"""Web control panel for the light show.  python web.py [--lan] [--simulate] [--port 8420]"""
import argparse, base64, copy, ipaddress, json, subprocess, sys, threading, time
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file
import hue, show

app = Flask(__name__)
SCENES = show.SCENES
STRIP_PX, PREVIEW_FPS = 48, show.FPS // 2


class Player(threading.Thread):
    """Owns audio and packet output. `devices` always matches `frames`, even while a new render runs."""
    def __init__(self, simulate):
        super().__init__(daemon=True)
        self.lock, self.simulate = threading.RLock(), simulate
        self.cfg = show.load_config()
        self.audio, self.pos, self.marks = None, 0.0, {}
        self.version, self.rendering, self.error, self.found = 0, False, None, []
        self.bridges = []
        self.load(self.cfg)

    def load(self, cfg):
        frames = show.load_frames(cfg)
        n = len(frames[0])
        parts = []
        for d, f in zip(cfg["devices"], frames):
            f = f[::show.FPS // PREVIEW_FPS]
            if "matrix" in d:
                f = f.reshape(len(f), 32, 2, 32, 2, 3).max((2, 4)).reshape(len(f), -1, 3)
            else:
                f = f[:, np.linspace(0, d["leds"] - 1, STRIP_PX).astype(int)]
            parts.append(f)
        blob = np.concatenate(parts, 1).tobytes()
        with np.load(show.FEATURES) as z:
            rms = z["rms"]
            step = show.FPS // PREVIEW_FPS
            music = {"beats": [round(float(b), 3) for b in z["beats"]], "phase": int(z["phase"]), "fps": PREVIEW_FPS, "parts": {},
                     "bands": base64.b64encode((z["bands"][:, ::step].T * 255).astype(np.uint8).tobytes()).decode()}
        if show.MELODY.exists():
            m = json.loads(show.MELODY.read_text())
            if m["song"] == cfg["song"]:
                music["parts"] = {role: m.get(key, []) for role, key in show.PARTS.items()}
        wave = [round(float(w.max()), 3) for w in np.array_split(rms, 600)]
        with self.lock:
            self.devices, self.frames, self.blob, self.wave = [dict(d) for d in cfg["devices"]], frames, blob, wave
            self.music = music
            self.duration, self.last = n / show.FPS, [-1] * len(frames)
            self.sender = show.Sender(self.devices)
            if self.simulate:
                self.sender.send = lambda k, rgb: None
            self.sender.brightness = cfg.get("brightness", 1.0)
            self.version += 1

    # --- transport
    def now(self):
        if self.audio is None:
            return self.pos
        t = self.audio.now()
        return self.pos if t is None else min(max(t, self.pos), self.duration)

    def play(self):
        with self.lock:
            if self.audio is None:
                a = show.Audio(show.ROOT / self.cfg["song"], self.pos, self.cfg.get("volume", 1.0),
                               self.cfg.get("audio_device"))
                a.stream.start()
                self.audio = a

    def pause(self, to=None, black=True):
        with self.lock:
            at = self.now()
            if self.audio:
                self.audio.stream.abort()
                self.audio.stream.close()
                self.audio = None
                if black:
                    self.sender.black()
            self.pos = at if to is None else min(max(to, 0), self.duration - .1)

    def seek(self, t):
        with self.lock:
            playing = self.audio is not None
            self.pause(t, black=False)
            if playing:
                self.play()

    def run(self):
        while True:
            try:
                with self.lock:
                    self.tick()
            except Exception as e:
                self.error = f"Playback stopped: {e}"
                with self.lock:
                    self.audio = None
                time.sleep(.5)
            time.sleep(.003)

    def tick(self):
        clock = time.monotonic()
        if self.audio and self.audio.done:
            self.pause(0)
        playing = self.audio is not None and self.audio.mark is not None
        now = self.now()
        for k, d in enumerate(self.devices):
            until = self.marks.get(d["ip"])
            if until:
                slot = -int(clock * 10)
                if clock > until:
                    del self.marks[d["ip"]]
                    self.sender.send(k, np.zeros((d["leds"], 3), np.uint8))
                elif slot != self.last[k]:
                    self.last[k] = slot
                    self.sender.send(k, show.identify_pattern(d))
            elif playing and d.get("enabled", True):
                rate = d.get("fps", show.FPS)
                slot = int((now + (self.cfg.get("offset_ms", 0) + d.get("offset_ms", 0)) / 1000) * rate)
                if slot != self.last[k] and slot >= 0:
                    self.last[k] = slot
                    self.sender.send(k, self.frames[k][min(int(slot * show.FPS / rate), len(self.frames[k]) - 1)])

    # --- rendering runs in its own process so it cannot disturb a show that is playing
    def rerender(self, before):
        self.rendering, self.error = True, None

        def work():
            try:
                while True:                                         # again if something changed meanwhile
                    with self.lock:
                        cfg = copy.deepcopy(self.cfg)
                    r = subprocess.run([sys.executable, str(show.ROOT / "show.py"), "render"], capture_output=True, text=True)
                    if r.returncode:
                        raise RuntimeError((r.stderr.strip().splitlines() or ["unknown error"])[-1])
                    with self.lock:
                        same = show.render_key(cfg) == show.render_key(self.cfg)
                    if same:
                        break
                self.load(cfg)
            except Exception as e:
                self.error = f"Render failed, changes undone: {e}"
                with self.lock:
                    self.cfg.update(before)
                    show.save_config(self.cfg)
            self.rendering = False
        threading.Thread(target=work, daemon=True).start()


player = None


@app.before_request
def guard():
    # Only answer to localhost or a plain IP, so other websites cannot reach this server through DNS tricks.
    host = request.host.rsplit(":", 1)[0].strip("[]")
    if host != "localhost":
        try:
            ipaddress.ip_address(host)
        except ValueError:
            abort(403)
    if request.method == "POST" and not isinstance(request.get_json(), dict):   # non-JSON is refused with 415
        abort(400)


@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
@app.errorhandler(TypeError)
def bad_input(e):
    return jsonify(error=f"Invalid request: {e}"), 400


def state():
    p = player
    with p.lock:
        return jsonify(pos=p.now(), playing=p.audio is not None, version=p.version, rendering=p.rendering,
                       error=p.error or hue.stream.error)


@app.get("/")
def index():
    return send_file(show.ROOT / "index.html", max_age=0)


@app.get("/api/state")
def get_state():
    return state()


@app.get("/api/show")
def get_show():
    import sounddevice as sd
    p = player
    api = sd.query_hostapis(sd.default.hostapi if isinstance(sd.default.hostapi, int) and sd.default.hostapi >= 0 else 0)
    outs = [f"{d['name']}, {api['name']}" for d in map(sd.query_devices, api["devices"]) if d["max_output_channels"] > 0]
    with p.lock:
        c = p.cfg
        return jsonify(song=c["song"], duration=p.duration, version=p.version, simulate=p.simulate, wave=p.wave,
                       hue_paired=bool(hue.load()),
                       cues=c["cues"], scenes=SCENES,
                       devices=[{**d, "map": m} for d, m in zip(c["devices"], show.room_map(c["devices"]))],
                       preview_devices=p.devices,
                       fps=PREVIEW_FPS, strip_px=STRIP_PX, outputs=outs, audio_device=c.get("audio_device"),
                       volume=c.get("volume", 1.0), brightness=c.get("brightness", 1.0), offset_ms=c.get("offset_ms", 0))


@app.get("/visualizer.js")
def visualizer():
    return send_file(show.ROOT / "visualizer.js", mimetype="text/javascript", max_age=0)


@app.get("/api/music")
def get_music():
    """Beats, loudness per band and the written notes, for the visualizer."""
    return jsonify(player.music)


@app.get("/api/preview.bin")
def get_preview():
    return Response(player.blob, mimetype="application/octet-stream")


@app.post("/api/transport")
def transport():
    b, p = request.json, player
    p.error = None
    action = b["action"]
    try:
        if action == "play": p.play()
        elif action == "pause": p.pause()
        elif action == "stop": p.pause(0)
        elif action == "seek": p.seek(float(b["pos"]))
        else: raise ValueError("unknown action")
    except (ValueError, KeyError, TypeError):
        raise
    except Exception as e:
        p.error = f"Could not start audio: {e}"
    return state()


@app.post("/api/settings")
def settings():
    b, p = request.json, player
    with p.lock:
        for key, lo, hi in (("volume", 0, 1), ("brightness", 0, 1), ("offset_ms", -1000, 1000)):
            if key in b:
                v = float(b[key])
                if not lo <= v <= hi:
                    raise ValueError(key)
                p.cfg[key] = v
        p.sender.brightness = p.cfg.get("brightness", 1.0)
        if p.audio:
            p.audio.volume = p.cfg.get("volume", 1.0)
        if "audio_device" in b:
            p.cfg["audio_device"] = b["audio_device"] or None
            if p.audio:
                p.seek(p.now())
        show.save_config(p.cfg)
    return state()


@app.post("/api/device")
def device():
    b, p = request.json, player
    with p.lock:
        ips = b.get("ips") or [b["ip"]]
        both = [d for d in p.cfg["devices"] + p.devices if d["ip"] in ips]
        if not both:
            raise ValueError("unknown device")
        if b.get("identify"):
            p.marks.update({ip: time.monotonic() + 3 for ip in ips})
            return state()
        for d in both:
            if "enabled" in b:
                d["enabled"] = bool(b["enabled"])
            if "role" in b and "matrix" not in d and "hue" not in d:
                if b["role"] not in (None, *show.PARTS):
                    raise ValueError("role")
                d["role"] = b["role"]
            if "offset_ms" in b:
                d["offset_ms"] = min(1000.0, max(-1000.0, float(b["offset_ms"])))
        if b.get("enabled") is False and p.audio:
            for k, d in enumerate(p.devices):
                if d["ip"] in ips:
                    p.sender.send(k, np.zeros((d["leds"], 3), np.uint8))
        show.save_config(p.cfg)
        if ("enabled" in b or "role" in b) and not p.rendering:                      # the remaining lights share out the parts again
            p.rerender({})
    return state()


def clean_map(m):
    p = [round(float(v), 4) for v in m["p"]]
    if len(p) != 4 or not all(0 <= v <= 1 for v in p) or m["shape"] not in ("line", "loop"):
        raise ValueError("bad position")
    out = {"p": p, "shape": m["shape"], "ccw": bool(m.get("ccw"))}
    if m.get("z") is not None:
        z = [round(float(v), 3) for v in m["z"]]
        if len(z) != 2 or not all(0 <= v <= 1 for v in z):
            raise ValueError("bad height")
        out["z"] = z
    return out


@app.post("/api/layout")
def layout():
    """Device membership, room map and cues: everything that needs a new render."""
    b, p = request.json, player
    with p.lock:
        if p.rendering:
            return jsonify(error="Still rendering the last change."), 409
        known = {d["ip"]: d for d in p.found} | {d["ip"]: d for d in p.cfg["devices"]}
        maps = {ip: clean_map(m) for ip, m in b["maps"].items()}
        devices = [{**known[ip], "map": maps[ip]} for ip in dict.fromkeys(b["order"])]
        if all("matrix" in d for d in devices):
            raise ValueError("keep at least one LED strip in the show")
        if any("matrix" in d and d["matrix"] != [64, 64] for d in devices):
            raise ValueError("only 64x64 matrices are supported")
        cues = sorted([round(float(t), 2), s] for t, s in b["cues"])
        if not cues or any(s not in SCENES or not 0 <= t < p.duration for t, s in cues):
            raise ValueError("bad section list")
        cues[0][0] = 0
        before = {"devices": p.cfg["devices"], "cues": p.cfg["cues"]}
        p.cfg.update(devices=devices, cues=cues)
        show.save_config(p.cfg)
        p.rerender(before)
    return state()


@app.errorhandler(hue.HueError)
def hue_failed(e):
    return jsonify(error=str(e)), 502


@app.post("/api/hue/find")
def hue_find():
    player.bridges = hue.find(player.subnet)
    return jsonify(bridges=player.bridges)


@app.post("/api/hue/pair")
def hue_pair():
    ip = request.json["ip"]
    if ip not in [b["ip"] for b in player.bridges]:
        raise ValueError("unknown bridge")
    return jsonify(paired=hue.pair(ip))


@app.post("/api/hue/areas")
def hue_areas():
    return jsonify(areas=[{"id": a["id"], "name": a["name"], "lights": [c["name"] for c in a["channels"]]}
                          for a in hue.areas()])


@app.post("/api/hue/use")
def hue_use():
    area = next((a for a in hue.areas() if a["id"] == request.json["id"]), None)
    if not area or not area["channels"]:
        raise ValueError("that area has no lights")
    p = player
    with p.lock:
        if p.rendering:
            return jsonify(error="Still rendering the last change."), 409
        before = {"devices": p.cfg["devices"]}
        maps = show.room_map(p.cfg["devices"])                      # keep the others where they are now
        p.cfg["devices"] = [{**d, "map": m} for d, m in zip(p.cfg["devices"], maps) if "hue" not in d] + hue.as_devices(area)
        show.save_config(p.cfg)
        p.rerender(before)
    return state()


@app.post("/api/scan")
def scan():
    found = show.scan(player.subnet)
    player.found = found
    return jsonify(found=found)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--lan", action="store_true", help="also allow phones and other devices on your network (no password)")
    ap.add_argument("--simulate", action="store_true", help="do everything except send to the lights")
    ap.add_argument("--subnet", default=show.local_subnet(), help="first three numbers of your network, e.g. 192.168.1")
    a = ap.parse_args()
    player = Player(a.simulate)
    player.subnet = a.subnet
    player.start()
    print(f"Light show: http://localhost:{a.port}" + ("  (simulating, lights untouched)" if a.simulate else ""), flush=True)
    from waitress import serve
    try:
        serve(app, host="0.0.0.0" if a.lan else "127.0.0.1", port=a.port, threads=8)
    finally:
        player.pause()
        time.sleep(.1)
        hue.stream.close()
