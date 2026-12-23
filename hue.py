"""Philips Hue Entertainment: pairing, areas and the encrypted low-latency colour stream."""
import hashlib, http.client, json, os, socket, ssl, struct, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEYS = Path(__file__).parent / "hue.json"                           # access keys: stays on this PC
HTTPS_PORT, STREAM_PORT = 443, 2100
RATE, IDLE = 50, 3.0                                                # messages per second; seconds until release


class HueError(Exception):
    pass


def load():
    return json.loads(KEYS.read_text()) if KEYS.exists() else {}


def save(data):
    tmp = KEYS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, KEYS)


def call(ip, method, path, body=None, key=None, cert=None):
    """One HTTPS request. The bridge's certificate is self-issued, so it is remembered at pairing and compared."""
    conn = http.client.HTTPSConnection(ip, HTTPS_PORT, timeout=5, context=ssl._create_unverified_context())
    try:
        conn.connect()
        seen = hashlib.sha256(conn.sock.getpeercert(True)).hexdigest()
        if cert and seen != cert:
            raise HueError("The Hue bridge's identity has changed. Connect it again.")
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json", **({"hue-application-key": key} if key else {})})
        r = conn.getresponse()
        text = r.read()
        if r.status in (401, 403):
            raise HueError("The Hue bridge refused the saved key. Connect it again.")
        if r.status >= 400:
            raise HueError(f"The Hue bridge answered with error {r.status}.")
        return (json.loads(text) if text.strip() else {}), r.headers, seen
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise HueError(f"Could not reach the Hue bridge: {e}") from e
    finally:
        conn.close()


def find(subnet):
    def probe(i):
        ip = f"{subnet}.{i}"
        for wait in (.5, 1.5):
            try:
                socket.create_connection((ip, HTTPS_PORT), wait).close()
                break
            except OSError:
                pass
        else:
            return None
        try:
            d = call(ip, "GET", "/api/config")[0]
            return {"ip": ip, "name": d["name"]} if "bridgeid" in d else None
        except (HueError, KeyError, TypeError):
            return None
    with ThreadPoolExecutor(128) as ex:
        return [b for b in ex.map(probe, range(1, 255)) if b]


def pair(ip):
    """True once the button has been pressed, False while waiting for it."""
    answer, _, cert = call(ip, "POST", "/api", {"devicetype": "light_show#pc", "generateclientkey": True})
    first = answer[0]
    if "error" in first:
        if first["error"].get("type") == 101:
            return False
        raise HueError(first["error"].get("description", "Pairing failed."))
    key, psk = first["success"]["username"], first["success"]["clientkey"]
    app = call(ip, "GET", "/auth/v1", key=key, cert=cert)[1].get("hue-application-id") or key
    save({"ip": ip, "key": key, "psk": psk, "app": app, "cert": cert})
    return True


def get(kind, h):
    return call(h["ip"], "GET", f"/clip/v2/resource/{kind}", key=h["key"], cert=h["cert"])[0]["data"]


def areas():
    h = load()
    owner = {e["id"]: e["owner"]["rid"] for e in get("entertainment", h)}
    names = {d["id"]: d["metadata"]["name"] for d in get("device", h)}
    out = []
    for a in get("entertainment_configuration", h):
        chans, seen = [], {}
        for c in a["channels"]:
            rid = c["members"][0]["service"]["rid"] if c.get("members") else None
            name = names.get(owner.get(rid), f"Hue light {c['channel_id'] + 1}")
            seen[name] = seen.get(name, 0) + 1
            chans.append({"channel": c["channel_id"], "name": name if seen[name] == 1 else f"{name} {seen[name]}",
                          "x": c["position"]["x"], "z": c["position"]["z"]})
        out.append({"id": a["id"], "name": a["metadata"]["name"], "channels": chans})
    return out


def as_devices(area):
    """Show devices for an area, placed on the room map where the Hue app says they are."""
    near = lambda v: min(.97, max(.03, v))
    out = []
    for c in area["channels"]:
        x, y = near((c["x"] + 1) / 2), near((1 - c["z"]) / 2)
        out.append({"name": c["name"], "ip": f"hue-{c['channel']}", "leds": 1,
                    "hue": {"area": area["id"], "channel": c["channel"]},
                    "map": {"p": [round(x, 3), round(max(0, y - .07), 3), round(x, 3), round(min(1, y + .07), 3)],
                            "shape": "line", "ccw": False}})
    return out


class Stream:
    """Connects when colours arrive and hands the lights back once they stop."""
    def __init__(self):
        self.lock, self.colours, self.area = threading.Lock(), {}, None
        self.used, self.thread, self.error, self.live = 0.0, None, None, False

    def set(self, area, channel, rgb):
        with self.lock:
            if area != self.area:
                self.area, self.colours = area, {}
            self.colours[channel] = tuple(int(v) for v in rgb)
            self.used = time.monotonic()
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()

    def idle(self):
        return time.monotonic() - self.used > IDLE

    def run(self):
        while True:
            try:
                self.session()
                self.error = None
            except Exception as e:
                self.error = f"Hue lights: {e}"
                time.sleep(2)                                       # the bridge needs a moment before a retry
            self.live = False
            with self.lock:
                if self.idle():
                    self.thread = None
                    return

    def session(self):
        from mbedtls import tls
        h, area = load(), self.area
        if not h:
            raise HueError("not connected")
        path = f"/clip/v2/resource/entertainment_configuration/{area}"
        call(h["ip"], "PUT", path, {"action": "start"}, h["key"], h["cert"])
        sock = None
        try:
            conf = tls.DTLSConfiguration(pre_shared_key=(h["app"], bytes.fromhex(h["psk"])),
                                         ciphers=("TLS-PSK-WITH-AES-128-GCM-SHA256",), validate_certificates=False)
            sock = tls.ClientContext(conf).wrap_socket(socket.socket(socket.AF_INET, socket.SOCK_DGRAM), server_hostname=None)
            sock.settimeout(4)
            sock.connect((h["ip"], STREAM_PORT))
            sock.do_handshake()
            self.live, self.error, due = True, None, time.perf_counter()
            while not self.idle() and self.area == area:
                with self.lock:
                    colours = dict(self.colours)
                sock.send(message(area, colours))
                due = max(due + 1 / RATE, time.perf_counter() - .05)
                time.sleep(max(0, due - time.perf_counter()))
        finally:
            self.live = False
            if sock:
                sock.close()
            try:
                call(h["ip"], "PUT", path, {"action": "stop"}, h["key"], h["cert"])
            except HueError:
                pass                                                # the bridge lets go by itself after 10 seconds

    def close(self):
        """Release the lights now (used when the program ends)."""
        self.used = -IDLE * 2
        t = self.thread
        if t:
            t.join(6)


def message(area, colours):
    out = b"HueStream" + bytes([2, 0, 0, 0, 0, 0, 0]) + area.encode()
    for channel, (r, g, b) in sorted(colours.items()):
        out += struct.pack(">BHHH", channel, r * 257, g * 257, b * 257)
    return out


stream = Stream()
