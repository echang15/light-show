"""Builds docs/demo.json and docs/frames.bin.gz for the project page.

Writes a small arrangement of Carol of the Bells (Leontovych, public domain), then lights a made-up
room with the real choreography in show.py. The page plays the same notes, so no audio is published.
"""
import gzip, json, sys, tempfile, wave
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import show

BEAT, FPS, PX = .325, 20, 40
PLAN = [("candle", 8), ("bells", 8), ("comets", 8), ("wipe", 12), ("meters", 8), ("explosion", 8), ("snowfall", 8),
        ("build", 8), ("candycane", 8), ("pingpong", 8), ("stack", 8), ("finale", 7)]
ROOM = [
    {"name": "Bookshelf", "leds": 90, "role": "melody", "map": {"p": [.07, .88, .07, .2], "shape": "line"}},
    {"name": "TV", "leds": 120, "role": "bass", "map": {"p": [.14, .42, .36, .76], "shape": "loop"}},
    {"name": "Window", "leds": 150, "map": {"p": [.4, .12, .72, .12], "shape": "line"}},
    {"name": "Fireplace", "leds": 100, "map": {"p": [.79, .5, .95, .86], "shape": "loop"}},
    {"name": "Matrix", "leds": 4096, "matrix": [64, 64], "map": {"p": [.82, .22, .92, .22], "shape": "line"}},
] + [{"name": f"Monitor bar {i + 1}", "leds": 1, "hue": {"area": "", "channel": i}, "map": {"p": p, "shape": "line"}}
     for i, p in enumerate([[.45, .5, .45, .66], [.48, .44, .55, .44], [.59, .44, .66, .44],
                            [.69, .5, .69, .66], [.59, .72, .66, .72], [.48, .72, .55, .72]])]
for r in ROOM:                                                      # the room is drawn from the front, so up is up
    x1, y1, x2, y2 = r["map"]["p"]
    r["map"]["z"] = [round(1 - y1, 2), round(1 - y2, 2)] if r["map"]["shape"] == "line" else [round(1 - y2, 2), round(1 - y1, 2)]


def compose():
    """Notes as [start beat, beats, MIDI note, instrument, loudness, pan]."""
    out, tune, bar = [], [], 0
    add = lambda b, d, n, i, v, p=0: out.append([b, d, n, i, v, p])
    motif = ((0, 1, 79), (1, .5, 78), (1.5, .5, 79), (2, 1, 76))
    bass = (40, 38, 36, 35)
    chords = ((52, 55, 59), (50, 54, 57), (48, 52, 57), (47, 51, 54))
    theme = ((83, 83, 83, 81, 79), (81, 81, 81, 79, 78), (79, 79, 79, 78, 76), (75, 76, 78, 79, 78))
    for look, bars in PLAN:
        for k in range(bars):
            s, c = bar * 3, k % 4
            def bell(v, up=0, p=0, i="bell"):
                for b, d, n in motif:
                    add(s + b, d, n + up, i, v, p)
                    tune.append([s + b, d, n])
            def band(v):
                add(s, 1.4, bass[c], "bass", v); add(s + 1.5, 1.2, bass[c] + 12, "bass", v * .8)
                add(s, .5, 36, "kick", v); add(s + 1, .3, 60, "snare", v * .5); add(s + 2, .3, 60, "snare", v * .7)
                for h in range(6):
                    add(s + h / 2, .1, 90, "hat", v * .3)
            def pad(v):
                for n in chords[c]:
                    add(s, 3, n, "pad", v)
            if look == "candle":
                pad(.12 + .06 * k)
                n = (64, 71, 67, 66, 64, 67, 71, 76)[k]
                add(s, 3, n, "bell", .35 + .05 * k); tune.append([s, 2.8, n])
            elif look == "bells":
                bell(.7)
                if k > 3: add(s, 3, bass[c] + 12, "bass", .5)
            elif look == "comets":
                bell(.65); pad(.25)
                for h in range(6): add(s + h / 2, .5, chords[c][h % 3] + 12, "pluck", .35, -.5 + h / 5)
            elif look == "wipe":
                bell(.8); band(.8); pad(.35)
            elif look == "meters":
                band(.6 + .1 * (k % 3))
                for b, n in zip((0, .5, 1, 1.5, 2), theme[c]):
                    add(s + b, .5 if b < 2 else 1, n, "pluck", .7); tune.append([s + b, .5 if b < 2 else 1, n])
            elif look == "explosion":
                bell(.6); pad(.35)
                if k % 2 == 0:
                    add(s, 2, 30, "boom", 1)
                    for n in (64, 67, 71, 76): add(s, 4, n, "bell", .5)
            elif look == "snowfall":
                bell(.45, 12)
                if k % 2: add(s, 3, 88, "bell", .2)
            elif look == "build":
                v = .25 + .09 * k
                for h in range(6 if k < 7 else 4):
                    add(s + h / 2, .4, 64 + (k // 2) * 2 + (h % 2) * 3, "pluck", v); add(s + h / 2, .2, 60, "snare", v * .6)
                    if h % 2 == 0: tune.append([s + h / 2, .9, 64 + (k // 2) * 2])
                add(s, 2.2, 35, "bass", v)
            elif look == "candycane":
                bell(.8); band(.9); pad(.4)
            elif look == "pingpong":
                bell(.85, 0 if k % 2 == 0 else -12, -.8 if k % 2 == 0 else .8); band(.8)
            elif look == "stack":
                band(.9); pad(.35)
                run = (71, 73, 75, 76, 78, 79) if c < 2 else (81, 79, 78, 76, 75, 71)
                for h, n in enumerate(run):
                    add(s + h / 2, .5, n, "pluck", .75); tune.append([s + h / 2, .5, n])
            else:
                if k == 0:
                    add(s, 3, 30, "boom", 1); add(s, 9, 28, "bass", .8)
                    for n in (52, 59, 64, 67, 71, 76): add(s, 9, n, "bell", .6)
                elif k < 5:
                    n = (83, 79, 76, 71)[k - 1]
                    add(s, 3, n, "bell", .4 - .05 * k); tune.append([s, 2, n])
            bar += 1
    return sorted(out), sorted(tune), bar


def synth(notes, seconds, sr=22050):
    """Rough sound, only for the analysis."""
    y, rng = np.zeros(int(seconds * sr) + sr), np.random.default_rng(1)
    for b, d, n, kind, v, _ in notes:
        f, i = 440 * 2 ** ((n - 69) / 12), int(b * BEAT * sr)
        t = np.arange(int(sr * max(.25, min(d * BEAT * 1.4, 2.5)))) / sr
        w = 2 * np.pi * f * t
        if kind == "bell": s = (np.sin(w) + .4 * np.sin(2 * w) + .2 * np.sin(5.4 * w)) * np.exp(-t * 3)
        elif kind == "pluck": s = (np.sin(w) + .5 * np.sin(2 * w) + .3 * np.sin(3 * w)) * np.exp(-t * 6)
        elif kind == "bass": s = (np.sin(w) + .4 * np.sin(2 * w)) * np.exp(-t * 2)
        elif kind == "pad": s = np.sin(w) * np.minimum(1, t * 5) * .7
        elif kind in ("kick", "boom"): s = 1.6 * np.sin(2 * np.pi * (45 * t + 3 * (1 - np.exp(-t * 30)))) * np.exp(-t * (12 if kind == "kick" else 3))
        else: s = rng.normal(size=len(t)) * np.exp(-t * (18 if kind == "snare" else 60)) * .6
        y[i:i + len(s)] += s[:len(y) - i] * v * .2
    return y / abs(y).max() * .9


def main():
    notes, tune, bars = compose()
    seconds = bars * 3 * BEAT
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        show.ROOT, show.CONFIG = d, d / "show.json"
        show.FEATURES, show.SHOW, show.MELODY = d / "features.npz", d / "frames.npz", d / "melody.json"
        with wave.open(str(d / "demo.wav"), "wb") as w:
            w.setparams((1, 2, 22050, 0, "NONE", ""))
            w.writeframes((synth(notes, seconds) * 32767).astype("<i2").tobytes())
        show.analyze(d / "demo.wav")
        f = dict(np.load(show.FEATURES))
        f.update(beats=np.arange(bars * 3) * BEAT, phase=0)         # the score is exact, so no need to guess
        np.savez(show.FEATURES, **f)
        timed = lambda part: [[b * BEAT, (b + l) * BEAT - .02, n] for b, l, n in part]
        low = [[b, l, n] for b, l, n, kind, *_ in notes if kind == "bass"]
        show.MELODY.write_text(json.dumps({"song": "demo.wav", "notes": timed(tune), "bass": timed(low)}))
        cues, at = [], 0
        for look, k in PLAN:
            cues.append([round(at * 3 * BEAT, 3), look]); at += k
        cfg = {"song": "demo.wav", "cues": cues, "devices": [{"ip": "", **r} for r in ROOM]}
        frames = show.load_frames(cfg)
    parts, lights = [], []
    for r, x in zip(ROOM, frames):
        x = x[::show.FPS // FPS]
        if "matrix" in r:
            x = x.reshape(len(x), 32, 2, 32, 2, 3).max((2, 4)).reshape(len(x), -1, 3)
        elif "hue" not in r:
            x = x[:, np.linspace(0, r["leds"] - 1, PX).astype(int)]
        parts.append(x)
        lights.append({"name": r["name"], "n": x.shape[1], "kind": "matrix" if "matrix" in r else "bar" if "hue" in r else "strip", **r["map"]})
    data = np.concatenate(parts, 1) & 0xF8                          # 32 levels per colour is plenty on screen
    out = REPO / "docs"
    (out / "frames.bin.gz").write_bytes(gzip.compress(data.tobytes(), 9, mtime=0))
    wave_ = [round(float(w.max()), 2) for w in np.array_split(f["rms"], 240)]
    (out / "demo.json").write_text(json.dumps({"fps": FPS, "beat": BEAT, "seconds": seconds, "lights": lights, "cues": cues,
        "looks": {k: show.SCENES[k] for k, _ in PLAN}, "wave": wave_, "notes": [[round(v, 3) if isinstance(v, float) else v for v in n] for n in notes]},
        separators=(",", ":")))
    print(f"{seconds:.1f} s, {len(data)} frames,", {p.name: f"{p.stat().st_size / 1024:.0f} KB" for p in out.glob("*.*")})


if __name__ == "__main__":
    main()
