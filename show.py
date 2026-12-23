"""Music-synchronised WLED show. Commands: setup | render | preview | identify | play"""
import argparse, functools, hashlib, json, os, socket, struct, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import hue

ROOT = Path(__file__).parent
CONFIG, FEATURES, SHOW = ROOT / "show.json", ROOT / "features.npz", ROOT / "frames.npz"
MELODY = ROOT / "melody.local.json"                                 # [start, end, MIDI note]; your own, not in git
if not MELODY.exists():
    MELODY = ROOT / "melody.json"
PARTS = {"melody": "notes", "piano": "piano", "grand": "grand", "bass": "bass"}       # what a light can play: its key in the file
FPS = 40
RED, GREEN, WHITE = np.array([1, .02, 0]), np.array([0, .9, .08]), np.array([1, .85, .65])
ICE, BLUE, GOLD = np.array([.45, .8, 1]), np.array([.02, .12, 1]), np.array([1, .5, .04])
VIOLET = np.array([.6, .05, 1])


def load_config():
    if not CONFIG.exists():
        sys.exit("No show.json yet. Copy show.example.json to show.json first (see README.md).")
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def save_config(cfg):
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG)


def render_key(cfg):
    """Changes only when something that affects the rendered frames changes."""
    parts = [cfg["song"], cfg["cues"], [[d["leds"], d.get("matrix"), d.get("enabled", True), m, "hue" in d, d.get("role")] for d, m in zip(cfg["devices"], room_map(cfg["devices"]))],
             MELODY.read_text() if MELODY.exists() else "",
             Path(__file__).read_text(encoding="utf-8").split("# ---------------------------------------------------------------- preview")[0]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


# ---------------------------------------------------------------- analysis
def analyze(song):
    import librosa
    y, sr = librosa.load(song, sr=22050)
    hop = 512
    S = np.abs(librosa.stft(y, hop_length=hop))
    freq = librosa.fft_frequencies(sr=sr)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=sr)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, start_bpm=180, tightness=200)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr)
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C4"), n_bins=36))
    pitch = np.array([cqt[:, o + 1:o + 6].sum(1).argmax() if o + 1 < cqt.shape[1] else 0 for o in onsets])
    grid = np.arange(int(len(y) / sr * FPS)) / FPS
    norm = lambda v: np.clip(np.interp(grid, times, v / np.percentile(v, 98)), 0, 1)
    edges = np.geomspace(50, 9000, 17)
    bands = np.array([norm(S[(freq >= a) & (freq < b)].mean(0)) for a, b in zip(edges, edges[1:])])
    # Downbeat: the phase of the 3-beat bar with the strongest accents.
    accent = env[beats] / env.max() + S[freq < 150].mean(0)[beats] / S[freq < 150].mean(0).max()
    phase = int(np.argmax([accent[k::3].mean() for k in range(3)]))
    np.savez(FEATURES, song=str(song), beats=times[beats], phase=phase, onsets=times[onsets],
             pitch=pitch, strength=env[onsets] / np.percentile(env[onsets], 95),
             rms=norm(np.sqrt((S ** 2).mean(0))), high=norm(S[freq > 5000].mean(0)),
             bands=bands, grid=grid)


# ---------------------------------------------------------------- choreography
SCENES = {   # look: (label, what you should see)
    "candle": ("Candlelight", "Warm pools wake up one light at a time and swell with the volume"),
    "bells": ("Bells", "The four-note bell tune hops from light to light"),
    "comets": ("Comets", "A comet flies across the room and back"),
    "wipe": ("Colour wall", "A wall of colour pushes across the room, then up and down"),
    "meters": ("Meters", "Each light follows its own part of the band, from bass to treble"),
    "explosion": ("Explosion", "Bursts spread from the middle of the room outwards"),
    "snowfall": ("Snowfall", "Calm blue with falling snow"),
    "build": ("Build", "Light climbs the room beat by beat, then blackout"),
    "candycane": ("Candy cane", "Red and white stripes scroll through every light"),
    "pingpong": ("Call and answer", "The left and right of the room take turns"),
    "stack": ("Stacking blocks", "A block flies in on every beat and piles up"),
    "finale": ("Lights out", "Everything glows, then goes out one light at a time"),
}
ASPECT = 2.0                                                        # the room map is twice as wide as tall


def default_map(k, count):
    x = (k + .5) / count
    w = min(.4 / count, .1)
    y = (.25, .5, .75)[k % 3]                                       # staggered so the names stay readable
    return {"p": [round(x - w, 3), y, round(x + w, 3), y], "shape": "line"}


def points(d):
    """How many points the effects are drawn on. A Hue light shows one colour: the blend of 24 points."""
    return 24 if "hue" in d else d["leds"]


def room_map(devices):
    return [d.get("map") or default_map(k, len(devices)) for k, d in enumerate(devices)]


def positions(m, n):
    """Room x, y (0..1, y down) of every LED on a strip drawn as a line or a rectangular loop."""
    x1, y1, x2, y2 = m["p"]
    s = np.linspace(0, 1, n)
    if m["shape"] == "line":
        return x1 + (x2 - x1) * s, y1 + (y2 - y1) * s
    a, b = ((x2, y1), (x1, y2)) if not m.get("ccw") else ((x1, y2), (x2, y1))
    pts = np.array([(x1, y1), a, (x2, y2), b, (x1, y1)])
    seg = np.hypot(np.diff(pts[:, 0]) * ASPECT, np.diff(pts[:, 1]))
    at = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-9)
    return np.interp(s, at, pts[:, 0]), np.interp(s, at, pts[:, 1])


def heights(m, py):
    """Real height of every LED, 0 at the floor to 1 at the ceiling, or None if the map gives none.
    "z" is [start, end] for a line and [bottom, top] for a loop, which is taken as an upright frame."""
    if "z" not in m:
        return None
    a, b = m["z"]
    if m["shape"] == "line":
        return np.linspace(a, b, len(py))
    return a + (b - a) * (py.max() - py) / max(np.ptp(py), 1e-9)


class Points:
    """LEDs as the effects see them. u: progress across the room, lx: progress across one light,
    y: from top to bottom, climb: the order a rising effect reaches them."""
    def __init__(self, u, y, lx, rank, n, d=None, seed=None):
        self.u, self.y, self.lx, self.rank, self.n = u, y, lx, rank, n
        self.climb = u
        self.d = abs(u - .5) * 2 if d is None else d                # distance from the middle of the room
        self.seed = np.random.default_rng(5).random(u.shape) if seed is None else seed


def mix(mask, colour):
    return np.asarray(mask, float)[..., None] * colour


class Choreographer:
    def __init__(self, cfg, f):
        self.f = f
        devs, maps = cfg["devices"], room_map(cfg["devices"])
        self.strips = [(k, d) for k, d in enumerate(devs) if "matrix" not in d]
        used = [k for k, d in self.strips if d.get("enabled", True)] or [k for k, _ in self.strips]
        self.maps, at, self.place, self.tall = maps, 0, {}, {}
        for k, d in self.strips:
            px, py = positions(maps[k], points(d))
            along = px if np.ptp(px) * ASPECT >= np.ptp(py) * .7 else -py   # left to right, or bottom to top
            z = heights(maps[k], py)
            self.tall[k] = np.full(len(py), z is not None)
            if z is not None:
                py = 1 - z
                if maps[k]["shape"] == "line" and np.ptp(z) > .15:  # a post: runs from bottom to top
                    along = z
            self.place[k] = (slice(at, at + points(d)), (along - along.min()) / max(np.ptp(along), 1e-9), py)
            at += points(d)
        self.beats, self.phase = f["beats"], int(f["phase"])
        first = self.beats[self.phase::3]
        self.cues = [(float(first[np.argmin(abs(first - t))]) if t else 0.0, s) for t, s in cfg["cues"]]
        self.cue_times = np.array([c[0] for c in self.cues])
        self.end = float(f["grid"][-1])
        self.swell = np.convolve(f["rms"], np.ones(20) / 20, "same")
        self.bands = self.falloff(f["bands"].copy())
        self.setup_matrix()

        parts = {}
        if MELODY.exists():
            m = json.loads(MELODY.read_text())
            if m["song"] == cfg["song"]:
                parts = {r: np.array(m.get(key, []), float).reshape(-1, 3) for r, key in PARTS.items() if m.get(key)}
        self.players = {k: devs[k]["role"] for k in used if devs[k].get("role") in parts and "hue" not in devs[k]}
        self.parts = {r: parts[r] for r in set(self.players.values())}
        self.keys = {r: self.section_keys(t) for r, t in self.parts.items()}
        # In each section, lights busy with a part step out and the rest share the look between them.
        self.casts, self.cast = [], {}
        for a, b in zip(self.cue_times, [*self.cue_times[1:], self.end]):
            busy = {r for r in self.parts if np.mean([self.plays(r, t) for t in np.linspace(a, b - .05, 60)]) > .5}
            out = frozenset(k for k, r in self.players.items() if r in busy)
            if len(out) == len(used):
                out = frozenset()
            if out not in self.cast:
                self.cast[out] = self.arrange([k for k in used if k not in out])
            self.casts.append(out)
        self.__dict__.update(self.cast[self.casts[0]])

    def arrange(self, used):
        """Share the room between these lights. Returns everything the looks need to know about it."""
        middle = lambda k, i=0: (self.maps[k]["p"][i] + self.maps[k]["p"][i + 2]) / 2
        hue_lights = {k for k, d in self.strips if "hue" in d}
        bars = [k for k in used if k in hue_lights]                 # all Hue lights together count as one light
        units = [[k] for k in used if k not in bars] + ([bars] if bars else [])
        # across the room, and down the map between lights that are about as far across
        units.sort(key=lambda unit: (round(np.mean([middle(k) for k in unit]), 1), np.mean([middle(k, 1) for k in unit])))
        slot = {k: r for r, unit in enumerate(units) for k in unit}
        n, share = len(units), {}
        lx, y = (np.concatenate([p[i] for p in self.place.values()]) for i in (1, 2))
        rank = np.concatenate([np.full(len(p[1]), slot.get(k, 0)) for k, p in self.place.items()])
        live = np.concatenate([np.full(len(p[1]), k in slot) for k, p in self.place.items()])
        lo, hi = y[live].min(), y[live].max()
        self.room = Points((rank + lx) / n, np.clip((y - lo) / max(hi - lo, .05), 0, 1), lx, rank, n)
        tall = np.concatenate(list(self.tall.values()))
        self.room.climb = np.where(tall, .85 * (1 - self.room.y) + .15 * lx, self.room.u)
        self.live, self.bar_at = live, {k: self.place[k][0] for k in bars}
        self.setup_bars(bars, self.maps, slot, n)
        g = np.array([b.mean(0) for b in np.array_split(self.f["bands"], n)])
        self.levels = self.falloff(g / np.percentile(g, 97, axis=1, keepdims=True))
        self.matrix_views(n)
        for name in ("room", "live", "bar_at", "bar_rows", "across", "downward", "ring", "bar_turn", "bar_left", "bar_low",
                     "levels", "views"):
            if name in self.__dict__:
                share[name] = self.__dict__[name]
        return share

    def section_keys(self, tune):
        """The notes each section uses, to be spread over the strip."""
        keys = []
        for a, b in zip(self.cue_times, [*self.cue_times[1:], self.end]):
            notes, count = np.unique(tune[(tune[:, 0] >= a - .05) & (tune[:, 0] < b), 2], return_counts=True)
            keep = notes[count >= .08 * count.sum()] if len(notes) else notes
            if len(notes) and count[count < .08 * count.sum()].sum() > .15 * count.sum():
                keep = notes                                        # a run up the scale uses many notes a little
            keys.append(keep if len(keep) > 1 else np.array([60., 84.]))
        return keys

    def plays(self, role, t):
        """0 to 1: how far a light has left the look to play its part. It stays through short rests."""
        tune = self.parts[role]
        k = np.searchsorted(tune[:, 0], t, "right")
        ago = t - tune[k - 1, 1] if k else 99
        soon = tune[k, 0] - t if k < len(tune) else 99
        if max(ago, 0) + max(soon, 0) < 1.5:
            return 1.0
        return float(np.clip(max(1 - max(ago - .2, 0) / .5, 1 - soon / .3), 0, 1))

    @staticmethod
    def falloff(v):
        """Meters jump up at once and sink slowly."""
        for i in range(1, v.shape[1]):
            v[:, i] = np.maximum(v[:, i], v[:, i - 1] - .035)
        return np.clip(v, 0, 1)

    def beat_at(self, t):
        """Musical position in beats, counted from the first downbeat."""
        return float(np.interp(t, self.beats, np.arange(len(self.beats)))) - self.phase if t >= self.beats[0] \
            else (t - self.beats[0]) / .325 - self.phase

    def context(self, i):
        self.i, self.t = i, i / FPS
        c = max(0, np.searchsorted(self.cue_times, self.t + 1e-6, "right") - 1)
        self.section = c
        self.__dict__.update(self.cast[self.casts[c]])
        start, self.scene = self.cues[c]
        stop = self.cue_times[c + 1] if c + 1 < len(self.cues) else self.end
        self.since, self.left, self.sp = self.t - start, stop - self.t, (self.t - start) / (stop - start)
        self.beat = max(0.0, self.beat_at(self.t) - self.beat_at(start))   # beats since this section began
        self.total = max(1.0, self.beat_at(stop) - self.beat_at(start))
        self.bar = self.beat / 3

    # --- looks: one clear movement each
    def candle(self, p):
        wake = np.clip(self.sp * (p.n + .3) - p.rank + .35, 0, 1)
        width = wake * (.12 + 1.0 * self.swell[self.i])
        pool = np.clip((width - abs(p.lx - .5) * 2) / .25 + .5, 0, 1) * np.minimum(1, wake * 3)
        return mix(pool * (.45 + .4 * self.swell[self.i]), GOLD)

    def bell_notes(self):
        """(which of the 4 notes, beats since it began, beats since it ended, bar) for recent notes."""
        out = []
        for bar in (int(self.bar) - 1, int(self.bar)):
            for k, (a, b) in enumerate(((0, 1), (1, 1.5), (1.5, 2), (2, 3))):
                age = self.beat - bar * 3 - a
                if bar >= 0 and age >= 0:
                    out.append((k if bar // 4 % 2 == 0 else 3 - k, age, self.beat - bar * 3 - b, bar))
        return out

    def bells(self, p):
        out = mix(np.ones(p.u.shape), BLUE * .05)
        for k, age, over, bar in self.bell_notes():
            where = p.rank == k % p.n if p.n <= 4 else p.rank * 4 // p.n == k
            fill = p.lx <= age / .3
            out = np.maximum(out, mix(where * fill * np.exp(-max(0, over) / .16), (ICE, GOLD)[bar // 8 % 2]))
        return out

    def comets(self, p):
        out = np.zeros(p.u.shape + (3,))
        lap, f = divmod(self.bar / 2, 1)
        for flip in ((lap % 2,) if self.bar < 8 else (0, 1)):
            behind = f * 1.35 - (1 - p.u if flip else p.u)
            tail = np.where(behind >= 0, np.exp(-behind / .11), 0)
            out = out + mix(tail, VIOLET if flip else ICE) + mix((behind >= 0) & (behind < .025), WHITE)
        return out

    def wipe(self, p):
        k, f = divmod(self.bar / 2, 1)
        c = p.u if self.bar % 16 < 8 else 1 - p.y
        c = c if k % 2 == 0 else 1 - c
        front = f * 1.12 - .04
        new, old = (RED, GREEN) if k % 2 == 0 else (GREEN, RED if k else GREEN * 0)
        return mix(c < front, new * .75) + mix(c >= front, old * .75) + mix(np.exp(-((c - front) / .025) ** 2), WHITE)

    def meters(self, p):
        level = self.levels[np.minimum(p.rank, len(self.levels) - 1), self.i]
        colour = np.where((p.lx < .55)[..., None], GREEN, np.where((p.lx < .82)[..., None], GOLD, RED))
        return mix(p.lx < level, 1) * colour * .8 + mix(abs(p.lx - level) < .02, WHITE)

    def explosion(self, p):
        f = self.bar / 2 % 1
        front = 1.35 * (1 - (1 - f) ** 1.7)
        ember = (p.d < front) * np.exp(-(front - np.minimum(p.d, front)) / .35) * (1 - f)
        return mix(ember, GOLD * .8 + RED * .2) + mix(np.exp(-((p.d - front) / .07) ** 2), WHITE)

    def snowfall(self, p):
        wave = .5 + .5 * np.sin(2 * np.pi * (p.u - self.t * .07))
        cycle = (self.t * (.12 + .1 * p.seed) + p.seed * 37) % 1
        star = np.clip(np.sin(np.pi * np.clip(cycle / .3, 0, 1)), 0, 1) ** 2 * ((p.seed * 971) % 1 < .3)
        column = np.sin((p.rank * 9 + np.floor(p.u * p.n * 8) * (p.climb == p.u) + 1) * 12.9898) * 43758.5453 % 1
        drop = (self.t * .3 + column) % 1 * 1.5 - .2                # snow falling past everything at its real height
        above = drop - p.y
        fall = np.where(above >= 0, np.exp(-above / .1), np.exp(-(above / .03) ** 2)) * (p.climb != p.u)
        return mix(.06 + .2 * wave, BLUE) + mix(np.maximum(star, fall * (.5 + .5 * p.seed)), ICE)

    def build(self, p):
        if self.left < .33:                                         # a breath of darkness before the drop
            return np.zeros(p.u.shape + (3,))
        whole, f = divmod(self.beat, 1)
        front = min(1, (whole + min(1, f * 3)) / (self.total - 2))
        ripple = .55 + .45 * np.sin(2 * np.pi * (p.u * 5 - .5 * self.bar - .22 * self.bar ** 2))
        return mix((p.climb < front) * ripple, BLUE * (1 - self.sp) + VIOLET * self.sp) \
            + mix(np.exp(-((p.climb - front) / .02) ** 2), WHITE)

    def candycane(self, p):
        turn = self.bar % 8
        move = turn if turn < 4 else 8 - turn                       # scroll one way 4 bars, then back
        s = np.sin(2 * np.pi * (p.u * p.n * 1.5 - move * 1.0))
        k = np.clip(s * 4 + .5, 0, 1)[..., None]
        return (RED * k + WHITE * (1 - k)) * .7

    def pingpong(self, p):
        side, f = divmod(self.bar, 1)
        out = np.zeros(p.u.shape + (3,))
        for left, colour in ((True, RED), (False, GREEN)):
            here = (p.u < .5) == left
            if (side % 2 == 0) == left:
                out += mix(here * np.clip((f * 1.5 - p.d) / .08, 0, 1), colour)
            elif side:
                out += mix(here * (p.d > f * 2.2), colour)          # drains away while the other side answers
        return out

    def stack(self, p):
        blocks = 12
        m, f = divmod(self.beat % blocks, 1)
        colours = np.array([RED, GOLD, GREEN])
        which = np.clip(((1 - p.u) * blocks).astype(int), 0, blocks - 1)
        out = mix(which < m, 1) * colours[which % 3] * .7
        lead = min(1, f / .8) * (1 - m / blocks)
        return out + mix((p.u <= lead) & (p.u > lead - 1 / blocks), colours[int(m) % 3] * .6 + WHITE * .4)

    def finale(self, p):
        off = 1.4 + .75 * (p.n - 1 - p.rank)
        gone = np.clip((self.since - off) / .5, 0, 1)
        return mix((1 - gone) * (.75 + .25 * np.exp(-self.since)), GOLD * .6 + WHITE * .4)

    def strip_frame(self):
        out = getattr(self, self.scene)(self.room) * self.live[:, None]
        for k, role in self.players.items():
            part, along, _ = self.place[k]
            if k in self.casts[self.section]:
                out[part] = self.play_part(role, along)
            elif share := self.plays(role, self.t):
                out[part] = out[part] * (1 - share) + self.play_part(role, along) * share
        if self.bar_at:
            lit = self.bars_frame()
            for k, part in self.bar_at.items():
                out[part] = lit[self.bar_rows[k]]
        return out

    def play_part(self, role, along):
        """A strip as an instrument. Melody and piano: each note lights its own spot, low to high along the strip.
        Bass: light spreads from the middle, wider for lower notes."""
        tune, section_keys = self.parts[role], self.keys[role]
        colour = {"candle": WHITE, "bells": GOLD, "comets": GOLD, "wipe": ICE, "meters": ICE, "explosion": ICE,
                  "snowfall": WHITE, "build": GOLD, "candycane": ICE, "pingpong": ICE, "stack": ICE}.get(self.scene, GOLD)
        if role == "bass":
            colour = RED if self.scene in ("comets", "build", "snowfall") else VIOLET
        elif role != "melody":                                      # the pianos answer in the other colour
            colour = GOLD if colour is not GOLD else ICE
        out = mix(np.ones(len(along)), colour * .03)
        if (self.scene == "build" and self.left < .33) or not len(tune):
            return out * 0
        keys = section_keys[self.section]
        half = min(.12, .36 / len(keys))
        first = np.searchsorted(tune[:, 0], self.t - 12)       # long enough for the longest held note
        for start, end, note in tune[first:np.searchsorted(tune[:, 0], self.t, "right")]:
            age, over = self.t - start, self.t - end
            if role == "bass":                                      # a gentle push on each note, not a flash
                level = (.72 + .28 * np.exp(-age / .12)) * np.exp(-age / 3) * np.exp(-max(0, over) / .15)
                wide = np.interp(note, keys, np.linspace(.95, .4, len(keys))) * (.88 + .12 * np.exp(-age / .1))
                out = np.maximum(out, mix(np.clip((wide - abs(along - .5) * 2) / .08 + .5, 0, 1) * level, colour * .85))
                continue
            level = (.55 + .45 * np.exp(-age / .15)) * np.exp(-age / max(1.2, end - start)) * np.exp(-max(0, over) / (.12 if end - start > .15 else .07))
            if level > .01:
                where = half + (1 - 2 * half) * np.interp(note, keys, np.linspace(0, 1, len(keys)))
                spot = np.clip((half - abs(along - where)) / .02 + .5, 0, 1)
                out = np.maximum(out, mix(spot * level, colour * .85 + WHITE * .15))
        return out

    # --- Hue bars: one light made of single-colour bars, usually a ring around a screen
    def setup_bars(self, bars, maps, slot, n):
        if not bars:
            return
        size = 24
        x = np.array([(maps[k]["p"][0] + maps[k]["p"][2]) / 2 for k in bars])
        y = np.array([(maps[k]["p"][1] + maps[k]["p"][3]) / 2 for k in bars])
        unit = lambda v: (v - v.min()) / np.ptp(v) if np.ptp(v) > .02 else np.zeros(len(v))
        across, height = unit(x), 1 - unit(y) if np.ptp(y) > .02 else unit(x)
        # clockwise from the left-hand side, as seen from the front
        angle = np.arctan2((y - (y.min() + y.max()) / 2) / max(np.ptp(y), .02),
                           (x - (x.min() + x.max()) / 2) / max(np.ptp(x), .02))
        turn = np.argsort(np.argsort((angle + np.pi + .3) % (2 * np.pi)))
        self.bar_rows = {k: slice(i * size, (i + 1) * size) for i, k in enumerate(bars)}
        fine = (np.arange(size) + .5) / size
        spread = lambda start, width: (start[:, None] + fine * width).ravel()
        m, r = len(bars), slot[bars[0]]
        wide = min(1, 1.5 / m)
        yy = np.concatenate([self.room.y[self.bar_at[k]] for k in bars])
        def view(lx, seed=None):
            return Points((r + lx) / n, yy, lx, np.full(len(lx), r), n, seed=seed)
        self.across = view(spread(across * (1 - wide), wide))
        self.downward = view(1 - spread(height * 2 / 3, 1 / 3))
        self.ring = view(spread(turn / m, 1 / m))
        self.bar_turn, self.bar_left = np.repeat(turn / m, size), np.repeat(across < .5, size)
        self.bar_low = np.repeat(1 - height, size)

    def bars_frame(self):
        s, one = self.scene, np.ones(len(self.bar_turn))
        if s == "candle":                                           # the glow rises from the desk with the volume
            wake = np.clip(self.sp * (self.across.n + .3) - self.across.rank + .35, 0, 1)
            loud = self.swell[self.i]
            rise = np.clip(loud * 2.2 - (1 - self.bar_low) * .8, .12, 1)
            sway = .88 + .12 * np.sin(self.t * 1.7 + self.bar_turn * 2 * np.pi)
            return mix(np.minimum(1, wake * 3) * rise * sway * .85, GOLD)
        if s == "snowfall":                                         # a slow blue swirl with single bars turning icy
            swirl = .5 + .5 * np.cos(2 * np.pi * (self.bar_turn - self.t * .1))
            ice = np.clip(np.cos(2 * np.pi * (self.bar_turn * 2 + self.t * .13)) - .75, 0, 1) * 4
            return mix(.1 + .4 * swirl, BLUE) + mix(ice * .45, ICE)
        if s == "candycane":                                        # half red, half white, turning one bar per beat
            step = self.bar % 8
            step = (step if step < 4 else 8 - step) * .5
            k = np.clip(np.sin(2 * np.pi * (self.bar_turn - step)) * 3 + .5, 0, 1)[:, None]
            return (RED * k + WHITE * (1 - k)) * .7
        if s == "pingpong":                                         # the two halves of the screen answer each other
            side, f = divmod(self.bar, 1)
            mine = self.bar_left == (side % 2 == 0)
            level = np.where(mine, np.clip(f / .12, 0, 1), np.clip(1 - f / .3, 0, 1) if side else 0)
            return np.where(self.bar_left[:, None], RED, GREEN) * level[:, None]
        if s == "finale":                                           # goes out bar by bar around the ring
            off = 1.4 + .75 * (self.ring.n - 1 - self.ring.rank) - .5 + self.bar_turn
            return mix(one * (1 - np.clip((self.since - off) / .25, 0, 1)), GOLD * .6 + WHITE * .4)
        if s == "build":                                            # one more bar per step, and it stays on
            if self.left < .33:
                return np.zeros((len(one), 3))
            whole, f = divmod(self.beat, 1)
            front = min(1, (whole + min(1, f * 3)) / (self.total - 2))
            tip = np.exp(-((self.ring.u - front) / .02) ** 2)
            return mix(self.ring.u < front, (BLUE * (1 - self.sp) + VIOLET * self.sp) * .8) + mix(tip, WHITE)
        if s == "meters":                                           # bottom bars, sides, then top bars
            level = self.levels[self.across.rank[0], max(0, self.i - 5):self.i + 6].mean()
            tier = np.round((1 - self.bar_low) * 2)
            lit = np.clip((level - tier / 3) * 3, 0, 1)
            return lit[:, None] * np.array([GREEN, GOLD, RED])[tier.astype(int)] * .85
        p = self.downward if s == "stack" else self.across
        return getattr(self, s)(p)

    # --- 64x64 matrix: the same idea as the room, drawn as a picture
    def matrix_views(self, n):
        x, y = (self.X + 1) / 2, (self.Y + 1) / 2
        def view(u, d=None, count=n):
            return Points(u, y, u, np.clip((u * count).astype(int), 0, count - 1), count, d)
        self.views = {"wipe": view(x), "comets": view(x), "pingpong": view(x), "build": view(1 - y),
                      "stack": view(y), "candycane": view((x + y) / 2, count=2), "explosion": view(x, self.R / 1.1)}

    def setup_matrix(self):
        r = np.linspace(-1, 1, 64)
        self.X, self.Y = np.meshgrid(r, r)
        self.R, self.A = np.hypot(self.X, self.Y), np.arctan2(self.Y, self.X)
        rng = np.random.default_rng(12)
        self.flakes = rng.random((70, 3))
        tier = self.Y + .72
        half = np.where((tier > 0) & (tier < 1.44), (tier % .48) * .55 + tier * .28, -1)
        self.tree, self.trunk = abs(self.X) < half, (abs(self.X) < .08) & (tier >= 1.44) & (tier < 1.64)
        self.star = np.hypot(self.X, self.Y + .8) < .1
        ty, tx = np.nonzero(self.tree)
        self.balls = [(ty[i], tx[i], int(np.clip((ty[i] - 9) / 46 * 4, 0, 3)))
                      for i in rng.choice(len(ty), 60, replace=False)]

    def m_snow(self, k):
        img = np.zeros((64, 64, 3))
        y = ((self.flakes[:, 1] + self.t * (.05 + .09 * self.flakes[:, 2])) % 1 * 64).astype(int)
        x = ((self.flakes[:, 0] + .02 * np.sin(self.t + self.flakes[:, 2] * 9)) % 1 * 64).astype(int)
        img[y, x] = ICE * k * (.3 + .7 * self.flakes[:, 2:3])
        return img

    def m_tree(self, rows, colour, glow=1.0):
        img = np.zeros((64, 64, 3))
        img[self.tree], img[self.trunk], img[self.star] = GREEN * .22 * glow, GOLD * .2 * glow, GOLD * glow
        for y, x, row in self.balls:
            img[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = colour * max(.1 * glow, rows[row])
        return img

    def matrix_frame(self):
        s = self.scene
        if s == "candle":                                           # one flame that grows with the cello
            size = .25 + .6 * self.swell[self.i]
            lean = .06 * np.sin(self.t * 2.1) + .04 * np.sin(self.t * 5.3)
            yy = (self.Y - .55) / (1.5 * size)
            body = np.where((yy < .25) & (yy > -1), (1 + yy) * .5 * np.sqrt(np.clip(.25 - yy, 0, 2)), 0) * size
            k = np.clip((body - abs(self.X - lean * -yy)) / .06, 0, 1)
            return mix(k, GOLD) + mix(k * np.clip(body * 4 - .5, 0, 1), WHITE * .4)
        if s == "bells":
            rows, colour = [0] * 4, ICE
            for k, _, over, bar in self.bell_notes():
                rows[k] = max(rows[k], np.exp(-max(0, over) / .16))
                colour = (ICE, GOLD)[bar // 8 % 2]
            return self.m_tree(rows, colour)
        if s == "snowfall":
            a = self.A + self.t * .15
            arm = abs((a / (np.pi / 3) + .5) % 1 - .5) * np.pi / 3 * self.R
            k = ((arm < .04) | (abs(arm - abs(self.R % .28 - .14)) < .03)) & (self.R < .75)
            return mix(k, ICE * .35) + self.m_snow(.9)
        if s == "meters":
            row = 63 - np.arange(64)[:, None]
            on = (row < np.repeat(self.bands[:, self.i], 4) * 62) & (np.arange(64) % 4 != 3)
            g = (row / 63)[..., None]
            return mix(on, 1) * np.where(g < .55, GREEN, np.where(g < .82, GOLD, RED)) * .8
        if s == "finale":
            glow = np.clip((5.5 - self.since) / 1.5, 0, 1)
            return self.m_tree([glow] * 4, GOLD, glow)
        img = getattr(self, s)(self.views[s])
        if s == "comets":                                           # a ball of light instead of a full-height bar
            img = img * np.exp(-((self.Y - .45 * np.sin(self.X * 2.5)) / .16) ** 2)[..., None]
        return img


def render(cfg):
    song = ROOT / cfg["song"]
    if not FEATURES.exists() or str(np.load(FEATURES)["song"]) != str(song):
        print("Analysing the song...")
        analyze(song)
    f = dict(np.load(FEATURES))
    ch, n = Choreographer(cfg, f), len(f["grid"])
    has_matrix = any("matrix" in d for d in cfg["devices"])
    strips = np.zeros((n, len(ch.live), 3), np.uint8)
    matrix = np.zeros((n, 4096, 3), np.uint8)
    u8 = lambda a: (np.clip(a, 0, 1) * 255).astype(np.uint8)
    for i in range(n):
        ch.context(i)
        strips[i] = u8(ch.strip_frame())
        if has_matrix:
            matrix[i] = u8(ch.matrix_frame()).reshape(-1, 3)
    out, at = {}, 0
    for k, d in enumerate(cfg["devices"]):
        if "matrix" in d:
            out[str(k)] = matrix
        else:
            part = strips[:, at:at + points(d)]
            at += points(d)
            if "hue" in d:                                          # root mean square keeps thin highlights visible
                part = np.sqrt((part.astype(np.float32) ** 2).mean(1, keepdims=True)).astype(np.uint8)
            out[str(k)] = part
    np.savez(SHOW, key=render_key(cfg), **out)
    print(f"Rendered {n} frames. Cues:", ", ".join(f"{t:.2f} {s}" for t, s in ch.cues))


def load_frames(cfg):
    def read():
        if not SHOW.exists():
            return None
        with np.load(SHOW) as z:
            if "key" not in z or str(z["key"]) != render_key(cfg):
                return None
            return [z[str(k)] for k in range(len(cfg["devices"]))]
    frames = read()
    if frames is None:
        render(cfg)
        frames = read()
    return frames


# ---------------------------------------------------------------- preview video
def preview(cfg, out):
    frames, W, H = load_frames(cfg), 960, 540
    strips = [k for k, d in enumerate(cfg["devices"]) if "matrix" not in d]
    mats = [k for k, d in enumerate(cfg["devices"]) if "matrix" in d]
    idx = {k: np.linspace(0, cfg["devices"][k]["leds"] - 1, 480).astype(int) for k in strips}
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-i", str(ROOT / cfg["song"]), "-map", "0:v", "-map", "1:a",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-shortest", str(out)], stdin=subprocess.PIPE)
    img, step = np.zeros((H, W, 3), np.uint8), H // max(1, len(strips))
    for i in range(len(frames[0])):
        for r, k in enumerate(strips):
            img[r * step + 12:(r + 1) * step - 12, 20:500] = frames[k][i][idx[k]]
        if mats:
            img[78:462, 540:924] = frames[mats[0]][i].reshape(64, 64, 3).repeat(6, 0).repeat(6, 1)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg failed")
    print("Wrote", out)


# ---------------------------------------------------------------- output
GAMMA = (np.linspace(0, 1, 256) ** 2.2 * 255 + .5).astype(np.uint8)   # WLED skips gamma on realtime data


class Sender:
    """DDP over UDP. WLED returns to its previous state by itself once packets stop."""
    def __init__(self, devices):
        self.devices, self.sock = devices, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.brightness = 1.0

    def send(self, k, rgb):
        d = self.devices[k]
        if "hue" in d:
            return hue.stream.set(d["hue"]["area"], d["hue"]["channel"], rgb[0] * self.brightness)
        data = GAMMA[(rgb * self.brightness).astype(np.uint8)].tobytes()
        for off in range(0, len(data), 1440):
            part = data[off:off + 1440]
            push = 1 if off + 1440 >= len(data) else 0
            head = struct.pack(">BBBBIH", 0x40 | push, 0, 0x0B, 1, off, len(part))
            try:
                self.sock.sendto(head + part, (d["ip"], d.get("port", 4048)))
            except OSError:
                pass                                                # one lost frame must not stop the show

    def black(self):
        for k, d in enumerate(self.devices):
            if d.get("enabled", True):
                self.send(k, np.zeros((d["leds"], 3), np.uint8))


@functools.lru_cache(maxsize=2)
def load_audio(song, sr):
    import librosa
    y = np.atleast_2d(librosa.load(song, sr=sr, mono=False)[0]).T.astype(np.float32)
    return y.repeat(2, 1) if y.shape[1] == 1 else y


class Audio:
    def __init__(self, song, start, volume, device):
        import sounddevice as sd
        self.sr = int(sd.query_devices(device, "output")["default_samplerate"])
        self.y, self.volume = load_audio(str(song), self.sr), volume
        self.pos, self.mark, self.done = int(start * self.sr), None, False
        self.stream = sd.OutputStream(samplerate=self.sr, channels=2, device=device, callback=self.fill)

    def fill(self, out, n, info, status):
        part = self.y[self.pos:self.pos + n]
        out[:len(part)], out[len(part):] = part * self.volume, 0
        self.mark = (self.pos / self.sr, info.outputBufferDacTime)
        self.pos += n
        self.done = self.pos >= len(self.y)

    def now(self):
        """Song position leaving the sound card right now."""
        if self.mark is None:
            return None
        at, dac = self.mark
        return at + self.stream.time - dac


def play(cfg, start=0, seconds=None, volume=1.0, device=None):
    frames = load_frames(cfg)
    send, audio = Sender(cfg["devices"]), Audio(ROOT / cfg["song"], start, volume, device)
    last = [-1] * len(frames)
    stop = start + seconds if seconds else len(frames[0]) / FPS
    print("Playing. Ctrl+C stops.")
    try:
        with audio.stream:
            while not audio.done:
                now = audio.now()
                if now is not None and now >= stop:
                    break
                for k, d in enumerate(cfg["devices"]):
                    if now is None or now < start or not d.get("enabled", True):
                        continue
                    t = now + (cfg.get("offset_ms", 0) + d.get("offset_ms", 0)) / 1000
                    rate = d.get("fps", FPS)
                    slot = int(t * rate)
                    if slot != last[k] and t >= 0:
                        last[k] = slot
                        send.send(k, frames[k][min(int(slot * FPS / rate), len(frames[k]) - 1)])
                time.sleep(.002)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        send.black()
        time.sleep(.1)
        hue.stream.close()


def identify_pattern(d):
    rgb = np.zeros((d["leds"], 3), np.uint8)
    rgb[:], rgb[:max(2, d["leds"] // 8)] = (0, 90, 0), (160, 0, 0)         # red marks the first LEDs
    return rgb


def identify(cfg):
    """Light each device in show order so the left-to-right order can be checked."""
    send = Sender(cfg["devices"])
    for k, d in enumerate(cfg["devices"]):
        print(f"{k + 1}. {d['name']}")
        rgb = identify_pattern(d)
        for _ in range(30):
            send.send(k, rgb)
            time.sleep(.1)
        send.send(k, rgb * 0)
    hue.stream.close()


# ---------------------------------------------------------------- device picker
def local_subnet():
    """First three numbers of this computer's own address. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0].rsplit(".", 1)[0]
        except OSError:
            return "192.168.1"


def scan(subnet):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def probe(i):
        for wait in (.5, 1.5):                                      # skip empty addresses quickly
            try:
                socket.create_connection((f"{subnet}.{i}", 80), wait).close()
                break
            except OSError:
                pass
        else:
            return None
        for _ in range(2):
            try:
                d = json.load(opener.open(f"http://{subnet}.{i}/json/info", timeout=3))
                if d.get("brand") != "WLED":
                    return None
                r = {"name": d["name"], "ip": f"{subnet}.{i}", "leds": d["leds"]["count"]}
                m = d["leds"].get("matrix")
                return {**r, "matrix": [m["w"], m["h"]], "fps": 30} if m else r
            except Exception:
                pass
    with ThreadPoolExecutor(128) as ex:
        return [d for d in ex.map(probe, range(1, 255)) if d]


def setup(cfg, subnet):
    print("Scanning", subnet)
    found = scan(subnet)
    old = {d["ip"]: d for d in cfg["devices"]}
    for n, d in enumerate(found, 1):
        print(f"{n:3} {'*' if d['ip'] in old else ' '} {d['name']:28} {d['ip']:16} {d['leds']} LEDs")
    ans = input("Numbers to use, in left-to-right room order (Enter keeps the * devices): ").replace(",", " ").split()
    if not ans:
        return print("Unchanged.")
    chosen = [found[int(a) - 1] for a in ans]
    if any("matrix" in d and d["matrix"] != [64, 64] for d in chosen):
        sys.exit("Only 64x64 matrices are supported.")
    cfg["devices"] = [{**old.get(d["ip"], {}), **d} for d in chosen] + [d for d in cfg["devices"] if "hue" in d]
    save_config(cfg)
    print("Saved", len(chosen), "devices.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["setup", "render", "preview", "identify", "play"])
    ap.add_argument("--start", type=float, default=0, help="play: start at this second")
    ap.add_argument("--seconds", type=float, help="play: stop after this long")
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--audio-device", help="output name or number from: python -m sounddevice")
    ap.add_argument("--subnet", default=local_subnet(), help="first three numbers of your network, e.g. 192.168.1")
    a, cfg = ap.parse_args(), load_config()
    if a.command == "setup": setup(cfg, a.subnet)
    elif a.command == "render": render(cfg)
    elif a.command == "preview": preview(cfg, ROOT / "preview.mp4")
    elif a.command == "identify": identify(cfg)
    else: play(cfg, a.start, a.seconds, a.volume,
              int(a.audio_device) if (a.audio_device or "").isdigit() else a.audio_device or cfg.get("audio_device"))
