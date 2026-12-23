"use strict";
const $ = id => document.getElementById(id);
const COL = {candle:"#b07a2c",bells:"#7fb4cc",comets:"#8a63d6",wipe:"#3f9a58",meters:"#8fae3a",explosion:"#e59a34",snowfall:"#3a66c4",build:"#6d4fc0",candycane:"#d85f5f",pingpong:"#c4463a",stack:"#c08a3a",finale:"#d9b98a"};
let D, F, stride, ctx, out, playing = false, base = 0, began = 0, next = 0, voices = new Set(), loop = null, noise, shown = "", poster = true;

// ---------------------------------------------------------------- clock and sound
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lag = () => ctx ? ctx.outputLatency || ctx.baseLatency || 0 : 0;
const now = () => playing ? Math.max(base, base + ctx.currentTime - began - lag()) : base;
const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const section = t => { let i = D.cues.length - 1; while (i && D.cues[i][0] > t + 1e-3) i--; return i; };
const ends = i => D.cues[i + 1] ? D.cues[i + 1][0] : D.seconds;

function audio() {
  if (ctx) return;
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  out = ctx.createGain(); out.gain.value = $("vol").value * .5;
  const squash = ctx.createDynamicsCompressor(); out.connect(squash).connect(ctx.destination);
  noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
  const n = noise.getChannelData(0); for (let i = 0; i < n.length; i++) n[i] = Math.random() * 2 - 1;
}

function note([beat, beats, midi, kind, loud, pan], at) {
  const len = beats * D.beat, f = 440 * 2 ** ((midi - 69) / 12), g = ctx.createGain(), p = ctx.createStereoPanner();
  p.pan.value = pan; g.connect(p).connect(out);
  const osc = (type, freq, level, decay, attack = .004) => {
    const o = ctx.createOscillator(), e = ctx.createGain(); o.type = type; o.frequency.value = freq;
    e.gain.setValueAtTime(0, at); e.gain.linearRampToValueAtTime(level * loud, at + attack);
    e.gain.exponentialRampToValueAtTime(.0004, at + attack + decay);
    o.connect(e).connect(g); keep(o, at, at + attack + decay + .02); return o;
  };
  const hiss = (level, decay, freq) => {
    const s = ctx.createBufferSource(), h = ctx.createBiquadFilter(), e = ctx.createGain(); s.buffer = noise; h.type = "highpass"; h.frequency.value = freq;
    e.gain.setValueAtTime(level * loud, at); e.gain.exponentialRampToValueAtTime(.0004, at + decay); s.connect(h).connect(e).connect(g); keep(s, at, at + decay + .02);
  };
  if (kind === "bell") { osc("sine", f, .34, 1.1 + len * .5); osc("sine", f * 2, .13, .8); osc("sine", f * 5.4, .05, .25); }
  else if (kind === "pluck") { osc("triangle", f, .34, .35 + len * .4); osc("sine", f * 2, .1, .2); }
  else if (kind === "bass") { osc("triangle", f, .5, len + .3, .01); osc("sine", f * 2, .12, len); }
  else if (kind === "pad") osc("triangle", f, .13, len + .8, .25);
  else if (kind === "kick" || kind === "boom") { const o = osc("sine", 130, .8, kind === "kick" ? .22 : 1.4); o.frequency.setValueAtTime(130, at); o.frequency.exponentialRampToValueAtTime(42, at + .09); }
  else if (kind === "snare") hiss(.32, .14, 1200);
  else hiss(.16, .04, 7000);
}
function keep(n, a, b) { n.start(a); n.stop(b); voices.add(n); n.onended = () => voices.delete(n); }
function silence() { voices.forEach(v => { try { v.stop(); } catch {} }); voices.clear(); }

function from(t) {                                     // (re)start the clock and the note queue at time t
  silence(); base = clamp(t, 0, D.seconds - .05);
  if (playing) { began = ctx.currentTime + .06; next = D.notes.findIndex(n => n[0] * D.beat >= base - .01); if (next < 0) next = D.notes.length; feed(); }
}
function feed() {
  if (!playing) return;
  while (next < D.notes.length) {
    const at = began + D.notes[next][0] * D.beat - base;
    if (at > ctx.currentTime + .35) break;
    if (loop !== null && D.notes[next][0] * D.beat >= ends(loop) - .01) break;
    note(D.notes[next++], Math.max(at, ctx.currentTime));
  }
}
setInterval(feed, 80);

async function play(on) {
  if (!D) return;
  if (on) { audio(); await ctx.resume(); if (base > D.seconds - .3) base = 0; playing = true; from(base); }
  else { base = now(); playing = false; silence(); }
  if (on) poster = false;
  $("big").hidden = true; $("play").textContent = on ? "Pause" : "Play";
}

// ---------------------------------------------------------------- drawing
function led(m, s) {
  const [a, b, c, d] = m.p;
  if (m.shape === "line") return [a + (c - a) * s, b + (d - b) * s];
  const q = [[a, b], [c, b], [c, d], [a, d], [a, b]], L = q.slice(1).map((p, i) => Math.hypot((p[0] - q[i][0]) * 2, p[1] - q[i][1]));
  let t = s * L.reduce((x, y) => x + y);
  for (let i = 0; i < 4; i++) { if (t <= L[i] || i === 3) { const f = Math.min(1, t / L[i]); return [q[i][0] + (q[i + 1][0] - q[i][0]) * f, q[i][1] + (q[i + 1][1] - q[i][1]) * f]; } t -= L[i]; }
}
const small = document.createElement("canvas"), pic = document.createElement("canvas"); pic.width = pic.height = 32;
const pg = pic.getContext("2d"), im = pg.createImageData(32, 32);
function fit(c) { const r = Math.min(2, devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight; if (c.width !== Math.round(w * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); } const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h]; }

function room(t) {
  const c = $("room"), [g, w, h] = fit(c), row = clamp(Math.floor(t * D.fps), 0, F.length / stride - 1) * stride, R = (x, y, a, b) => g.fillRect(x * w, y * h, a * w, b * h);
  g.globalCompositeOperation = "source-over"; g.fillStyle = "#050706"; g.fillRect(0, 0, w, h);
  g.fillStyle = "#0b100e"; R(0, .93, 1, .07);
  let at = row, picture = null; const z = Math.max(3, w / 170), sw = small.width = 128, sh = small.height = 64, sg = small.getContext("2d");
  const lit = q => `rgb(${F[q]},${F[q + 1]},${F[q + 2]})`;          // the glow is drawn small, then stretched back over the room
  for (const m of D.lights) {
    if (m.kind === "matrix") {
      const k = .36 * h, x = (m.p[0] + m.p[2]) / 2 * w - k / 2, y = m.p[1] * h - k / 2;
      for (let q = 0, i = at; q < 4096; q += 4) { im.data[q] = F[i++]; im.data[q + 1] = F[i++]; im.data[q + 2] = F[i++]; im.data[q + 3] = 255; }
      pg.putImageData(im, 0, 0); picture = [x, y, k]; sg.globalAlpha = .5; sg.drawImage(pic, x / w * sw, y / h * sh, k / w * sw, k / h * sh); sg.globalAlpha = 1;
    } else if (m.kind === "bar") {
      const [a, b] = led(m, 0), [e, f] = led(m, 1); g.lineCap = "round"; g.lineWidth = z * 1.9;
      g.strokeStyle = `rgb(${Math.max(16, F[at])},${Math.max(21, F[at + 1])},${Math.max(19, F[at + 2])})`; g.beginPath(); g.moveTo(a * w, b * h); g.lineTo(e * w, f * h); g.stroke();
      sg.strokeStyle = lit(at); sg.lineWidth = 2.4; sg.beginPath(); sg.moveTo(a * sw, b * sh); sg.lineTo(e * sw, f * sh); sg.stroke();
    } else for (let i = 0; i < m.n; i++) {
      const [x, y] = m.xy[i], q = at + i * 3; g.fillStyle = `rgb(${Math.max(16, F[q])},${Math.max(21, F[q + 1])},${Math.max(19, F[q + 2])})`; g.fillRect(x * w - z / 2, y * h - z / 2, z, z);
      sg.fillStyle = lit(q); sg.fillRect(x * sw - .9, y * sh - .9, 1.8, 1.8);
    }
    at += m.n * 3;
  }
  g.globalCompositeOperation = "lighter"; g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  for (const [s, a] of [[1, .5], [3, .6], [7, .6]]) {
    g.globalAlpha = a;
    if (s === 1) g.drawImage(small, 0, 0, w, h);
    else { const t = room["c" + s] ||= document.createElement("canvas"); t.width = Math.round(sw / s); t.height = Math.round(sh / s); const tg = t.getContext("2d"); tg.imageSmoothingQuality = "high"; tg.drawImage(small, 0, 0, t.width, t.height); g.drawImage(t, 0, 0, w, h); }
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  if (picture) { const [x, y, k] = picture; g.imageSmoothingEnabled = false; g.drawImage(pic, x, y, k, k); g.lineWidth = 1; g.strokeStyle = "#26302b"; g.strokeRect(x, y, k, k); }
  g.fillStyle = "#030403"; R(.155, .45, .19, .28); R(.465, .475, .21, .21);          // the TV and the monitor
  g.fillStyle = "#0a0e0c"; R(.807, .535, .126, .29); R(.56, .7, .02, .1); R(.42, .8, .3, .025); R(.44, .825, .01, .105); R(.69, .825, .01, .105); R(.12, .82, .26, .11);
  if (w > 560) { g.fillStyle = "#8b9a91"; g.font = "13px 'Plus Jakarta Sans','Segoe UI',sans-serif"; g.textAlign = "center";
    for (const [n, x, y] of [["Bookshelf (melody)", .075, .965], ["TV (bass)", .25, .6], ["Window", .56, .075], ["Hue bars", .57, .59], ["Fireplace", .87, .72], ["Matrix", .87, .465]]) g.fillText(n, Math.max(66, x * w), y * h); }
}

function line(t) {
  const c = $("line"), [g, w, h] = fit(c); g.clearRect(0, 0, w, h); g.font = "13px 'Plus Jakarta Sans','Segoe UI',sans-serif"; g.textAlign = "left";
  D.cues.forEach(([a, k], i) => { const x = a / D.seconds * w, e = ends(i) / D.seconds * w; g.fillStyle = COL[k]; g.globalAlpha = loop !== null && loop !== i ? .1 : .26; g.fillRect(x, 0, e - x - 1.5, h); g.globalAlpha = 1; g.fillRect(x, 0, e - x - 1.5, 4);
    const l = D.looks[k][0]; if (g.measureText(l).width < e - x - 10) { g.fillStyle = "#edf2ed"; g.fillText(l, x + 6, 22); } });
  const b = w / D.wave.length; D.wave.forEach((v, i) => { g.fillStyle = i / D.wave.length < t / D.seconds ? "#f0b34a" : "#6c7d73"; g.fillRect(i * b, h - v * h * .58, Math.max(1, b - 1), v * h * .58); });
  g.fillStyle = "#fff"; g.fillRect(clamp(t / D.seconds * w - 1, 0, w - 2), 0, 2, h);
  c.setAttribute("aria-valuenow", Math.round(t)); c.setAttribute("aria-valuetext", fmt(t) + ", " + D.looks[D.cues[section(t)][1]][0]);
}

function frame() {
  requestAnimationFrame(frame);
  let t = now();
  if (playing && loop !== null && t >= ends(loop) - .02) { from(D.cues[loop][0]); t = base; }
  if (playing && t >= D.seconds - .05) { play(false); base = t = 0; $("big").hidden = false; }
  room(poster ? 24.4 : t); line(t); $("time").textContent = fmt(t) + " / " + fmt(D.seconds);
  if (poster) { $("look").textContent = "Twelve looks, one song"; $("what").textContent = "Press play, or pick a look below"; return; }
  const k = D.cues[section(t)][1];
  if (k !== shown) { shown = k; $("look").textContent = D.looks[k][0]; $("what").textContent = D.looks[k][1];
    document.querySelectorAll("#looks button").forEach(b => b.setAttribute("aria-current", b.dataset.k === k)); }
}

function go(t) { if (loop !== null) loop = section(t); from(t); }
$("big").onclick = () => play(true);
$("play").onclick = () => play(!playing);
$("loop").onclick = () => { loop = loop === null ? section(now()) : null; $("loop").setAttribute("aria-pressed", loop !== null); if (playing) from(now()); };
$("vol").oninput = () => { if (out) out.gain.value = $("vol").value * .5; };
$("line").onpointerdown = e => D && go(e.offsetX / $("line").clientWidth * D.seconds);
$("line").onkeydown = e => { const s = { ArrowLeft: -5, ArrowRight: 5 }[e.key]; if (s && D) { e.preventDefault(); go(clamp(now() + s, 0, D.seconds)); } };
document.addEventListener("visibilitychange", () => { if (document.hidden && playing) play(false); });

(async () => {
  $("status").textContent = "Loading the show…"; $("big").hidden = true;
  try {
    const [a, b] = await Promise.all([fetch("demo.json"), fetch("frames.bin.gz")]);
    if (!a.ok || !b.ok) throw new Error("missing file");
    const d = await a.json();
    let raw = new Uint8Array(await b.arrayBuffer());
    if (raw[0] === 0x1f && raw[1] === 0x8b) raw = new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    d.lights.forEach(m => { if (m.kind === "strip") m.xy = Array.from({ length: m.n }, (_, i) => led(m, i / (m.n - 1))); });
    stride = d.lights.reduce((s, m) => s + m.n * 3, 0); F = raw; D = d;
  } catch (e) { $("status").textContent = "The demo could not load. Refresh the page to try again."; return; }
  $("status").textContent = ""; $("big").hidden = false; $("line").setAttribute("aria-valuemax", Math.round(D.seconds));
  $("looks").append(...D.cues.map(([t, k]) => { const b = document.createElement("button"), h = document.createElement("b"), i = document.createElement("i"); b.type = "button"; b.dataset.k = k; i.style.background = COL[k]; h.append(i, D.looks[k][0]); b.append(h, D.looks[k][1]);
    b.onclick = () => { go(t + .001); if (!playing) play(true); const r = $("room").getBoundingClientRect(); if (r.top < 0 || r.bottom > innerHeight) $("room").scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); }; return b; }));
  requestAnimationFrame(frame);
})();
