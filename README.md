# Light show

**[Try the interactive demo](https://echang15.github.io/light-show/)** in your browser. No lights needed.

Plays a song on your computer and drives WLED strips, a 64x64 WLED matrix and Philips Hue
lights in time with it, controlled from a web page. Each strip can join the room-wide looks or play one
instrument's part: melody, piano, grand piano or bass.

The choreography is written for one track: Trans-Siberian Orchestra, *Christmas Eve / Sarajevo 12/24*
(instrumental). The music is not included, so you need your own copy.

## Set up

Built and tested on Windows with Python 3.10. `ffmpeg` is needed only for the `preview` command.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy show.example.json show.json
```

Put the song in this folder and set `"song"` in `show.json` to its file name. Then start it:

```
.venv\Scripts\python web.py
```

Open http://localhost:8420 and:

1. Press **Find devices**, add your WLED lights, and remove the example strip.
2. Press **Arrange lights** and drag each light to where it is in the room.
   If your map is a floor plan, also set each light's height (0 is the floor, 100 the ceiling), so that snow falls
   and the build climbs.
3. For Hue, press **Connect Hue**. You need a Hue Bridge and an entertainment area made in the Hue app.
4. Press **Apply**.
5. In the device list, choose what each strip does: **Joins the show**, or plays a part. A strip rejoins the show
   while its part rests. Only the melody is included, see [Your own notes](#your-own-notes).
6. Press **Play**.

**Full-screen visuals** fills the screen with animation that follows the beats, notes and colours of the show.
Space plays or pauses, the left and right arrows skip 5 seconds, and Esc exits. It needs a browser with WebGL 2.

![Six scenes: rings for the bells, a red and green wall of colour, a golden burst, falling snow, a violet tunnel and a red and white spiral](docs/visuals.jpg)

WLED devices need realtime UDP input enabled, which is the default.

## Options

- `--simulate` does everything except send to the lights. Sound still plays.
- `--lan` lets phones on your network open the page. There is no password.
- `--subnet 192.168.1` sets which network to search, if the automatic choice is wrong.

## Good to know

- Some looks flash or move quickly. Warn anyone who is photosensitive.
- `show.json` (your devices and room) and `hue.json` (your bridge's access key) stay on your computer
  and are ignored by git. Do not share `hue.json`.
- `melody.json` holds the notes for the light set to **Plays the melody**. It fits this song only, and is
  used only when its `"song"` matches the file name in `show.json`.

## Your own notes

Make a `melody.local.json`. It is used instead of `melody.json` and is ignored by git. Each note is
`[start, end, pitch]`, with times in seconds and pitch as a MIDI note number:

```json
{
  "song": "my song.mp3",
  "notes": [[32.65, 32.96, 67], [32.98, 33.12, 66]],
  "piano": [],
  "grand": [],
  "bass": [[32.65, 33.60, 28]]
}
```

`"notes"` is the melody, and `"song"` must match `show.json`. A strip set to a part that has no notes joins the show.

## Files

| File | What it does |
|---|---|
| `show.py` | Song analysis, choreography, rendering and sending to WLED |
| `hue.py` | Hue pairing and streaming |
| `web.py`, `index.html` | The control page |
| `visualizer.js` | The full-screen visuals |
| `melody.json` | Melody notes for the song |
| `docs/` | The demo page. `tools/make_demo.py` rebuilds its data |
