# Light show

**[Try the interactive demo](https://echang15.github.io/light-show/)** in your browser. No lights needed.

Plays a song on your computer and drives WLED strips, a 64x64 WLED matrix and Philips Hue
lights in time with it, controlled from a web page.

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
3. For Hue, press **Connect Hue**. You need a Hue Bridge and an entertainment area made in the Hue app.
4. Press **Apply**, then **Play**.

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

## Files

| File | What it does |
|---|---|
| `show.py` | Song analysis, choreography, rendering and sending to WLED |
| `hue.py` | Hue pairing and streaming |
| `web.py`, `index.html` | The control page |
| `melody.json` | Melody notes for the song |
| `docs/` | The demo page. `tools/make_demo.py` rebuilds its data |
