# Voice Eyes — find it, then reach it

> For a low-vision person in an unfamiliar room, "the bottle is on the table" is not enough.
> Voice Eyes listens to *"where's my water bottle?"*, watches through the camera, keeps talking as things move,
> and then guides your hand the last 30 cm: *"move your hand right… a bit lower… you've got it."*

Built in 5 hours at the **Voice AI Hackathon, Singapore (Nov 2026)** · Track: **Conversational GPT Live**

---

## What it does

- **Just ask.** Hold Space (or a big on-screen button) and say *"帮我找水杯"* / *"Where's my cup?"*
- **Directions that follow the camera.** *"The cup is on your right, next to the laptop, quite close."*
  It speaks again only when something stably changes: the item comes into view, moves, or leaves the view
  (*"I can't see it now — turn slowly to the left."*). A new hint always cuts off the old one.
- **The last 30 cm.** It also tracks your hand and guides it to the object:
  *"Move your hand right… a bit lower… you've got it!"* Apps like Google Lookout tell you where an object is;
  Voice Eyes helps you actually grab it.
- **"My one, not that one."** Two similar bottles on the table? Say *"the blue one with a lid"* and it picks the right one,
  or briefly describes the difference and asks.
- **Never stuck on what the detector doesn't know.** When the on-device detector can't find or can't tell items apart,
  GPT-5.5 looks at the whole frame and answers, then live tracking takes over again.
- **Accessible by design.** Fully keyboard operable (Space to talk, Enter to type, Esc to stop),
  screen-reader live status, large high-contrast text.

---

## How it works

```
 camera ──► YOLO-World (on-device, ~36 ms/frame) ──► cross-frame label voting ──► objects + hand positions
                                                                                     │
 mic ──► gpt-4o-transcribe ──► target ("水杯") ──► live tracker ◄────────────────────┘
                                                     │  stable change? item / hand moved?
                                                     │  detector unsure? ──► GPT-5.5 looks at the frame
                                                     ▼
                               gpt-4o-mini-tts (calm, clear guidance voice) ──► speaker
```

| Layer | Model / tech | Why |
|---|---|---|
| See | **YOLO-World v8s**, open vocabulary, on-device | Tracks objects *and hands* every frame; vocabulary set by text, no training |
| Stabilise | Cross-frame label voting, class-agnostic NMS, 2-step change confirmation | No flickering labels, no chattering voice |
| Hear | **gpt-4o-transcribe** | Mandarin and English |
| Think | **GPT-5.5**, multimodal | Fallback when the detector misses or can't tell items apart; understands "the blue one" |
| Speak | **gpt-4o-mini-tts** with style instructions | Calm, warm guidance; short hand cues are pre-generated so they play instantly |

Fast things run locally every frame; the smart model is called only when needed.

---

## Run it (macOS, Python 3.12)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env          # never committed (.gitignore)
.venv/bin/python server.py                   # or double-click start-server.command
```

Open <http://localhost:8000>, press Start, hold Space and ask for something.
The first start downloads YOLO-World and builds the vocabulary model.

## Files

| File | What it does |
|---|---|
| `server.py` | Camera loop, detection, video stream, API, live events |
| `findmode.py` | Find session: target tracking, change detection, hand guidance, GPT-5.5 fallback |
| `scene_description.py` | YOLO-World model and vocabulary (cups, bottles, phones, glasses, hands…) |
| `ai_services.py` | Speech-to-text, text-to-speech, model calls with fallbacks |
| `static/index.html` | Accessible find-mode UI |

`/booth` contains an earlier experiment from the same day (a two-language interpreter that resolves "this one" with the camera).
