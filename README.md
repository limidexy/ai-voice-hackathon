# This One — a voice AI that sees what you mean

> Translation apps hear the word **"this"**. They can't see *which* thing you mean.
> This One watches the table through a camera, figures out what "this" refers to,
> and speaks to people in their own language — even before they ask.

Built in 5 hours at the **Voice AI Hackathon, Singapore (Nov 2026)** · Track: **Conversational GPT Live**

---

## Two modes, one engine

### 1. Booth interpreter (`/`)
Two people, two languages, one table of real objects.

- **Owner teaches once.** Hold up the mouse and say in Chinese *"这个可以借走"* ("this can be borrowed").
  The AI locks onto whatever was in the picking box **at the moment you started speaking**,
  remembers the rule, and tells the visitor in English: *"You can borrow the mouse!"*
- **Then nobody has to call it.** When a visitor later picks up the keyboard, the AI notices and
  speaks up on its own: *"Sorry, the keyboard has to stay at the booth — feel free to try it here though."*
- **Real conversation:** the visitor can ask *"Can I take this one?"*, interrupt mid-sentence with
  *"等一下，用中文说"* ("wait, say it in Chinese"), and the AI switches language and keeps going.
- **Asks when unsure:** two items in the box → *"Do you mean the mouse or the keyboard?"*
- **Takes correction, never argues:** *"It's not a phone, it's a soda can"* → *"Sorry, my mistake — that's a soda can."*
  It remembers the new name, even for objects the detector never learned.
- Remembered rules and corrections are shown live on screen; the item being discussed is highlighted in gold.

### 2. Find mode for low-vision users (`/assist`)
*"帮我找水瓶" / "Where's my water bottle?"*

- Live spoken guidance that follows the camera: *"The bottle is on the right, next to the laptop."*
- Speaks again only when something stably changes: item appears, moves, or leaves the view.
- **The last 30 cm:** it also tracks your hand and guides it to the object —
  *"Move your hand right… a bit lower… you've got it!"* Existing apps tell you where the object is;
  we help you actually grab it.
- Fully keyboard operable (Space to talk, Esc to stop), screen-reader friendly status.

---

## How it works

```
 camera ──► YOLO-World (local, ~36 ms/frame) ──► cross-frame label voting ──► "what is where"
                                                                                │
 mic ──► gpt-4o-transcribe ──► GPT-5.5 (text + crop of the picking box) ◄───────┘
                                  │  decides: set rule / answer / ask back /
                                  │  switch language / accept correction
                                  ▼
                          gpt-4o-mini-tts (tone per situation: warm, clear, apologetic)
                                  ▼
                     browser plays it; talking again interrupts it
```

| Layer | Model / tech | Why |
|---|---|---|
| See | **YOLO-World v8s** (open vocabulary), on-device | Fast, continuous "where is everything"; vocabulary defined by text, no training |
| Stabilise | Cross-frame label voting + class-agnostic NMS | Stops names flickering between frames |
| Hear | **gpt-4o-transcribe** | Mixed Chinese / English speech |
| Think | **GPT-5.5**, multimodal | Resolves "this", keeps memory, verifies the detector by looking at the crop |
| Speak | **gpt-4o-mini-tts** with tone instructions | Warm when welcoming, clear when saying no |

Fast things run locally every frame; the smart model is called only when someone speaks.
Every layer has a fallback (rule-based answers, macOS voice) so the demo never goes silent.

---

## Run it (macOS, Python 3.12)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env          # never committed (.gitignore)
.venv/bin/python server.py                   # or double-click start-server.command
```

Open <http://localhost:8000> (booth interpreter) or <http://localhost:8000/assist> (find mode).
The first start downloads the YOLO-World weights and builds the vocabulary model.

Optional: `ELEVENLABS_API_KEY` switches the voice to ElevenLabs.

## Files

| File | What it does |
|---|---|
| `server.py` | Camera loop, detection, video stream, API, live events |
| `scene_description.py` | YOLO-World model and booth vocabulary |
| `booth.py` | Interpreter brain: "this" resolution, rules, corrections, language switching |
| `guard.py` | Proactive reminders when someone picks up an item with a rule |
| `findmode.py` | Find mode state machine and hand guidance |
| `ai_services.py` | Speech-to-text, text-to-speech, model calls with fallbacks |
| `static/booth.html`, `static/index.html` | The two web UIs |

## Beyond the booth
The same "teach once, it watches and speaks for you" pattern fits places where objects have no labels
and rules are decided on the spot: onboarding a domestic helper at home, training workers on a factory floor,
explaining medicines to a patient who speaks another language.
