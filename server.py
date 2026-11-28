"""Voice Eyes backend: camera + YOLO + proactive alerts + voice Q&A.

Run:  .venv/bin/python server.py      then open http://localhost:8000
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageDraw

import ai_services
from booth import Booth, EN_NAMES, TONES
from guard import Guard
from findmode import FindSession
from camera_preview import _chinese_font
from scene_description import POSITIONS, Detection, detect_objects, open_camera, read_frame, scene_sentence

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

DETECT_INTERVAL = float(os.getenv("DETECT_INTERVAL", "0.4"))
MIRROR = os.getenv("CAMERA_MIRROR", "1") == "1"  # selfie view: "right" on screen = the user's right
ALERT_CLASSES = {
    "人", "狗", "猫", "自行车", "汽车", "摩托车", "椅子", "手机", "杯子", "瓶子",
    "背包", "笔记本电脑", "刀", "剪刀", "行李箱", "餐桌", "沙发",
}
CENTER = (0.30, 0.15, 0.70, 0.92)  # x1, y1, x2, y2 of the item-picking box
DANGER_CLASSES = {"刀", "剪刀", "汽车", "自行车", "摩托车"}


def det_to_dict(d: Detection, width: int, height: int) -> dict:
    x1, y1, x2, y2 = d.bounds
    return {
        "name": d.name, "measure": d.measure, "position": POSITIONS[d.position],
        "size": d.size, "confidence": round(d.confidence, 2),
        "area": round((x2 - x1) * (y2 - y1) / (width * height), 3),
        "box": [round(x1 / width, 3), round(y1 / height, 3), round(x2 / width, 3), round(y2 / height, 3)],
        "in_center": CENTER[0] <= (x1 + x2) / 2 / width <= CENTER[2] and CENTER[1] <= (y1 + y2) / 2 / height <= CENTER[3],
    }


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class LabelSmoother:
    """Keeps a label vote per object across frames so names stop flickering."""

    def __init__(self) -> None:
        self.tracks: list[dict] = []
        self.next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        from collections import Counter
        from dataclasses import replace

        now = time.monotonic()
        used: set[int] = set()
        out: list[Detection] = []
        for d in sorted(detections, key=lambda d: -d.confidence):
            best, best_iou = None, 0.3
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                overlap = _iou(d.bounds, t["box"])
                if overlap > best_iou:
                    best, best_iou = i, overlap
            if best is None:
                self.tracks.append({"id": self.next_id, "box": d.bounds, "votes": Counter(), "measures": {}, "seen": now})
                self.next_id += 1
                best = len(self.tracks) - 1
            used.add(best)
            t = self.tracks[best]
            for name in t["votes"]:
                t["votes"][name] *= 0.9  # older frames count a bit less
            t["votes"][d.name] += d.confidence
            t["measures"][d.name] = d.measure
            t["box"], t["seen"] = d.bounds, now
            name = "人" if d.name == "人" else t["votes"].most_common(1)[0][0]
            out.append(replace(d, name=name, measure=t["measures"].get(name, "个")))
        self.tracks = [t for t in self.tracks if now - t["seen"] < 1.5]
        return sorted(out, key=lambda d: d.position)


class Vision:
    """Owns the camera: keeps the newest frame, detections and annotated JPEG."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.detections: list[Detection] = []
        self.det_dicts: list[dict] = []
        self.sentence = "正在启动摄像头……"
        self.jpeg: bytes | None = None
        self.error: str | None = None
        self.on_detections = None  # callback(list[dict])
        self.highlight: tuple[str, float] | None = None  # (item name, until monotonic)
        self.smoother = LabelSmoother()
        self.last_center: tuple[list[str], float] = ([], 0.0)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                with open_camera() as (camera, name):
                    print(f"摄像头已打开：{name}", flush=True)
                    self.error = None
                    last_detect = 0.0
                    while True:
                        frame = read_frame(camera)
                        if MIRROR:
                            frame = cv2.flip(frame, 1)
                        now = time.monotonic()
                        if now - last_detect >= DETECT_INTERVAL:
                            last_detect = now
                            self._detect(frame)
                        self._annotate(frame)
                        time.sleep(0.03)
            except Exception as error:
                self.error = f"摄像头错误：{error}"
                self.sentence = self.error
                print(self.error, flush=True)
                time.sleep(2)

    def _detect(self, frame: np.ndarray) -> None:
        detections = self.smoother.update(detect_objects(frame))
        h, w = frame.shape[:2]
        dicts = [det_to_dict(d, w, h) for d in detections]
        with self.lock:
            self.frame = frame
            self.detections = detections
            self.det_dicts = dicts
            self.sentence = scene_sentence(detections)
        if self.on_detections:
            try:
                self.on_detections(dicts)
            except Exception as error:
                print(f"提醒逻辑出错：{error}", flush=True)

    def _annotate(self, frame: np.ndarray) -> None:
        with self.lock:
            detections = list(self.detections)
            self.frame = frame
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        font = _chinese_font(22)
        w, h = image.size
        cx1, cy1, cx2, cy2 = CENTER[0] * w, CENTER[1] * h, CENTER[2] * w, CENTER[3] * h
        for i in range(int(cx1), int(cx2), 24):
            draw.line((i, cy1, min(i + 12, cx2), cy1), fill=(255, 214, 102), width=3)
            draw.line((i, cy2, min(i + 12, cx2), cy2), fill=(255, 214, 102), width=3)
        for j in range(int(cy1), int(cy2), 24):
            draw.line((cx1, j, cx1, min(j + 12, cy2)), fill=(255, 214, 102), width=3)
            draw.line((cx2, j, cx2, min(j + 12, cy2)), fill=(255, 214, 102), width=3)
        draw.text((cx1 + 6, cy1 + 4), "选物框 · this one", fill=(255, 214, 102), font=font)
        hl = self.highlight if self.highlight and self.highlight[1] > time.monotonic() else None
        for d in detections:
            if d.name == "人":
                continue
            x1, y1, x2, y2 = d.bounds
            if d.name == "手":
                draw.rectangle((x1, y1, x2, y2), outline=(122, 167, 255), width=2)
                continue
            shown = booth.display(d.name)
            lit = hl is not None and shown == hl[0]
            color = (255, 196, 0) if lit else (106, 235, 179)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=8 if lit else 3)
            label = f"{shown} {EN_NAMES.get(shown, '')}".strip()
            tw = draw.textlength(label, font=font)
            draw.rectangle((x1, max(0, y1 - 28), x1 + tw + 10, max(28, y1)), fill=color)
            draw.text((x1 + 5, max(0, y1 - 27)), label, fill=(15, 15, 15), font=font)
        if hl and not any(booth.display(d.name) == hl[0] for d in detections):
            draw.rectangle((cx1, cy1, cx2, cy2), outline=(255, 196, 0), width=8)
            label = f"{hl[0]} {EN_NAMES.get(hl[0], '')}".strip()
            tw = draw.textlength(label, font=font)
            draw.rectangle((cx1, cy2 - 34, cx1 + tw + 14, cy2), fill=(255, 196, 0))
            draw.text((cx1 + 7, cy2 - 31), label, fill=(15, 15, 15), font=font)
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.jpeg = buffer.tobytes()

    def raw_jpeg(self) -> bytes | None:
        with self.lock:
            frame = self.frame
        if frame is None:
            return None
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buffer.tobytes() if ok else None

    def center_crop(self) -> bytes | None:
        with self.lock:
            frame = self.frame
        if frame is None:
            return None
        h, w = frame.shape[:2]
        # A little margin around the picking box so hands and edges are visible.
        x1, y1 = int(max(0, CENTER[0] - 0.05) * w), int(max(0, CENTER[1] - 0.05) * h)
        x2, y2 = int(min(1, CENTER[2] + 0.05) * w), int(min(1, CENTER[3] + 0.05) * h)
        crop = frame[y1:y2, x1:x2]
        crop = cv2.resize(crop, (512, max(1, int(512 * crop.shape[0] / crop.shape[1]))))
        ok, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buffer.tobytes() if ok else None

    def center_items(self) -> list[str]:
        with self.lock:
            dets = [d for d in self.det_dicts if d["in_center"] and d["name"] not in ("人", "手")]
        names: list[str] = []
        for d in sorted(dets, key=lambda d: -d["area"]):
            if d["name"] not in names:
                names.append(d["name"])
        now = time.monotonic()
        if names:
            self.last_center = (names, now)
        elif now - self.last_center[1] < 1.5:  # it flickered out a moment ago: still count it
            names = list(self.last_center[0])
        return names

    def snapshot(self) -> tuple[str, list[dict], bytes | None]:
        with self.lock:
            frame = self.frame
            sentence, dicts = self.sentence, list(self.det_dicts)
        raw = None
        if frame is not None:
            small = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
            ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            raw = buffer.tobytes() if ok else None
        return sentence, dicts, raw


class Events:
    """Fan out events (alerts, answers) to all connected pages via SSE."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: set[asyncio.Queue] = set()
        self.recent: deque[dict] = deque(maxlen=30)
        self.audio: dict[str, Path] = {}

    def add_audio(self, path: Path) -> str:
        audio_id = path.name
        self.audio[audio_id] = path
        return f"/api/audio/{audio_id}"

    def publish(self, event: dict) -> None:
        event.setdefault("time", time.strftime("%H:%M:%S"))
        self.recent.append(event)
        if self.loop:
            for queue in list(self.queues):
                self.loop.call_soon_threadsafe(queue.put_nowait, event)


class Watcher:
    """Turns detection changes into short spoken alerts."""

    def __init__(self, events: Events) -> None:
        self.events = events
        self.enabled = os.getenv("WATCH", "0") == "1"
        self.seen: dict[str, int] = {}
        self.absent: dict[str, int] = {}
        self.announced: set[str] = set()
        self.person_area: deque[tuple[float, float]] = deque(maxlen=12)
        self.last_said: dict[str, float] = {}
        self.last_any = 0.0
        self.started = time.monotonic()
        self.close_streak: dict[str, int] = {}
        self.far_streak: dict[str, int] = {}
        self.close_armed: dict[str, bool] = {}

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.started = time.monotonic()
        self.announced = {name for name, count in self.seen.items() if count > 0}
        self.close_armed = {name: False for name, count in self.close_streak.items() if count > 0}

    def update(self, dets: list[dict]) -> None:
        now = time.monotonic()
        by_name: dict[str, dict] = {}
        for d in dets:
            if d["name"] not in by_name or d["area"] > by_name[d["name"]]["area"]:
                by_name[d["name"]] = d
        for name in set(self.seen) | set(by_name):
            if name in by_name:
                self.seen[name] = self.seen.get(name, 0) + 1
                self.absent[name] = 0
            else:
                self.seen[name] = 0
                self.absent[name] = self.absent.get(name, 0) + 1
                if self.absent[name] >= 5:
                    self.announced.discard(name)
        person = by_name.get("人")
        self.person_area.append((now, person["area"] if person else 0.0))

        if not self.enabled or now - self.started < 2.5:
            if now - self.started < 2.5:
                self.announced |= set(by_name)
            return
        alert = self._pick_alert(by_name, now)
        if alert:
            key, text, level = alert
            self.last_said[key] = now
            self.last_any = now
            threading.Thread(target=self._speak, args=(text, level), daemon=True).start()

    def _pick_alert(self, by_name: dict[str, dict], now: float):
        def ready(key: str, cooldown: float = 8.0) -> bool:
            return now - self.last_said.get(key, -99) > cooldown and now - self.last_any > 3.0

        person = by_name.get("人")
        if person and person["area"] >= 0.12:
            window = [a for t, a in self.person_area if now - t <= 1.8]
            if window and person["area"] >= 1.5 * max(min(window), 0.02) and ready("approach"):
                return "approach", f"注意，{person['position']}有人正在靠近。", "warn"
        for name in set(self.close_streak) | set(by_name):
            d = by_name.get(name)
            is_close = bool(d and d["position"] == "正前方" and d["area"] >= 0.4)
            if is_close:
                self.close_streak[name] = self.close_streak.get(name, 0) + 1
                self.far_streak[name] = 0
                # Speak once when something becomes close, not every few seconds while it stays.
                if self.close_streak[name] == 2 and self.close_armed.get(name, True) and ready(f"close:{name}", 15):
                    self.close_armed[name] = False
                    return f"close:{name}", f"小心，正前方很近有{d['measure']}{name}。", "warn"
            else:
                self.close_streak[name] = 0
                self.far_streak[name] = self.far_streak.get(name, 0) + 1
                if self.far_streak[name] >= 4:
                    self.close_armed[name] = True
        for name, d in by_name.items():
            if name in ALERT_CLASSES and self.seen.get(name) == 2 and name not in self.announced:
                self.announced.add(name)
                if ready(f"new:{name}", 6):
                    prefix = "注意，" if name in DANGER_CLASSES else ""
                    level = "warn" if name in DANGER_CLASSES else "info"
                    return f"new:{name}", f"{prefix}{d['position']}出现了{d['measure']}{name}。", level
        return None

    def _speak(self, text: str, level: str) -> None:
        event = {"type": "alert", "level": level, "text": text}
        try:
            path, engine = ai_services.speak_to_file(text)
            event.update(audio_url=self.events.add_audio(path), engine=engine)
        except Exception as error:
            event["error"] = str(error)
        self.events.publish(event)
        print(f"[提醒] {text}", flush=True)


events = Events()
booth = Booth()
marks: dict[str, tuple[list[str], float, bytes | None]] = {}
watcher = Watcher(events)
vision = Vision()
guard = Guard(booth, vision, events)
finder = FindSession(vision, events)


def _on_detections(dets: list[dict]) -> None:
    watcher.update(dets)
    guard.update(dets)
    finder.update(dets)


vision.on_detections = _on_detections
app = FastAPI(title="Voice Eyes")


@app.exception_handler(Exception)
async def _errors(request, error: Exception):
    import traceback

    detail = f"{type(error).__name__}: {error}"
    with open(ROOT / "server.log", "a", encoding="utf-8") as log:
        log.write(time.strftime("%H:%M:%S ") + request.url.path + "\n" + traceback.format_exc() + "\n")
    print(f"[错误] {request.url.path} {detail}", flush=True)
    return JSONResponse({"detail": "服务器出错：" + detail[:200]}, status_code=500)


app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")  # noqa
async def _startup() -> None:
    events.loop = asyncio.get_running_loop()


@app.get("/", response_class=HTMLResponse)
@app.get("/assist", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")  # low-vision find mode


@app.get("/booth", response_class=HTMLResponse)
def booth_page() -> str:
    return (ROOT / "static" / "booth.html").read_text(encoding="utf-8")


@app.post("/api/mark")
def mark() -> dict:
    """Called when the speaker presses talk: remember what was in the box at that moment."""
    items = vision.center_items()
    guard.hush(10, items)
    marks["last"] = (items, time.monotonic(), vision.center_crop())
    return {"center_items": [booth.display(i) for i in items]}


@app.post("/api/find/start")
def find_start(audio: UploadFile | None = File(None), question: str | None = Form(None)) -> dict:
    if audio is not None:
        try:
            question = ai_services.transcribe(audio.file.read(), audio.filename or "speech.webm", language=None)
        except RuntimeError as error:
            raise HTTPException(400, str(error))
    question = (question or "").strip()
    if not question:
        raise HTTPException(400, "没有听清，请再说一次。")
    guard.hush(3600)  # no booth reminders while helping someone find things
    finder.warm_up()
    return {"question": question, **finder.start(question)}


def _setting_intent(text: str, zh: bool = False) -> dict | None:
    t = text.lower()
    pick = lambda cn, en: cn if zh else en
    print(f"[听到] {text}", flush=True)
    if re.search(r"loud(er)?\b(?!.*(too|太))|lauder|speak up|turn (it )?up|volume|can'?t hear|hard to hear|大声|大点声|声音大|听不见|听不清", t) and not re.search(r"too loud|quiet|soft", t):
        return {"volume": 1, "reply": pick("好的，我大声一点。", "Sure, I'll speak louder.")}
    if re.search(r"quieter|softer|lower your voice|turn (it )?down|volume down|too loud|小声|小点声|声音小|太吵", t):
        return {"volume": -1, "reply": pick("好的，我小声一点。", "Okay, I'll speak more quietly.")}
    if re.search(r"slower|slow down|too fast|慢一点|慢点|说慢", t):
        return {"rate": -1, "reply": pick("好的，我说慢一点。", "Okay, I'll slow down.")}
    if re.search(r"faster|speed up|too slow|快一点|快点|说快", t):
        return {"rate": 1, "reply": pick("好的，我说快一点。", "Sure, I'll speak faster.")}
    if re.search(r"more (precise|detail|accurate|exact)|be (precise|exact|specific)|precisely|准确|精确|详细|具体", t):
        return {"detail": "precise", "reply": pick("好的，我会用钟点方向和距离告诉你。", "Got it. I'll use clock directions and distances.")}
    if re.search(r"less detail|keep it (short|simple)|simpler|shorter|简单|简短", t):
        return {"detail": "normal", "reply": pick("好的，我说简短一点。", "Okay, I'll keep it short.")}
    return None


@app.post("/api/find/detail")
def find_detail(mode: str = Form(...)) -> dict:
    from findmode import DETAIL
    DETAIL["mode"] = "precise" if mode == "precise" else "normal"
    return DETAIL


@app.post("/api/find/talk")
def find_talk(audio: UploadFile | None = File(None), text: str | None = Form(None)) -> dict:
    """Free conversation while searching: new target, follow-up, or stop."""
    from findmode import parse_target

    if audio is not None:
        try:
            text = ai_services.transcribe(audio.file.read(), audio.filename or "speech.webm", language=None)
        except RuntimeError as error:
            raise HTTPException(400, str(error))
    text = (text or "").strip()
    junk = {"", "谢谢", "谢谢观看", "谢谢大家", "字幕", "thank you", "thanks for watching", "you", "bye", "嗯", "啊"}
    if text.strip(" .,!?。，！？…").lower() in junk:
        raise HTTPException(400, "没有听清")
    from findmode import set_lang_from
    zh = set_lang_from(text) == "zh"
    setting = _setting_intent(text, zh)
    if setting:
        from findmode import DETAIL
        if "detail" in setting:
            DETAIL["mode"] = setting["detail"]
        reply = setting.pop("reply")
        path, _ = ai_services.speak_to_file(reply)
        return {"text": text, "kind": "setting", "setting": setting, "reply": reply,
                "audio_url": events.add_audio(path), "active": finder.active, "target": (finder.state or {}).get("target")}
    target = parse_target(text)
    current = (finder.state or {}).get("target")
    if target and target != current:  # "算了，帮我找手机" = switch target, not stop
        guard.hush(3600)
        finder.warm_up()
        return {"text": text, **finder.start(text), "active": True}
    if re.search(r"(^停|停止|停下|不用了|不用找了|^算了吧?$|^好了|拿到了|找到了|\bstop\b|never ?mind|got it|found it|i have it|i've got it)", text.lower()):
        finder.stop()
        reply = "好的，不找了。需要时再叫我。" if zh else "Okay, I'll stop. Just ask when you need me again."
        path, _ = ai_services.speak_to_file(reply)
        return {"text": text, "kind": "stopped", "reply": reply, "audio_url": events.add_audio(path), "active": False}
    if not finder.active:
        guard.hush(3600)
        finder.warm_up()
        return {"text": text, **finder.start(text), "active": True}
    return {"text": text, **finder.follow_up(text), "active": True}


@app.post("/api/find/stop")
def find_stop() -> dict:
    finder.stop()
    guard.mute_until = 0
    return {"active": False}


@app.get("/api/find/state")
def find_state() -> dict:
    return {"active": finder.active, "question": finder.question, "hand_guide": finder.hand_guide, **finder.state}


@app.post("/api/find/hand")
def find_hand(enabled: bool = Form(...)) -> dict:
    finder.hand_guide = enabled
    return {"hand_guide": enabled}


@app.post("/api/guard")
def set_guard(enabled: bool = Form(...)) -> dict:
    guard.enabled = enabled
    return {"guard": guard.enabled}


@app.get("/api/booth/state")
def booth_state() -> dict:
    return {**booth.state(), "center_items": [booth.display(i) for i in vision.center_items()]}


@app.post("/api/booth/reset")
def booth_reset() -> dict:
    booth.reset()
    return booth.state()


@app.post("/api/booth/ask")
def booth_ask(audio: UploadFile | None = File(None), text: str | None = Form(None)) -> dict:
    started = time.monotonic()
    if audio is not None:
        try:
            text = ai_services.transcribe(audio.file.read(), audio.filename or "speech.webm", language=None)
        except RuntimeError as error:
            raise HTTPException(400, str(error))
    text = (text or "").strip()
    # Speech models sometimes "hear" these in silence or room noise.
    junk = {"", "谢谢", "谢谢观看", "谢谢大家", "字幕", "thank you", "thanks for watching", "you", "bye", "嗯", "啊"}
    if text.strip(" .,!?。，！？…").lower() in junk:
        raise HTTPException(400, "没有听清，请再说一次。")
    # One interface: "帮我找水杯" / "where is my bottle" switches to find mode, "停止" ends it.
    if re.search(r"帮我找|找一下|找找|在哪|where('?s| is| are)|\bfind\b", text.lower()):
        guard.hush(3600)
        finder.warm_up()
        event = finder.start(text)
        return {"type": "booth", "action": "find", "text": text, "reply": event["reply"], "reply_lang": event.get("reply_lang", "zh"),
                "speaker_lang": "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en", "center_items": [],
                "audio_url": event.get("audio_url"), "seconds": 0, **booth.state()}
    if finder.active and re.search(r"停止|不用找了|找到了|\bstop\b|got it", text.lower()):
        finder.stop()
        guard.mute_until = 0
        reply = "好的，停止找东西。" if re.search(r"[\u4e00-\u9fff]", text) else "Okay, I've stopped searching."
        path, _ = ai_services.speak_to_file(reply)
        return {"type": "booth", "action": "find_stop", "text": text, "reply": reply, "reply_lang": "zh",
                "speaker_lang": "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en", "center_items": [],
                "audio_url": events.add_audio(path), "seconds": 0, **booth.state()}
    mark_items, mark_time, mark_image = marks.pop("last", ([], 0.0, None))
    fresh = time.monotonic() - mark_time < 30
    items = mark_items if fresh else vision.center_items()
    image = mark_image if fresh else vision.center_crop()
    result = booth.handle(text, items, image)
    item = (result.get("item") or "").strip()
    guard.hush(5, items + ([item] if item else []))
    if item:
        vision.highlight = (item, time.monotonic() + 5)
    try:
        path, engine = ai_services.speak_to_file(result["reply"], TONES.get(result.get("tone"), TONES["neutral"]))
        result.update(audio_url=events.add_audio(path), engine=engine)
    except RuntimeError as error:
        result["error"] = str(error)
    result.update(type="booth", text=text, seconds=round(time.monotonic() - started, 1), **booth.state())
    print(f"[口译] {text} | 框内{items} → {result.get('action')} {result['reply']}（{result['seconds']}秒）", flush=True)
    return result


@app.get("/api/health")
def health() -> dict:
    return {**ai_services.status(), "camera": vision.error is None and vision.jpeg is not None,
            "camera_error": vision.error, "watch": watcher.enabled, "guard": guard.enabled}


@app.get("/api/scene")
def scene() -> dict:
    sentence, dets, _ = vision.snapshot()
    return {"sentence": sentence, "detections": dets}


@app.get("/api/video")
def video() -> StreamingResponse:
    def frames():
        while True:
            jpeg = vision.jpeg
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(1 / 15)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/frame.jpg")
def frame_jpg():
    if not vision.jpeg:
        raise HTTPException(503, "摄像头还没准备好")
    return StreamingResponse(iter([vision.jpeg]), media_type="image/jpeg")


@app.post("/api/ask")
def ask(audio: UploadFile | None = File(None), question: str | None = Form(None)) -> dict:
    started = time.monotonic()
    if audio is not None:
        try:
            question = ai_services.transcribe(audio.file.read(), audio.filename or "speech.webm")
        except RuntimeError as error:
            raise HTTPException(400, str(error))
    question = (question or "").strip()
    if not question:
        raise HTTPException(400, "没有听清问题，请再说一次。")
    sentence, dets, jpeg = vision.snapshot()
    reply, mode = ai_services.answer(question, sentence, dets, jpeg)
    result = {"type": "answer", "question": question, "scene": sentence, "answer": reply, "mode": mode}
    try:
        path, engine = ai_services.speak_to_file(reply)
        result.update(audio_url=events.add_audio(path), engine=engine)
    except RuntimeError as error:
        result["error"] = str(error)
    result["seconds"] = round(time.monotonic() - started, 1)
    events.publish(dict(result))
    print(f"[问答] {question} → {reply}（{result['seconds']}秒）", flush=True)
    return result


@app.get("/api/raw.jpg")
def raw_jpg():
    jpeg = vision.raw_jpeg()
    if not jpeg:
        raise HTTPException(503, "摄像头还没准备好")
    return StreamingResponse(iter([jpeg]), media_type="image/jpeg")


@app.post("/api/watch")
def set_watch(enabled: bool = Form(...)) -> dict:
    watcher.set_enabled(enabled)
    return {"watch": watcher.enabled}


@app.get("/api/audio/{audio_id}")
def audio_file(audio_id: str):
    path = events.audio.get(audio_id)
    if not path or not path.exists():
        raise HTTPException(404, "音频不存在")
    return FileResponse(path)


@app.get("/api/events")
async def stream_events():
    queue: asyncio.Queue = asyncio.Queue()
    events.queues.add(queue)

    async def gen():
        try:
            yield "retry: 2000\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            events.queues.discard(queue)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/events/recent")
def recent_events() -> JSONResponse:
    return JSONResponse(list(events.recent))


if __name__ == "__main__":
    print("打开 http://localhost:8000", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")), log_level="warning")
