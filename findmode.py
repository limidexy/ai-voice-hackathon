"""Find mode for low-vision users: "帮我找水瓶" -> live spoken guidance that follows the camera,
plus hand guidance for the last 30 cm ("手往右一点……碰到了")."""

from __future__ import annotations

import re
import threading
import time

import ai_services
from scene_description import OBJECT_NAMES
from booth import EN_NAMES

DIR_ZH = {"left": "左边", "center": "正前方", "right": "右边"}
DIR_EN = {"left": "on the left", "center": "straight ahead", "right": "on the right"}
# Things people call by one word but the detector may label differently.
FAMILIES = {"水杯": {"水杯", "杯子", "水瓶", "瓶子"}, "杯子": {"杯子", "水杯"}, "水瓶": {"水瓶", "瓶子", "水杯"},
            "瓶子": {"瓶子", "水瓶", "水杯"}}
SYNONYMS = {"瓶子": "水瓶", "矿泉水": "水瓶", "水壶": "水瓶", "电话": "手机",
            "bottle": "水瓶", "water": "水瓶", "cup": "水杯", "mug": "水杯", "tumbler": "水杯", "phone": "手机",
            "mouse": "鼠标", "keyboard": "键盘", "laptop": "笔记本电脑", "glasses": "眼镜", "book": "书",
            "pen": "笔", "headphones": "耳机", "charger": "充电器", "bag": "帆布袋", "can": "易拉罐"}
IGNORE = {"人", "手"}


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _direction(box) -> str:
    cx, _ = _center(box)
    return "left" if cx < 0.38 else "right" if cx > 0.62 else "center"


def parse_target(question: str) -> str | None:
    lowered = question.lower()
    for word, name in SYNONYMS.items():
        if re.search(r"[a-z]", word) and re.search(rf"\b{word}\b", lowered):
            return name
    names = sorted(set(OBJECT_NAMES.values()) | set(SYNONYMS), key=len, reverse=True)
    hit = next((n for n in names if n in question and not re.search(r"[a-z]", n)), None)
    return SYNONYMS.get(hit, hit) if hit else None


def temp_find_object(question: str, detections: list[dict]) -> dict:
    """Stand-in with the same output shape as the teammate's ai_services.find_object."""
    lang = "zh" if re.search(r"[\u4e00-\u9fff]", question) else "en"
    target = parse_target(question)
    en = (EN_NAMES.get(target) or {"水杯": "cup"}.get(target, target)) if target else ""
    if not target:
        reply = "你想找什么？比如说：帮我找水瓶。" if lang == "zh" else "What should I look for? For example: find my water bottle."
        return {"target": None, "status": "not_seen", "direction": None, "reply": reply, "reply_lang": lang}
    family = FAMILIES.get(target, {target})
    hits = [d for d in detections if d["name"] in family]
    if not hits:
        reply = f"还没看到{target}，请把镜头慢慢往右扫一点。" if lang == "zh" else f"I don't see the {en} yet. Pan slowly to the right."
        return {"target": target, "status": "not_seen", "direction": None, "reply": reply, "reply_lang": lang}
    if len(hits) > 1:
        dirs = "、".join(DIR_ZH[_direction(d["box"])] for d in hits[:3])
        reply = f"我看到{len(hits)}个{target}，分别在{dirs}。你要哪一个？" if lang == "zh" else \
            f"I see {len(hits)} of them: " + ", ".join(DIR_EN[_direction(d['box'])] for d in hits[:3]) + ". Which one?"
        return {"target": target, "status": "ambiguous", "direction": None, "reply": reply, "reply_lang": lang}
    d = hits[0]
    direction = _direction(d["box"])
    cx, cy = _center(d["box"])
    others = [o for o in detections if o is not d and o["name"] not in IGNORE]
    near = min(others, key=lambda o: (_center(o["box"])[0] - cx) ** 2 + (_center(o["box"])[1] - cy) ** 2, default=None)
    dist = {"大": "很近", "中": "不远", "小": "有点远"}.get(d["size"], "")
    if lang == "zh":
        reply = f"{target}在镜头{DIR_ZH[direction]}" + (f"，靠着{near['name']}" if near else "") + (f"，{dist}" if dist else "") + "。"
    else:
        reply = f"The {en} is {DIR_EN[direction]}" + (f", next to the {EN_NAMES.get(near['name'], near['name'])}" if near else "") + "."
    return {"target": target, "status": "found", "direction": direction, "reply": reply, "reply_lang": lang}


def find_object(question: str, detections: list[dict]) -> dict:
    real = getattr(ai_services, "find_object", None)  # the teammate's version, once pushed
    if real:
        try:
            result = real(question, detections)
            if isinstance(result, dict) and result.get("reply"):
                return result
        except Exception as error:
            print(f"find_object 出错，改用临时版本：{type(error).__name__} {error}", flush=True)
    return temp_find_object(question, detections)


class FindSession:
    def __init__(self, vision, events) -> None:
        self.vision, self.events = vision, events
        self.active = False
        self.question = ""
        self.hand_guide = True
        self.state: dict = {}
        self.spoken_key = None
        self.candidate, self.cand_count = None, 0
        self.hand_key, self.hand_cand, self.hand_count, self.last_hand = None, None, 0, 0.0
        self.busy = False
        self.last_eval = 0.0
        self.tts_cache: dict[str, str] = {}
        self.lock = threading.Lock()

    # ---------- speech ----------
    def _audio(self, text: str) -> str | None:
        if text in self.tts_cache:
            return self.tts_cache[text]
        try:
            path, _ = ai_services.speak_to_file(text, "Speak calmly, clearly and warmly, like a helpful guide for a low-vision person.")
            url = self.events.add_audio(path)
            self.tts_cache[text] = url
            return url
        except Exception as error:
            print(f"找物语音失败：{error}", flush=True)
            return None

    def _announce(self, result: dict, kind: str) -> dict:
        event = {"type": "find", "kind": kind, **{k: result.get(k) for k in ("target", "status", "direction", "reply", "reply_lang")}}
        event["audio_url"] = self._audio(result["reply"])
        self.events.publish(dict(event))
        print(f"[找物/{kind}] {result['reply']}", flush=True)
        return event

    def warm_up(self) -> None:
        for text in ("手往左一点。", "手往右一点。", "往上一点。", "往下一点。", "碰到了，就在你手边。",
                     "Move your hand left.", "Move your hand right.", "A bit higher.", "A bit lower.", "You've got it!"):
            threading.Thread(target=self._audio, args=(text,), daemon=True).start()

    # ---------- control ----------
    def start(self, question: str) -> dict:
        with self.lock:
            self.question, self.active = question, True
            self.candidate, self.cand_count, self.hand_key = None, 0, None
        _, dets, _ = self.vision.snapshot()
        result = find_object(question, dets)
        self.state = result
        self.spoken_key = (result.get("status"), result.get("direction"))
        self._highlight(result)
        return self._announce(result, "start")

    def stop(self) -> None:
        self.active = False
        self.state = {}

    def _highlight(self, result: dict) -> None:
        if result.get("status") == "found" and result.get("target"):
            _, dets, _ = self.vision.snapshot()
            family = FAMILIES.get(result["target"], {result["target"]})
            shown = next((d["name"] for d in dets if d["name"] in family), result["target"])
            self.vision.highlight = (shown, time.monotonic() + 1.5)

    # ---------- live updates (called on every detection cycle) ----------
    def update(self, dets: list[dict]) -> None:
        if not self.active or self.busy or time.monotonic() - self.last_eval < 0.7:
            return
        self.busy, self.last_eval = True, time.monotonic()
        threading.Thread(target=self._evaluate, args=(dets,), daemon=True).start()

    def _evaluate(self, dets: list[dict]) -> None:
        try:
            result = find_object(self.question, dets)
            if not self.active:
                return
            self.state = result
            self._highlight(result)
            key = (result.get("status"), result.get("direction"))
            if key == self.spoken_key:
                self.candidate, self.cand_count = None, 0
            else:
                self.cand_count = self.cand_count + 1 if key == self.candidate else 1
                self.candidate = key
                if self.cand_count >= 2:  # stable for two evaluations (~1.5 s) before speaking
                    previous = self.spoken_key[0] if self.spoken_key else None
                    self.spoken_key, self.candidate, self.cand_count = key, None, 0
                    if key[0] == "found":
                        kind = "moved" if previous == "found" else "appeared"
                    else:
                        kind = {"not_seen": "left_view", "ambiguous": "ambiguous"}.get(key[0], "update")
                    self.hand_key = None
                    self._announce(result, kind)
                    return
            if self.hand_guide and result.get("status") == "found":
                self._guide_hand(result, dets)
        finally:
            self.busy = False

    def _guide_hand(self, result: dict, dets: list[dict]) -> None:
        family = FAMILIES.get(result.get("target"), {result.get("target")})
        target = next((d for d in dets if d["name"] in family), None)
        hand = max((d for d in dets if d["name"] == "手"), key=lambda d: d["confidence"], default=None)
        if not target or not hand:
            self.hand_key = None
            return
        tx, ty = _center(target["box"])
        hx, hy = _center(hand["box"])
        b, h = target["box"], hand["box"]
        overlap = max(0, min(b[2], h[2]) - max(b[0], h[0])) * max(0, min(b[3], h[3]) - max(b[1], h[1]))
        zh = result.get("reply_lang", "zh") == "zh"
        if overlap > 0.25 * (h[2] - h[0]) * (h[3] - h[1]):
            key, text = "touch", ("碰到了，就在你手边。" if zh else "You've got it!")
        elif abs(tx - hx) > 0.10:
            right = tx > hx
            key = "right" if right else "left"
            text = ("手往右一点。" if right else "手往左一点。") if zh else ("Move your hand right." if right else "Move your hand left.")
        elif abs(ty - hy) > 0.10:
            up = ty < hy
            key = "up" if up else "down"
            text = ("往上一点。" if up else "往下一点。") if zh else ("A bit higher." if up else "A bit lower.")
        else:
            key, text = "touch", ("碰到了，就在你手边。" if zh else "You've got it!")
        now = time.monotonic()
        self.hand_count = self.hand_count + 1 if key == self.hand_cand else 1
        self.hand_cand = key
        if key != self.hand_key and self.hand_count >= 1 and now - self.last_hand > 1.6:
            self.hand_key, self.last_hand = key, now
            self._announce({**result, "reply": text}, "hand")
