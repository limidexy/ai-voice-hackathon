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


DETAIL = {"mode": "normal", "lang": "en"}  # lang follows whatever the user last spoke


def set_lang_from(text: str) -> str:
    DETAIL["lang"] = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
    return DETAIL["lang"]


def temp_find_object(question: str, detections: list[dict]) -> dict:
    """Stand-in with the same output shape as the teammate's ai_services.find_object."""
    lang = DETAIL["lang"]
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
    clock = round(9 + cx * 6) % 12 or 12  # left edge = 9 o'clock, centre = 12, right edge = 3
    reach = {"大": "within reach", "中": "about an arm's length away", "小": "a few steps away"}.get(d["size"], "")
    if lang == "zh" and DETAIL["mode"] == "precise":
        reach_zh = {"大": "伸手就能拿到", "中": "大约一臂远", "小": "还有几步远"}.get(d["size"], "")
        reply = f"{target}在你{clock}点钟方向，{reach_zh}" + (f"，就在{near['name']}旁边" if near else "") + "。"
    elif lang == "zh":
        reply = f"{target}在你{DIR_ZH[direction]}" + (f"，靠着{near['name']}" if near else "") + (f"，{dist}" if dist else "") + "。"
    else:
        if DETAIL["mode"] == "precise":
            reply = f"The {en} is at {clock} o'clock, {reach}" + (f", just beside the {EN_NAMES.get(near['name'], near['name'])}" if near else "") + "."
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


VISION_PROMPT = """你在帮一位低视力用户找东西。附图是他的摄像头画面（已镜像：画面右边就是用户的右边）。
用户说：{q}
本地检测器看到的（可能认错或漏掉，只作参考）：{dets}
只输出一个 JSON 对象：
{{"status": "found 或 not_seen 或 ambiguous", "target": "用户要找的东西的中文名",
  "direction": "left 或 center 或 right（没找到或不确定时为 null）",
  "reply": "要说给用户听的话，用用户的语言，最多两句",
  "reply_lang": "zh 或 en"}}
要求：
- 找到了：说在左边/正前方/右边，挨着什么，大概多远（很近/不远/有点远）。例如“水杯在你右边，挨着笔记本电脑，很近。”
- 有好几个像的：如果用户说了特征（颜色、形状、有没有盖子），挑出符合的那个；分不清就简短描述区别再问是哪一个。
- 没看到：建议用户把镜头往哪边慢慢转。
- 用户看不见，所以不要说“看画面”“你看”。
- {detail}
- 用户最后一句话是什么语言，reply 就用什么语言（中文就用简体中文，英文就用自然的英文口语，物品名也用对应语言），reply_lang 填 zh 或 en。"""


def vision_find(question: str, detections: list[dict], jpeg: bytes | None) -> dict | None:
    """Ask GPT-5.5 to look at the whole frame when the detector can't settle it."""
    if not jpeg or not ai_services.openai_key():
        return None
    try:
        import base64
        import json
        import os

        from openai import OpenAI

        client = OpenAI(api_key=ai_services.openai_key(), timeout=20, max_retries=0)
        dets = [f"{d['name']}（{DIR_ZH[_direction(d['box'])]}）" for d in detections if d["name"] not in IGNORE]
        model = os.getenv("FIND_MODEL", "gpt-5.4")
        extra = {"reasoning": {"effort": "none"}} if model.startswith("gpt-5") else {}
        response = client.responses.create(
            model=model, max_output_tokens=600, store=False, text={"format": {"type": "json_object"}},
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": VISION_PROMPT.format(q=question, dets="、".join(dets) or "无", detail=(
                    "精确模式：用钟点方向（如 at 2 o'clock，正前方是 12 点）、大概距离（within reach / about an arm's length / about 30 cm）、紧挨着的参照物，可以说两句。"
                    if DETAIL["mode"] == "precise" else "简短模式：一句话说清方向和挨着什么。"))},
                {"type": "input_image", "detail": "high", "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
            ]}], **extra,
        )
        data = json.loads(response.output_text)
        if data.get("reply") and data.get("status") in ("found", "not_seen", "ambiguous"):
            if data.get("direction") not in ("left", "center", "right"):
                data["direction"] = None
            data["by_vision"] = True
            return data
    except Exception as error:
        print(f"看图找物失败：{type(error).__name__} {str(error)[:120]}", flush=True)
    return None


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
        self.vision_result: dict | None = None
        self.vision_time = 0.0
        self.last_vision_call = 0.0
        self.miss_count = 0
        self.last_announce = 0.0
        self.touch_count = 0
        self.started_at = 0.0
        self.last_found_size, self.last_found_time = "", 0.0
        self.lock = threading.Lock()

    # ---------- speech ----------
    def _audio(self, text: str) -> str | None:
        if text in self.tts_cache:
            return self.tts_cache[text]
        try:
            path, _ = ai_services.speak_to_file(text, "Speak calmly, clearly and warmly, like a friendly guide walking beside a low-vision person. Short and reassuring.")
            url = self.events.add_audio(path)
            self.tts_cache[text] = url
            return url
        except Exception as error:
            print(f"找物语音失败：{error}", flush=True)
            return None

    def _announce(self, result: dict, kind: str) -> dict:
        event = {"type": "find", "kind": kind, **{k: result.get(k) for k in ("target", "status", "direction", "reply", "reply_lang")}}
        event["audio_url"] = self._audio(result["reply"])
        if kind not in ("hand", "done"):
            self.last_announce = time.monotonic()
        self.events.publish(dict(event))
        print(f"[找物/{kind}] {result['reply']}", flush=True)
        return event

    def warm_up(self) -> None:
        for text in ("手往左一点。", "手往右一点。", "往上一点。", "往下一点。", "碰到了，就在你手边。",
                     "Move your hand left.", "Move your hand right.", "A bit higher.", "A bit lower.", "That's it, it's in your hand. Found it!"):
            threading.Thread(target=self._audio, args=(text,), daemon=True).start()

    # ---------- control ----------
    def start(self, question: str) -> dict:
        self.started_at = time.monotonic()
        with self.lock:
            self.question, self.active = question, True
            self.candidate, self.cand_count, self.hand_key = None, 0, None
        _, dets, jpeg = self.vision.snapshot()
        result = find_object(question, dets)
        self.vision_result, self.miss_count = None, 0
        if result.get("status") != "found":  # detector unsure: let GPT-5.5 look at the whole frame
            self.last_vision_call = time.monotonic()
            seen = vision_find(question, dets, jpeg)
            if seen:
                result = {**result, **seen}
                if seen["status"] == "found":
                    self.vision_result, self.vision_time = result, time.monotonic()
        self.state = result
        self.spoken_key = (result.get("status"), result.get("direction"))
        self._highlight(result)
        return self._announce(result, "start")

    def follow_up(self, text: str) -> dict:
        """User talks during a search: refine ("the blue one"), ask ("how far?"), or check."""
        _, dets, jpeg = self.vision.snapshot()
        question = f"用户一开始要找：{self.question}。现在接着说：{text}。请直接回应这句话。"
        seen = vision_find(question, dets, jpeg)
        if re.search(r"蓝|红|绿|黑|白|透明|盖|大的|小的|左边那|右边那|blue|red|green|black|white|lid|bigger|smaller", text):
            self.question = f"{self.question}（{text}）"  # remember the description for later checks
        result = seen or find_object(self.question, dets)
        if result.get("status") == "found":
            self.vision_result, self.vision_time = result, time.monotonic()
        self.active = True
        self.state = result
        return self._announce(result, "answer")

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
            now = time.monotonic()
            if result.get("status") == "found":
                self.vision_result, self.miss_count = None, 0  # the detector sees it: follow it live
                fam = FAMILIES.get(result.get("target"), {result.get("target")})
                hit = next((d for d in dets if d["name"] in fam), None)
                if hit:
                    self.last_found_size, self.last_found_time = hit["size"], now
            else:
                self.miss_count += 1
                if self.vision_result and now - self.vision_time < 6:
                    result = self.vision_result  # keep GPT's answer for a moment instead of flip-flopping
                elif self.miss_count >= 2 and now - self.last_vision_call > 5:
                    self.last_vision_call = now
                    _, _, jpeg = self.vision.snapshot()
                    seen = vision_find(self.question, dets, jpeg)
                    if seen:
                        result = {**result, **seen}
                        if seen["status"] == "found":
                            self.vision_result, self.vision_time = result, time.monotonic()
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
                hand_busy = time.monotonic() - self.last_hand < 4 and key[0] == "found"
                gap_ok = time.monotonic() - self.last_announce > 5 or key[0] != self.spoken_key[0]
                if self.cand_count >= 2 and gap_ok and not hand_busy:  # stable ~1.5 s, not chatty
                    previous = self.spoken_key[0] if self.spoken_key else None
                    self.spoken_key, self.candidate, self.cand_count = key, None, 0
                    last_close = (self.last_found_size == "大" and time.monotonic() - self.last_found_time < 4)
                    if key[0] == "not_seen" and previous == "found" and last_close:
                        self.active = False  # picked up, not lost
                        self._announce({**result, "reply": "看起来你已经拿到了。" if DETAIL["lang"] == "zh" else "Looks like you've got it."}, "done")
                        return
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
        hand = max((d for d in dets if d["name"] == "手" and d["confidence"] >= 0.3), key=lambda d: d["confidence"], default=None)
        if not target or not hand:
            self.hand_key = None
            return
        tx, ty = _center(target["box"])
        hx, hy = _center(hand["box"])
        b, h = target["box"], hand["box"]
        overlap = max(0, min(b[2], h[2]) - max(b[0], h[0])) * max(0, min(b[3], h[3]) - max(b[1], h[1]))
        zh = DETAIL["lang"] == "zh"
        target_area = (b[2] - b[0]) * (b[3] - b[1])
        hand_inside = b[0] <= hx <= b[2] and b[1] <= hy <= b[3]
        if time.monotonic() - self.started_at < 3:  # don't claim "in your hand" right after the question
            return
        if overlap > 0.4 * target_area or hand_inside:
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
        if key == "touch":
            if self.hand_count >= 3:  # confirmed on three evaluations (~2 s): done
                self.active = False
                done = "碰到了，就在你手里。找到啦！" if zh else "That's it, it's in your hand. Found it!"
                self._announce({**result, "reply": done}, "done")
            return
        if key != self.hand_key and now - self.last_hand > 1.6:
            self.hand_key, self.last_hand = key, now
            self._announce({**result, "reply": text}, "hand")
