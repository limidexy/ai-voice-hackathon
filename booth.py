"""Booth interpreter: resolves "this one" with the camera, remembers item rules,
and speaks in the listener's language with a fitting tone."""

from __future__ import annotations

import json
import re
import threading

import ai_services

EN_NAMES = {
    "鼠标": "mouse", "键盘": "keyboard", "手机": "phone", "笔记本电脑": "laptop", "杯子": "cup",
    "瓶子": "bottle", "书": "book", "剪刀": "scissors", "遥控器": "remote", "背包": "backpack",
    "雨伞": "umbrella", "时钟": "clock", "花瓶": "vase", "泰迪熊玩偶": "teddy bear", "椅子": "chair",
    "易拉罐": "soda can", "水瓶": "water bottle", "笔记本": "notebook", "笔": "pen", "耳机": "headphones",
    "充电器": "charger", "贴纸": "sticker", "徽章": "badge", "帆布袋": "tote bag", "墨镜": "sunglasses",
    "零食": "snack", "眼镜": "glasses",
}

BOOTH_PROMPT = """你是展位上的现场口译员。展位主人说中文，访客说英文。
你会收到 JSON：说话内容、说话语言、说话那一刻"中央选物框"里的物品、已记住的物品规则、最近对话、当前输出语言。
"这个/this/this one/that" 指的是选物框里的物品。物品换位置后，仍按物品名对应已记住的规则。

判断这句话属于哪一类，只输出一个 JSON 对象：
{"action": "set_rule" | "answer" | "clarify" | "switch_language" | "rename" | "chat",
 "item": "中文物品名或空字符串",
 "rule": "set_rule 时用简短中文写规则，比如“可以借走”“只能在展位使用”，否则空",
 "reply": "要说出口的话",
 "reply_lang": "en 或 zh",
 "tone": "warm | clear | apologetic | neutral",
 "new_name": "rename 时：对方说它真正叫什么（中文）", "new_name_en": "rename 时：英文名"}

规则：
1. 主人用中文设定规则（"这个可以借走"）→ set_rule，用当前输出语言（默认英文）热情自然地转告访客，提到物品名，比如 "You can borrow the mouse!"。如果规则已有多条，可以一起概括。
2. 访客问能不能拿/借/这是什么 → answer，先说物品名再说规则，简短明确，用当前输出语言。比如 "That's the keyboard. It's for use at the booth."；没记过规则就说还不确定，需要问主人。
3. 选物框里有两件以上物品且没法确定指哪件 → clarify，用说话人自己的语言反问，比如中文"你指鼠标还是键盘？"/英文 "Do you mean the mouse or the keyboard?"。
4. 选物框里没有物品，却说"这个" → clarify，请对方把东西放到镜头中间。
5. 要求换语言（"等一下，用中文说"、"in English please"）→ switch_language，reply_lang 换成要求的语言，把你上一句 AI 回复的意思用新语言自然地重说一遍（不要加“你说的是……吧”这类反问）。之后的回答都用这个语言，直到再次被要求切换。
选物框里的物品已经由系统确定为一件，直接针对它回答，不要反问。
6. 如果说话人是在回答你之前的反问（比如"鼠标"），按上下文完成原来的动作。
7. 摄像头的识别可能出错，人永远比摄像头可信。只要有人纠正物品名（"这不是墨镜，是眼镜"、"it's not a phone, it's a soda can"、"这个叫易拉罐"）→ rename：
   item 填框里原来的名字，new_name/new_name_en 填正确名字，reply 用说话人的语言简短认错并确认，比如 "Sorry, my mistake — that's your glasses." / "抱歉，看错了，是眼镜。" tone 用 apologetic。绝不和人争辩。
8. 可能附带一张"按下说话那一刻选物框的截图"。检测名只是参考，截图才是真相：
   - 如果截图里的东西明显不是检测名（比如检测成手机，图里是易拉罐），照常判断动作，但在 new_name/new_name_en 填你看到的正确名字，reply 里用正确名字。
   - 如果检测结果为空，但截图里能清楚看到一件被拿着或放在中间的物品，就当它是"这个"，new_name/new_name_en 填它的名字。
   - 截图里看不清或有多件分不清 → clarify。
   - "大家教过你的物品名"是之前被人纠正过的叫法。截图里的东西如果就是其中之一，直接用那个名字（检测不到也一样）。
9. 回答最多两句，口语化，不要解释你是 AI。"""


class Booth:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rules: dict[str, str] = {}
        self.history: list[dict] = []
        self.output_lang = "en"
        self.pending: dict | None = None  # last clarify context
        self.aliases: dict[str, str] = {}  # detector name -> name people taught us
        self.taught: dict[str, str] = {}  # names people taught us (zh -> en), even if YOLO never saw it

    def display(self, name: str) -> str:
        return self.aliases.get(name, name)

    def state(self) -> dict:
        with self.lock:
            return {
                "aliases": [{"seen": k, "called": v} for k, v in self.aliases.items()]
                + [{"seen": "现场教的", "called": zh} for zh in self.taught if zh not in self.aliases.values()],
                "rules": [{"item": k, "item_en": EN_NAMES.get(k, ""), "rule": v} for k, v in self.rules.items()],
                "output_lang": self.output_lang,
            }

    def reset(self) -> None:
        with self.lock:
            self.rules.clear()
            self.history.clear()
            self.output_lang = "en"
            self.aliases.clear()
            self.taught.clear()

    def handle(self, text: str, center_items: list[str], image: bytes | None = None) -> dict:
        detected = list(center_items)
        center_items = [self.display(n) for n in center_items]
        original = dict(zip(center_items, detected))
        speaker_lang = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
        lowered = text.lower()
        named = [zh for zh, en in EN_NAMES.items() if zh in text or re.search(rf"\b{en}\b", lowered)]
        named = [n for n in sorted(named, key=len, reverse=True)
                 if not any(n != m and n in m for m in named)]  # 笔 inside 笔记本 -> keep 笔记本
        is_rename = bool(re.search(r"不是|叫|应该是|\bnot\b|\bcalled\b|\bwrong\b|actually", lowered))
        wants_language = bool(re.search(r"中文|英文|英语|chinese|english", lowered)) and len(text) <= 30
        heard = text
        if self.pending and named and len(text) <= 16 and not wants_language:
            # The speaker is answering "mouse or keyboard?": finish the original request.
            text, speaker_lang, center_items = self.pending["text"], self.pending["lang"], [named[0]]
            self.pending = None
        elif named and not wants_language and not is_rename:
            center_items = [named[0]]
        if not wants_language and len(center_items) > 1:
            return self._clarify(heard, text, speaker_lang, center_items)
        if not wants_language and not is_rename and not center_items and not (image and ai_services.openai_key()):
            return self._clarify(heard, text, speaker_lang, center_items)
        self.pending = None
        with self.lock:
            payload = {
                "说话内容": text, "说话语言": speaker_lang,
                "选物框里的物品": [f"{n}（{EN_NAMES.get(n, n)}）" for n in center_items],
                "已记住的规则": self.rules, "最近对话": self.history[-8:],
                "当前输出语言": self.output_lang,
                "大家教过你的物品名": [f"{zh}（{en}）" for zh, en in self.taught.items()],
            }
        result = self._ask_model(payload, image) if ai_services.openai_key() else None
        if result is None:
            result = self._fallback(text, speaker_lang, center_items)

        with self.lock:
            item = (result.get("item") or "").strip()
            new_name = (result.get("new_name") or "").strip()
            if new_name and result.get("action") != "rename" and new_name not in (item, self.display(item)):
                # The model saw something different from (or missed by) the detector.
                if len(detected) == 1:
                    self.aliases[detected[0]] = new_name
                if result.get("new_name_en"):
                    EN_NAMES[new_name] = result["new_name_en"].strip()
                item = new_name
                result["item"] = new_name
                result["corrected_by_vision"] = True
            if new_name:
                self.taught[new_name] = (result.get("new_name_en") or EN_NAMES.get(new_name, "")).strip()
            if result.get("action") == "rename" and new_name:
                source = original.get(item) or (detected[0] if len(detected) == 1 else "")
                old_display = self.display(source) if source else item
                if source:  # YOLO saw it under another name: relabel it from now on
                    self.aliases[source] = new_name
                if result.get("new_name_en"):
                    EN_NAMES[new_name] = result["new_name_en"].strip()
                if old_display in self.rules and old_display != new_name:
                    self.rules[new_name] = self.rules.pop(old_display)
                item = new_name
                result["item"] = new_name
            if result.get("action") == "set_rule" and item and result.get("rule"):
                self.rules[item] = result["rule"].strip()
            if result.get("action") == "switch_language" and result.get("reply_lang") in ("en", "zh"):
                self.output_lang = result["reply_lang"]
            self.history.append({"speaker": speaker_lang, "said": text, "center": center_items})
            self.history.append({"speaker": "AI", "said": result.get("reply", "")})
            self.history = self.history[-16:]
        result["speaker_lang"] = "zh" if re.search(r"[\u4e00-\u9fff]", heard) else "en"
        result["center_items"] = center_items
        return result

    def _clarify(self, heard: str, text: str, lang: str, items: list[str]) -> dict:
        if not items:
            reply = "请把东西放到镜头中间的框里。" if lang == "zh" else "Could you hold it up in the middle of the frame?"
        elif lang == "zh":
            reply = f"你指{'还是'.join(items[:3])}？"
        else:
            reply = "Do you mean the " + " or the ".join(EN_NAMES.get(i, i) for i in items[:3]) + "?"
        if items:
            self.pending = {"text": text, "lang": lang}
        with self.lock:
            self.history.append({"speaker": lang, "said": heard, "center": items})
            self.history.append({"speaker": "AI", "said": reply})
        return {"action": "clarify", "item": "", "reply": reply, "reply_lang": lang, "tone": "neutral",
                "speaker_lang": "zh" if re.search(r"[\u4e00-\u9fff]", heard) else "en", "center_items": items}

    def _ask_model(self, payload: dict, image: bytes | None = None) -> dict | None:
        from openai import OpenAI
        import os

        try:
            import base64

            client = OpenAI(api_key=ai_services.openai_key(), timeout=25, max_retries=0)
            content: list[dict] = [{"type": "input_text", "text": "JSON input:\n" + json.dumps(payload, ensure_ascii=False)}]
            if image:
                content.append({"type": "input_image", "detail": "low",
                                "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode()})
            model = os.getenv("BOOTH_MODEL", "gpt-5.5")
            extra = {"reasoning": {"effort": os.getenv("BOOTH_EFFORT", "none")}} if model.startswith(("gpt-5", "o")) else {}
            response = client.responses.create(
                model=model,
                instructions=BOOTH_PROMPT,
                input=[{"role": "user", "content": content}],
                text={"format": {"type": "json_object"}},
                max_output_tokens=2000,
                store=False,
                **extra,
            )
            data = json.loads(response.output_text)
            if not data.get("reply"):
                return None
            return data
        except Exception as error:
            print(f"口译大模型失败：{type(error).__name__} {str(error)[:120]}", flush=True)
            return None

    def _fallback(self, text: str, lang: str, items: list[str]) -> dict:
        if len(items) != 1:
            ask = "请把东西放到镜头中间。" if not items else f"你指{'还是'.join(items)}？"
            if lang == "en":
                ask = "Please put the item in the middle." if not items else \
                    "Do you mean the " + " or the ".join(EN_NAMES.get(i, i) for i in items) + "?"
            return {"action": "clarify", "item": "", "reply": ask, "reply_lang": lang, "tone": "neutral"}
        item = items[0]
        if lang == "zh" and ("借" in text or "只能" in text or "不能" in text):
            rule = "可以借走" if "借走" in text and "不" not in text else "只能在展位使用"
            self.rules[item] = rule
            en = EN_NAMES.get(item, item)
            reply = f"You can borrow the {en}!" if rule == "可以借走" else f"The {en} stays at the booth."
            return {"action": "set_rule", "item": item, "rule": rule, "reply": reply, "reply_lang": "en", "tone": "warm"}
        rule = self.rules.get(item)
        en = EN_NAMES.get(item, item)
        if not rule:
            reply = f"That's the {en}. I'm not sure yet, let me ask the owner."
        elif rule == "可以借走":
            reply = f"That's the {en}. You can borrow it."
        else:
            reply = f"That's the {en}. It's for use at the booth."
        return {"action": "answer", "item": item, "reply": reply, "reply_lang": "en", "tone": "clear"}


TONES = {
    "warm": "Speak warmly and naturally, friendly and upbeat, like a helpful booth host.",
    "clear": "Speak briefly and clearly, polite and confident.",
    "apologetic": "Speak gently and politely.",
    "neutral": "Speak naturally and clearly.",
}
