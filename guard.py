"""Guard mode: nobody calls the AI. When someone picks up an item that has a rule,
the AI notices it in the picking box and tells them the rule in their language."""

from __future__ import annotations

import os
import threading
import time

import ai_services
from booth import EN_NAMES, TONES

DWELL = 0.8        # item must stay in the box this long (seconds)
REARM = 1.2        # item must leave the box this long before it can trigger again
GAP = 4.0          # minimum gap between any two spoken reminders

PHRASE_PROMPT = """You are a friendly multilingual booth attendant. A visitor just picked up an item.
Say ONE short spoken sentence (max 14 words) in {lang} telling them the owner's rule for it.
Name the item. If it may be taken or borrowed, sound warm and welcoming. If not, sound polite but clear.
Sound like a natural native speaker, not a robot. Examples of the style:
- "Oh, the mouse? You're welcome to borrow it!"
- "Sorry, the keyboard has to stay at the booth — feel free to try it here though."
- "这个鼠标可以借走哦！" / "不好意思，这个键盘只能在展位用。"
Item: {zh} ({en}). Owner's rule (Chinese): {rule}. Output only the sentence."""


class Guard:
    def __init__(self, booth, vision, events) -> None:
        self.booth, self.vision, self.events = booth, vision, events
        self.enabled = os.getenv("GUARD", "1") == "1"
        self.since: dict[str, float] = {}
        self.absent: dict[str, float] = {}
        self.armed: dict[str, bool] = {}
        self.last_any = 0.0
        self.mute_until = 0.0
        self.cache: dict[tuple, tuple[str, str]] = {}  # (item, rule, lang) -> (text, audio_url)
        self.pending: set[tuple] = set()
        self.lock = threading.Lock()

    # Called by the server whenever people are talking to the AI directly.
    def hush(self, seconds: float = 8.0, items: list[str] | None = None) -> None:
        self.mute_until = max(self.mute_until, time.monotonic() + seconds)
        for name in items or []:
            self.armed[self.booth.display(name)] = False  # the owner is holding it while teaching

    def update(self, dets: list[dict]) -> None:
        now = time.monotonic()
        in_box = {self.booth.display(d["name"]) for d in dets if d["in_center"] and d["name"] not in ("人", "手")}
        for name in list(self.since):
            if name not in in_box:
                self.since.pop(name)
                self.absent.setdefault(name, now)
        for name, gone in list(self.absent.items()):
            if name in in_box:
                self.absent.pop(name)
            elif now - gone >= REARM:
                self.armed[name] = True
                self.absent.pop(name)
        rules = dict(self.booth.rules)
        lang = self.booth.output_lang
        for item, rule in rules.items():  # prepare the sentence + audio before anyone picks it up
            key = (item, rule, lang)
            with self.lock:
                if key not in self.cache and key not in self.pending:
                    self.pending.add(key)
                    threading.Thread(target=self._prepare, args=(key,), daemon=True).start()
        if not self.enabled:
            return
        for name in in_box:
            self.since.setdefault(name, now)
            rule = rules.get(name)
            if not rule or not self.armed.get(name, True):
                continue
            if now - self.since[name] < DWELL or now < self.mute_until or now - self.last_any < GAP:
                continue
            self.armed[name] = False
            self.last_any = now
            threading.Thread(target=self._speak, args=(name, rule, lang), daemon=True).start()
            break

    def _phrase(self, item: str, rule: str, lang: str) -> str:
        en = EN_NAMES.get(item, item)
        if ai_services.openai_key():
            try:
                from openai import OpenAI

                client = OpenAI(api_key=ai_services.openai_key(), timeout=12, max_retries=0)
                model = os.getenv("GUARD_MODEL", "gpt-5.4-mini")
                extra = {"reasoning": {"effort": "none"}} if model.startswith("gpt-5") else {}
                response = client.responses.create(
                    model=model, max_output_tokens=200, store=False,
                    input=PHRASE_PROMPT.format(lang="Simplified Chinese" if lang == "zh" else "English",
                                               zh=item, en=en, rule=rule), **extra,
                )
                text = (response.output_text or "").strip().strip('"')
                if text:
                    return text
            except Exception as error:
                print(f"主动提醒措辞失败：{type(error).__name__}", flush=True)
        allowed = "可以" in rule and "不" not in rule
        if lang == "zh":
            return f"这是{item}，{rule}。"
        return f"That's the {en} — you're welcome to borrow it!" if allowed else f"Sorry, the {en} stays at the booth."

    def _prepare(self, key: tuple) -> tuple[str, str]:
        item, rule, lang = key
        try:
            text = self._phrase(item, rule, lang)
            allowed = "可以" in rule and "不" not in rule
            path, _ = ai_services.speak_to_file(text, TONES["warm" if allowed else "clear"])
            result = (text, self.events.add_audio(path))
            with self.lock:
                self.cache[key] = result
            return result
        finally:
            with self.lock:
                self.pending.discard(key)

    def _speak(self, item: str, rule: str, lang: str) -> None:
        key = (item, rule, lang)
        with self.lock:
            ready = self.cache.get(key)
        text, audio_url = ready or self._prepare(key)
        self.vision.highlight = (item, time.monotonic() + 5)
        self.events.publish({"type": "guard", "item": item, "text": text, "audio_url": audio_url,
                             "reply_lang": lang})
        print(f"[主动提醒] {item}: {text}", flush=True)
