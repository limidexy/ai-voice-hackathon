"""Speech-to-text, answering and text-to-speech, each with a fallback.

Keys come only from the environment (or a git-ignored .env file).
Nothing here prints or logs key values.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import httpx

AUDIO_DIR = Path(tempfile.gettempdir()) / "voice-eyes-audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "你是视障用户的语音眼睛。用户看不见，你根据摄像头画面帮他理解周围。"
    "你会收到：YOLO 检测结果（物体、左侧/正前方/右侧、大中小，大表示离得近）和一张画面截图。"
    "规则：1. 用中文口语回答，最多两句，先说最重要的。"
    "2. 涉及位置时用方向引导，比如“在你左前方，伸手往左一点”。"
    "3. 有安全风险（有人靠近、障碍物很近、刀具）先提醒。"
    "4. 画面里看不清或没有的东西，直接说“我没看到”，不要编造。"
)


ENV_FILE = Path(__file__).parent / ".env"


def _env(name: str) -> str:
    """Read .env on every call so a new key works without restarting."""
    try:
        from dotenv import dotenv_values

        value = dotenv_values(ENV_FILE).get(name)
        if value:
            return value.strip()
    except Exception:
        pass
    return os.getenv(name, "").strip()


def openai_key() -> str:
    return _env("OPENAI_API_KEY")


def elevenlabs_key() -> str:
    return _env("ELEVENLABS_API_KEY")


def status() -> dict:
    return {"openai": bool(openai_key()), "elevenlabs": bool(elevenlabs_key())}


# ---------- speech to text ----------

def transcribe(audio_bytes: bytes, filename: str = "speech.webm", language: str | None = "zh") -> str:
    if not openai_key():
        raise RuntimeError("没有 OPENAI_API_KEY，无法识别语音，请改用文字输入。")
    from openai import OpenAI

    client = OpenAI(api_key=openai_key(), timeout=20, max_retries=1)
    last_error: Exception | None = None
    for model in (os.getenv("OPENAI_STT_MODEL", "gpt-4o-transcribe"), "gpt-transcribe", "gpt-4o-mini-transcribe", "whisper-1"):
        try:
            extra = {"language": language} if language else {}
            prompt = "以下是普通话提问，请用简体中文转写。" if language == "zh" else \
                "展位对话，可能是中文或英文。Booth chat in Mandarin (简体中文) or English: mouse, keyboard, borrow."
            result = client.audio.transcriptions.create(
                model=model, file=(filename, audio_bytes), prompt=prompt, **extra,
            )
            text = (result.text or "").strip()
            return text.translate(str.maketrans("邊這裡麼個嗎們點後麵兒東來說還開關門車機燈書筆電視腦椅",
                                                "边这里么个吗们点后面儿东来说还开关门车机灯书笔电视脑椅"))
        except Exception as error:  # try the next model
            last_error = error
    raise RuntimeError(f"语音识别失败：{type(last_error).__name__}")


# ---------- answering ----------

def answer(question: str, scene_sentence: str, detections: list[dict], jpeg: bytes | None) -> tuple[str, str]:
    """Return (answer, mode). mode is 'ai' or 'rule'."""
    if openai_key():
        try:
            return _ai_answer(question, scene_sentence, detections, jpeg), "ai"
        except Exception as error:
            print(f"大模型调用失败（{type(error).__name__}），改用规则回答。", flush=True)
    return rule_answer(question, scene_sentence, detections), "rule"


def _ai_answer(question: str, scene_sentence: str, detections: list[dict], jpeg: bytes | None) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=openai_key(), timeout=15, max_retries=0)
    text = json.dumps(
        {"用户问题": question, "画面描述": scene_sentence, "检测结果": detections},
        ensure_ascii=False,
    )
    content: list[dict] = [{"type": "input_text", "text": text}]
    if jpeg and os.getenv("SEND_IMAGE", "1") == "1":
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        content.append({"type": "input_image", "image_url": image_url, "detail": "low"})
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        instructions=SYSTEM_PROMPT,
        input=[{"role": "user", "content": content}],
        max_output_tokens=150,
        store=False,
    )
    reply = (response.output_text or "").strip()
    if not reply:
        raise RuntimeError("大模型未返回回答")
    return reply


def rule_answer(question: str, scene_sentence: str, detections: list[dict]) -> str:
    names = sorted({d["name"] for d in detections}, key=len, reverse=True)
    all_names = _known_names()
    asked = next((n for n in sorted(all_names, key=len, reverse=True) if n in question), None)
    if asked:
        hits = [d for d in detections if d["name"] == asked]
        if not hits:
            return f"我没看到{asked}。"
        d = max(hits, key=lambda item: item["area"])
        distance = {"大": "很近", "中": "不远", "小": "比较远"}[d["size"]]
        return f"{asked}在你{d['position']}，{distance}。"
    if not names:
        return "我现在没看到明显的物体。"
    return scene_sentence


def _known_names() -> set[str]:
    from scene_description import OBJECT_NAMES

    return set(OBJECT_NAMES.values())


# ---------- text to speech ----------

def speak_to_file(text: str, instructions: str | None = None) -> tuple[Path, str]:
    """Synthesize text, return (audio path, engine name)."""
    text = re.sub(r"\s+", " ", text).strip()[:400]
    for engine in (_elevenlabs_tts, _openai_tts, _mac_tts):
        try:
            path = engine(text, instructions) if engine is _openai_tts else engine(text)
            if path is not None:
                return path, engine.__name__.strip("_").replace("_tts", "")
        except Exception as error:
            print(f"{engine.__name__} 失败：{type(error).__name__}", flush=True)
    raise RuntimeError("所有语音合成方式都失败了")


_voice_cache: dict[str, str] = {}


def _elevenlabs_voice_id() -> str:
    configured = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    if configured:
        return configured
    if "id" not in _voice_cache:
        response = httpx.get(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": elevenlabs_key()}, timeout=10,
        )
        response.raise_for_status()
        voices = response.json().get("voices", [])
        if not voices:
            raise RuntimeError("ElevenLabs 账号里没有可用声音")
        _voice_cache["id"] = voices[0]["voice_id"]
    return _voice_cache["id"]


def _elevenlabs_tts(text: str) -> Path | None:
    if not elevenlabs_key():
        return None
    response = httpx.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{_elevenlabs_voice_id()}",
        params={"output_format": "mp3_44100_128"},
        headers={"xi-api-key": elevenlabs_key()},
        json={"text": text, "model_id": os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")},
        timeout=20,
    )
    response.raise_for_status()
    path = AUDIO_DIR / f"{uuid.uuid4().hex}.mp3"
    path.write_bytes(response.content)
    return path


def _openai_tts(text: str, instructions: str | None = None) -> Path | None:
    if not openai_key():
        return None
    from openai import OpenAI

    client = OpenAI(api_key=openai_key(), timeout=20, max_retries=0)
    path = AUDIO_DIR / f"{uuid.uuid4().hex}.mp3"
    with client.audio.speech.with_streaming_response.create(
        model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
        voice=os.getenv("OPENAI_TTS_VOICE", "coral"),
        input=text,
        instructions=instructions or "Speak naturally and clearly.",
        response_format="mp3",
    ) as response:
        response.stream_to_file(path)
    return path


def _mac_tts(text: str) -> Path | None:
    aiff = AUDIO_DIR / f"{uuid.uuid4().hex}.aiff"
    wav = aiff.with_suffix(".wav")
    is_chinese = bool(re.search(r"[\u4e00-\u9fff]", text))
    for voice in (("Tingting", "Meijia", None) if is_chinese else ("Samantha", None)):
        command = ["/usr/bin/say", "-o", str(aiff)] + (["-v", voice] if voice else []) + [text]
        if subprocess.run(command, capture_output=True).returncode == 0:
            break
    subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16", str(aiff), str(wav)],
        check=True, capture_output=True,
    )
    aiff.unlink(missing_ok=True)
    return wav
