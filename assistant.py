"""Ask a question about one webcam frame and hear the answer on macOS."""

import json
import os
import subprocess
import sys
from contextlib import nullcontext

import cv2
from openai import OpenAI, OpenAIError

from scene_description import describe_scene

SYSTEM_PROMPT = (
    '你是一个画面问答助手。只根据输入中的「画面描述」回答「用户问题」。'
    '不要猜测描述中未提供的信息，也不要根据问题本身补充事实。'
    '如果描述不足以回答，或你不确定，只回答“我没看清”。'
    '全程用中文回答，最多两句话。'
)
DEFAULT_MODEL = "gpt-4.1-mini"


def answer_question(client: OpenAI, description: str, question: str) -> str:
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        instructions=SYSTEM_PROMPT,
        input=json.dumps({"画面描述": description, "用户问题": question}, ensure_ascii=False),
        max_output_tokens=120,
        store=False,
    )
    answer = response.output_text.strip()
    if response.status != "completed" or not answer:
        raise RuntimeError("大模型未返回完整回答")
    return answer


def speak(text: str) -> bool:
    for voice in ("Tingting", "Meijia"):
        try:
            subprocess.run(
                ["/usr/bin/say", "-v", voice], input=text, text=True,
                check=True, stderr=subprocess.PIPE,
            )
            return True
        except subprocess.CalledProcessError:
            continue
        except OSError:
            break
    return False


def main() -> int:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("未设置 OPENAI_API_KEY，将直接朗读画面描述。", flush=True)
    client_context = OpenAI(api_key=api_key, timeout=12, max_retries=0) if api_key else nullcontext()

    try:
        with client_context as client:
            while True:
                question = input("请输入问题（q 退出）：").strip()
                if question.lower() == "q":
                    break
                if not question:
                    continue

                try:
                    description = describe_scene()
                except (cv2.error, OSError, RuntimeError) as error:
                    print(f"读取画面失败：{error}", file=sys.stderr, flush=True)
                    continue
                print(f"画面描述：{description}", flush=True)

                answer = description
                fallback = True
                if client is not None:
                    try:
                        answer = answer_question(client, description, question)
                        fallback = False
                    except (OpenAIError, RuntimeError) as error:
                        print(f"大模型调用失败（{type(error).__name__}），改为朗读画面描述。", flush=True)

                label = "回答（降级）" if fallback else "回答"
                print(f"{label}：{answer}", flush=True)
                if not speak(answer):
                    print("朗读失败，请检查 macOS 是否安装 Tingting 或 Meijia 语音。", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        pass

    print("已退出。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
