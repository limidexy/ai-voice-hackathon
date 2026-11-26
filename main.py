"""Open the webcam preview and detect objects when Enter is pressed."""

import sys

import cv2

from camera_preview import run_preview


def main() -> int:
    print("在预览窗口或终端按回车检测。窗口里按 S 比较同一帧。按 Esc、Ctrl+C 或红色按钮退出。", flush=True)
    try:
        run_preview()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, cv2.error) as error:
        print(f"摄像头预览失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
