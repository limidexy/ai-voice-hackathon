"""Live camera preview and the most recent annotated snapshot."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from select import select

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from scene_description import (
    MIN_CONFIDENCE, STANDARD_IMAGE_SIZE, Detection, detect_objects, open_camera, read_frame, scene_sentence,
)

WINDOW_NAME = "Camera Preview"
ENTER_KEYS = (10, 13)
ESCAPE_KEY = 27
SENSITIVE_CONFIDENCE = 0.30
SENSITIVE_IMAGE_SIZE = 960
HEADER_HEIGHT = 34
FOOTER_HEIGHT = 32
PANEL_GAP = 8
BACKGROUND = (22, 27, 35)
TEXT_COLOR = (235, 240, 247)
BOX_COLOR = (106, 235, 179)
LOW_CONFIDENCE_COLOR = (250, 205, 126)


def _configure_macos_window() -> None:
    if sys.platform != "darwin" or cv2.currentUIFramework() != "COCOA":
        return

    from AppKit import NSApplication, NSWindowStyleMaskClosable

    application = NSApplication.sharedApplication()
    for window in application.windows():
        if window.title() == WINDOW_NAME:
            # Use Cocoa for the Unicode title and enable the native red close button.
            window.setTitle_("摄像头预览")
            window.setStyleMask_(window.styleMask() | NSWindowStyleMaskClosable)
            break


@lru_cache(maxsize=2)
def _chinese_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise RuntimeError("找不到中文字体，无法在预览窗口里绘制标签。")


def _to_bgr(image: Image.Image) -> NDArray:
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _message_panel(
    size: tuple[int, int], text: str, *, color: tuple[int, int, int] = TEXT_COLOR
) -> NDArray:
    image = Image.new("RGB", size, BACKGROUND)
    ImageDraw.Draw(image).text(
        (size[0] // 2, size[1] // 2), text, font=_chinese_font(18),
        fill=color, anchor="mm",
    )
    return _to_bgr(image)


def render_detections(
    frame: NDArray, detections: list[Detection], size: tuple[int, int]
) -> NDArray:
    """Draw the same names and size labels that will be printed in the terminal."""
    width, height = size
    source_height, source_width = frame.shape[:2]
    snapshot = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    image = Image.fromarray(cv2.cvtColor(snapshot, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = _chinese_font(16)

    if not detections:
        draw.rectangle((0, 0, 162, 30), fill=BACKGROUND)
        draw.text((8, 7), "未检测到物体", fill=TEXT_COLOR, font=font)

    labels = []
    for detection in detections:
        x1, y1, x2, y2 = detection.bounds
        left = min(width - 1, max(0, round(x1 * width / source_width)))
        top = min(height - 1, max(0, round(y1 * height / source_height)))
        right = min(width - 1, max(0, round(x2 * width / source_width)))
        bottom = min(height - 1, max(0, round(y2 * height / source_height)))
        low_confidence = detection.confidence < MIN_CONFIDENCE
        color = LOW_CONFIDENCE_COLOR if low_confidence else BOX_COLOR
        draw.rectangle((left, top, right, bottom), outline=color, width=2)

        label = f"{detection.label} {detection.confidence:.0%}"
        if low_confidence:
            label += " 待确认"
        label_width = min(width, int(draw.textlength(label, font=font)) + 12)
        label_height = 25
        label_x = max(0, min(left, width - label_width))
        label_y = min(max(top - label_height, 0), max(0, height - label_height))
        label_right = label_x + label_width - 1
        for shift in (0, -26, 26, -52, 52):
            y = label_y + shift
            if 0 <= y <= height - label_height and all(
                label_right < x1 or label_x > x2 or y + label_height - 1 < y1 or y > y2
                for (x1, y1, x2, y2), _, _ in labels
            ):
                label_y = y
                break
        labels.append(((label_x, label_y, label_right, label_y + label_height - 1), label, color))

    for bounds, label, color in labels:
        draw.rectangle(bounds, fill=color)
        draw.text((bounds[0] + 6, bounds[1] + 5), label, font=font, fill=BACKGROUND)
    return _to_bgr(image)


class TerminalInput:
    def __init__(self) -> None:
        self.has_text = False
        self.pending_enters = 0

    def poll(self) -> int:
        if self.pending_enters == 0:
            chunk = self._read_available()
            if chunk == b"":
                return ESCAPE_KEY
            if chunk:
                self._read_lines(chunk)
        if self.pending_enters:
            self.pending_enters -= 1
            return 10
        return -1

    def _read_lines(self, chunk: bytes) -> None:
        *complete_lines, partial_line = chunk.split(b"\n")
        for line in complete_lines:
            if not self.has_text and not line.strip():
                self.pending_enters += 1
            self.has_text = False
        self.has_text = self.has_text or bool(partial_line.strip())

    @staticmethod
    def _read_available() -> bytes | None:
        if os.name == "nt":
            if sys.stdin.isatty():
                import msvcrt

                if msvcrt.kbhit():
                    return msvcrt.getwch().replace("\r", "\n").encode("utf-8", "replace")
        elif select([sys.stdin], [], [], 0)[0]:
            return os.read(sys.stdin.fileno(), 4096)
        return None


def run_preview() -> None:
    terminal = TerminalInput()
    with open_camera() as (camera, source_name):
        frame = read_frame(camera)
        height, width = frame.shape[:2]
        scale = min(540 / width, 440 / height, 1)
        panel_size = max(1, round(width * scale)), max(1, round(height * scale))
        panel_width, panel_height = panel_size
        right_start = panel_width + PANEL_GAP
        footer_start = HEADER_HEIGHT + panel_height
        canvas = np.full((footer_start + FOOTER_HEIGHT, right_start + panel_width, 3), 17, np.uint8)
        canvas[:HEADER_HEIGHT, :panel_width] = _message_panel(
            (panel_width, HEADER_HEIGHT), f"实时预览 · {source_name}"
        )
        header_size = (panel_width, HEADER_HEIGHT)
        footer_size = (panel_width, FOOTER_HEIGHT)
        canvas[:HEADER_HEIGHT, right_start:] = _message_panel(header_size, "标准模式 · 保留高分结果")
        canvas[footer_start:, :panel_width] = _message_panel(footer_size, "回车拍一帧 · S 切换模式")
        canvas[footer_start:, right_start:] = _message_panel(footer_size, "拍摄后可比较同一帧")
        result_panel = _message_panel(panel_size, "按回车检测")
        sensitive = False
        snapshot = None
        results: dict[bool, list[Detection]] = {}

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        try:
            _configure_macos_window()
            print(f"预览已打开，正在使用：{source_name}。", flush=True)
            while True:
                canvas[HEADER_HEIGHT:footer_start, :panel_width] = cv2.resize(
                    frame, panel_size, interpolation=cv2.INTER_AREA
                )
                canvas[HEADER_HEIGHT:footer_start, right_start:] = result_panel
                cv2.imshow(WINDOW_NAME, canvas)
                window_key = cv2.waitKey(12)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                terminal_key = terminal.poll()
                if ESCAPE_KEY in (window_key, terminal_key):
                    break
                mode_changed = window_key in (ord("s"), ord("S"))
                if mode_changed:
                    sensitive = not sensitive
                    header = "灵敏模式 · 高分辨率和更多候选" if sensitive else "标准模式 · 保留高分结果"
                    canvas[:HEADER_HEIGHT, right_start:] = _message_panel(
                        header_size, header, color=LOW_CONFIDENCE_COLOR if sensitive else TEXT_COLOR
                    )
                capture_requested = window_key in ENTER_KEYS or terminal_key in ENTER_KEYS
                if capture_requested:
                    snapshot = frame.copy()
                    results.clear()
                if snapshot is not None and (capture_requested or mode_changed):
                    if sensitive not in results:
                        results[sensitive] = detect_objects(
                            snapshot,
                            confidence=SENSITIVE_CONFIDENCE if sensitive else MIN_CONFIDENCE,
                            image_size=SENSITIVE_IMAGE_SIZE if sensitive else STANDARD_IMAGE_SIZE,
                        )
                    detections = results[sensitive]
                    result_panel = render_detections(snapshot, detections, panel_size)
                    mode = "灵敏" if sensitive else "标准"
                    if len(results) == 2:
                        summary = f"同一帧 · 标准 {len(results[False])} 个 · 灵敏 {len(results[True])} 个"
                    else:
                        summary = f"{mode} {len(detections)} 个 · 按 S 比较同一帧"
                    canvas[footer_start:, right_start:] = _message_panel(footer_size, summary)
                    if mode_changed and not capture_requested:
                        print(f"{mode}模式（同一帧）。{summary}", flush=True)
                    print(scene_sentence(detections), flush=True)
                frame = read_frame(camera)
        finally:
            cv2.destroyAllWindows()
