"""Capture one webcam frame and describe its YOLOv8 detections in Chinese."""

from __future__ import annotations

import sys
from concurrent.futures import Future, TimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep

import cv2
from numpy.typing import NDArray
from ultralytics import YOLO


# English class names come from the pretrained model's COCO label set.
OBJECT_NAMES = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停车标志", "parking meter": "停车计时器", "bench": "长椅",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马",
    "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
    "handbag": "手提包", "tie": "领带", "suitcase": "行李箱",
    "frisbee": "飞盘", "skis": "滑雪板", "snowboard": "单板滑雪板",
    "sports ball": "球", "kite": "风筝", "baseball bat": "棒球棒",
    "baseball glove": "棒球手套", "skateboard": "滑板", "surfboard": "冲浪板",
    "tennis racket": "网球拍", "bottle": "瓶子", "wine glass": "高脚杯",
    "cup": "杯子", "fork": "叉子", "knife": "刀", "spoon": "勺子", "bowl": "碗",
    "banana": "香蕉", "apple": "苹果", "sandwich": "三明治", "orange": "橙子",
    "broccoli": "西兰花", "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "披萨",
    "donut": "甜甜圈", "cake": "蛋糕", "chair": "椅子", "couch": "沙发",
    "potted plant": "盆栽", "bed": "床", "dining table": "餐桌",
    "toilet": "马桶", "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机", "microwave": "微波炉",
    "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽", "refrigerator": "冰箱",
    "book": "书", "clock": "时钟", "vase": "花瓶", "scissors": "剪刀",
    "teddy bear": "泰迪熊玩偶", "hair drier": "吹风机", "toothbrush": "牙刷",
}

MEASURE_WORD_GROUPS = {
    "辆": ("bicycle", "car", "motorcycle", "bus", "truck"),
    "列": ("train",),
    "艘": ("boat",),
    "架": ("airplane",),
    "张": ("bench", "bed", "dining table"),
    "只": ("bird", "cat", "dog", "sheep", "bear", "baseball glove"),
    "匹": ("horse", "zebra"),
    "头": ("cow", "elephant", "giraffe"),
    "把": ("umbrella", "tennis racket", "knife", "chair", "scissors"),
    "条": ("tie",),
    "双": ("skis",),
    "块": ("snowboard", "skateboard", "surfboard"),
    "根": ("banana", "carrot", "baseball bat"),
    "盆": ("potted plant",),
    "台": ("tv", "laptop", "microwave", "oven", "toaster", "refrigerator"),
    "部": ("cell phone",),
    "本": ("book",),
    "支": ("toothbrush",),
}
MEASURE_WORDS = {
    name: measure for measure, names in MEASURE_WORD_GROUPS.items() for name in names
}

# Open-vocabulary booth items (YOLO-World). English prompt -> Chinese name.
WORLD_VOCAB = {
    "computer mouse": "鼠标", "mouse": "鼠标", "wireless mouse": "鼠标", "keyboard": "键盘",
    "eyeglasses": "眼镜", "glasses": "眼镜", "soda can": "易拉罐", "water bottle": "水瓶", "tumbler": "水杯", "thermos": "水杯", "drinking cup": "水杯",
    "cup": "杯子", "mobile phone": "手机", "laptop": "笔记本电脑", "book": "书", "notebook": "笔记本",
    "pen": "笔", "headphones": "耳机", "charger": "充电器", "sticker": "贴纸", "badge": "徽章",
    "tote bag": "帆布袋", "hand": "手", "snack bag": "零食", "scissors": "剪刀", "person": "人",
}
WORLD_MEASURES = {"pen": "支", "headphones": "副", "sunglasses": "副", "book": "本", "notebook": "本",
                  "mobile phone": "部", "laptop": "台", "sticker": "张"}
DETECTOR = __import__("os").getenv("DETECTOR", "world")
OBJECT_NAMES.update(WORLD_VOCAB)
MEASURE_WORDS.update(WORLD_MEASURES)

POSITIONS = ("左侧", "正前方", "右侧")
MIN_CONFIDENCE = 0.20 if DETECTOR == "world" else 0.50
STANDARD_IMAGE_SIZE = 640


@dataclass(frozen=True)
class Detection:
    bounds: tuple[float, float, float, float]
    name: str
    measure: str
    size: str
    position: int
    confidence: float

    @property
    def label(self) -> str:
        return f"{self.name}（{self.size}）"

    @property
    def description(self) -> str:
        return f"{POSITIONS[self.position]}有一{self.measure}{self.label}"


def _ensure_camera_permission() -> None:
    if sys.platform != "darwin":
        return

    from AVFoundation import (
        AVAuthorizationStatusAuthorized,
        AVAuthorizationStatusNotDetermined,
        AVCaptureDevice,
        AVMediaTypeVideo,
    )

    status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
    if status == AVAuthorizationStatusAuthorized:
        return
    if status == AVAuthorizationStatusNotDetermined:
        print("请在 macOS 的摄像头权限弹窗中点「允许」，程序会自动继续。", file=sys.stderr)
        permission: Future[bool] = Future()
        AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVMediaTypeVideo, permission.set_result
        )
        try:
            if permission.result(timeout=60):
                return
        except TimeoutError:
            raise RuntimeError("等待摄像头授权超时。点「允许」后，再按一次回车。") from None

    raise RuntimeError(
        "摄像头未获授权。请打开「系统设置 → 隐私与安全性 → 摄像头」，"
        "允许当前应用（例如「终端」）使用摄像头。"
    )


@lru_cache(maxsize=1)
def _load_model() -> YOLO:
    cache = Path.home() / ".cache" / "yolo-scene-description"
    cache.mkdir(parents=True, exist_ok=True)
    if DETECTOR == "world":
        import hashlib

        tag = hashlib.md5("|".join(WORLD_VOCAB).encode()).hexdigest()[:8]
        baked = cache / f"booth-world-{tag}.pt"
        try:
            if baked.exists():
                print(f"开放词汇模型：{len(WORLD_VOCAB)} 类", file=sys.stderr)
                return YOLO(str(baked))
            from ultralytics import YOLOWorld

            model = YOLOWorld(str(cache / "yolov8s-worldv2.pt"))
            model.set_classes(list(WORLD_VOCAB))
            model.save(str(baked))
            print(f"开放词汇模型已生成：{len(WORLD_VOCAB)} 类", file=sys.stderr)
            return YOLO(str(baked))
        except Exception as error:
            print(f"开放词汇模型加载失败，改用 COCO：{error}", file=sys.stderr)
    return YOLO(str(cache / "yolov8n.pt"))


def _classify_box(name: str, box: list[float], width: int, height: int, confidence: float) -> Detection:
    x1, y1, x2, y2 = box
    center_fraction = ((x1 + x2) / 2) / width
    position = 0 if center_fraction < 1 / 3 else 1 if center_fraction < 2 / 3 else 2

    # Apparent size is the box area divided by the frame area.
    area_fraction = (x2 - x1) * (y2 - y1) / (width * height)
    if area_fraction < 0.05:
        size = "小"
    elif area_fraction < 0.20:
        size = "中"
    else:
        size = "大"

    return Detection(
        (x1, y1, x2, y2), OBJECT_NAMES.get(name, name), MEASURE_WORDS.get(name, "个"),
        size, position, confidence,
    )


@contextmanager
def open_camera():
    _ensure_camera_permission()
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    index, source_name = _camera_source()
    camera = cv2.VideoCapture(index, backend)
    try:
        if not camera.isOpened():
            raise RuntimeError("无法打开摄像头，请检查系统摄像头权限及设备连接。")
        # The first valid frame can arrive before the camera auto-exposure settles.
        read_frame(camera)
        yield camera, source_name
    finally:
        camera.release()


def _camera_source() -> tuple[int, str]:
    if sys.platform == "darwin":
        from AVFoundation import (
            AVCaptureDevice,
            AVCaptureDeviceTypeBuiltInWideAngleCamera,
            AVMediaTypeMuxed,
            AVMediaTypeVideo,
        )

        devices = [
            *AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo),
            *AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed),
        ]
        # OpenCV's AVFoundation backend sorts these devices by unique ID.
        devices.sort(key=lambda device: device.uniqueID())
        for index, device in enumerate(devices):
            if device.deviceType() == AVCaptureDeviceTypeBuiltInWideAngleCamera:
                return index, str(device.localizedName())
        if devices:
            return 0, str(devices[0].localizedName())
    return 0, "默认摄像头"


def read_frame(camera: cv2.VideoCapture) -> NDArray:
    deadline = monotonic() + 3.0
    while True:
        ok, frame = camera.read()
        if ok and frame is not None and frame.size > 0:
            return frame
        if monotonic() >= deadline:
            raise RuntimeError("摄像头已打开，但未读到画面，请重新启动程序。")
        sleep(0.05)


def detect_objects(
    frame: NDArray, *, confidence: float = MIN_CONFIDENCE, image_size: int = STANDARD_IMAGE_SIZE
) -> list[Detection]:
    height, width = frame.shape[:2]
    result = _load_model().predict(
        source=frame, conf=confidence, imgsz=image_size, save=False, verbose=False,
        agnostic_nms=True,  # one box = one label, even when synonyms overlap
    )[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    detections = [
        _classify_box(result.names[int(class_id)], box, width, height, score)
        for class_id, box, score in zip(
            boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True
        )
    ]
    return sorted(detections, key=lambda detection: detection.position)


def scene_sentence(detections: list[Detection]) -> str:
    if not detections:
        return "画面中没有检测到物体。"
    return "，".join(detection.description for detection in detections) + "。"


def describe_scene() -> str:
    """Read one frame from the selected camera and return one Chinese sentence."""
    with open_camera() as (camera, _):
        frame = read_frame(camera)
    return scene_sentence(detect_objects(frame))
