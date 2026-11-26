# 摄像头物体识别

使用电脑摄像头和预训练的 YOLOv8n 检测物体，在预览画面上标出检测框，并用中文描述物体的位置和大小。项目面向 macOS，建议使用 Python 3.12。

## 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 启动

```bash
python main.py
```

也可以在 Finder 里双击 `start-camera.command`。首次打开时，按 macOS 提示允许摄像头权限。按回车拍摄并检测，按 `S` 对同一帧切换标准与灵敏模式，按 `Esc` 或关闭预览窗口退出。

第一次检测时会自动下载 `yolov8n.pt`。这一步需要联网，权重随后保存在本地缓存中。
