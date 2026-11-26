# 摄像头物体识别

使用电脑摄像头和预训练的 YOLOv8n 检测物体，在预览画面上标出检测框，并用中文描述物体的位置和大小。也可以在终端对当前画面提问，由大模型回答，再用 macOS 语音朗读。项目面向 macOS，建议使用 Python 3.12。

## 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

第一次检测时会自动下载 `yolov8n.pt`。这一步需要联网，权重随后保存在本地缓存中。

## 启动视觉预览

```bash
python main.py
```

也可以在 Finder 里双击 `start-camera.command`。首次打开时，按 macOS 提示允许摄像头权限。按回车拍摄并检测，按 `S` 对同一帧切换标准与灵敏模式，按 `Esc` 或关闭预览窗口退出。

## 启动语音问答

视觉预览如果还开着，可以先关闭它，避免两个程序同时占用摄像头。

1. 在 [OpenAI API keys](https://platform.openai.com/api-keys) 创建 API key。在项目目录的 macOS 终端运行下面这一行，再粘贴 key 并按回车。输入不会显示，也不会作为命令写入终端历史。

   ```bash
   printf '请输入 OpenAI API key（输入不显示）：'; read -rs OPENAI_API_KEY; printf '\n'
   ```

2. 在**同一个终端**运行：

   ```bash
   export OPENAI_API_KEY
   .venv/bin/python assistant.py
   ```

在出现提示后输入问题，例如「杯子在哪边？」。程序会拍一帧、打印画面描述和回答，并用 macOS 的 Tingting 或 Meijia 朗读。OpenAI 只收到画面描述和问题文本。输入 `q` 退出；如果没有设置 key 或 API 请求失败，程序会直接朗读画面描述。

不要把真实 key 写进代码、README 或提交到 Git。只在当前终端会话使用时，退出程序后可运行 `unset OPENAI_API_KEY` 清除它。
