"""Serve the FER2013 demo and its trained CNN on a local loopback port.
启动本地 HTTP 服务，托管离线可视化页面并提供单图实时表情识别接口 POST /predict。
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image
import torch

from emotion import LABELS, input_tensor, new_model


# 项目根目录及上传图片的大小/像素上限（防止恶意大图耗尽内存）
PROJECT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 12_000_000


class DemoHandler(SimpleHTTPRequestHandler):
    """静态资源托管处理器，并扩展 /predict 接口用于实时推理。"""
    def __init__(self, *args, models, selected, **kwargs):
        self.models = models
        self.selected = selected
        super().__init__(*args, **kwargs)

    def reply(self, status, body):
        """以 UTF-8 JSON 格式返回 HTTP 响应。"""
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        """处理前端上传的单张 JPEG/PNG 人脸裁剪图，返回七类表情概率。"""
        target = urlsplit(self.path)
        if target.path != "/predict":
            self.reply(404, {"error": "找不到预测接口。"})
            return
        # 通过查询参数 model 选择等权或加权模型，默认使用验证集选优模型
        mode = parse_qs(target.query).get("model", [self.selected])[0]
        if mode not in self.models:
            self.reply(400, {"error": "请选择可用的模型。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD_BYTES:
            self.reply(413, {"error": "请上传 2 MB 以内的 JPEG 或 PNG 人脸裁剪图。"})
            return
        try:
            # 统一转换为单通道灰度图并双线性缩放到 48×48，与训练集预处理保持一致
            with Image.open(BytesIO(self.rfile.read(size)), formats=("JPEG", "PNG")) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image is too large")
                gray = image.convert("L").resize((48, 48), Image.Resampling.BILINEAR)
                pixels = np.asarray(gray, dtype=np.uint8).reshape(1, 1, 48, 48).copy()
        except (OSError, ValueError, Image.DecompressionBombError):
            self.reply(400, {"error": "无法读取图片，请换一张清晰的 JPEG 或 PNG。"})
            return
        # 无梯度前向推理并找出最高概率类别
        with torch.inference_mode():
            scores = self.models[mode](input_tensor(torch.from_numpy(pixels), "cpu"))[0].tolist()
        predicted = max(range(len(scores)), key=scores.__getitem__)
        self.reply(200, {"model": mode, "label": LABELS[predicted], "predicted": predicted,
                         "scores": scores})


def main():
    # 限制 CPU 推理线程数，仅监听本地回环地址 127.0.0.1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, default=PROJECT / "trained")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    selection = json.loads((args.trained / "selection.json").read_text(encoding="utf-8"))
    models = {}
    for mode in selection["models"]:
        model = new_model("cpu")
        model.load_state_dict(torch.load(args.trained / mode / "best.pth",
                                         map_location="cpu", weights_only=True))
        models[mode] = model.eval()

    handler = partial(DemoHandler, directory=PROJECT / "demo/dist", models=models,
                      selected=selection["selected_mode"])
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"FER2013 demo: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
