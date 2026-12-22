"""Shared DeepFace model, tensor preparation and classification metrics.
共享的 DeepFace 表情分类模型加载、张量预处理与分类评估指标计算模块。
"""

from pathlib import Path
import sys

import numpy as np
import torch

from prepare_fer2013 import LABELS, image_pixels


# 固定的上游 DeepFace 仓库提交哈希，确保模型结构可复现
UPSTREAM_REVISION = "c2a6fd9a2b845a958ec5d0e61d592ec7fedc0a49"
# 若本地已归档 DeepFace 源码，则优先加入模块搜索路径
archived_source = Path(__file__).resolve().parent.parent / "algorithm" / "deepface"
if archived_source.is_dir():
    sys.path.insert(0, str(archived_source))

from deepface.models.demography.pytorch.Emotion import base_model, labels


# 校验上游 DeepFace 的标签顺序与 FER2013 约定完全一致
if tuple(labels) != LABELS:
    raise RuntimeError("The archived DeepFace label order does not match FER2013.")


def jpeg_array(jpeg):
    """将 48×48 灰度 JPEG 字节流解码为 (1, 48, 48) uint8 数组。"""
    return np.frombuffer(image_pixels(jpeg), dtype=np.uint8).reshape(1, 48, 48)


def input_tensor(pixels, device):
    """将像素张量转为 channels_last float32 并归一化到 [0, 1]。"""
    return pixels.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).div_(255)


def new_model(device):
    """实例化未加载预训练权重的 DeepFace EmotionModel 并迁移至目标设备。"""
    return base_model().to(device=device, memory_format=torch.channels_last)


def classification_metrics(confusion):
    """基于 7×7 混淆矩阵计算准确率、Macro-F1 及逐类支持数/召回率/F1。"""
    matrix = np.asarray(confusion, dtype=np.int64)
    actual = matrix.sum(axis=1)  # 各类真实样本数
    predicted = matrix.sum(axis=0)  # 各类预测样本数
    correct = matrix.diagonal()  # 对角线正确预测数
    # 计算逐类 F1 与召回率，分母为 0 时置 0 防止除零
    f1 = np.divide(
        2 * correct, actual + predicted,
        out=np.zeros(len(LABELS), dtype=float), where=(actual + predicted) != 0,
    )
    recall = np.divide(correct, actual, out=np.zeros(len(LABELS), dtype=float), where=actual != 0)
    return {
        "rows": int(matrix.sum()),
        "accuracy": float(correct.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
        "by_class": {
            label: {"support": int(actual[index]), "recall": float(recall[index]),
                    "f1": float(f1[index])}
            for index, label in enumerate(LABELS)
        },
    }
