"""Train the archived DeepFace CNN on the verified FER2013 Parquet data.
基于校验通过的 FER2013 Parquet 训练集与验证集，本地训练 DeepFace EmotionModel
的等权损失 (equal) 与类别逆频加权损失 (weighted) 两组模型并按验证集 Macro-F1 选优。
"""

import argparse
import fcntl
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from emotion import LABELS, UPSTREAM_REVISION, classification_metrics, input_tensor, jpeg_array, new_model


def load_split(root, split, expected):
    """读取指定 split 的 Parquet 分区并校验样本数量、ID 唯一性与各类别分布。"""
    sources = [pq.ParquetFile(path) for path in sorted((root / f"split={split}").glob("*.parquet"))]
    row_count = sum(source.metadata.num_rows for source in sources)
    if row_count != sum(expected.values()):
        raise ValueError(f"The {split} partition has {row_count} rows, expected {sum(expected.values())}.")
    ids = []
    pixels = np.empty((row_count, 1, 48, 48), dtype=np.uint8)
    labels = np.empty(row_count, dtype=np.int64)
    for source in sources:
        for batch in source.iter_batches(columns=["image_id", "label_id", "image_bytes"]):
            for row in batch.to_pylist():
                index = len(ids)
                ids.append(row["image_id"])
                pixels[index] = jpeg_array(row["image_bytes"])
                labels[index] = row["label_id"]
    expected_by_label = [expected[label] for label in LABELS]
    if len(set(ids)) != row_count or np.bincount(labels, minlength=len(LABELS)).tolist() != expected_by_label:
        raise ValueError(f"The {split} images or class counts do not match the validation report.")
    order = np.argsort(ids)
    return torch.from_numpy(pixels[order]), torch.from_numpy(labels[order])


@torch.inference_mode()
def evaluate(model, split, batch_size, device):
    """在验证集上无梯度前向评估，累计混淆矩阵并返回准确率与 Macro-F1。"""
    model.eval()
    images, labels = split
    confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.int64)
    for batch, targets in zip(images.split(batch_size), labels.split(batch_size)):
        predicted = model(input_tensor(batch, device)).argmax(dim=1).cpu()
        confusion += (targets * len(LABELS) + predicted).bincount(
            minlength=len(LABELS) ** 2
        ).reshape(len(LABELS), len(LABELS))
    return classification_metrics(confusion.numpy())


def save_checkpoint(state, path):
    """通过临时文件原子替换保存模型权重或断点状态，防止写入中断损坏。"""
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def train_mode(mode, output, training, validation, configuration, device):
    """使用文件锁与断点续训机制执行单组模式（equal 或 weighted）训练。"""
    output.mkdir(exist_ok=True)
    lock = (output / ".train.lock").open("w")
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.manual_seed(configuration["seed"])
        model = new_model(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=configuration["learning_rate"])
        resume_path = output / ".resume.pt"
        history, best, best_state = [], None, None
        if resume_path.is_file():
            prior = torch.load(resume_path, map_location=device, weights_only=True)
            if prior["configuration"] != configuration:
                raise ValueError(f"Training settings changed for existing run: {output}")
            model.load_state_dict(prior["model"])
            optimizer.load_state_dict(prior["optimizer"])
            history, best, best_state = prior["history"], prior["best"], prior["best_state"]

        # 计算类别损失权重：equal 全 1，weighted 按训练集频数取逆频 w_c = N / (K * n_c)
        images, labels = training
        class_weights = torch.ones(len(LABELS), dtype=torch.float32, device=device)
        if mode == "weighted":
            frequencies = labels.bincount(minlength=len(LABELS)).to(device)
            class_weights = len(labels) / (len(LABELS) * frequencies)

        for epoch in range(len(history) + 1, configuration["epochs"] + 1):
            if best is not None and epoch - best["epoch"] > configuration["patience"]:
                break
            started = monotonic()
            torch.manual_seed(configuration["seed"] + epoch)
            order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(
                configuration["seed"] + epoch
            ))
            model.train()
            total_loss = total_weight = 0.0
            # 逐 batch 前向与反向传播；EmotionModel 输出为 Softmax 概率，需先 clamp 再取 log
            for indices in order.split(configuration["batch_size"]):
                targets = labels[indices].to(device)
                inputs = input_tensor(images[indices], device)
                optimizer.zero_grad(set_to_none=True)
                probabilities = model(inputs)
                loss_sum = F.nll_loss(probabilities.float().clamp_min(1e-12).log(), targets,
                                     weight=class_weights, reduction="sum")
                batch_weight = class_weights[targets].sum()
                loss = loss_sum / batch_weight
                loss.backward()
                optimizer.step()
                total_loss += loss_sum.detach().item()
                total_weight += batch_weight.item()
            valid = evaluate(model, validation, configuration["batch_size"], device)
            epoch_record = {
                "epoch": epoch, "train_loss": total_loss / total_weight,
                "validation_macro_f1": valid["macro_f1"], "validation_accuracy": valid["accuracy"],
                "seconds": round(monotonic() - started, 2),
            }
            if not np.isfinite(epoch_record["train_loss"]):
                raise ValueError(f"Training produced a non-finite loss in epoch {epoch}.")
            history.append(epoch_record)
            # 仅依据验证集 (Macro-F1, Accuracy) 更新最佳权重，避免使用测试集选模
            score = (valid["macro_f1"], valid["accuracy"])
            if best is None or score > (best["metrics"]["macro_f1"], best["metrics"]["accuracy"]):
                best = {"epoch": epoch, "metrics": valid}
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
            save_checkpoint(
                {"configuration": configuration, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "history": history, "best": best,
                 "best_state": best_state},
                resume_path,
            )
            print(json.dumps({"mode": mode, **epoch_record}), flush=True)

        save_checkpoint(best_state, output / "best.pth")
        result = {
            "mode": mode, "configuration": configuration, "label_order": list(LABELS),
            "upstream_revision": UPSTREAM_REVISION, "normalization": "grayscale uint8 / 255",
            "training_rows": len(training[1]), "validation_rows": len(validation[1]),
            "class_weights": class_weights.cpu().tolist(), "best": best, "history": history,
        }
        (output / "training.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result


def main():
    # 读取并校验 Spark 入库报告指纹，确保训练数据版本一致
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("both", "equal", "weighted"), default="both")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("Epochs, patience, batch size and thread count must be positive.")

    report = json.loads((args.data.parent / "spark_validation.json").read_text(encoding="utf-8"))
    if report["status"] != "PASS" or "full_fingerprint" not in report:
        raise ValueError("Provide the verified full FER2013 Parquet dataset.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    configuration = {
        "data_fingerprint": report["full_fingerprint"], "seed": args.seed,
        "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "learning_rate": 0.001, "threads": args.threads, "device": device.type,
        "pytorch": str(torch.__version__),
    }
    counts = report["counts_by_split_and_label"]
    training = load_split(args.data, "train", counts["train"])
    validation = load_split(args.data, "validation", counts["validation"])
    args.output.mkdir(exist_ok=True, parents=True)
    print(json.dumps({"configuration": configuration, "train": len(training[1]),
                      "validation": len(validation[1])}), flush=True)

    modes = ("equal", "weighted") if args.mode == "both" else (args.mode,)
    results = [train_mode(mode, args.output / mode, training, validation, configuration, device)
               for mode in modes]
    selected = max(results, key=lambda result: (result["best"]["metrics"]["macro_f1"],
                                                result["best"]["metrics"]["accuracy"]))
    (args.output / "selection.json").write_text(
        json.dumps({"selected_mode": selected["mode"], "criterion": "validation_macro_f1",
                    "models": {result["mode"]: result["best"] for result in results}}, indent=2)
        + "\n", encoding="utf-8",
    )
    print("FER2013 training complete:", selected["mode"], flush=True)


if __name__ == "__main__":
    main()
