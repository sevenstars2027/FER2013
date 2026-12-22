"""Run trained DeepFace CNN partitions on HDFS and evaluate the reserved test split.
在 Spark Standalone 上使用 RDD.mapPartitions 并行加载自训 DeepFace CNN 权重，
对 HDFS 上留出的测试集 (split=test) 执行批量推理并统计混淆矩阵与预测指纹。
"""

import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from time import monotonic

import numpy as np
from pyspark import SparkFiles
from pyspark.sql import SparkSession, functions as F
import torch

from emotion import LABELS, UPSTREAM_REVISION, classification_metrics, input_tensor, jpeg_array, new_model


# 写回 HDFS 的逐图预测结果 Schema
PREDICTION_SCHEMA = (
    "image_id string, zip_path string, true_label int, predicted_label int, scores array<double>"
)


def read_json(resource):
    """通过 SparkFiles 读取由 --files 分发至 Executor 的 JSON 报告。"""
    return json.loads(Path(SparkFiles.get(resource)).read_text(encoding="utf-8"))


def load_checkpoint(name):
    """每个分区单次加载权重文件，并固定 PyTorch 线程数为 1 以避免多核争抢。"""
    torch.set_num_threads(1)
    model = new_model("cpu")
    state = torch.load(SparkFiles.get(name), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def predict_partition(rows, weights, batch_size):
    """分区级批量推理生成器：按 batch_size 拼装张量执行无梯度前向计算。"""
    model = None
    while batch := list(islice(rows, batch_size)):
        if model is None:
            model = load_checkpoint(weights)
        pixels = np.stack([jpeg_array(bytes(row.image_bytes)) for row in batch])
        with torch.inference_mode():
            scores = model(input_tensor(torch.from_numpy(pixels), "cpu"))
            if not torch.isfinite(scores).all():
                raise ValueError("Model returned a non-finite score.")
            for row, prediction, probabilities in zip(
                batch, scores.argmax(dim=1).tolist(), scores.tolist()
            ):
                yield row.image_id, row.zip_path, row.label_id, prediction, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", default="best.pth")
    parser.add_argument("--training-report", default="training.json")
    parser.add_argument("--dataset-report", default="spark_validation.json")
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if min(args.partitions, args.batch_size) < 1:
        parser.error("Partitions and batch size must be positive.")
    if not all(path.startswith("hdfs://") for path in (args.input, args.output)):
        parser.error("Use HDFS input and output paths.")

    spark = SparkSession.builder.appName("FER2013 DeepFace batch inference").getOrCreate()
    try:
        master = spark.sparkContext.master
        if not master.startswith("spark://"):
            raise ValueError("Submit this job to Spark Standalone.")
        training = read_json(args.training_report)
        dataset = read_json(args.dataset_report)
        fingerprint = dataset["full_fingerprint"]
        if (
            dataset["status"] != "PASS"
            or training["configuration"]["data_fingerprint"] != fingerprint
            or tuple(training["label_order"]) != LABELS
            or training["upstream_revision"] != UPSTREAM_REVISION
        ):
            raise ValueError("The training and dataset reports do not agree.")

        # 仅裁剪读取 split=test 分区并重分区，通过 mapPartitions 执行分布式批量推理
        started = monotonic()
        inputs = (
            spark.read.parquet(args.input).where(F.col("split") == "test")
            .select("image_id", "zip_path", "label_id", "image_bytes")
            .repartition(args.partitions)
        )
        predictions = inputs.rdd.mapPartitions(
            lambda rows: predict_partition(rows, args.weights, args.batch_size)
        )
        spark.createDataFrame(predictions, PREDICTION_SCHEMA).write.parquet(args.output)
        duration = monotonic() - started

        # 回读预测 Parquet 汇总 7×7 混淆矩阵，并计算按 image_id 排序的预测结果 SHA-256 指纹
        result = spark.read.parquet(args.output)
        sizes = result.agg(F.count("*").alias("rows"), F.countDistinct("image_id").alias("ids")).first()
        confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
        for row in result.groupBy("true_label", "predicted_label").count().collect():
            confusion[row.true_label, row.predicted_label] = row["count"]
        metrics = classification_metrics(confusion)
        expected = dataset["counts_by_split_and_label"]["test"]
        if sizes.rows != sizes.ids or {label: values["support"]
                                       for label, values in metrics["by_class"].items()} != expected:
            raise ValueError("The prediction output does not match the held-out test split.")
        prediction_digest = sha256()
        ordered = result.select("image_id", "true_label", "predicted_label").orderBy("image_id")
        for row in ordered.toLocalIterator():
            prediction_digest.update(json.dumps(list(row), separators=(",", ":")).encode("utf-8"))
            prediction_digest.update(b"\n")
        report = {
            "status": "PASS", "application_id": spark.sparkContext.applicationId,
            "master": master, "mode": training["mode"], "best_epoch": training["best"]["epoch"],
            "dataset_fingerprint": fingerprint, "split": "test", "label_order": list(LABELS),
            "predictions_hdfs": args.output, "partitions": args.partitions, "batch_size": args.batch_size,
            "prediction_fingerprint": prediction_digest.hexdigest(),
            "read_predict_write_seconds": round(duration, 3),
            "images_per_second": round(metrics["rows"] / duration, 2), **metrics,
        }
        print("FER2013_INFERENCE " + json.dumps(report), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
