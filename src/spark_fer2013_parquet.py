"""Build and validate FER2013 Parquet in Spark Standalone and HDFS.
在 Spark Standalone 上读取 HDFS 中的 JSONL 图像记录，按 split 分区写成
Snappy Parquet，并在 Executor 侧重读全表逐图校验像素哈希与数据集指纹。
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from pyspark import SparkFiles
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from prepare_fer2013 import LABELS, SPLITS, count_matrix, pixel_hash, sample_entry, sample_fingerprint


# 输入 JSONL 的显式 Schema，避免推断开销并确保字段类型一致
INPUT_SCHEMA = (
    "image_id string, zip_path string, split string, label_name string, "
    "label_id int, pixel_sha256 string, jpeg_base64 string"
)


def validate_partition(rows):
    """在 Spark 分区内逐条校验 split、标签编号与解码后像素 SHA-256。"""
    for row in rows:
        if row.split not in SPLITS.values() or not 0 <= row.label_id < len(LABELS):
            raise ValueError(f"Invalid split or label ID: {row.image_id}")
        if LABELS[row.label_id] != row.label_name:
            raise ValueError(f"Label ID does not match the label name: {row.image_id}")
        jpeg = bytes(row.image_bytes)
        if pixel_hash(jpeg) != row.pixel_sha256:
            raise ValueError(f"Pixel hash does not match: {row.image_id}")
        yield sample_entry(row.image_id, row.split, row.label_id, row.pixel_sha256, jpeg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", default="dataset_summary.json")
    parser.add_argument("--partitions", type=int, default=2)
    args = parser.parse_args()
    if args.partitions < 1:
        parser.error("--partitions must be positive")
    spark = SparkSession.builder.appName("FER2013 dataset Parquet validation").getOrCreate()
    try:
        summary = json.loads(Path(SparkFiles.get(args.summary)).read_text(encoding="utf-8"))
        mode = "full" if "full" in summary else "sample"
        expected = summary[mode]
        master = spark.sparkContext.master
        if not master.startswith("spark://"):
            raise ValueError("Submit this job to Spark Standalone.")
        if not all(path.startswith("hdfs://") for path in (args.input, args.output)):
            raise ValueError("Use HDFS paths for the sample input and output.")

        # 将 Base64 解码为原始 JPEG 二进制列并按 split 分区写入 HDFS Parquet
        images = (
            spark.read.schema(INPUT_SCHEMA).json(args.input)
            .withColumn("image_bytes", F.unbase64("jpeg_base64"))
            .drop("jpeg_base64")
        )
        images.repartition(args.partitions).write.partitionBy("split").parquet(args.output)
        # 回读刚写入的 Parquet 并在 Executor 上核验行数、唯一性、类别分布与全局指纹
        reread = spark.read.parquet(args.output).repartition(args.partitions)
        entries = reread.rdd.mapPartitions(validate_partition).collect()
        counts = Counter((split, LABELS[label_id]) for _, split, label_id, _, _ in entries)
        fingerprint = sample_fingerprint(entries)
        if (
            len(entries) != expected["rows"]
            or len({row[0] for row in entries}) != len(entries)
            or len({row[3] for row in entries}) != len(entries)
            or count_matrix(counts) != expected["counts_by_split_and_label"]
            or fingerprint != expected["fingerprint"]
        ):
            raise ValueError("HDFS Parquet does not reconcile with the prepared FER2013 records.")

        report = {
            "status": "PASS",
            "application_id": spark.sparkContext.applicationId,
            "master": master,
            "hdfs_path": args.output,
            "rows": len(entries),
            "counts_by_split_and_label": count_matrix(counts),
            f"{mode}_fingerprint": fingerprint,
            "validation_partitions": reread.rdd.getNumPartitions(),
        }
        print("FER2013_VALIDATION " + json.dumps(report), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
