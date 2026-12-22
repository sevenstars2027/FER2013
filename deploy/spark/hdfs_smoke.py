"""Read two HDFS text files and persist verified Spark results as Parquet.
Spark Standalone 连通性与 HDFS 读写冒烟测试脚本（词频统计并写入 Parquet 校验）。
"""

import argparse
from operator import add

from pyspark.sql import SparkSession


def words_in_partition(rows):
    """在分区内按空白字符切分文本行并输出 (词, 1) 键值对。"""
    for row in rows:
        for word in row.value.split():
            yield word, 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("FER2013 HDFS smoke").getOrCreate()
    try:
        if not spark.sparkContext.master.startswith("spark://"):
            raise RuntimeError("The smoke test requires a Spark Standalone master.")
        # 读取输入文本并重分区为 2，执行 WordCount 后写出 Parquet 并回读核验结果
        lines = spark.read.text(args.input).repartition(2)
        words = lines.rdd.mapPartitions(words_in_partition)
        counts = words.reduceByKey(add, numPartitions=2)
        spark.createDataFrame(counts, "word string, count long").write.parquet(args.output)

        written = spark.read.parquet(args.output).orderBy("word").collect()
        result = [(row.word, row["count"]) for row in written]
        if result != [("happy", 2), ("sad", 1)]:
            raise RuntimeError(f"Unexpected HDFS Parquet contents: {result!r}")
        print(f"Spark application ID: {spark.sparkContext.applicationId}", flush=True)
        print(f"Spark input partitions: {lines.rdd.getNumPartitions()}", flush=True)
        for word, count in result:
            print(f"{word}\t{count}", flush=True)
        print(f"Spark HDFS Parquet verified: {args.output}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
