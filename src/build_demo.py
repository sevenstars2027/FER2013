"""Build deterministic test examples for the offline demo from Spark predictions.
从 Spark 导出的测试集预测 Parquet 中按混淆矩阵单元格抽取代表性样本，
生成供前端离线展示页 (demo/dist/index.html) 使用的 data.js。
"""

import argparse
from base64 import b64encode
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq


def main():
    # 解析原始压缩包、评测结果目录和输出 data.js 路径
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = json.loads((args.results / "test_metrics.json").read_text(encoding="utf-8"))
    benchmark = json.loads((args.results / "benchmark.json").read_text(encoding="utf-8"))
    samples, images = {}, {}

    with ZipFile(args.archive) as archive:
        # 逐模型读取 Spark 导出的预测 Parquet，并核对样本数量与唯一性
        for mode, report in results["test_models"].items():
            files = sorted((args.results / "predictions" / mode).glob("*.parquet"))
            rows = pq.read_table([str(path) for path in files]).to_pylist()
            if len(rows) != report["rows"] or len({row["image_id"] for row in rows}) != len(rows):
                raise ValueError(f"Prediction count does not match the recorded test result: {mode}")
            # 按 (真实标签, 预测标签) 分组，每个单元格按 image_id 排序取前 3 张代表样本
            by_cell = defaultdict(list)
            for row in rows:
                by_cell[row["true_label"], row["predicted_label"]].append(row)
            selected = []
            for key in sorted(by_cell):
                first = sorted(by_cell[key], key=lambda row: row["image_id"])[:3]
                selected.extend(first)
            samples[mode] = []
            for row in selected:
                image_id = row["image_id"]
                if image_id not in images:
                    jpeg = archive.read(row["zip_path"])
                    images[image_id] = "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")
                samples[mode].append({
                    "id": image_id, "true": row["true_label"], "predicted": row["predicted_label"],
                    "scores": row["scores"],
                })

    # 汇总离线演示所需指标与 Base64 图片，并原子写入目标文件
    data = {
        "selected": results["selection"]["selected_mode"], "models": results["test_models"],
        "samples": samples, "images": images,
        "benchmark": {key: value for key, value in benchmark.items() if key != "runs"},
    }
    staged = args.output.with_suffix(".tmp")
    staged.write_text("window.FER2013_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                      encoding="utf-8")
    staged.replace(args.output)
    print(f"Demo exported from verified Spark predictions. {len(images)} distinct sample images.")


if __name__ == "__main__":
    main()
