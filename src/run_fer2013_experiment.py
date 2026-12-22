"""Evaluate both trained checkpoints and benchmark 1 versus 2 local Spark workers.
在 Spark Standalone 上依次评测等权与加权两组自训模型，随后拉起独立端口集群
对比 1 Worker 与 2 Workers（各 1 核）的推理耗时、吞吐率与 Executor 任务均衡性。
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


# 关键路径及推理日志中的 JSON 结果行前缀标记
PROJECT = Path(__file__).resolve().parent.parent
SPARKCTL = PROJECT / "deploy/spark/sparkctl"
HDFSCTL = PROJECT / "deploy/hdfs/hdfsctl"
INFERENCE = PROJECT / "deploy/spark/infer_fer2013"
RESULT_MARKER = "FER2013_INFERENCE "


def save_json(path, data):
    """格式化保存 JSON 报告文件。"""
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def export_predictions(reports, output):
    """将 HDFS 上各模型的测试集预测 Parquet 目录拉回本地结果目录。"""
    predictions = output / "predictions"
    predictions.mkdir()
    for mode, report in reports.items():
        subprocess.run([str(HDFSCTL), "dfs", "-get", report["predictions_hdfs"],
                        str(predictions / mode)], check=True)


def submit(model, dataset, input_uri, output_uri, log, runtime, env):
    """调用 infer_fer2013 提交推理作业，并解析 Spark 事件日志统计各 Executor 成功任务数。"""
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(
            [str(INFERENCE), str(model), str(dataset), input_uri, output_uri],
            env=env, stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    if process.returncode:
        raise RuntimeError(f"Spark inference failed. Review {log}.")
    report, = [json.loads(line.removeprefix(RESULT_MARKER))
               for line in log.read_text(encoding="utf-8").splitlines()
               if line.startswith(RESULT_MARKER)]
    events = runtime / "events" / report["application_id"]
    tasks = Counter()
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["Event"] == "SparkListenerTaskEnd" and event["Task End Reason"]["Reason"] == "Success":
                executor = event["Task Info"]["Executor ID"]
                if executor != "driver":
                    tasks[executor] += 1
    if report["status"] != "PASS" or not tasks:
        raise ValueError(f"No successful executor tasks recorded for {report['application_id']}")
    report["successful_tasks_by_executor"] = dict(tasks)
    print(report["mode"], report["application_id"], report["rows"],
          report["read_predict_write_seconds"], dict(tasks), flush=True)
    return report


def benchmark(model, dataset, hdfs_input, hdfs_root, output, repeats, env, expected_fingerprint):
    """在隔离的临时运行目录中启动独立 Spark 集群，完成 1/2 Worker 重复基准测试。"""
    spark_home = subprocess.check_output([str(SPARKCTL), "home"], text=True).strip()
    runs = []
    with TemporaryDirectory(prefix="fer2013-benchmark-", dir=output.parent) as directory:
        runtime = Path(directory)
        isolated = {
            **env, "FER_SPARK_RUNTIME": str(runtime), "FER_SPARK_HOME": spark_home,
            "FER_SPARK_MASTER_PORT": os.environ.get("FER_BENCHMARK_RPC_PORT", "17077"),
            "FER_SPARK_MASTER_UI_PORT": os.environ.get("FER_BENCHMARK_MASTER_UI", "17280"),
            "FER_SPARK_WORKER_UI_PORT": os.environ.get("FER_BENCHMARK_WORKER_UI", "17281"),
            "FER_SPARK_WORKER_CORES": "1", "FER_SPARK_WORKER_MEMORY": "1g",
        }
        for workers in (1, 2):
            setting = {**isolated, "FER_SPARK_WORKERS": str(workers), "FER_INFERENCE_CORES": str(workers)}
            try:
                subprocess.run([str(SPARKCTL), "start"], env=setting, check=True)
                for repeat in range(1, repeats + 1):
                    name = f"workers-{workers}-run-{repeat}"
                    report = submit(model, dataset, hdfs_input, f"{hdfs_root}/{name}",
                                    output / f"{name}.log", runtime, setting)
                    if len(report["successful_tasks_by_executor"]) != workers:
                        raise ValueError(f"Expected {workers} executors to complete tasks for {name}.")
                    if report["prediction_fingerprint"] != expected_fingerprint:
                        raise ValueError("Benchmark predictions differ from the selected model's test run.")
                    report.update(workers=workers, repeat=repeat)
                    runs.append(report)
                    save_json(output / "benchmark-runs.json", runs)
            finally:
                subprocess.run([str(SPARKCTL), "stop"], env=setting, check=True)
    # 以三次运行的中位数计算 1 Worker -> 2 Workers 加速比
    medians = {
        str(workers): {
            "seconds": median(run["read_predict_write_seconds"] for run in runs if run["workers"] == workers),
            "images_per_second": median(run["images_per_second"] for run in runs if run["workers"] == workers),
        }
        for workers in (1, 2)
    }
    return {
        "topology": "standalone workers on a single physical host",
        "cores_per_worker": 1, "executor_memory_mib": 768,
        "repeats": repeats, "worker_medians": medians, "prediction_fingerprint": expected_fingerprint,
        "speedup": medians["1"]["seconds"] / medians["2"]["seconds"], "runs": runs,
    }


def main():
    # 先在默认集群评估两组模型，再对验证集选优模型执行单/双 Worker 扩展性对照
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--hdfs-input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    trained, dataset, output = args.trained.resolve(), args.dataset.resolve(), args.output.resolve()
    selection = json.loads((trained / "selection.json").read_text(encoding="utf-8"))
    data = json.loads(dataset.read_text(encoding="utf-8"))
    hdfs_input = args.hdfs_input or data["hdfs_path"]
    uri = urlsplit(hdfs_input)
    if uri.scheme != "hdfs":
        parser.error("The input must be an HDFS URI")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    hdfs_root = f"hdfs://{uri.netloc}/fer2013/results/{run_id}"
    output.mkdir(parents=True, exist_ok=False)

    env = {**os.environ, "FER_MODEL_PYTHON": sys.executable}
    runtime = Path(os.environ.get("FER_SPARK_RUNTIME", PROJECT / "deploy/spark/.runtime")).resolve()
    reports = {}
    for mode in selection["models"]:
        reports[mode] = submit(trained / mode, dataset, hdfs_input, f"{hdfs_root}/{mode}",
                               output / f"{mode}.log", runtime, env)
    save_json(output / "test_metrics.json", {"selection": selection, "test_models": reports})

    chosen = selection["selected_mode"]
    measurements = benchmark(trained / chosen, dataset, hdfs_input, f"{hdfs_root}/benchmark",
                             output, args.repeats, env, reports[chosen]["prediction_fingerprint"])
    save_json(output / "benchmark.json", measurements)
    export_predictions(reports, output)
    print("FER2013 Spark evaluation complete:", output, flush=True)


if __name__ == "__main__":
    main()
