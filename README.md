# 基于 Hadoop/Spark 与 DeepFace CNN 的 FER2013 人脸表情识别

《大数据架构与技术》课程开源项目（小组成员：辛昊达、王仲阳、李轲、李熠昕）。

本项目围绕 FER2013 人脸表情数据集，基于 **Apache Hadoop 3.5.0（HDFS + YARN MapReduce）** 与 **Apache Spark Standalone 3.5.10** 实现了：
1. **图像清洗与像素级去重**：解码校验 35,887 张 `48×48` 灰度人脸图，对 2,304 个解码像素计算 SHA-256，按 `train → validation → test` 顺序剔除集内重复、跨集合重复（防止测试集数据泄漏）与标签冲突图像，保留 33,994 张有效样本；
2. **HDFS Snappy Parquet 分区入库**：通过 Spark 将图像原始二进制列按 `split` 分区写成列式 Parquet 并逐图回读核验像素哈希与指纹；
3. **DeepFace PyTorch CNN 自训对比**：基于固定提交版本的 DeepFace `EmotionModel`（1,485,831 参数）从随机初始化训练等权与类别逆频加权两组模型，按验证集 Macro-F1 自动选优；
4. **Spark 分区并行批量推理与扩展性评测**：通过 `RDD.mapPartitions` 在每个分区仅单次加载模型权重，按 `batch_size=64` 并行推理 3,268 张留出测试集，并完成同一物理机 1 Worker 与 2 Workers 的耗时与任务均衡对照；
5. **离线/在线双模 Web 演示应用**：无需启动集群即可直接打开 `demo/dist/index.html` 查看混淆矩阵与误判样本；启动本地服务后可上传单张人脸图实时输出七类表情概率。

关于全部代码、配置与数据目录的逐文件说明，请参见 [代码文件说明.md](代码文件说明.md)。

---

## 1. 环境要求与快速体验

### 1.1 免安装离线查看
直接用浏览器打开 [`demo/dist/index.html`](demo/dist/index.html)，即可离线切换等权/类别加权模型、交互点击 `7×7` 混淆矩阵、按类别筛选复核误判样本，并查看 Spark 单/双 Worker 性能对比结果。

### 1.2 系统与软件依赖（复现实验或启动单图识别）
- **操作系统**：Linux `x86_64` 或 `ARM64`
- **基础工具**：Java 17（Hadoop 3.5.0 服务端要求）、Python 3.12、`bash`、`curl`、`tar`、GNU coreutils、`flock`（`util-linux`）
- **大数据组件**：由项目脚本自动下载并校验官方发行包（或指定本地离线压缩包）：
  - Apache Hadoop `3.5.0`
  - Apache Spark `3.5.10`（`bin-hadoop3`）

在项目根目录创建 Python 3.12 虚拟环境并安装依赖（CPU 版 PyTorch、PyArrow、Pillow 等）：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-training.txt
```

启动本地单图实时识别 Web 服务（默认监听 `http://127.0.0.1:8765/`）：

```bash
.venv/bin/python src/serve_demo.py --trained trained --port 8765
```

浏览器打开终端输出的地址，上传 2 MB 以内的 JPEG 或 PNG 单人脸部裁剪图即可查看七类表情预测得分。

---

## 2. HDFS、YARN WordCount 与 Spark Standalone 部署

本项目将 Hadoop 与 Spark 的软件目录、配置、数据块、PID 和日志统一隔离在 `deploy/hdfs/.runtime/` 与 `deploy/spark/.runtime/` 下，不污染系统全局环境变量，便于一键启停和跨机器迁移。

### 2.1 启动 HDFS 并执行读写检查

```bash
# 在线下载官方 Hadoop 3.5.0 并校验 SHA-512（也可传入本地包路径离线安装：./deploy/hdfs/hdfsctl install /path/to/hadoop-3.5.0.tar.gz）
./deploy/hdfs/hdfsctl install
./deploy/hdfs/hdfsctl start
./deploy/hdfs/hdfsctl status
./deploy/hdfs/hdfsctl smoke
```

| HDFS 配置项 | 默认值 | 可覆盖环境变量 |
|---|---|---|
| 运行时目录 | `deploy/hdfs/.runtime/` | `FER_HDFS_RUNTIME` |
| NameNode RPC | `127.0.0.1:8020` | `FER_HDFS_RPC_PORT` |
| NameNode Web UI | `127.0.0.1:9870` | `FER_HDFS_NN_HTTP_PORT` |
| DataNode 数据传输 / IPC / Web UI | `9866` / `9867` / `9864` | `FER_HDFS_DN_DATA_PORT`、`FER_HDFS_DN_IPC_PORT`、`FER_HDFS_DN_HTTP_PORT` |

常用命令：`./deploy/hdfs/hdfsctl dfs -ls /` 可直接执行 HDFS 文件操作。

### 2.2 运行 YARN 原生 MapReduce WordCount 与 Spark Standalone 验收

```bash
# 启动 YARN 并运行 Hadoop 官方示例 MapReduce WordCount（核验 happy=2, sad=1）
./deploy/hdfs/hdfsctl yarn-start
./deploy/hdfs/hdfsctl yarn-status
./deploy/hdfs/hdfsctl wordcount

# 安装并启动 Spark Standalone 3.5.10（同样支持传入本地 spark-3.5.10-bin-hadoop3.tgz 离线安装）
./deploy/spark/sparkctl install
./deploy/spark/sparkctl start
./deploy/spark/sparkctl status
./deploy/spark/sparkctl smoke
```

| YARN / Spark 配置项 | 默认值 | 可覆盖环境变量 |
|---|---|---|
| YARN ResourceManager Web UI | `127.0.0.1:8088` | `FER_YARN_HTTP_PORT` |
| YARN ResourceManager RPC | `8030–8033` | `FER_YARN_SCHEDULER_PORT`、`FER_YARN_TRACKER_PORT`、`FER_YARN_RPC_PORT`、`FER_YARN_ADMIN_PORT` |
| Spark Master RPC / Web UI | `127.0.0.1:7077` / `127.0.0.1:8080` | `FER_SPARK_MASTER_PORT`、`FER_SPARK_MASTER_UI_PORT` |
| Spark Worker 数量与资源 | `1` 个 Worker（`2` 核、`2 GiB`），Web UI `8081` | `FER_SPARK_WORKERS`、`FER_SPARK_WORKER_CORES`、`FER_SPARK_WORKER_MEMORY` |
| Spark Python 解释器 | `python3` | `FER_SPARK_PYTHON` |

停止集群时按逆序执行：`./deploy/spark/sparkctl stop`、`./deploy/hdfs/hdfsctl yarn-stop`、`./deploy/hdfs/hdfsctl stop`。实际运行截图保存在 `deploy/evidence/screenshots/`，验收摘要见 `deploy/hdfs/验收记录.txt` 与 `deploy/evidence/平台验收记录.txt`。

---

## 3. 数据清洗与 Spark Parquet 入库

原始数据集存放在 `dataset/FER2013.zip`（共 35,887 张 `48×48` 灰度 JPEG，SHA-256 为 `7d265049b9468983b0bfe4bfafd0826a14b44701000855940857250325f0e91e`）。项目已随包提供清洗产物（`prepared/manifest.csv` 保留 33,994 张、`prepared/excluded.csv` 剔除 1,893 张）以及全量 Parquet 数据（`prepared/full/images/`）。

如需从原始压缩包重新执行全量清洗、上传 HDFS 并由 Spark Executor 转换与逐图校验 Parquet：

```bash
set -o pipefail
staging=$(mktemp -d)
.venv/bin/python src/prepare_fer2013.py --input dataset/FER2013.zip \
  --output "$staging/prepared" --full

base_uri=$(./deploy/hdfs/hdfsctl exec hdfs getconf -confKey fs.defaultFS)
remote="/fer2013/dataset/full-$(date -u +%Y%m%dT%H%M%SZ)-$$"
./deploy/hdfs/hdfsctl dfs -mkdir -p "$remote/input"
./deploy/hdfs/hdfsctl dfs -put "$staging/prepared/full_images.jsonl" "$remote/input/"

FER_SPARK_PYTHON="$PWD/.venv/bin/python" ./deploy/spark/sparkctl submit \
  --executor-memory 512m --total-executor-cores 2 \
  --conf "spark.pyspark.python=$PWD/.venv/bin/python" \
  --files "$staging/prepared/dataset_summary.json" \
  --py-files src/prepare_fer2013.py src/spark_fer2013_parquet.py \
  --input "$base_uri$remote/input/full_images.jsonl" \
  --output "$base_uri$remote/images" --partitions 6 2>&1 | tee "$staging/spark-validation.log"

sed -n 's/^FER2013_VALIDATION //p' "$staging/spark-validation.log" > "$staging/prepared/spark_validation.json"
./deploy/hdfs/hdfsctl dfs -get "$remote/images" "$staging/prepared/images"
```

（若仅跑 420 张小样本快速验证，将 `--full` 替换为 `--sample-per-class 20`，并将 `full_images.jsonl` 替换为 `sample_images.jsonl`。）

---

## 4. 模型训练与 Spark 并行批量推理评测

### 4.1 训练等权与类别加权两组 DeepFace CNN 模型

项目已随包交付训练好的两组 PyTorch 权重（`trained/equal/best.pth` 与 `trained/weighted/best.pth`）及验证集选型记录 `trained/selection.json`。如需在本地重新训练（支持断点续训）：

```bash
.venv/bin/python src/train_emotion.py --data prepared/full/images \
  --output trained-rerun --epochs 10 --batch-size 64 --threads 4 --seed 42
```

### 4.2 在 Spark Standalone 上运行测试集批量推理与 1/2 Worker 性能对照

在 HDFS 与 Spark 启动后，将全量 Parquet 数据上传至当前 HDFS 实例，并运行自动化评估与单/双 Worker 三次重复基准测试：

```bash
base_uri=$(./deploy/hdfs/hdfsctl exec hdfs getconf -confKey fs.defaultFS)
remote="/fer2013/dataset/full-$(date -u +%Y%m%dT%H%M%SZ)-$$"
./deploy/hdfs/hdfsctl dfs -mkdir -p "$remote"
./deploy/hdfs/hdfsctl dfs -put prepared/full/images "$remote/"

.venv/bin/python src/run_fer2013_experiment.py --trained trained \
  --dataset prepared/full/spark_validation.json --hdfs-input "$base_uri$remote/images" \
  --output results-rerun --repeats 3
```

可根据新的预测输出重新构建离线网页数据包：

```bash
.venv/bin/python src/build_demo.py --archive dataset/FER2013.zip \
  --results results-rerun --output demo/dist/data.js
```

### 4.3 已交付实验核心指标汇总

| 模型组别 | 验证集最佳轮次 | 留出测试集样本数 | 测试集准确率 | 测试集 Macro-F1 |
|---|---:|---:|---:|---:|
| 等权模型 (`equal`，验证集选定) | 10 | 3,268 | 52.02% | 0.4282 |
| 类别加权模型 (`weighted`) | 1 | 3,268 | 25.86% | 0.0587 |

- **单/双 Worker 并行推理对照**（同机独立 Spark Master `17077`，每 Worker 固定 `1` 核、`768 MiB`，8 分区，`batch_size=64`，各跑 3 次取中位数）：
  - `1 Worker`：中位总耗时 `13.859 s`，吞吐 `235.81 张/秒`（Executor 0 处理全部 8 个推理分区）；
  - `2 Workers`：中位总耗时 `12.945 s`，吞吐 `252.45 张/秒`（两个 Executor 各均衡处理 4 个推理分区），实测加速比 `1.07×`，6 次运行预测标签 SHA-256 指纹完全一致。

---

## 5. 数据来源与开源协议

- **本项目代码与部署脚本**：采用 [MIT License](LICENSE) 开源。
- **上游模型源码**：`algorithm/deepface/` 来自开源项目 [serengil/deepface](https://github.com/serengil/deepface)（固定于提交 `c2a6fd9a2b845a958ec5d0e61d592ec7fedc0a49`），遵循其原仓库 [MIT License](algorithm/deepface/LICENSE)。
- **数据集来源**：`dataset/FER2013.zip` 源自 ICML 2013 表示学习挑战赛公开基准数据集（Ian J. Goodfellow et al., *"Challenges in Representation Learning: A Report on Three Machine Learning Contests"*, ICML 2013 Workshop, [arXiv:1307.0414](https://arxiv.org/abs/1307.0414)），仅用于学术研究与课程教学实验复现。
