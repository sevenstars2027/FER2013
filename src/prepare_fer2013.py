"""Reconcile FER2013 splits and stage JPEG records for Spark.
FER2013 数据集清洗与去重脚本：校验 48×48 灰度 JPEG，按像素 SHA-256 剔除
集内重复、跨集合泄漏与标签冲突样本，并导出供 Spark 入库使用的 JSONL 与清单文件。
"""

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


# 七类表情标签顺序、原始文件名前缀到集合划分的映射、压缩包目录约束及 CSV 字段
LABELS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
SPLITS = {"Training": "train", "PublicTest": "validation", "PrivateTest": "test"}
FOLDERS = {"train": "train", "validation": "test", "test": "test"}
FIELDS = ("image_id", "zip_path", "split", "label_name", "label_id", "pixel_sha256")


@dataclass(frozen=True)
class ImageRecord:
    """单张 FER2013 图像的元数据记录。"""
    image_id: str
    zip_path: str
    split: str
    label_name: str
    label_id: int
    pixel_sha256: str


def image_pixels(data):
    """解码 JPEG 字节并校验其必须为 48×48 单通道灰度图，返回原始像素字节。"""
    with Image.open(BytesIO(data)) as image:
        if (image.format, image.mode, image.size) != ("JPEG", "L", (48, 48)):
            raise ValueError("expected a 48×48 grayscale JPEG")
        return image.tobytes()


def pixel_hash(data):
    """计算解码后 2,304 个灰度像素字节的 SHA-256 哈希，用于去重。"""
    return sha256(image_pixels(data)).hexdigest()


def sample_entry(image_id, split, label_id, pixel_sha256, jpeg):
    """构造用于生成数据集全局指纹的单样本五元组。"""
    return image_id, split, label_id, pixel_sha256, sha256(jpeg).hexdigest()


def sample_fingerprint(entries):
    """对排序后的样本五元组列表计算整体 SHA-256 指纹，便于端到端核验。"""
    digest = sha256()
    for entry in sorted(entries):
        digest.update(json.dumps(entry, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def count_matrix(counts):
    """将扁平 Counter 转换为按 split 和类别嵌套的统计字典。"""
    return {
        split: {label: counts[split, label] for label in LABELS}
        for split in SPLITS.values()
    }


def classify_archive(archive):
    """扫描原始 zip 并按 train -> validation -> test 顺序执行像素级去重与冲突剔除。"""
    groups = {split: defaultdict(list) for split in SPLITS.values()}
    raw_counts = Counter()
    excluded = []
    known_paths = set()

    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if len(path.parts) != 3 or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected JPEG archive path: {entry.filename}")
        folder, label, filename = path.parts
        split = SPLITS.get(filename.split("_", 1)[0])
        if split is None or FOLDERS[split] != folder or label not in LABELS:
            raise ValueError(f"Unrecognized split or label: {entry.filename}")
        image_id = path.with_suffix("").as_posix()
        if image_id in known_paths:
            raise ValueError(f"Repeated image ID: {image_id}")
        known_paths.add(image_id)
        raw_counts[split, label] += 1

        label_id = LABELS.index(label)
        try:
            digest = pixel_hash(archive.read(entry))
        except (OSError, ValueError):
            record = ImageRecord(image_id, entry.filename, split, label, label_id, "")
            excluded.append((record, "unreadable_or_invalid_jpeg"))
            continue
        groups[split][digest].append(
            ImageRecord(image_id, entry.filename, split, label, label_id, digest)
        )

    # 按集合先后顺序处理：跨集合重复、同集标签冲突、同集同标签重复均按规则剔除
    kept = []
    earlier_hashes = set()
    for split, split_groups in groups.items():
        current = []
        for digest, matches in split_groups.items():
            if digest in earlier_hashes:
                excluded.extend((row, "duplicate_of_earlier_split") for row in matches)
            elif len({row.label_id for row in matches}) > 1:
                excluded.extend((row, "label_conflict_within_split") for row in matches)
            else:
                first, *copies = sorted(matches, key=lambda row: row.zip_path)
                current.append(first)
                excluded.extend((row, "duplicate_within_split") for row in copies)
        kept.extend(sorted(current, key=lambda row: row.zip_path))
        earlier_hashes.update(split_groups)

    if sum(raw_counts.values()) != len(kept) + len(excluded):
        raise RuntimeError("Archive counts do not reconcile.")
    return kept, excluded, raw_counts


def write_outputs(directory, archive_path, sample_per_class):
    """写出 JSONL（全量或分层抽样）、manifest.csv、excluded.csv、labels.json 与汇总报告。"""
    with ZipFile(archive_path) as archive:
        kept, excluded, raw_counts = classify_archive(archive)
        if sample_per_class is None:
            selected = kept
            staged_name = "full_images.jsonl"
        else:
            groups = defaultdict(list)
            for row in kept:
                groups[row.split, row.label_name].append(row)
            selected = []
            for split in SPLITS.values():
                for label in LABELS:
                    group = groups[split, label]
                    if len(group) < sample_per_class:
                        raise ValueError(f"{split}/{label} has only {len(group)} eligible samples")
                    group.sort(key=lambda row: (row.pixel_sha256, row.image_id))
                    selected.extend(group[:sample_per_class])
            staged_name = "sample_images.jsonl"

        entries = []
        with (directory / staged_name).open("w", encoding="utf-8") as stream:
            for row in selected:
                jpeg = archive.read(row.zip_path)
                entry = asdict(row)
                entry["jpeg_base64"] = b64encode(jpeg).decode("ascii")
                stream.write(json.dumps(entry, separators=(",", ":")) + "\n")
                entries.append(
                    sample_entry(row.image_id, row.split, row.label_id, row.pixel_sha256, jpeg)
                )

    with (directory / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in kept)
    with (directory / "excluded.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*FIELDS, "reason"))
        writer.writeheader()
        for row, reason in sorted(excluded, key=lambda entry: entry[0].zip_path):
            writer.writerow({**asdict(row), "reason": reason})
    (directory / "labels.json").write_text(
        json.dumps({label: i for i, label in enumerate(LABELS)}, indent=2) + "\n",
        encoding="utf-8",
    )

    with archive_path.open("rb") as source:
        archive_hash = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            archive_hash.update(chunk)

    kept_counts = Counter((row.split, row.label_name) for row in kept)
    sample_counts = Counter((row.split, row.label_name) for row in selected)
    summary = {
        "source_archive": archive_path.name,
        "source_sha256": archive_hash.hexdigest(),
        "raw_counts_by_split_and_label": count_matrix(raw_counts),
        "kept_counts_by_split_and_label": count_matrix(kept_counts),
        "excluded_counts_by_split_and_reason": {
            split: dict(sorted(Counter(
                reason for row, reason in excluded if row.split == split
            ).items()))
            for split in SPLITS.values()
        },
        "raw_rows": sum(raw_counts.values()),
        "kept_rows": len(kept),
        "excluded_rows": len(excluded),
    }
    selected_summary = {
        "rows": len(selected),
        "counts_by_split_and_label": count_matrix(sample_counts),
        "fingerprint": sample_fingerprint(entries),
    }
    if sample_per_class is None:
        summary["full"] = selected_summary
    else:
        summary["sample"] = {"per_split_and_label": sample_per_class, **selected_summary}
    (directory / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    # 使用同级临时目录原子重命名输出，避免中途失败留下半成品目录
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sample-per-class", type=int)
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.sample_per_class is not None and args.sample_per_class < 1:
        parser.error("--sample-per-class must be positive")
    if args.output.exists():
        parser.error("--output already exists, choose a fresh output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fer2013-", dir=args.output.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        per_class = None if args.full else (args.sample_per_class or 20)
        summary = write_outputs(staging, args.input, per_class)
        staging.rename(args.output)
    keys = ("raw_rows", "kept_rows", "excluded_rows", "full" if args.full else "sample")
    print(json.dumps({key: summary[key] for key in keys}))


if __name__ == "__main__":
    main()
