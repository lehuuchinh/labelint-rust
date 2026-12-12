#!/usr/bin/env python3
"""Tag labelint issues on a FiftyOne dataset.

Usage:
    labelint lint datasets/pets/data.yaml --deep --output json --output-file report.json
    python examples/fiftyone_tags.py datasets/pets/data.yaml report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import fiftyone as fo
import yaml

# Splits labelint reads from data.yaml, in order.
SPLITS = ("train", "val", "test")
YAML_NAMES = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml")


def yolo_splits(yaml_path: Path) -> list[str]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    splits = [split for split in SPLITS if split in data]
    if not splits:
        raise ValueError(f"{yaml_path} has no train, val or test entry")
    return splits


def dataset_name(stem: str) -> str:
    return fo.get_default_dataset_name() if fo.dataset_exists(stem) else stem


def load_yolo_yaml(path: Path) -> tuple[fo.Dataset, list[str]]:
    splits = yolo_splits(path)
    dataset = fo.Dataset(dataset_name(path.stem))
    for split in splits:
        dataset.add_dir(
            dataset_dir=str(path.resolve().parent),
            dataset_type=fo.types.YOLOv5Dataset,
            yaml_path=path.resolve().name,
            split=split,
            tags=split,
            include_all_data=True,
        )
    return dataset, splits


def load_dataset(path: Path) -> tuple[fo.Dataset, list[str]]:
    if path.suffix.lower() in {".yaml", ".yml"}:
        return load_yolo_yaml(path)
    for name in YAML_NAMES:
        if (path / name).is_file():
            return load_yolo_yaml(path / name)
    name = dataset_name(path.stem)
    try:
        dataset = fo.Dataset.from_dir(
            dataset_type=fo.types.YOLOv5Dataset,
            dataset_dir=str(path),
            name=name,
            include_all_data=True,
        )
        return dataset, []
    except Exception:
        return (
            fo.Dataset.from_dir(
                dataset_type=fo.types.ImageClassificationDirectoryTree,
                dataset_dir=str(path),
                name=name,
            ),
            [],
        )


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <data.yaml|dataset-dir> <report.json>", file=sys.stderr)
        sys.exit(2)

    data, report_path = Path(sys.argv[1]), Path(sys.argv[2])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    dataset, splits = load_dataset(data)
    by_path = {str(Path(s.filepath).resolve()): s for s in dataset}

    missing, matched, tagged = 0, 0, set()
    for issue in report.get("issues", []):
        image, rule = issue.get("image"), issue.get("rule")
        if not image or not rule:
            missing += 1
            continue
        key = str(Path(image).resolve())
        sample = by_path.get(key)
        if sample is None:
            missing += 1
            continue
        matched += 1
        tagged.add(key)
        if rule not in sample.tags:
            sample.tags.append(rule)
        if issue.get("other_image"):
            sample["other_image"] = str(Path(issue["other_image"]).resolve())
        sample.save()

    counts = {
        tag: n for tag, n in dataset.count_sample_tags().items() if tag not in splits
    }
    print(f"Tagged {matched} issue(s) across {len(tagged)} image(s)")
    for rule, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {rule}: {n}")
    print(f"Issues with no image in the dataset: {missing}")
    fo.launch_app(dataset).wait()


if __name__ == "__main__":
    main()
