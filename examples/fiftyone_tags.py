#!/usr/bin/env python3
"""Tag labelint issues on a FiftyOne dataset.

Usage:
    labelint lint datasets/pets/data.yaml --deep --output json --output-file report.json
    python examples/fiftyone_tags.py datasets/pets/data.yaml report.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import fiftyone as fo


def load_dataset(path: Path) -> fo.Dataset:
    name = fo.get_default_dataset_name(path.stem)
    if path.suffix.lower() in {".yaml", ".yml"}:
        return fo.Dataset.from_dir(
            dataset_type=fo.types.YOLOv5Dataset,
            dataset_dir=str(path.resolve().parent),
            yaml_path=path.resolve().name,
            name=name,
        )
    try:
        return fo.Dataset.from_dir(
            dataset_type=fo.types.YOLOv5Dataset, dataset_dir=str(path), name=name
        )
    except Exception:
        return fo.Dataset.from_dir(
            dataset_type=fo.types.ImageClassificationDirectoryTree,
            dataset_dir=str(path),
            name=name,
        )


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <data.yaml|dataset-dir> <report.json>", file=sys.stderr)
        sys.exit(2)

    data, report_path = Path(sys.argv[1]), Path(sys.argv[2])
    report = json.loads(report_path.read_text())
    dataset = load_dataset(data)
    by_path = {str(Path(s.filepath).resolve()): s for s in dataset}

    missing, counts = 0, Counter()
    for issue in report.get("issues", []):
        image, rule = issue.get("image"), issue.get("rule")
        if not image or not rule:
            missing += 1
            continue
        sample = by_path.get(str(Path(image).resolve()))
        if sample is None:
            missing += 1
            continue
        if rule not in sample.tags:
            sample.tags.append(rule)
        if issue.get("other_image"):
            sample["other_image"] = str(Path(issue["other_image"]).resolve())
        sample.save()
        counts[rule] += 1

    print(f"Tagged {sum(counts.values())} issue(s) across {len(dataset)} image(s)")
    for rule, n in counts.most_common():
        print(f"  {rule}: {n}")
    print(f"Issues with no image in the dataset: {missing}")
    fo.launch_app(dataset).wait()


if __name__ == "__main__":
    main()
