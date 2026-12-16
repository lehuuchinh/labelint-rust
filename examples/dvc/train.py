"""Stands in for a training script. DVC runs it only when the lint stage passed.

Usage: python train.py DATA_YAML LABELINT_JSON
"""
import json
import sys
from pathlib import Path

data, report = sys.argv[1], sys.argv[2]
summary = json.loads(Path(report).read_text(encoding="utf-8"))["summary"]
print(f"training on {data}: {summary['images']} images, "
      f"{summary['warnings']} warnings left in the labels")

Path("model").mkdir(exist_ok=True)
Path("model/weights.txt").write_text("not a real model\n", encoding="utf-8")
