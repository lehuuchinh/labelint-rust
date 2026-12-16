"""Measure labelint on problems planted in a copy of a class-folder dataset.

Usage:
    python bench/planted_classes.py --labelint PATH/TO/labelint --data DATASET_DIR \
        --out WORK_DIR [--per-kind 20] [--seed 0]

The dataset must have `<split>/<class>/<image>` folders with `train` and `val`
splits.

What it does:
1. Lints the dataset as it is (`lint --deep`), to know the issues it already
   has. Images involved in them are not used below.
2. Copies the dataset to WORK_DIR/data and plants problems in the copy:
   a training image copied into the same class of val (as it is, resized to
   half, and saved again as JPEG quality 30), an image copied into
   another class of the same split, a JPEG cut off at 60%, an image moved out
   of its class folder, an empty class folder, and a .gif copy of an image.
   Every planted problem is written to WORK_DIR/truth.json.
3. Lints the copy and counts, for each kind of problem, how many labelint
   found, and how many issues it reports that match nothing planted (false
   alarms). The table goes to WORK_DIR/results.md and standard output.

Needs Pillow (`pip install pillow`).
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# (kind, rule, what it is), in table order.
KINDS = [
    ("leak-to-val", "split-leakage", "training image copied into the same class of val"),
    ("leak-resized", "split-leakage", "... resized to half"),
    ("leak-recompressed", "split-leakage", "... saved again as JPEG quality 30"),
    ("wrong-class", "conflicting-labels", "image copied into another class of the same split"),
    ("truncated-jpeg", "corrupt-image", "JPEG cut off at 60%"),
    ("outside-class", "missing-label", "image moved out of its class folder"),
    ("empty-folder", "empty-class-folder", "class folder without images"),
    ("gif-copy", "ignored-image-file", "`.gif` copy of an image"),
]


def lint(exe, data):
    """Runs `labelint lint --deep` and returns (report, seconds)."""
    start = time.perf_counter()
    out = subprocess.run(
        [exe, "--color", "never", "lint", str(data), "--format", "imagefolder",
         "--deep", "--output", "json", "--no-config"],
        capture_output=True, text=True, encoding="utf-8",
    )
    seconds = time.perf_counter() - start
    if out.returncode not in (0, 1):
        sys.exit(f"labelint failed on {data}:\n{out.stderr}")
    return json.loads(out.stdout), seconds


def rel(path, root):
    """`path` relative to `root`, with forward slashes, lower case."""
    p = str(path).replace("\\", "/").lower()
    r = str(root).replace("\\", "/").lower().rstrip("/") + "/"
    return p[len(r):] if p.startswith(r) else p


def plant(data, work, per_kind, seed, avoid):
    copy = work / "data"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(data, copy)

    rng = random.Random(seed)
    classes = sorted(d.name for d in (copy / "train").iterdir() if d.is_dir())
    if len(classes) < 2:
        sys.exit("need at least 2 classes in train/")

    images = []
    for split in ("train", "val"):
        split_dir = copy / split
        if not split_dir.is_dir():
            sys.exit(f"missing split directory: {split_dir}")
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for img in sorted(cls_dir.rglob("*")):
                if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                    continue
                key = rel(data / img.relative_to(copy), data)
                if key in avoid:
                    continue
                images.append((split, cls_dir.name, img))
    rng.shuffle(images)
    pool = iter(images)
    truth = []

    def add(kind, rule, file, source=None):
        truth.append({
            "kind": kind,
            "rule": rule,
            "file": rel(file, copy),
            "source": source and rel(source, copy),
        })

    # 1. Training image copied into the same class of val: as it is, resized,
    # and saved again as JPEG.
    for kind in ("leak-to-val", "leak-resized", "leak-recompressed"):
        done = 0
        while done < per_kind:
            split, cls, img = next(pool)
            if split != "train":
                continue
            dst_dir = copy / "val" / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            if kind == "leak-to-val":
                dst = dst_dir / f"{kind}-{done:03d}{img.suffix.lower()}"
                shutil.copy2(img, dst)
            else:
                dst = dst_dir / f"{kind}-{done:03d}.jpg"
                with Image.open(img) as src:
                    changed = src.convert("RGB")
                if kind == "leak-resized":
                    half = (max(1, changed.width // 2), max(1, changed.height // 2))
                    changed = changed.resize(half, Image.LANCZOS)
                changed.save(dst, quality=30 if kind == "leak-recompressed" else 92)
            add(kind, "split-leakage", dst, source=img)
            done += 1

    # 2. Image copied into another class of the same split.
    for i in range(per_kind):
        split, cls, img = next(pool)
        other_cls = rng.choice([c for c in classes if c != cls])
        dst_dir = copy / split / other_cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"conflict-{i:03d}{img.suffix.lower()}"
        shutil.copy2(img, dst)
        add("wrong-class", "conflicting-labels", dst, source=img)

    # 3. JPEG cut off at 60%.
    done = 0
    while done < per_kind:
        split, cls, img = next(pool)
        if img.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        raw = img.read_bytes()
        img.write_bytes(raw[: int(len(raw) * 0.6)])
        add("truncated-jpeg", "corrupt-image", img)
        done += 1

    # 4. Image moved out of its class folder into the split folder.
    for i in range(per_kind):
        split, cls, img = next(pool)
        dst = copy / split / f"unfiled-{i:03d}{img.suffix.lower()}"
        shutil.move(str(img), str(dst))
        add("outside-class", "missing-label", dst)

    # 5. Class folder without images.
    for i in range(per_kind):
        split = "train" if i % 2 == 0 else "val"
        folder = copy / split / f"empty-{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        add("empty-folder", "empty-class-folder", folder)

    # 6. .gif copy of an image.
    for i in range(per_kind):
        split, cls, img = next(pool)
        dst = img.with_name(f"ignored-{i:03d}.gif")
        with Image.open(img) as src:
            src.convert("RGB").save(dst)
        add("gif-copy", "ignored-image-file", dst, source=img)

    (work / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return copy, truth


def score(report, copy, truth, base_keys):
    issues = report["issues"]
    used = set()
    found = {}
    for t in truth:
        hit = None
        for i, issue in enumerate(issues):
            if issue["rule"] != t["rule"] or "file" not in issue:
                continue
            f = rel(issue["file"], copy)
            other = rel(issue.get("other_image", ""), copy)
            if f == t["file"] or (t["source"] and (f == t["source"] or other == t["file"])):
                hit = i
                break
        found.setdefault(t["kind"], [0, 0])
        found[t["kind"]][0] += 1
        if hit is not None:
            found[t["kind"]][1] += 1
            used.add(hit)

    planted_files = {t["file"] for t in truth} | {t["source"] for t in truth if t["source"]}
    extra = []
    for i, issue in enumerate(issues):
        if i in used:
            continue
        key = (issue["rule"], rel(issue.get("file", ""), copy), issue.get("line"))
        if key in base_keys:
            continue
        # The planted empty folders are classes without images as well, and
        # each is in one split only.
        if issue["rule"] == "unused-class" and "empty-000" in issue["message"]:
            continue
        if issue["rule"] == "class-folders-differ" and "`empty-0" in issue["message"]:
            continue
        f = rel(issue.get("file", ""), copy)
        other = rel(issue.get("other_image", ""), copy)
        if issue["rule"] in ("split-leakage", "conflicting-labels", "duplicate-image") and (
            f in planted_files or other in planted_files
        ):
            continue
        extra.append(issue)
    return found, extra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelint", required=True)
    ap.add_argument("--data", required=True, type=Path, help="class-folder dataset directory")
    ap.add_argument("--out", required=True, type=Path, help="work directory")
    ap.add_argument("--per-kind", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = args.data.resolve()
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base, base_seconds = lint(args.labelint, data)
    avoid = set()
    base_keys = set()
    for issue in base["issues"]:
        for field in ("file", "image", "other_image"):
            if issue.get(field):
                avoid.add(rel(issue[field], data))
        base_keys.add((issue["rule"], rel(issue.get("file", ""), data), issue.get("line")))

    copy, truth = plant(data, work, args.per_kind, args.seed, avoid)
    report, seconds = lint(args.labelint, copy)
    (work / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    found, extra = score(report, copy, truth, base_keys)

    version = report.get("labelint", "?")
    rows = [
        f"labelint {version}, `lint --deep` on `{data.name}` "
        f"({report['summary']['images']} images) with problems planted (seed {args.seed})",
        "",
        "| Planted problem | Rule | Planted | Found |",
        "| --- | --- | ---: | ---: |",
    ]
    for kind, rule, desc in KINDS:
        total, hit = found.get(kind, [0, 0])
        rows.append(f"| {desc} | `{rule}` | {total} | {hit} |")
    planted = sum(v[0] for v in found.values())
    hits = sum(v[1] for v in found.values())
    rows += [
        "",
        f"Found {hits} of {planted} planted problems ({hits / planted:.1%}).",
        f"Issues matching nothing planted (false alarms): {len(extra)}.",
    ]
    by_rule = {}
    for issue in extra:
        by_rule[issue["rule"]] = by_rule.get(issue["rule"], 0) + 1
    if by_rule:
        rows.append("By rule: " + ", ".join(f"`{r}` {n}" for r, n in sorted(by_rule.items())) + ".")
    rows.append(f"Time: {base_seconds:.2f} s on the original, {seconds:.2f} s on the copy.")
    text = "\n".join(rows) + "\n"
    (work / "results.md").write_text(text, encoding="utf-8")
    (work / "false-alarms.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
