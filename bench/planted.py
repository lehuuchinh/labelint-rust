"""Measure labelint on problems planted in a copy of a real YOLO dataset.

Usage:
    python bench/planted.py --labelint PATH/TO/labelint --data DATASET/data.yaml \
        --out WORK_DIR [--per-kind 20] [--seed 0]

The dataset must be a YOLO dataset whose data.yaml has `path: .` (or none)
and whose splits are `images/<split>` directories with `labels/<split>` next
to them; it needs a `train` and a `val` split.

What it does:
1. Lints the dataset as it is (`lint --deep`), to know the issues it already
   has. Images involved in them are not used below.
2. Copies the dataset to WORK_DIR/data and plants problems in the copy:
   label mistakes (a box past the border, a duplicate box, a box without
   width, an unknown class id, pixel coordinates), file problems (a label
   without image, an image without label, a truncated JPEG), and copies of
   training images put into val, changed in the ways copies get changed
   (resized, recompressed, brighter, grey, mirrored, turned, cropped,
   tilted, blurred). Every planted problem is written to WORK_DIR/truth.json.
3. Lints the copy and counts, for each kind of problem, how many labelint
   found, and how many issues it reports that match nothing planted (false
   alarms). The table goes to WORK_DIR/results.md and standard output.

Needs Pillow (`pip install pillow`).
"""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# (kind, rule, what it is), in table order.
LABEL_KINDS = [
    ("box-past-border", "box-out-of-bounds", "box past the image border"),
    ("duplicate-line", "duplicate-box", "box copied on a second line"),
    ("zero-width", "degenerate-box", "box with zero width"),
    ("unknown-class", "class-out-of-range", "class id not in data.yaml"),
    ("pixel-values", "not-normalized", "line in pixels instead of fractions"),
]
FILE_KINDS = [
    ("no-image", "missing-image", "label file whose image is deleted"),
    ("no-label", "missing-label", "image whose label file is deleted"),
    ("truncated-jpeg", "corrupt-image", "JPEG cut off at 60%"),
]
LEAK_KINDS = [
    ("exact", "the same file"),
    ("resized", "resized to half"),
    ("recompressed", "saved again as JPEG quality 30"),
    ("brighter", "30% brighter"),
    ("grey", "turned grey"),
    ("mirrored", "mirrored"),
    ("turned", "turned 90 degrees"),
    ("cropped", "8% cut from every side"),
    ("tilted", "tilted 3 degrees"),
    ("blurred", "blurred (radius 2)"),
]


def lint(exe, data):
    """Runs `labelint lint --deep` and returns (report, seconds)."""
    start = time.perf_counter()
    out = subprocess.run(
        [exe, "--color", "never", "lint", str(data), "--deep", "--output", "json", "--no-config"],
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


def class_count(yaml_text):
    m = re.search(r"^names:\s*\[(.*)\]", yaml_text, re.M)
    if m:
        return len([n for n in m.group(1).split(",") if n.strip()])
    block = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", yaml_text, re.M)
    if not block:
        sys.exit("cannot find `names:` in data.yaml")
    return len(re.findall(r"^[ \t]+(?:\d+\s*:|-)", block.group(1), re.M))


def read_lines(path):
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def fmt(v):
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def transform(img, kind):
    """The changed copy, and how a normalized box (cx, cy, w, h) moves."""
    w, h = img.size
    same = lambda b: b
    if kind == "exact":
        return img, same
    if kind == "resized":
        return img.resize((max(1, w // 2), max(1, h // 2)), Image.LANCZOS), same
    if kind == "recompressed":
        return img, same  # saved at quality 30 below
    if kind == "brighter":
        return ImageEnhance.Brightness(img).enhance(1.3), same
    if kind == "grey":
        return ImageOps.grayscale(img).convert("RGB"), same
    if kind == "mirrored":
        return ImageOps.mirror(img), lambda b: (1 - b[0], b[1], b[2], b[3])
    if kind == "turned":
        # Counter-clockwise: (x, y) -> (y, 1 - x).
        return img.rotate(90, expand=True), lambda b: (b[1], 1 - b[0], b[3], b[2])
    if kind == "cropped":
        m = 0.08
        box = (round(w * m), round(h * m), round(w * (1 - m)), round(h * (1 - m)))

        def move(b):
            x0 = (b[0] - b[2] / 2 - m) / (1 - 2 * m)
            x1 = (b[0] + b[2] / 2 - m) / (1 - 2 * m)
            y0 = (b[1] - b[3] / 2 - m) / (1 - 2 * m)
            y1 = (b[1] + b[3] / 2 - m) / (1 - 2 * m)
            x0, x1 = max(0, x0), min(1, x1)
            y0, y1 = max(0, y0), min(1, y1)
            if x1 - x0 < 0.01 or y1 - y0 < 0.01:
                return None
            return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)

        return img.crop(box), move
    if kind == "tilted":
        return img.rotate(3, resample=Image.BICUBIC, fillcolor=(0, 0, 0)), same
    if kind == "blurred":
        return img.filter(ImageFilter.GaussianBlur(2)), same
    raise ValueError(kind)


def move_label(lines, move):
    out = []
    for line in lines:
        t = line.split()
        b = move(tuple(float(v) for v in t[1:5]))
        if b is None:
            continue
        # Keep boxes inside the image, so that copies plant nothing else.
        x0, x1 = max(0.0, b[0] - b[2] / 2), min(1.0, b[0] + b[2] / 2)
        y0, y1 = max(0.0, b[1] - b[3] / 2), min(1.0, b[1] + b[3] / 2)
        out.append(" ".join([t[0], fmt((x0 + x1) / 2), fmt((y0 + y1) / 2), fmt(x1 - x0), fmt(y1 - y0)]))
    return out


def plant(data, work, per_kind, seed, avoid):
    root = data.parent
    copy = work / "data"
    if copy.exists():
        shutil.rmtree(copy)
    copy.mkdir(parents=True)
    for d in ("images", "labels"):
        shutil.copytree(root / d, copy / d)
    yaml_text = data.read_text(encoding="utf-8")
    yaml_text = re.sub(r"^path:.*$", "path: .", yaml_text, flags=re.M)
    (copy / "data.yaml").write_text(yaml_text, encoding="utf-8")
    nc = class_count(yaml_text)

    rng = random.Random(seed)
    images = []
    for split in ("train", "val"):
        for img in sorted((copy / "images" / split).iterdir()):
            label = copy / "labels" / split / (img.stem + ".txt")
            key = rel(root / "images" / split / img.name, root)
            if key in avoid or not label.is_file() or not read_lines(label):
                continue
            images.append((split, img, label))
    rng.shuffle(images)
    pool = iter(images)
    truth = []

    def add(kind, rule, file, line=None, source=None):
        truth.append({"kind": kind, "rule": rule, "file": rel(file, copy), "line": line,
                      "source": source and rel(source, copy)})

    for kind, rule, _ in LABEL_KINDS:
        done = 0
        while done < per_kind:
            split, img, label = next(pool)
            lines = read_lines(label)
            k = rng.randrange(len(lines))
            t = lines[k].split()
            cls, cx, cy, w, h = int(float(t[0])), *map(float, t[1:5])
            iw, ih = Image.open(img).size
            if kind == "box-past-border":
                # Past the right border, but within what Ultralytics accepts.
                over = min(0.08, 0.01 + w / 2 - 0.002)
                if over * iw < 4:
                    continue
                lines[k] = " ".join([t[0], fmt(1 + over - w / 2), t[2], t[3], t[4]])
                line = k + 1
            elif kind == "duplicate-line":
                lines.append(lines[k])
                line = len(lines)
            elif kind == "zero-width":
                lines[k] = " ".join([t[0], t[1], t[2], "0", t[4]])
                line = k + 1
            elif kind == "unknown-class":
                lines[k] = " ".join([str(nc + rng.randrange(5))] + t[1:5])
                line = k + 1
            else:  # pixel-values
                lines[k] = " ".join([str(cls), fmt(cx * iw), fmt(cy * ih), fmt(w * iw), fmt(h * ih)])
                line = k + 1
            label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            add(kind, rule, label, line)
            done += 1

    for kind, rule, _ in FILE_KINDS:
        done = 0
        while done < per_kind:
            split, img, label = next(pool)
            if kind == "no-image":
                img.unlink()
                add(kind, rule, label)
            elif kind == "no-label":
                label.unlink()
                add(kind, rule, img)
            else:
                if img.suffix.lower() not in (".jpg", ".jpeg"):
                    continue
                data_bytes = img.read_bytes()
                img.write_bytes(data_bytes[: int(len(data_bytes) * 0.6)])
                add(kind, rule, img)
            done += 1

    train = [x for x in pool if x[0] == "train"]
    for kind, _ in LEAK_KINDS:
        for i in range(per_kind):
            _, img, label = train.pop()
            with Image.open(img) as src:
                changed, move = transform(src.convert("RGB"), kind)
            name = f"leak-{kind}-{i:03d}"
            dst = copy / "images" / "val" / (name + ".jpg")
            changed.save(dst, quality=30 if kind == "recompressed" else 92)
            (copy / "labels" / "val" / (name + ".txt")).write_text(
                "\n".join(move_label(read_lines(label), move)) + "\n", encoding="utf-8")
            add("leak-" + kind, "split-leakage", dst, source=img)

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
            if rel(issue["file"], copy) != t["file"]:
                continue
            if t["line"] is not None and issue.get("line") != t["line"]:
                continue
            hit = i
            break
        found.setdefault(t["kind"], [0, 0])
        found[t["kind"]][0] += 1
        if hit is not None:
            found[t["kind"]][1] += 1
            used.add(hit)
    # Issues that match nothing planted and were not there before. A planted
    # copy may also be reported against the other copies of its source.
    planted_files = {t["file"] for t in truth} | {t["source"] for t in truth if t["source"]}
    extra = []
    for i, issue in enumerate(issues):
        if i in used:
            continue
        key = (issue["rule"], rel(issue.get("file", ""), copy), issue.get("line"))
        if key in base_keys:
            continue
        if issue["rule"] == "split-leakage" and rel(issue.get("file", ""), copy) in planted_files:
            continue
        extra.append(issue)
    return found, extra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelint", required=True)
    ap.add_argument("--data", required=True, type=Path, help="the dataset's data.yaml")
    ap.add_argument("--out", required=True, type=Path, help="work directory")
    ap.add_argument("--per-kind", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = args.data.resolve()
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base, base_seconds = lint(args.labelint, data)
    root = data.parent
    avoid = set()
    base_keys = set()
    for issue in base["issues"]:
        for field in ("file", "image", "other_image"):
            if issue.get(field):
                avoid.add(rel(issue[field], root))
        base_keys.add((issue["rule"], rel(issue.get("file", ""), root), issue.get("line")))

    copy, truth = plant(data, work, args.per_kind, args.seed, avoid)
    report, seconds = lint(args.labelint, copy / "data.yaml")
    (work / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    found, extra = score(report, copy, truth, base_keys)

    version = report.get("labelint", "?")
    rows = [f"labelint {version}, `lint --deep` on `{data.parent.name}` "
            f"({report['summary']['images']} images) with problems planted (seed {args.seed})",
            "", "| Planted problem | Rule | Planted | Found |", "| --- | --- | ---: | ---: |"]
    names = {k: (r, d) for k, r, d in LABEL_KINDS + FILE_KINDS}
    names.update({"leak-" + k: ("split-leakage", "train image copied into val, " + d) for k, d in LEAK_KINDS})
    for kind, (rule, desc) in names.items():
        total, hit = found.get(kind, [0, 0])
        rows.append(f"| {desc} | `{rule}` | {total} | {hit} |")
    planted = sum(v[0] for v in found.values())
    hits = sum(v[1] for v in found.values())
    rows += ["", f"Found {hits} of {planted} planted problems ({hits / planted:.1%}).",
             f"Issues matching nothing planted (false alarms): {len(extra)}."]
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
