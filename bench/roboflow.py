"""Measure leakage detection on a Roboflow export, where file names give the truth.

Usage:
    python bench/roboflow.py --labelint PATH/TO/labelint --data DATASET/data.yaml \
        --out WORK_DIR [--hide-names]

Roboflow names every exported image after the photo it comes from:
`car10_jpg.rf.<hash>.jpg` is a version of `car10.jpg`, augmented or not. So
an image in val or test whose source photo also has a version in an earlier
split (train, or val for test) is a known leak, whoever looks at the pixels.

This lints the dataset with `--deep` and counts how many of those leaks
labelint reports: as `split-leakage` when the pixels match, or as
`same-source-in-splits` from the names alone. With `--hide-names` the images
are linked into WORK_DIR under neutral names first, and only the pixels are
left to find the copies.

Images flagged without a shared source name are listed too: they can be real
near-copies of different photos, so check them by eye before calling them
false alarms. Results go to WORK_DIR/results.md and standard output.
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SPLITS = ("train", "val", "test")


def source_of(name):
    """`car10_jpg.rf.0a1b.jpg` -> `car10_jpg`; None without a Roboflow name."""
    m = re.match(r"(.+?)\.rf\.[0-9a-f]+\.\w+$", name)
    return m.group(1) if m else None


def lint(exe, data):
    start = time.perf_counter()
    out = subprocess.run(
        [exe, "--color", "never", "lint", str(data), "--deep", "--output", "json", "--no-config"],
        capture_output=True, text=True, encoding="utf-8",
    )
    if out.returncode not in (0, 1):
        sys.exit(f"labelint failed on {data}:\n{out.stderr}")
    return json.loads(out.stdout), time.perf_counter() - start


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelint", required=True)
    ap.add_argument("--data", required=True, type=Path, help="the dataset's data.yaml")
    ap.add_argument("--out", required=True, type=Path, help="work directory")
    ap.add_argument("--hide-names", action="store_true",
                    help="rename the images first, so that only pixels can match them")
    args = ap.parse_args()

    data = args.data.resolve()
    root = data.parent
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)

    # (split, file name) of every image, and its source photo.
    images = []
    for split in SPLITS:
        d = root / "images" / split
        if d.is_dir():
            images += [(split, p.name) for p in sorted(d.iterdir()) if p.is_file()]
    sources = {}
    for split, name in images:
        src = source_of(name)
        if src:
            sources.setdefault(src, set()).add(split)

    # A leak: an image whose source photo also has a version in an earlier split.
    truth = set()
    for split, name in images:
        src = source_of(name)
        earlier = SPLITS[: SPLITS.index(split)]
        if src and any(s in sources[src] for s in earlier):
            truth.add((split, name))

    lint_data = data
    shown = {(s, n): (s, n) for s, n in images}
    if args.hide_names:
        copy = work / "data"
        if copy.exists():
            shutil.rmtree(copy)
        rng = random.Random(0)
        order = list(images)
        rng.shuffle(order)
        shown = {}
        for i, (split, name) in enumerate(order):
            new = f"img{i:06d}{Path(name).suffix}"
            for kind, ext in (("images", None), ("labels", ".txt")):
                src = root / kind / split / (name if ext is None else Path(name).stem + ext)
                dst = copy / kind / split / (new if ext is None else Path(new).stem + ext)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_file():
                    link_or_copy(src, dst)
            shown[(split, new)] = (split, name)
        yaml_text = data.read_text(encoding="utf-8")
        yaml_text = re.sub(r"^path:.*$", "path: .", yaml_text, flags=re.M)
        lint_data = copy / "data.yaml"
        lint_data.write_text(yaml_text, encoding="utf-8")

    report, seconds = lint(args.labelint, lint_data)
    def image_of(path):
        parts = path.replace("\\", "/").split("/")
        key = (parts[-2], parts[-1])
        return shown.get(key, key)

    flagged = set()
    named = set()
    for issue in report["issues"]:
        if issue["rule"] == "split-leakage" and "file" in issue:
            flagged.add(image_of(issue["file"]))
        elif issue["rule"] == "same-source-in-splits":
            # The message ends with every file of the source, in parentheses.
            listed = issue["message"].split("from one photo (", 1)[1][:-1]
            named |= {image_of(p) for p in listed.split(", ")}

    # The rule names the training copies too; count the leaked ones.
    named = (named & truth) - flagged
    found = truth & (flagged | named)
    extra = sorted(flagged - truth)
    rows = [f"labelint {report.get('labelint', '?')}, `lint --deep` on `{root.name}`"
            + (" with the image names hidden" if args.hide_names else ""), "",
            "| Split | Images | Leaked (shared source photo) | Found |",
            "| --- | ---: | ---: | ---: |"]
    for split in SPLITS[1:]:
        n = sum(1 for s, _ in images if s == split)
        if n == 0:
            continue
        leaked = sum(1 for s, _ in truth if s == split)
        hit = sum(1 for s, _ in found if s == split)
        rows.append(f"| {split} | {n} | {leaked} | {hit} |")
    rate = f" ({len(found) / len(truth):.1%})" if truth else ""
    rows += ["", f"Found {len(found)} of {len(truth)} leaked images{rate}: "
             f"{len(found) - len(named)} as `split-leakage` and {len(named)} more as "
             "`same-source-in-splits`.",
             f"Flagged without a shared source name: {len(extra)} (check by eye).",
             f"Time: {seconds:.2f} s."]
    text = "\n".join(rows) + "\n"
    suffix = "-hidden" if args.hide_names else ""
    (work / f"results{suffix}.md").write_text(text, encoding="utf-8")
    (work / f"missed{suffix}.json").write_text(
        json.dumps(sorted(truth - found), indent=1), encoding="utf-8")
    (work / f"extra{suffix}.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
