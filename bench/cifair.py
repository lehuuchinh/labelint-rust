"""Score leakage detection on CIFAR-10 and CIFAR-100 against ciFAIR.

Usage:
    python bench/cifair.py --labelint PATH/TO/labelint --cifar10 DIR \
        --cifar100 DIR --hf DIR --cifair DIR --out WORK_DIR

ciFAIR (Barz & Denzler, "Do We Train on Test Data? Purging CIFAR of
Near-Duplicates", J. Imaging 2020, https://cvjena.github.io/cifair) lists,
for every CIFAR test image with a near-copy in the training set, the test
index, the train index and a judgment made by hand: 0 exact duplicate,
1 near-duplicate (the same shot, processed differently), 2 very similar (a
different shot).

labelint reads CIFAR as class folders (Ultralytics' copies: train/<class>/
and test/<class>/ PNGs), which do not keep CIFAR's order. So every PNG is
matched by its pixels to its index in Hugging Face's copy of CIFAR
(uoft-cs/cifar10 and uoft-cs/cifar100, one parquet file per split, saved as
<HF>/cifar10-train.parquet and so on). That copy keeps CIFAR's order, except
for CIFAR-10's five train batches, which it holds in archive order;
toronto_order() puts them back, and check_order() fails unless ciFAIR's
same-shot pairs really look alike.

Every ciFAIR pair of the same shot is sorted by how the two 32x32 images
differ (aligned, moved by up to 4 pixels, mirrored, or more: cropped or
zoomed), and the script counts the test images labelint reports as
`split-leakage`. Test images reported but not in ciFAIR are listed with both
images saved side by side in WORK_DIR/extra/, to be checked by eye: ciFAIR
is not complete. Results go to WORK_DIR/results.md and standard output.

Needs Python 3 with numpy, pyarrow and Pillow.
"""
import argparse
import hashlib
import io
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SETS = {
    "cifar10": dict(label="label", dups="duplicates_cifar10.csv"),
    "cifar100": dict(label="fine_label", dups="duplicates_cifar100.csv"),
}
KINDS = (
    ("same", "nearly identical, aligned"),
    ("shift", "moved by 1 to 4 pixels"),
    ("other", "cropped or zoomed"),
    ("mirror", "mirrored"),
)


def read_split(hf, name, split, label):
    """Class names, labels and planar RGB bytes of every image, in CIFAR's order."""
    table = pq.read_table(hf / f"{name}-{split}.parquet")
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"][label]["names"]
    # Hugging Face's CIFAR-100 card names class 45 "cra"; CIFAR calls it "crab".
    names = ["crab" if n == "cra" else n for n in names]
    labels = np.array(table.column(label).to_pylist())
    pixels = np.stack([
        np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("RGB"), np.uint8)
        .transpose(2, 0, 1).reshape(-1)
        for img in table.column("img").to_pylist()
    ])
    return names, labels, pixels


def key(planar):
    return hashlib.md5(planar.tobytes()).hexdigest()


def map_folder(folder, names, originals):
    """{relative path: [original indices]} for both splits, matched by pixels."""
    out = {}
    for split in ("train", "test"):
        labels, pixels = originals[split]
        by_key = defaultdict(list)
        for i, row in enumerate(pixels):
            by_key[key(row)].append(i)
        missing = 0
        for png in sorted((folder / split).rglob("*.png")):
            a = np.asarray(Image.open(png).convert("RGB"), np.uint8)
            planar = a.transpose(2, 0, 1).reshape(-1)
            idx = [i for i in by_key.get(key(planar), [])
                   if names[labels[i]] == png.parent.name]
            if not idx:
                missing += 1
                continue
            out[png.relative_to(folder).as_posix()] = idx
        mapped = sum(1 for k in out if k.startswith(split + "/"))
        print(f"  {split}: {len(labels)} originals, mapped {mapped}, unmatched {missing}")
        assert missing == 0 and mapped == len(labels), "the folder is not CIFAR as published"
    return out


def load_dups(path):
    rows = path.read_text().strip().splitlines()[1:]
    return [(int(t), int(r), float(d), int(j)) for t, r, d, j in (row.split(",") for row in rows)]


def gray(planar):
    rgb = planar.reshape(3, 32, 32).astype(np.float64)
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def best_shift(a, b, r=4):
    """Highest correlation over shifts of up to r pixels (overlap only)."""
    best = corr(a, b)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == dy == 0:
                continue
            ya, yb = (slice(dy, 32), slice(0, 32 - dy)) if dy >= 0 else (slice(0, 32 + dy), slice(-dy, 32))
            xa, xb = (slice(dx, 32), slice(0, 32 - dx)) if dx >= 0 else (slice(0, 32 + dx), slice(-dx, 32))
            best = max(best, corr(a[ya, xa], b[yb, xb]))
    return best


def how_it_differs(test_px, train_px):
    """Aligned, mirrored, moved, or more (cropped or zoomed)."""
    a, b = gray(test_px), gray(train_px)
    direct = corr(a, b)
    if direct >= 0.9:
        return "same"
    mirror = max(corr(a, b[:, ::-1]), best_shift(a, b[:, ::-1]))
    shift = best_shift(a, b)
    if mirror >= 0.9 and mirror > max(direct, shift):
        return "mirror"
    return "shift" if shift >= 0.9 else "other"


def toronto_order(train, test, dups, block=10000):
    """Hugging Face built CIFAR-10's train split from the archive in member
    order (data_batch_4, 3, 2, 5, 1), not in batch order. Find which block of
    10,000 holds each original batch: the one where ciFAIR's pairs from that
    batch look alike. Returns train reordered as data_batch_1..5."""
    labels, pixels = train
    n = len(pixels) // block
    order = []
    for b in range(n):
        rows = [(t, r % block) for t, r, d, j in dups if r // block == b and j < 2]
        means = [np.mean([corr(gray(test[1][t]), gray(pixels[k * block + o])) for t, o in rows])
                 for k in range(n)]
        best = int(np.argmax(means))
        assert means[best] > 0.6 and sorted(means)[-2] < 0.3, "no clear block"
        order.append(best)
    assert sorted(order) == list(range(n))
    idx = np.concatenate([np.arange(k * block, (k + 1) * block) for k in order])
    return labels[idx], pixels[idx]


def check_order(originals, dups):
    """ciFAIR's same-shot pairs must look alike, or the indices are wrong."""
    sims = [max(corr(gray(originals["test"][1][t]), gray(originals["train"][1][r])),
                best_shift(gray(originals["test"][1][t]), gray(originals["train"][1][r])))
            for t, r, d, j in dups if j < 2]
    assert float(np.median(sims)) > 0.8, "the indices do not match ciFAIR's"


def rel(path, folder):
    s = str(path).replace("\\", "/")
    return s.split(folder.as_posix().rstrip("/") + "/", 1)[-1]


def side_by_side(a, b, path):
    pair = Image.new("RGB", (2 * 128 + 4, 128), "white")
    for i, planar in enumerate((a, b)):
        img = Image.fromarray(planar.reshape(3, 32, 32).transpose(1, 2, 0))
        pair.paste(img.resize((128, 128), Image.NEAREST), (i * 132, 0))
    pair.save(path)


def score(name, folder, args):
    cfg = SETS[name]
    print(name)
    originals = {}
    for split in ("train", "test"):
        names, labels, pixels = read_split(args.hf, name, split, cfg["label"])
        originals[split] = (labels, pixels)
    dups = load_dups(args.cifair / cfg["dups"])
    if name == "cifar10":
        originals["train"] = toronto_order(originals["train"], originals["test"], dups)
    check_order(originals, dups)
    mapping = map_folder(folder, names, originals)

    t0 = time.time()
    run = subprocess.run([str(args.labelint), "lint", str(folder), "--deep", "--output", "json"],
                         capture_output=True, text=True, encoding="utf-8")
    seconds = time.time() - t0
    report = json.loads(run.stdout)
    (args.out / f"{name}.lint.json").write_text(run.stdout, encoding="utf-8")

    said = {}
    for issue in report["issues"]:
        if issue["rule"] != "split-leakage" or "other_image" not in issue:
            continue
        a, b = rel(issue["image"], folder), rel(issue["other_image"], folder)
        if a.startswith("test/") and b.startswith("train/"):
            said[a] = b
    inv = {"train": {}, "test": {}}
    for f, idx in mapping.items():
        for i in idx:
            inv[f.split("/")[0]][i] = f

    kinds = defaultdict(lambda: [0, 0])
    similar = [0, 0]
    truth = set()
    for t, r, d, j in dups:
        tf = inv["test"][t]
        truth.add(tf)
        if j == 2:
            similar[0] += 1
            similar[1] += tf in said
            continue
        kind = how_it_differs(originals["test"][1][t], originals["train"][1][r])
        kinds[kind][0] += 1
        kinds[kind][1] += tf in said

    extra_dir = args.out / "extra"
    extra_dir.mkdir(exist_ok=True)
    extra = sorted(set(said) - truth)
    for f in extra:
        t, r = mapping[f][0], mapping[said[f]][0]
        side_by_side(originals["test"][1][t], originals["train"][1][r],
                     extra_dir / f"{name}-test{t}-train{r}.png")
    return {
        "images": report["summary"]["images"],
        "seconds": seconds,
        "cifair": len(truth),
        "found": len(truth & set(said)),
        "kinds": {k: v for k, v in kinds.items()},
        "similar": similar,
        "extra": len(extra),
        "labelint": report["labelint"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labelint", required=True, type=Path)
    ap.add_argument("--cifar10", type=Path, help="class folders with train/ and test/")
    ap.add_argument("--cifar100", type=Path, help="class folders with train/ and test/")
    ap.add_argument("--hf", required=True, type=Path, help="Hugging Face parquet files")
    ap.add_argument("--cifair", required=True, type=Path, help="ciFAIR's duplicates_*.csv")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {name: score(name, getattr(args, name), args)
               for name in SETS if getattr(args, name)}

    version = next(iter(results.values()))["labelint"]
    names = list(results)
    lines = [f"labelint {version}, `lint --deep`, test images reported as `split-leakage`",
             "against the ciFAIR list", "",
             "| How the test image differs from its training copy | "
             + " | ".join(names) + " |",
             "| --- | " + " | ".join("---:" for _ in names) + " |"]
    for k, label in KINDS:
        cells = [f"{r['kinds'].get(k, [0, 0])[1]}/{r['kinds'].get(k, [0, 0])[0]}" for r in results.values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("| a different shot of the same scene (\"very similar\") | "
                 + " | ".join(f"{r['similar'][1]}/{r['similar'][0]}" for r in results.values()) + " |")
    lines.append("| **all test images in ciFAIR** | "
                 + " | ".join(f"**{r['found']}/{r['cifair']}**" for r in results.values()) + " |")
    lines.append("| reported, not in ciFAIR (check by eye) | "
                 + " | ".join(str(r["extra"]) for r in results.values()) + " |")
    lines.append("| time | " + " | ".join(f"{r['seconds']:.1f} s" for r in results.values()) + " |")
    text = "\n".join(lines) + "\n"
    (args.out / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
