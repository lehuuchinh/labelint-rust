"""Plant mistakes in masks of a semantic segmentation dataset and score labelint.

    python bench/planted_masks.py --labelint target/release/labelint \\
        --images Kvasir-SEG/images --masks Kvasir-SEG/masks \\
        --out bench-work/kvasir

The script takes a folder of images and one of masks with the same names, for
one kind of object: a mask pixel above 127 is the object. It writes a clean
copy in Ultralytics' layout, with masks of 0 and 1 as PNG and every fifth image
in val, and lints it: whatever is reported there is in the images themselves.
Then it plants mistakes, each in an image of its own, and lints again:

- missing: the mask is deleted;
- orphan: a mask is added that no image has;
- half: the mask has half the size of the image;
- turned: the mask is turned by 90 degrees (images that are not square);
- wrong id: the object is 2 in a dataset whose only class is 1;
- smoothed: the mask was resized with smoothing, which mixes 0 and 255;
- 0 and 255: the object is 255, which trainers ignore;
- jpeg: the mask is a JPEG file;
- colour: the mask is a red and black picture;
- cut short: the second half of the file is missing.

A mistake counts as found when an issue of the expected rule points at its
file. Any other issue that the clean copy does not have is a false alarm.

Needs Python 3 with numpy and Pillow.
"""

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {
    "missing": "missing-label",
    "orphan": "missing-image",
    "half": "size-mismatch",
    "turned": "size-mismatch",
    "wrong id": "class-out-of-range",
    "smoothed": "class-out-of-range",
    "0 and 255": "binary-mask-255",
    "jpeg": "lossy-mask",
    "colour": "color-mask",
    "cut short": "parse-error",
}


def lint(labelint, path):
    out = subprocess.run(
        [labelint, "lint", str(path / "data.yaml"), "--output", "json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if out.returncode not in (0, 1):
        raise SystemExit(f"labelint failed: {out.stderr}")
    issues = json.loads(out.stdout)["issues"]
    root = path.resolve().as_posix() + "/"
    return [(i["rule"], i.get("file", "").replace(root, "")) for i in issues]


def clean_copy(args, out):
    """Writes the dataset with masks of 0 and 1; gives the names per split."""
    names = {"train": [], "val": []}
    masks = {p.stem: p for p in args.masks.iterdir()}
    images = sorted(p for p in args.images.iterdir() if p.stem in masks)
    for n, image in enumerate(images[: args.limit or None]):
        split = "val" if n % 5 == 4 else "train"
        for kind in ("images", "masks"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(image, out / "images" / split / image.name)
        grey = np.asarray(Image.open(masks[image.stem]).convert("L"))
        Image.fromarray((grey > 127).astype(np.uint8)).save(
            out / "masks" / split / f"{image.stem}.png"
        )
        names[split].append(image.stem)
    (out / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames: [object]\n"
    )
    return names


def plant(kind, path):
    """Makes one mistake in the mask at `path`; gives the file to look for."""
    if kind == "missing":
        path.unlink()
        # Reported on the image.
        folder = path.parents[2] / "images" / path.parent.name
        return next(folder.glob(path.stem + ".*"))
    if kind == "orphan":
        extra = path.with_name(f"extra_{path.name}")
        shutil.copy(path, extra)
        return extra
    if kind == "cut short":
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 2])
        return path
    mask = np.asarray(Image.open(path))
    height, width = mask.shape
    grey = Image.fromarray(mask * 255)
    small = (max(width // 2, 1), max(height // 2, 1))
    if kind == "half":
        Image.fromarray(mask).resize(small, Image.NEAREST).save(path)
    elif kind == "turned":
        Image.fromarray(np.rot90(mask)).save(path)
    elif kind == "wrong id":
        Image.fromarray(mask * 2).save(path)
    elif kind == "smoothed":
        grey.resize(small, Image.BILINEAR).resize((width, height), Image.BILINEAR).save(path)
    elif kind == "0 and 255":
        grey.save(path)
    elif kind == "jpeg":
        path.unlink()
        path = path.with_suffix(".jpg")
        grey.save(path, quality=90)
    elif kind == "colour":
        red = np.zeros((height, width, 3), np.uint8)
        red[..., 0] = mask * 128
        Image.fromarray(red).save(path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelint", required=True)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="work directory")
    ap.add_argument("--per-kind", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="use this many images")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    base = args.out / "clean"
    names = clean_copy(args, base)
    before = lint(args.labelint, base)
    total = sum(map(len, names.values()))
    print(f"{total} images; issues in the clean copy: {len(before)}")
    for issue in before[:10]:
        print("  ", *issue)

    copy = args.out / "planted"
    shutil.copytree(base, copy)
    rng = random.Random(args.seed)
    free = [(split, n) for split, ns in names.items() for n in ns]
    rng.shuffle(free)
    planted = []
    for kind, rule in KINDS.items():
        n = 0
        for split, name in list(free):
            path = copy / "masks" / split / f"{name}.png"
            mask = np.asarray(Image.open(path))
            # Mistakes that need an object, or a shape that turning changes.
            if not mask.any() or (kind == "turned" and mask.shape[0] == mask.shape[1]):
                continue
            free.remove((split, name))
            file = plant(kind, path).resolve().as_posix()
            planted.append((kind, rule, file.replace(copy.resolve().as_posix() + "/", "")))
            n += 1
            if n == args.per_kind:
                break
    after = lint(args.labelint, copy)

    print("| Planted mistake | Rule | Found |")
    print("| --- | --- | ---: |")
    claimed = set()
    for kind, rule in KINDS.items():
        files = [f for k, _, f in planted if k == kind]
        found = [f for f in files if (rule, f) in after]
        claimed.update((rule, f) for f in found)
        print(f"| {kind} | `{rule}` | {len(found)}/{len(files)} |")
    false = [i for i in after if i not in claimed and i not in before]
    print(f"false alarms: {len(false)}")
    for issue in false[:20]:
        print("  ", *issue)


if __name__ == "__main__":
    main()
