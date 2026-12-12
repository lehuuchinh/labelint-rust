# Class-folder datasets

Use class folders for image classification with torchvision's `ImageFolder`
or Ultralytics classify. The folder name is the class; no separate label file
is needed.

## Layout

Use `<split>/<class>/<image>` for split data, or `<class>/<image>` without
splits. The recognized split folder names are `train`, `val`, `valid`,
`validation`, and `test`. Images in subfolders still belong to the enclosing
class. labelint assigns class IDs in sorted folder-name order. If auto-detection
doesn't recognize your layout, pass `--format imagefolder`.

## What lint checks

| Check | Example |
| --- | --- |
| `hidden-class-folder` | `train/.ipynb_checkpoints/` looks like a class to torchvision. |
| `empty-class-folder` | `train/dog/` contains no images torchvision can load. |
| `ignored-image-file` | `train/dog/clip.gif` has an extension torchvision skips. |
| `missing-label` | `train/unfiled.png` is directly in the split, not in a class folder. |
| `unused-class` | The class `dog` is defined by a folder, but no loaded image is assigned to it anywhere. |

Run `labelint lint DATASET --deep` to compare image contents. It can find
`duplicate-image` copies or near-copies in one split, `split-leakage` when the
same or a near-identical image appears under different splits, and `conflicting-labels` when
matching images are assigned to different classes.

`labelint stats DATASET` shows image counts by class and split and the share
of labeled images for each class. The class balance line compares the largest
and smallest classes with images when at least two such classes exist.

## Make a new split

`labelint split` copies the images into a new directory, because torchvision
and Ultralytics read class folders and not lists of images:

```console
$ labelint split caltech101 --ratios 0.8,0.1,0.1 --out caltech101-split
Kept 665 images together in 265 groups (largest: 25 images)
train        7,310 images   102 classes  -> caltech101-split/train
val            917 images   102 classes  -> caltech101-split/val
test           917 images   102 classes  -> caltech101-split/test
```

- Each split gets its share of every class, and near-identical images stay in
  one split. `--seed` makes another split, and `--group-by` keeps together
  images whose names belong together, such as the photos of one patient.
- Existing splits are joined and split again. If two images then have the same
  name in one class folder, the old split goes in front of the second name:
  `val_0001.jpg`.
- Every split gets a folder for every class, even an empty one. torchvision and
  Ultralytics number the classes of a split by its sorted folder names, so a
  missing folder would give the same id to another class. `split` names the
  classes that a split has no image of. torchvision loads such a split with
  `ImageFolder(..., allow_empty=True)`.
- The old dataset is not changed, and `--out` must be a new or empty directory
  outside it.

## Try it on five handwritten digits

Export a tiny subset of the public [Optical Recognition of Handwritten Digits
dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
With scikit-learn and Pillow installed, run this Python snippet in a directory
without an existing `digits-sample` folder. The images are doubled to 16×16
pixels so they pass the minimum image-size check:

```python
from pathlib import Path

from PIL import Image
from sklearn.datasets import load_digits

digits = load_digits()
root = Path("digits-sample")
root.mkdir()
for label, train_count in [(0, 2), (1, 1)]:
    indices = [i for i, target in enumerate(digits.target) if target == label]
    batches = [("train", indices[:train_count]), ("val", indices[train_count:train_count + 1])]
    for split, selected in batches:
        folder = root / split / str(label)
        folder.mkdir(parents=True)
        for i in selected:
            image = Image.fromarray((digits.images[i] * 15).astype("uint8"))
            image.resize((16, 16), Image.Resampling.NEAREST).save(folder / f"{i}.png")
```

Run `labelint lint digits-sample` to check the layout, then run
`labelint stats digits-sample`. It reports five images: class `0` has two in
`train` and one in `val`; class `1` has one in each split. The balance line
is:

```text
class balance: largest `0` 3 images, smallest `1` 2 images (1.5x)
```
