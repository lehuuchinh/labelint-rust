# Class-folder datasets

Use class folders for image classification with torchvision's `ImageFolder`
or Ultralytics classify. The folder name is the class; no separate label file
is needed.

To see it on a real dataset, run the notebook
[examples/classification.ipynb](../examples/classification.ipynb)
([open it in Colab](https://colab.research.google.com/github/lehuuchinh/labelint-rust/blob/main/examples/classification.ipynb)).
It lints Imagenette with one leak planted in it, shows the leaked pair, and makes
a clean split that `ImageFolder` loads.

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
| `class-folders-differ` | `val/` has no `dog/` folder, so torchvision numbers `fox` 1 in `val` and 2 in `train`. |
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

## Find images in the wrong folder

A model that did not train on an image is often right when it is sure that the
image belongs to another class. Give `lint` a CSV file with the probability of
every class for every image:

```csv
image,cat,dog,fox
train/cat/0001.jpg,0.97,0.02,0.01
train/cat/0002.jpg,0.01,0.98,0.01
```

```console
$ labelint lint pets --predictions probs.csv
warning[wrong-class]: labelled `cat`, but the model sees `dog` (confidence 0.98, and 0.01 for `cat`)
  --> pets/train/cat/0002.jpg
```

- The columns have the names of the class folders, in any order. The values are
  probabilities, so apply softmax to the model's outputs. A file with one row
  per prediction works too, with the columns `image`, `class` and
  `confidence`.
- `image` is a file name or a path. A path is compared from its end, so a file
  written on another computer works, and `cat/0001.jpg` is never taken for
  `dog/0001.jpg`.
- An image is reported when the model is sure of another class: at least
  `--pred-conf` (default 0.5), at least as sure as it is on average about the
  images labelled with that class, and ten times as sure as of the label. The
  second limit comes from confident learning (Northcutt et al., 2021).
- The least likely labels come first, so begin at the top. The model can be the
  one that is wrong, and the further down the list, the more often it is.
- `-o html --output-file review.html` shows the images.

Use predictions from a model that did not train on the images it checks,
because a model repeats the mistakes it has learned. For the training images
that means cross-validation: split them into folds, and let a model that
trained on the other folds predict each one. With PyTorch, this writes the
file for an `ImageFolder`, where `probs` has the softmax outputs in the order
of the dataset:

```python
import csv

with open("probs.csv", "w", newline="", encoding="utf-8") as f:
    out = csv.writer(f)
    out.writerow(["image", *dataset.classes])
    for (path, _), p in zip(dataset.samples, probs.tolist()):
        out.writerow([path, *p])
```

How well this works depends on the model. I moved 600 of the 60,000 images of
CIFAR-10 to a wrong folder and cross-validated a small network that agrees
with 83% of the labels:

| Wrong folder | Reported | Planted mistakes found | In the first 100 |
| --- | --- | --- | --- |
| any other class | 1,420 | 407 of 600 | 99 |
| the most similar class, such as cat and dog | 1,391 | 359 of 600 | 81 |

Among the others are mistakes of CIFAR-10 itself, such as a green frog in
`cat`.

`--predictions` also takes the `labels` folder of Ultralytics
`yolo classify predict save_txt=True`. Those files have the name of the image
without its folder, so labelint skips the images whose name is in several
class folders, and says how many.

### Without a trained model

`--embed` needs no predictions. It compares the images with each other, using
DINOv2, a vision model that was trained without labels:

```console
$ hf download facebook/dinov2-small model.safetensors   # once, 88 MB
$ labelint lint caltech-101 --embed
warning[suspect-class]: labelled `BACKGROUND_Google`, but looks like `umbrella`: 20 of the 20 most similar images have that label
  --> caltech-101/BACKGROUND_Google/image_0334.jpg
```

In Caltech-101 (9,144 images) it reports 41. Among them are a helicopter, an
umbrella and a laptop in the folder for everything else, a cougar from head to
tail in `cougar_face`, and three Windsor chairs in `chair`. That took 2 minutes
and 42 seconds on the CPU of a laptop.

With the same 600 planted mistakes in CIFAR-10 as above, it finds more of them
and reports fewer other images:

| Wrong folder | Reported | Planted mistakes found | In the first 100 |
| --- | --- | --- | --- |
| any other class | 781 | 545 of 600 | 89 |
| the most similar class, such as cat and dog | 776 | 528 of 600 | 93 |

The other images near the top are mostly seaplanes on the water, which look
like ships. Among the rest are mistakes of CIFAR-10 itself, such as a horse and
a kitten in `dog`. The 60,000 images took 16 to 19 minutes.

DINOv2 learned from photos of everyday things. On pictures of another kind,
such as X-rays, it may tell the classes apart less well; I have not measured
that. The [README](../README.md#find-wrong-labels-without-a-trained-model) says
how labelint decides and what it leaves out.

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
