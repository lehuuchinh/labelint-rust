# Semantic segmentation datasets

In semantic segmentation the label of an image is another image, its mask: every
pixel is the id of a class. labelint reads such datasets the way Ultralytics'
semantic task (`yolo26n-sem.pt`) does, so it reports the masks that task cannot
train on, or trains wrongly.

These mistakes are easy to miss. Ultralytics leaves an image with a bad mask out
of training and writes one line about it into a long log, and a mask of 0 and
255 it accepts, and learns nothing from.

## Layout

A `data.yaml` as for Ultralytics:

```yaml
path: my-data
train: images/train
val: images/val
masks_dir: masks        # images/train/a.jpg has the mask masks/train/a.png
names:
  0: road
  1: sidewalk
label_mapping:          # optional: what the values in the files stand for
  7: 0
  8: 1
  0: ignore_label
```

Without a `data.yaml`, labelint finds a folder of images and one of masks with
the same names: `images/` and `masks/` (or `annotations/`, as in ADE20K, or
`labels/`), with or without folders for the splits, `train/images/` and
`train/masks/`, or `img_dir/` and `ann_dir/`. Cityscapes works too: images in
`leftImg8bit/` and masks in `gtFine/`, named `_gtFine_labelTrainIds` or
`_gtFine_labelIds`; its `_gtFine_color` and `_gtFine_instanceIds` files are
ignored, along with the `train_extra` split whose masks are in `gtCoarse/`.
When no mask has the name of its image, labelint looks for one ending
that most of them share: `_mask`, `-mask`, `_seg`, `_segmentation` (ISIC),
`_label`, `_labels`, `_gt`, `_L` (CamVid) or `_P` (CamVid for fastai). Ultralytics takes only the same name, and so does
labelint when there is a `data.yaml`. The class names come from
`classes.txt`, `labels.txt`, `codes.txt` or `--classes`. Label files (`.txt`) go
before masks when a dataset has both; `--format masks` reads the masks then.

How pixels are read:

- 255 is left out of training. Any other value must be a class id, after
  `label_mapping`.
- With one class, 0 is the background and 1 the class.
- A palette PNG keeps its ids, whatever its colours. 16-bit masks work too.
- Without a `data.yaml`, a GIF is a mask too, as in Carvana, and its palette
  indexes are the ids. Ultralytics does not read GIF masks, so with a
  `data.yaml` labelint does not either.

## What lint checks

| Check | What goes wrong |
| --- | --- |
| `binary-mask-255` (error) | All masks hold only 0 and 255. 255 is ignored, so the object is never learned, and nothing says so. Write the object as 1, or add `label_mapping: {255: 1}`. A few such masks among good ones are a warning each. |
| `lossy-mask` (error) | The mask is a JPEG or lossy WebP file. Values near edges change, so classes appear that are not in the picture. |
| `color-mask` (error) | The mask is a colour picture. Ultralytics turns it into grey levels and takes those for class ids. |
| `class-out-of-range` (error) | A value is no class. The message names the values with the most pixels. Ultralytics skips the image, and PyTorch's cross-entropy stops with `Target 2 is out of bounds`. Many such values in one mask mean that it was resized with smoothing. Also a `label_mapping` to a class that does not exist. |
| `size-mismatch` (error) | The mask is smaller or larger than its image, or turned (often a phone photo with an EXIF orientation). Ultralytics skips the image. |
| `missing-label` (warning) | An image has no mask. Ultralytics skips it. |
| `missing-image` (error) | A mask has no image. |
| `parse-error` (error) | A mask cannot be decoded. |
| `empty-label` (note) | A mask holds only background, or only 255. |
| `unused-class`, `class-missing-in-split` (warning) | A class has no pixel in any mask, or in none of a validation or test split, where its IoU is undefined. |

`--deep` adds the checks of the images: corrupt files, duplicates, and copies in
both train and val.

Without a `data.yaml`, the first three are warnings, since your own training
code may turn the masks into class ids itself.

## Other commands

`labelint stats` counts the pixels of each class. On Ultralytics' cityscapes8:

```text
Classes
     id  name              images           pixels   share
      0  road                   8        6,303,541   40.2%
      1  sidewalk               8          843,168    5.4%
      2  building               8        3,920,413   25.0%
    ...
     17  motorcycle             2            1,790    0.0%
     18  bicycle                3            3,983    0.0%
Ignored (255): 1,089,691 pixels, 6.5% of all
```

`labelint split` gives every split its share of the classes and keeps related
images together. `labelint show` and the HTML report lay the mask over the image
in the colours of its classes, white where it is ignored and red where it is not
defined.

`convert` and `fix` do not work on masks. A mask does not say where one car ends
and the next begins, so there are no objects to write.

## How well it works

In a copy of Kvasir-SEG (1,000 images) with clean masks, labelint reports
nothing. With 20 mistakes of each of ten kinds planted in it, three times over,
it finds all 600 and raises no false alarm
([bench/README.md](../bench/README.md#mistakes-in-masks)).

The [original Kvasir-SEG](audits.md#kvasir-seg) has two of these problems in all
of its masks.
