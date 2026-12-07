# Benchmarks: how many problems labelint finds

These scripts measure labelint on datasets where the right answer is known,
so that each release can say what it finds, what it misses, and how often it
raises a false alarm. The datasets are not in the repository (their licenses
vary); the scripts work on any copy you download.

| Script | The truth comes from | Measures |
| --- | --- | --- |
| [`planted.py`](planted.py) | problems planted in a copy of a real YOLO dataset | every label and file rule, and leakage of copies changed in ten ways |
| [`roboflow.py`](roboflow.py) | Roboflow file names, which name the photo each image comes from | leakage of heavily augmented copies, with and without the names |

Both need Python 3 and Pillow (`pip install pillow`), and a labelint binary.

## Planted problems

```sh
python bench/planted.py --labelint target/release/labelint \
    --data datasets/african-wildlife/data.yaml --out bench-work/aw
```

The script lints the dataset as it is, copies it, plants 20 problems of each
kind in images that had no issue, lints the copy with `--deep`, and matches
the issues against what it planted. Issues that were already there do not
count; any other new issue is a false alarm.

labelint 0.6.0, with Ultralytics' african-wildlife (1,504 images) and
HomeObjects-3K (2,689 images) as the base, seed 0:

| Planted problem | Rule | african-wildlife | HomeObjects-3K |
| --- | --- | ---: | ---: |
| box past the image border | `box-out-of-bounds` | 20/20 | 20/20 |
| box copied on a second line | `duplicate-box` | 20/20 | 20/20 |
| box with zero width | `degenerate-box` | 20/20 | 20/20 |
| class id not in data.yaml | `class-out-of-range` | 20/20 | 20/20 |
| line in pixels instead of fractions | `not-normalized` | 20/20 | 20/20 |
| label file whose image is deleted | `missing-image` | 20/20 | 20/20 |
| image whose label file is deleted | `missing-label` | 20/20 | 20/20 |
| JPEG cut off at 60% | `corrupt-image` | 20/20 | 20/20 |
| train image copied into val, the same file | `split-leakage` | 20/20 | 20/20 |
| ... resized to half | `split-leakage` | 20/20 | 20/20 |
| ... saved again as JPEG quality 30 | `split-leakage` | 19/20 | 20/20 |
| ... 30% brighter | `split-leakage` | 19/20 | 14/20 |
| ... turned grey | `split-leakage` | 20/20 | 20/20 |
| ... mirrored | `split-leakage` | 20/20 | 20/20 |
| ... turned 90 degrees | `split-leakage` | 20/20 | 20/20 |
| ... blurred (radius 2) | `split-leakage` | 20/20 | 20/20 |
| ... 8% cut from every side | `split-leakage` | 0/20 | 0/20 |
| ... tilted 3 degrees | `split-leakage` | 3/20 | 2/20 |
| **False alarms** | | **0** | **0** |

Every label and file problem is found. Copies are found when the whole
picture is kept, even mirrored, turned, recoloured or recompressed, but not
when it is cropped or tilted: the perceptual hashes compare whole images.
That is what the planned image-embedding checks are for.

## Augmented copies in a Roboflow export

```sh
python bench/roboflow.py --labelint target/release/labelint \
    --data datasets/carparts-seg/data.yaml --out bench-work/carparts [--hide-names]
```

Roboflow names every exported image after its source photo
(`car10_jpg.rf.<hash>.jpg`). An image in val or test whose source photo also
has a version in an earlier split is a leak, whatever was done to the pixels.
labelint reads these names as well, so `--hide-names` links the images under
neutral names first, leaving only the pixels.

labelint 0.6.0 on Ultralytics' carparts-seg (3,156 train, 401 val, 276 test):

| | Leaked images | Found | Flagged without a shared source |
| --- | ---: | ---: | ---: |
| With the Roboflow names | 664 | 380 (57%) | 0 |
| Pixels only (`--hide-names`) | 664 | 28 (4%) | 0 |

These copies are cropped, turned, tilted and recoloured together, which
whole-image hashes do not survive. With the names, labelint finds the copies
whose pixels it can confirm. `labelint split` keeps all of them together, as
it groups by name without asking the pixels.

## Next datasets

Public datasets whose errors were checked by people, for the checks on the
roadmap:

- [ciFAIR](https://cvjena.github.io/cifair): the CIFAR-10 and CIFAR-100 test
  images that have a near-copy in train (3.3% and 10%), for leakage in
  classification datasets.
- [Pervasive label errors](https://github.com/cleanlab/label-errors): wrong
  labels confirmed by people in the test sets of CIFAR, ImageNet and others,
  for checks of labels that look like another class.
- Re-annotations of detection benchmarks, such as
  [COCO-ReM](https://arxiv.org/abs/2403.18819) and the
  [2026 re-annotation of COCO, VOC, Cityscapes and KITTI](https://arxiv.org/abs/2609.21822),
  where most errors are missing boxes, for `--predictions` and model review.
