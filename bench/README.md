# Benchmarks: how many problems labelint finds

These scripts measure labelint on datasets where the right answer is known,
so that each release can say what it finds, what it misses, and how often it
raises a false alarm. The datasets are not in the repository (their licenses
vary); the scripts work on any copy you download.

| Script | The truth comes from | Measures |
| --- | --- | --- |
| [`planted.py`](planted.py) | problems planted in a copy of a real YOLO dataset | every label and file rule, and leakage of copies changed in ten ways |
| [`roboflow.py`](roboflow.py) | Roboflow file names, which name the photo each image comes from | leakage of heavily augmented copies, with and without the names |
| [`cifair.py`](cifair.py) | ciFAIR, the CIFAR test images that people found to have a copy in train | leakage in classification datasets: copies moved, cropped, zoomed or mirrored |
| [`planted_classes.py`](planted_classes.py) | problems planted in a copy of a class-folder dataset | the checks of class folders, and leakage of copies resized or saved again |
| [`planted_masks.py`](planted_masks.py) | mistakes planted in a copy of a dataset of masks | the checks of masks for semantic segmentation |
| [`tracks.py`](tracks.py) | mistakes planted in a copy of MOT ground truth | the track rules: swapped ids, boxes out of place or of the wrong size, ids given twice, class changes |

All need Python 3 and a labelint binary. All but `tracks.py` also need Pillow
(`pip install pillow`), `planted_masks.py` and `cifair.py` numpy, and
`cifair.py` pyarrow.

## Planted problems

```sh
python bench/planted.py --labelint target/release/labelint \
    --data datasets/african-wildlife/data.yaml --out bench-work/aw
```

The script lints the dataset as it is, copies it, plants 20 problems of each
kind in images that had no issue, lints the copy with `--deep`, and matches
the issues against what it planted. Issues that were already there do not
count; any other new issue is a false alarm.

labelint 0.10.0, with Ultralytics' african-wildlife (1,504 images) and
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
| ... saved again as JPEG quality 30 | `split-leakage` | 20/20 | 20/20 |
| ... 30% brighter | `split-leakage` | 20/20 | 16/20 |
| ... turned grey | `split-leakage` | 20/20 | 20/20 |
| ... mirrored | `split-leakage` | 20/20 | 20/20 |
| ... turned 90 degrees | `split-leakage` | 20/20 | 20/20 |
| ... blurred (radius 2) | `split-leakage` | 20/20 | 20/20 |
| ... 8% cut from every side | `split-leakage` | 15/20 | 12/20 |
| ... tilted 3 degrees | `split-leakage` | 14/20 | 13/20 |
| **False alarms** | | **0** | **0** |

Every label and file problem is found. Copies are found when the whole
picture is kept, even mirrored, turned, recoloured or recompressed. Copies cut
or tilted a little are found when their pixels still match at one of the
shifts and zooms tried; heavier crops and tilts are what the planned
image-embedding checks are for.

## Planted problems in class folders

```sh
python bench/planted_classes.py --labelint target/release/labelint \
    --data datasets/imagenette2-160 --out bench-work/imagenette
```

The same idea for `<split>/<class>/<image>` datasets, by @sumitkhond111-del
(#164). On [Imagenette 160](https://github.com/fastai/imagenette) (13,394
images), seed 0, with `--deep`, the same with labelint 0.15.0 and with `main`
after `class-folders-differ` (#72):

| Planted problem | Rule | Planted | Found |
| --- | --- | ---: | ---: |
| training image copied into the same class of val | `split-leakage` | 20 | 20 |
| ... resized to half | `split-leakage` | 20 | 20 |
| ... saved again as JPEG quality 30 | `split-leakage` | 20 | 20 |
| image copied into another class of the same split | `conflicting-labels` | 20 | 20 |
| JPEG cut off at 60% | `corrupt-image` | 20 | 20 |
| image moved out of its class folder | `missing-label` | 20 | 20 |
| class folder without images | `empty-class-folder` | 20 | 20 |
| `.gif` copy of an image | `ignored-image-file` | 20 | 20 |

160 of 160, with no false alarm, in 11 seconds on the copy. The planted empty
folders are also classes without images (`unused-class`), and a folder in one
split only (`class-folders-differ`); the script does not count those as false
alarms.

## Mistakes in tracks

```sh
python bench/tracks.py --labelint target/release/labelint \
    --mot MOT17/train --out bench-work/mot17 --per-kind 40 --seed 0
```

The script needs only the labels: `MOT17Labels.zip` (10 MB) and
`MOT20Labels.zip` (19 MB) from motchallenge.net. It copies `seqinfo.ini` and
`gt/` of every video, lints the copy, plants mistakes in long pedestrian
tracks, one per track, and lints again. A mistake counts as found when a track
rule reports one of the lines it changed; any other new track issue is a false
alarm. MOT17 has each video three times (`-DPM`, `-FRCNN`, `-SDP`) with the
same ground truth; the numbers use the `-SDP` copies.

labelint with `track-gap` (#232), 40 of each kind, seeds 0, 1 and 2 added up:

| Planted mistake | Rule | MOT17 (7 videos) | MOT20 (4 videos) |
| --- | --- | ---: | ---: |
| two tracks trade ids from one frame on | `track-jump` | 114/120 | 120/120 |
| ... people less than one box size apart | | 12/18 | 3/3 |
| ... one to two sizes apart | | 22/22 | 11/11 |
| ... two or more sizes apart | | 80/80 | 106/106 |
| one box moved by 1 to 3 times its size | `track-jump` | 118/120 | 120/120 |
| one box 2.5 to 4 times larger or smaller | `track-jump` | 120/120 | 120/120 |
| another box in the frame given the id | `repeated-track-id` | 120/120 | 120/120 |
| the track is `static_person` from one frame on | `track-class-change` | 120/120 | 120/120 |
| 1 to 3 boxes in the middle of a track left out | `track-gap` | 120/120 | 120/120 |
| **False alarms** | | **0** | **0** |

Before planting, the track rules report nothing. Two people who walk close
together and trade ids take a step that looks like walking, and is not
reported. The other rules find real mistakes in the ground truth: in MOT17-05,
tracks 28 and 29 cover one person in frames 274 and 275, and in MOT20 five
pairs of tracks do, in 20 frames: 32 and 33, 176 and 177 in MOT20-02, and
132 and 233, 544 and 552, 460 and 726 (15 frames between 2501 and 2616) in
MOT20-05. In MOT17, track 45 goes on for two frames after it has left the
picture, and an `occluder_on_ground` lies outside it.

## Mistakes in masks

```sh
python bench/planted_masks.py --labelint target/release/labelint \
    --images Kvasir-SEG/images --masks Kvasir-SEG/masks \
    --out bench-work/kvasir --per-kind 20 --seed 0
```

[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (46 MB) has 1,000 images of
polyps, each with a mask. The script writes the masks as PNG files of 0 and 1,
with a `data.yaml` for Ultralytics, lints that copy, and plants mistakes, each in
the mask of another image.

20 of each kind, seeds 0, 1 and 2 added up:

| Planted mistake | Rule | Found |
| --- | --- | ---: |
| the mask is deleted | `missing-label` | 60/60 |
| a mask that no image has | `missing-image` | 60/60 |
| the mask has half the size of the image | `size-mismatch` | 60/60 |
| the mask is turned by 90 degrees | `size-mismatch` | 60/60 |
| the object is 2, where the only class is 1 | `class-out-of-range` | 60/60 |
| the mask was resized with smoothing | `class-out-of-range` | 60/60 |
| the object is 255 | `binary-mask-255` | 60/60 |
| the mask is a JPEG file | `lossy-mask` | 60/60 |
| the mask is a red and black picture | `color-mask` | 60/60 |
| the second half of the file is missing | `parse-error` | 60/60 |
| **False alarms** | | **0** |

Before planting, labelint reports nothing in the 1,000 clean masks.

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

labelint on Ultralytics' carparts-seg (3,156 train, 401 val, 276 test), main
after #117:

| | Leaked images | Found | Flagged without a shared source |
| --- | ---: | ---: | ---: |
| With the Roboflow names | 664 | 664 (100%) | 0 |
| Pixels only (`--hide-names`) | 664 | 92 (14%) | 0 |

With the names, 391 of the 664 are reported as `split-leakage`, because their
pixels match once moved or tilted, and the other 273 as
`same-source-in-splits`, from the names alone (0.10.0 found the 391). These
copies are cropped, turned, tilted and recoloured together, which whole-image
hashes do not survive, and the search for moved copies finds only the lighter
ones. `labelint split` keeps all of them together, as it groups by name too.

## Copies of training images in CIFAR's test sets

```sh
python bench/cifair.py --labelint target/release/labelint \
    --cifar10 datasets/cifar10 --cifar100 datasets/cifar100 \
    --hf hf-cifar --cifair cifair-meta --out bench-work/cifair
```

[ciFAIR](https://cvjena.github.io/cifair) (Barz & Denzler, J. Imaging 2020)
lists every CIFAR-10 and CIFAR-100 test image that has a near-copy in the
training set, checked by hand: download `duplicates_cifar10.csv` and
`duplicates_cifar100.csv` from its repository's `meta/` folder. labelint reads
CIFAR as class folders, as Ultralytics ships it (`cifar10.zip`,
`cifar100.zip`), which do not keep CIFAR's image order. The script matches
every PNG by its pixels to Hugging Face's copy of CIFAR, which does
(`uoft-cs/cifar10` and `uoft-cs/cifar100`; save each split's parquet file as
`<hf>/cifar10-train.parquet`, `<hf>/cifar10-test.parquet` and so on).

It sorts ciFAIR's pairs of the same shot by how the two 32 x 32 images differ
and counts the test images labelint reports as `split-leakage`. Test images
it reports that ciFAIR does not list are saved side by side in `extra/`:
ciFAIR is not complete, so look at them before calling them false alarms.

labelint 0.9.0 → 0.10.0, test images reported as `split-leakage`:

| How the test image differs from its training copy | CIFAR-10 | CIFAR-100 |
| --- | ---: | ---: |
| nearly identical, aligned | 41 → 102 of 111 | 89 → 169 of 204 |
| moved by 1 to 4 pixels | 2 → 51 of 63 | 4 → 62 of 107 |
| cropped or zoomed | 6 → 34 of 75 | 5 → 89 of 289 |
| mirrored | none in the list | 1 → 15 of 21 |
| a different shot of the same scene ("very similar") | 0 → 9 of 37 | 5 → 28 of 270 |
| **all test images in ciFAIR** | **49 → 196 of 286** | **104 → 363 of 891** |
| reported, not in ciFAIR | 23 → 179 | 6 → 32 |

I looked at every pair that 0.10.0 reports and ciFAIR does not list: all 179
in CIFAR-10 and 30 of the 32 in CIFAR-100 show the same photo as their
training image, mirrored, recoloured, moved or framed. The other two are a
grey sea and a sunset sea with different coasts, and a salt flat matched with
a skyscraper wall turned 90 degrees (reported since 0.8.0). Of the 348 test
images of the same shot that are still missed, 241 are in the "cropped or
zoomed" row, and 65 have half or more of their pixels near white or black,
which the moved-copy search leaves to the stricter checks for such images.

## Next datasets

Public datasets whose errors were checked by people, for the checks on the
roadmap:

- [Pervasive label errors](https://github.com/cleanlab/label-errors): wrong
  labels confirmed by people in the test sets of CIFAR, ImageNet and others,
  for checks of labels that look like another class.
- Re-annotations of detection benchmarks, such as
  [COCO-ReM](https://arxiv.org/abs/2403.18819) and the
  [2026 re-annotation of COCO, VOC, Cityscapes and KITTI](https://arxiv.org/abs/2609.21822),
  where most errors are missing boxes, for `--predictions` and model review.
