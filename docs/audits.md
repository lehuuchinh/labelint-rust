# Dataset audits

I run labelint on public datasets and report what it finds to the people who
maintain them. This page lists those reports. Every finding was checked by
opening the images, and each report links to the full lists of files.

| Dataset | Problem | Reported | Status |
|---|---|---|---|
| Ultralytics [carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg/) | 392 of 401 val and 264 of 276 test images are rotated, mirrored or recoloured copies of training photos | [ultralytics#27567](https://github.com/ultralytics/ultralytics/issues/27567#issuecomment-7470874692), 2026-12-07 | Fixed in the new release, 2026-12-08 |
| Ultralytics [package-seg](https://docs.ultralytics.com/datasets/segment/package-seg/) | 57 val and 26 test images are within 3 video frames of an image in another split | same comment | Fixed in the new release, 2026-12-08 |
| Hugging Face [cppe-5](https://huggingface.co/datasets/rishitdagli/cppe-5) | 12 of the 29 test images are in train: 11 identical, 1 the next video frame | [discussion #10](https://huggingface.co/datasets/rishitdagli/cppe-5/discussions/10), 2026-12-07 | Reported |
| Ultralytics [african-wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife/) | 29 val and test images are copies of other images (21 test, 8 val) | [ultralytics#27567](https://github.com/ultralytics/ultralytics/issues/27567), 2026-12-06 | Fixed in the new release, 2026-12-08 |
| Ultralytics [HomeObjects-3K](https://docs.ultralytics.com/datasets/detect/homeobjects-3k/) | 8 val images are copies of train images | same issue | Fixed in the new release, 2026-12-08 |
| Ultralytics [signature](https://docs.ultralytics.com/datasets/detect/signature/) | 34 val images are frames a few frames away from a train frame | same issue | Fixed in the new release, 2026-12-08 |
| Ultralytics [medical-pills](https://docs.ultralytics.com/datasets/detect/medical-pills/) | 18 val images are frames a few frames away from a train frame | same issue | Fixed in the new release, 2026-12-08 |
| Ultralytics [tiger-pose](https://docs.ultralytics.com/datasets/pose/tiger-pose/) | 52 of the 53 val images are one or two frames from a train frame of the same walk | [#105](https://github.com/lehuuchinh/labelint-rust/issues/105#issuecomment-7643123228), 2026-12-12 | Not reported upstream yet |
| Simula [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) | All 1,000 masks are JPEG files of 0 and 255 with 13 to 18 values each, and four pairs of images show one polyp seconds apart | [below](#kvasir-seg), 2026-12-23 | Not reported upstream yet |
| Stanford [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) | 27 photos are in two classes; 7 of them are in val with one class and in train with the other | [below](#tiny-imagenet), 2026-12-27 | Not reported upstream yet |

All but the masks of Kvasir-SEG and the double classes of Tiny ImageNet make
validation and test scores look better than they are: the model is scored on
images it was trained on.

## Fixed by Ultralytics

Ultralytics rebuilt all six of its datasets and released new archives on
2026-12-08
([summary](https://github.com/ultralytics/ultralytics/issues/27567#issuecomment-7515607519),
[#27599](https://github.com/ultralytics/ultralytics/pull/27599)). Related
photos, the augmentations of one source photo and the frames of one recording
now stay in one split, and medical-pills and signature have new validation
images from other sources. On held-out images, YOLO26n trained on the new
releases scored 0.989 mAP50 on medical-pills and 0.854 on signature, against
0.848 and 0.047 when trained on the old ones.

`labelint lint --deep` finds no copies across splits in the new archives. The
near-duplicates it still lists are within one split, such as augmentations of
one carparts-seg photo.

## How the checks were made

```sh
labelint lint path/to/data.yaml --deep    # finds the copies across splits
labelint split path/to/data.yaml --ratios train=0.8,val=0.2   # writes new split lists
```

`--deep` hashes every image (turned all eight ways), confirms each match on the
pixels, and reports images in two splits. For each dataset I opened pairs to
check them, including the least similar ones. `split` assigns linked images to
one split together, and running `lint --deep` on the new lists finds no copies
across splits.

## carparts-seg

The 3,833 images are Roboflow exports of 585 photos (`<photo>.rf.<hash>.jpg`),
and the photos were augmented before the split. 429 of the 585 photos have
copies in more than one split, and 94 have copies in both val and test. The
proposed lists keep every copy of a photo in one split: 464, 70 and 51 photos
for train, val and test. Lists and details:
[gist](https://gist.github.com/lehuuchinh/5a884ba55c16ede5735efc7493c465f4).

## package-seg

Most images are video frames (`frame_<n>_jpg.rf.<hash>.jpg`), and neighbouring
frames were split independently. With the proposed lists, no image is within 3
frames of an image in another split. Same gist as carparts-seg.

## cppe-5

This is the dataset of the transformers object-detection guide. Test images
1003, 1004, 1011, 1013, 1014, 1015, 1016, 1017, 1025, 1027 and 1029 are
identical to train images, and test image 1010 is the next frame of the video
that train image 906 comes from. The discussion lists the pairs. labelint also
finds the 48 images whose stored width and height do not match the file, which
were already known ([discussion #6](https://huggingface.co/datasets/rishitdagli/cppe-5/discussions/6)).

## african-wildlife, HomeObjects-3K, signature, medical-pills

The issue lists every pair. In african-wildlife the copies are exact
(28 of 29 are pixel-identical after resizing). In HomeObjects-3K some are
cropped or rescaled. signature and medical-pills are frames of a few video
clips that were split at random. The maintainers asked for split lists with
paths relative to the dataset root, which are in this
[gist](https://gist.github.com/lehuuchinh/f8e328732780ce990436d2d1ff81ac18).

## tiger-pose

The 263 images are frames of one tiger walking in an enclosure, named
`Frame_0.jpg` to `Frame_262.jpg`, split at random into 210 train and 53 val
images from the [v0.0.0 archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/tiger-pose.zip)
(2025-08-21). `labelint lint tiger-pose/tiger-pose.yaml --deep` reports 52
`split-leakage` errors and 87 `duplicate-image` warnings. Every one of the 52
val images is one or two frame numbers from a train image of the same walk:
val `Frame_101.jpg` with train `Frame_102.jpg`, val `Frame_191.jpg` with train
`Frame_189.jpg`, and val `Frame_25.jpg` with train `Frame_26.jpg` are examples.
The duplicate warnings are adjacent frames inside one split (84 in train, 3 in
val), including `Frame_0.jpg`, `Frame_1.jpg` and `Frame_2.jpg`, which have the
same hash.

Every pair was checked by decoding both images and comparing their pixels, and
the least similar ones were opened side by side, including val `Frame_61.jpg`
with train `Frame_62.jpg`. They all show the same tiger a step apart, so none is
a false alarm, and no other rule fired. The findings are in
[#105](https://github.com/lehuuchinh/labelint-rust/issues/105#issuecomment-7643123228).

## Kvasir-SEG

[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) has 1,000 pictures of
polyps from colonoscopies, each with a mask, and is used to train and compare
models for medical segmentation. `labelint lint Kvasir-SEG --deep` reports:

- **Every mask is a JPEG file** (`lossy-mask`). The object should be 255 and
  the rest 0, but each mask holds 13 to 18 different values, such as 3 or 251
  along the edge of the polyp. All of them are within 15 of 0 or 255, so
  `mask > 127` gives the mask that was meant.
- **The object is 255** (`binary-mask-255`), which trainers of semantic
  segmentation leave out. Many training scripts for this dataset make the masks
  binary themselves. Ultralytics' semantic task does not, and would skip all
  1,000 images because of the other values.
- **Four pairs of images show the same polyp 1 to 3 seconds apart**, by the
  clock in the picture (`duplicate-image`). The download has no split, so a
  random one can put the two on both sides. In one of the pairs, the masks
  differ a lot as well: 52% and 34% of the picture (IoU 0.65).

| Image | The other | Mask, share of the picture | IoU of the masks |
| --- | --- | --- | ---: |
| `cju772304yw5t0818vbw8kkjf` | `cju76lsehyia10987u54vn8rb` | 5.9% and 5.5% | 0.93 |
| `cju77k828z46w0871r0avuoo9` | `cju30bmab08bi0835mvlr6e0r` | 9.7% and 9.8% | 0.96 |
| `cju7avvi51iox0817ym55y6tt` | `cju5fydrud94708507vo6oy21` | 51.7% and 33.9% | 0.65 |
| `cju8amfdtqi4x09871tygrgqe` | `cju886ryxnsl50801r93jai7q` | 13.4% and 12.8% | 0.94 |

To train on it with Ultralytics, write the masks as PNG files of 0 and 1:

```python
from pathlib import Path

import numpy as np
from PIL import Image

out = Path("Kvasir-SEG/masks_png")
out.mkdir(exist_ok=True)
for mask in Path("Kvasir-SEG/masks").glob("*.jpg"):
    grey = np.asarray(Image.open(mask).convert("L"))
    Image.fromarray((grey > 127).astype(np.uint8)).save(out / f"{mask.stem}.png")
```

## Tiny ImageNet

[Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) has 200
classes of ImageNet at 64 x 64 pixels, with 500 training and 50 validation
images each. `labelint lint tiny-imagenet-200 --deep` compares all 110,000 in
half a minute. I opened all 31 pairs it reports:

- **27 photos are in two classes** (`conflicting-labels`). The same picture is
  a `pop bottle` and a `beer bottle`, a `sock` and an `iPod`, or a `meat loaf`
  and a `mashed potato`. Most show both things, but each file has one class. In
  20 of the pairs both files are in train, so the model is taught two answers
  for one picture.
- **In the other 7, val has the photo in one class and train in another.** A
  model that remembers its training images gets these wrong. They are 7 of
  10,000, so they change the accuracy by 0.07 points at most.
- Two pairs are copies within a class of train: a lion, once blurred, and a hog,
  once mirrored.
- Two pairs are false alarms, pictures that look alike at this size: an obelisk
  and a plunger, and two goldfish.

| Image in val | Its class | The same photo in train | Its class |
| --- | --- | --- | --- |
| `val_1801.JPEG` | flagpole | `n03976657_498.JPEG` | pole |
| `val_2157.JPEG` | black stork | `n01855672_44.JPEG` | goose |
| `val_5035.JPEG` | orange | `n07753592_446.JPEG` | banana |
| `val_5819.JPEG` | fur coat | `n03770439_128.JPEG` | miniskirt |
| `val_7310.JPEG` | coral reef | `n01917289_323.JPEG` | brain coral |
| `val_8670.JPEG` | reel | `n03976657_298.JPEG` | pole |
| `val_9920.JPEG` | flagpole | `n03976657_138.JPEG` | pole |

## Checked, no copies across splits

- Ultralytics brain-tumor and construction-ppe. The only construction-ppe match
  is the same CCTV view with different people in it.

## Found something?

If labelint finds a problem in a public dataset, please
[open an issue](https://github.com/lehuuchinh/labelint-rust/issues/new) with
the dataset, the command you ran and a few of the files. I will check it and
add it here.
