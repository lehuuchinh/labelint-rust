# labelint

English | [Tiếng Việt](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/i18n/README.vi.md) | [हिन्दी](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/i18n/README.hi.md) | [add your language](https://github.com/lehuuchinh/labelint-rust/issues/138)

**A fast linter for computer-vision datasets.** labelint checks YOLO, COCO,
Pascal VOC and CSV detection datasets, the files of CVAT, Label Studio and
LabelMe, masks for semantic segmentation, tracking videos in the MOT format,
and image classification datasets in class folders or with a CSV file, for the
problems that silently hurt training: labels your trainer throws away, boxes
outside the image, duplicate and conflicting boxes, masks that teach nothing,
missing files, track ids that jump to another object, and the same picture in
both the training and the validation split.

**Contributors wanted:** [this list](https://github.com/lehuuchinh/labelint-rust/issues/173) shows what is free, for Python,
TypeScript, YAML and Rust, and some of it needs no code.

[![CI](https://github.com/lehuuchinh/labelint-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/lehuuchinh/labelint-rust/actions/workflows/ci.yml)
![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)
[![crates.io](https://img.shields.io/crates/v/labelint.svg)](https://crates.io/crates/labelint)
[![PyPI](https://img.shields.io/pypi/v/labelint.svg)](https://pypi.org/project/labelint/)
![MSRV 1.88](https://img.shields.io/badge/rustc-1.88+-orange)
[![good first issues](https://img.shields.io/github/issues/lehuuchinh/labelint-rust/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

<p align="center">
  <img src="https://raw.githubusercontent.com/lehuuchinh/labelint-rust/main/docs/demo.svg" width="880" alt="labelint lint site-cam --deep reports a class id that does not exist, a value above 1.0, a label without an image, an image copied from train into val, a box outside the image and a duplicate box">
</p>

It is a single binary with no Python, no GPU and no setup. It works like
`clippy` or `ruff`, but for datasets: rule names, `file:line` locations, JSON
output, GitHub Actions annotations, and exit codes for CI.

```text
$ labelint lint coco128 --max-per-rule 2
error[missing-image]: label file has no matching image in `coco128/images/train2017`
  --> coco128/labels/train2017/000000000656.txt

error[missing-image]: label file has no matching image in `coco128/images/train2017`
  --> coco128/labels/train2017/000000000659.txt

warning[missing-label]: image has no label file
  --> coco128/images/train2017/000000000250.jpg

warning[missing-label]: image has no label file
  --> coco128/images/train2017/000000000508.jpg

warning[tiny-box]: box is only 1.86 x 2.76 px
  --> coco128/labels/train2017/000000000531.txt:6

warning[tiny-box]: box is only 1.81 x 1.93 px
  --> coco128/labels/train2017/000000000540.txt:7

note[no-class-names]: no data.yaml or classes.txt found, so class ids are not checked (use --classes FILE)

Issues by rule
        2  error    missing-image
        2  warning  missing-label
        3  warning  tiny-box
        1  note     no-class-names
  (1 issue not shown above; use --max-per-rule 0 to list all)

Checked 128 images and 929 boxes (yolo) in 0.07s: 2 errors, 5 warnings, 1 note
```

That is real output on Ultralytics' own `coco128` sample. Two of its label
files have no image, and two images have no labels. Ultralytics keeps them on
purpose to test its loader, but both folders hold 128 files, so a quick
`ls | wc -l` does not show it: two users reported them as a bug after finding
them by hand ([#5342](https://github.com/ultralytics/ultralytics/issues/5342),
[#21615](https://github.com/ultralytics/ultralytics/issues/21615)).

## Why

Most dataset bugs do not crash anything. They make the model a bit worse, or
make your metrics look better than they are:

- **A YOLO coordinate past 1.01 removes the whole image.** Ultralytics treats a
  label file with any coordinate more than 1% outside `[0, 1]` as corrupt and
  skips the image and all its boxes, with one warning line in a long log.
  labelint reports the file and the line (`not-normalized`).
- **The same image in train and val inflates mAP.** Frames from one video,
  re-exported copies and resized duplicates leak between splits, and so do
  copies that an augmentation step rotated or mirrored. With `--deep`, labelint
  compares perceptual hashes of every image, turned all eight ways, confirms
  each match on the pixels, and reports near-duplicates across splits
  (`split-leakage`). Copies in val or test that were moved, cropped or zoomed a
  little, which no whole-image hash survives, are found by comparing the
  pixels at a range of shifts and zooms. Roboflow exports name every copy
  after its source image, so copies of one source in two splits are also found
  when augmentation tilted them by a few degrees. `labelint split` makes new
  splits that keep them on one side.
- **Duplicate and conflicting boxes** usually come from merged annotation
  exports or double-clicks in the labeling tool (`duplicate-box`,
  `conflicting-labels`).
- **Objects with the wrong class**: a rhino labelled as a zebra teaches the
  model that rhinos are zebras. With `--embed`, labelint compares the objects
  with each other and reports those that look like another class
  (`suspect-class`). You do not have to train a model first.
- **Masks of 0 and 255 teach nothing.** Trainers for semantic segmentation
  leave out pixels of 255, so a model trained on such masks never sees the
  object, and its loss still goes down. Ultralytics skips images whose mask has
  another size or an unknown id, with one line in the log (`binary-mask-255`,
  `size-mismatch`, `class-out-of-range`).
- **COCO files that do not match the images**: wrong `width`/`height` (often
  EXIF rotation), annotations pointing at deleted images, duplicate ids
  (`size-mismatch`, `invalid-reference`, `missing-image`).

These are not rare. 392 of the 401 val images of Ultralytics' carparts-seg were
copies of training photos; Ultralytics rebuilt it and five other datasets after
I reported what labelint found. 12 of the 29 test images of cppe-5, the
dataset of the transformers object-detection guide, are also in train.
[Dataset audits](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/audits.md) lists what labelint found in public datasets
and where it was reported.

## Install

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lehuuchinh/labelint-rust/blob/main/examples/quickstart.ipynb)

The button opens a notebook for a detection dataset; there is
[another one for classification](https://colab.research.google.com/github/lehuuchinh/labelint-rust/blob/main/examples/classification.ipynb).

With Python 3.8 or newer, on Linux, macOS or Windows:

```sh
pip install labelint
labelint --version
```

The wheel holds the labelint binary and a small Python module that runs it
(see [From Python](#from-python)). To run it without installing, use
`uvx labelint lint <path>` with [uv](https://docs.astral.sh/uv/).

Or download a pre-built binary (no Rust, Python or GPU needed):

```sh
# Linux (x86_64; for ARM use aarch64-unknown-linux-gnu)
curl -sSL https://github.com/lehuuchinh/labelint-rust/releases/latest/download/labelint-x86_64-unknown-linux-gnu.tar.gz | tar xz
./labelint-*/labelint --version

# macOS (Apple silicon)
curl -sSL https://github.com/lehuuchinh/labelint-rust/releases/latest/download/labelint-aarch64-apple-darwin.tar.gz | tar xz
./labelint-*/labelint --version
```

```powershell
# Windows (PowerShell)
Invoke-WebRequest https://github.com/lehuuchinh/labelint-rust/releases/latest/download/labelint-x86_64-pc-windows-msvc.zip -OutFile labelint.zip
Expand-Archive labelint.zip -DestinationPath .
```

Put the `labelint` binary somewhere on your `PATH`. All archives are on the
[releases page](https://github.com/lehuuchinh/labelint-rust/releases).

Or use the container image from the GitHub Container Registry, for
`linux/amd64` and `linux/arm64`, tagged with the release version and `latest`:

```sh
docker run --rm -v "$PWD:/data" ghcr.io/lehuuchinh/labelint:latest lint /data/datasets/pets
```

The image runs as the non-root user `10001:10001`. Files in a bind mount keep
their owner on the host, so `fix --write` needs `--user` with your own ids:

```sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" \
  ghcr.io/lehuuchinh/labelint:latest fix --write /data/datasets/pets
```

In GitLab CI, clear the image's entry point so the job script runs:

```yaml
labelint:
  image:
    name: ghcr.io/lehuuchinh/labelint:0.20.0
    entrypoint: [""]
  script:
    - labelint lint datasets/pets --deep
```

Or install from [crates.io](https://crates.io/crates/labelint) with
[Rust](https://rustup.rs) 1.88 or newer:

```sh
cargo install labelint
```

To try it on the demo dataset shown above, which a script in this repository
generates (needs only Python 3):

```sh
git clone https://github.com/lehuuchinh/labelint-rust
python labelint-rust/docs/demo/make_dataset.py site-cam
labelint lint site-cam --deep
```

## Usage

```sh
labelint lint path/to/dataset            # directory, data.yaml or COCO .json
labelint lint data.yaml --deep           # also decode images: corrupt files, duplicates, leakage
labelint lint project-3.json --images photos/   # a Label Studio or CVAT export
labelint lint coco/ --output json        # machine-readable
labelint lint data.yaml --deep -o html --output-file report.html   # review in a browser
labelint lint data.yaml -o markdown --output-file comment.md   # a pull-request comment
labelint stats path/to/dataset           # class balance, box sizes, image sizes
labelint convert coco/ --to yolo --out yolo/ --copy-images
labelint split path/to/dataset --ratios 0.8,0.1,0.1 --seed 42
labelint fix path/to/dataset             # show safe fixes; --write makes them
labelint show data.yaml img_042.jpg --annotation 3 --out a.jpg   # draw one image's labels
labelint show data.yaml a.jpg --other b.jpg --out pair.jpg        # compare a duplicate pair
labelint rules                           # every rule with its severity
labelint rules tiny-box                  # what a rule means and how to fix it
labelint rules --output json             # the same for scripts and agents
labelint init                            # write a starter labelint.toml
labelint completions bash                # print a shell completion script (bash, zsh, fish, powershell)
labelint mcp                             # a server for coding agents
```

To complete commands and options with Tab, add the line for your shell to the
file it reads at the start:

```sh
source <(labelint completions bash)      # ~/.bashrc
source <(labelint completions zsh)       # ~/.zshrc, after compinit
labelint completions fish | source       # ~/.config/fish/config.fish
```

```powershell
labelint completions powershell | Out-String | Invoke-Expression   # $PROFILE
```

`lint` exits with status **0** when there are no errors, **1** when there are
errors (or warnings, with `-D`/`--deny-warnings`), and **2** when the dataset
cannot be read. The JSON report has a stable, versioned format, described in
[docs/json-report.md](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/json-report.md).

`convert` writes YOLO, COCO or Pascal VOC from any detection format, and MOT
from videos. Boxes, segmentation polygons and keypoints carry over, clipped to
the image. A YOLO dataset holds one kind of line, so the output is a pose
dataset when any object has keypoints, a segmentation dataset when any object
has a polygon, and an OBB dataset when boxes are turned. In a segmentation
dataset, boxes become rectangles and a polygon in several parts is joined into
one. From COCO keypoint names with `left` and `right` in them, `convert` also
writes the `flip_idx` Ultralytics needs to flip pose images. `--to voc` writes
`Annotations/<image>.xml`, `ImageSets/Main/<split>.txt` and, with
`--copy-images`, `JPEGImages/`. A VOC object is an upright box, so polygons and
oriented boxes become their bounding boxes and keypoints are left out. VOC
keeps all images in one folder, so an image whose name is already taken
(`a.jpg` in both train and val) gets its split in front (`val_a.jpg`). `--to
coco` writes the tracks of videos as `track_id`, numbered anew when there are
several videos, and which image is which frame of which video (`videos`,
`video_id` and `frame_id`). `--to mot` writes a folder for each video of a CVAT for video
or MOT dataset: `gt/gt.txt` with the track ids as they are and the frames
counted from 1, `seqinfo.ini`, `gt/labels.txt` and, with `--copy-images`,
`img1/`. MOT draws the whole of a person who is partly out of the picture, so
its boxes are not clipped. The summary says what was changed.

### Fix what has one right answer

`labelint fix` shows the changes for four rules, and `--write` makes them:

- `degenerate-box`: a box without area is removed.
- `duplicate-box`: the second copy is removed and the first one kept. Two
  polygons or pose objects with the same box can still be different objects,
  so one is removed only when it is an exact copy.
- `box-out-of-bounds`: the box is clipped to the image, together with its
  polygon and keypoints. A keypoint outside the image is marked as missing;
  with two values per keypoint (`kpt_shape: [k, 2]`), which cannot mark one,
  it is moved to the border instead of to `0 0`, which Ultralytics would train
  as a point in the corner. An object with nothing left inside is removed.
- `wrong-num-keypoints`: a COCO `num_keypoints` that does not match the keypoints
  is set to the number of keypoints with visibility above 0. A file with an
  annotation that has no `num_keypoints` is left alone.

```text
$ labelint fix site-cam
remove[duplicate-box]: box duplicates line 1 (same class, IoU 1.00)
  --> site-cam/labels/train/frame_004.txt:2
  - 0 0.30 0.45 0.20 0.50

clip[box-out-of-bounds]: box [272, 72, 336, 168] extends 16 px beyond the 320x240 image
  --> site-cam/labels/train/frame_006.txt:1
  - 0 0.95 0.50 0.20 0.40
  + 0 0.925 0.50 0.15 0.40

Would fix 2 objects in 2 files: 1 clipped, 1 removed.
Nothing was written: run again with --write to apply these changes.
Left for you to decide: 3 issues (class-out-of-range 1, not-normalized 1, missing-image 1); `labelint lint` lists them.
```

Only those objects change, so `git diff` shows just the fixes. Other lines of
a YOLO file stay as they are, line endings included. A COCO file keeps its key
order and layout, and a VOC file keeps its comments and indentation. A box is
not clipped when the annotation gives the image another size than it has
(`size-mismatch`): the image was probably resized after labelling, and the box
fits the old size. On the CPPE-5 dataset, that is true of all 22 boxes outside
their image. Fix the size first. Nor is a box clipped when, clipped, it would
lie on another object of its class: it was more likely moved than drawn too
large, and clipping would only hide that.

`--diff` prints the same changes as a unified diff instead, and writes
nothing. The paths are relative to the dataset folder, so you can review the
diff, or apply it there with `git apply` or `patch -p1`:

```sh
labelint fix site-cam --diff > fixes.diff
cd site-cam && git apply ../fixes.diff
```

Issues that `labelint.toml` allows or ignores are not fixed. `--rule` picks
rules, and `--output json` gives the planned changes to scripts and agents.

### Coding agents

Most label problems need someone to look at the image: is that box a second
person or a duplicate, a cat or a dog? `labelint mcp` lets the coding agent
you already use do the looking. It is a
[Model Context Protocol](https://modelcontextprotocol.io) server with tools to
lint, explain a rule, draw an image with its labels numbered and one object
highlighted, and plan and apply fixes. The agent runs on your own plan or API
key; labelint needs none and sends nothing anywhere.

```sh
claude mcp add labelint -- labelint mcp      # Claude Code
agy mcp add labelint labelint mcp            # Antigravity CLI
```

For Codex, Gemini CLI, Cursor and VS Code, the setup, the tools and an
`AGENTS.md` snippet are in [docs/agents.md](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/agents.md). The same picture
is available on the command line: `labelint show data.yaml img_042.jpg
--annotation 3 --out a.jpg` draws the labels of one image, numbered as the
reports number them.

### Review in a browser

`labelint lint data.yaml --deep -o html --output-file report.html` writes a
single HTML file. Open it in any browser, or keep it as a CI artifact. Each
issue shows its image with the boxes drawn and the problem box marked. A leaked
or duplicate image appears next to the image it matches.

Click a picture to enlarge it, or reach it with Tab and press Enter, and go on
with the arrow keys. Filter by rule, split or file name, and copy the file names
of all issues that match. The thumbnails are embedded in the file: by default
for the first 20 issues of each rule, or for every issue with
`--max-per-rule 0`.

`--output-file` writes any report as UTF-8. Prefer it to `>` in Windows
PowerShell 5, which writes UTF-16.

If you use [FiftyOne](https://github.com/voxel51/fiftyone),
[examples/fiftyone_tags.py](https://github.com/lehuuchinh/labelint-rust/blob/main/examples/fiftyone_tags.py)
opens the dataset there with the rule of each issue as a tag on its image.

<img src="https://raw.githubusercontent.com/lehuuchinh/labelint-rust/main/docs/report.png" width="880" alt="labelint HTML report: a box with an undefined class, a box wider than the image, and a val image shown next to the identical training image">

### Check the labels against a model

A model trained on similar data sees most objects the way they should be
labelled. Where it confidently disagrees with a label, the label is often
wrong. Give `lint` the model's predictions and it reports three kinds of
disagreement:

| Rule | What it means |
| --- | --- |
| `unlabeled-object` | The model finds an object (confidence at least `--pred-conf`, default 0.5) that overlaps no label (IoU below 0.2). Often a box someone forgot to draw. |
| `wrong-class` | The model's box matches a label (IoU at least 0.5) with another class, and no prediction of the label's class matches it. |
| `misplaced-box` | The model's box of the same class overlaps the label only partly (IoU 0.25 to 0.5), so the label may be too loose, too tight or shifted. |

The model can be the one that is wrong, so these are warnings, listed most
confident first. Use predictions from a model that did not train on the images
it checks, such as predictions on the validation split or on held-out folds: a
model repeats the label errors it has learned. The idea comes from ObjectLab
(Tkachenko et al., 2023), here in a simpler form without a combined score.

```sh
# Ultralytics: one .txt file per image, with a confidence column
yolo predict model=best.pt source=datasets/my-data/images/val save_txt=True save_conf=True
labelint lint datasets/my-data/data.yaml --predictions runs/detect/predict/labels

# A COCO results file (Ultralytics `yolo val save_json=True`, Detectron2, MMDetection)
labelint lint coco/ --predictions predictions.json -o html --output-file review.html
```

Predictions are matched to images by file name; images without predictions are
not checked. In a COCO results file for a YOLO dataset, `category_id` is read
the way Ultralytics writes it, as the class index plus 1. In the HTML report
the model's box is drawn with a dashed line next to the labels.

For class folders, `--predictions` takes a CSV file with the probability of
each class and reports images that are probably in the wrong folder
(`wrong-class`): see [Find images in the wrong
folder](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/classification.md#find-images-in-the-wrong-folder).

### Find wrong labels without a trained model

`lint --embed` compares the labelled objects with each other. DINOv2, a vision
model that was trained without labels, turns each one into a vector, and
objects of one kind get similar vectors. An object that looks like those of
another class is a `suspect-class`:

```console
$ hf download facebook/dinov2-small model.safetensors   # once, 88 MB
$ labelint lint african-wildlife/data.yaml --embed
warning[suspect-class]: labelled `zebra`, but looks like `rhino`: 20 of the 20 most similar objects in other images have that label
  --> african-wildlife/labels/train/3 (373).txt:1
```

In african-wildlife (2,685 boxes, 4 classes) labelint reports seven boxes, and
all seven are wrong: four rhinos labelled as zebras and three zebras labelled as
buffalo. In HomeObjects-3K (22,292 boxes, 12 classes of furniture) it reports
199. (Both are datasets of Ultralytics, in the versions from before their
rebuild of 8 December 2026.) I looked at the first 24 of the 199 and at 48 drawn
at random:

| | Wrong label | Unclear (is an armchair a chair or a sofa?) | False alarm |
| --- | --- | --- | --- |
| The first 24 | 19 | 4 | 1 |
| 48 at random | 16 | 21 | 11 |

So start at the top, and use `-o html --output-file review.html` to see the
pictures. The two datasets took 46 seconds and 7 minutes on the CPU of a laptop
(Ryzen 7 6800H).

- An object is reported when two tests agree. Among the 20 most similar objects
  in other images, the other label leads its own by at least 14; and a linear
  classifier made from other images finds the other class more likely by at
  least 0.7. It is left alone when a labelled object of that class covers part
  of it, as chairs do with a table.
- Classes with fewer than 10 objects, and objects with a side shorter than 24
  pixels, are not checked. If most of a class has the same wrong label, that
  label looks right.
- Everything runs on your computer. labelint does not download the model: it
  uses the copy in the Hugging Face cache, or the file you name with
  `--embed-model`.
- Class folders work too, with one vector per image. Of 600 images I moved to
  a wrong folder of CIFAR-10, it finds 545
  ([details](https://github.com/lehuuchinh/labelint-rust/blob/main/docs/classification.md#without-a-trained-model)).

### Formats

The format is detected from the path. You can force it with `--format`.

| Format | What labelint reads |
| --- | --- |
| **YOLO** (Ultralytics, Darknet, Roboflow export) | `data.yaml` with `train`/`val`/`test` as directories, `.txt` image lists or lists of either. Label paths follow the Ultralytics rule (`.../images/...` becomes `.../labels/...`). Works without `data.yaml` too: `images/` + `labels/`, or both in each of the folders `train/`, `valid/` and `test/`, optional `classes.txt`. Boxes, segmentation polygons, pose keypoints (`kpt_shape`) and oriented boxes (OBB, four corners) are supported. |
| **COCO** | `instances_*.json` files, or a directory with `annotations/*.json`, or Roboflow's `<split>/_annotations.coco.json`. The image directory is found automatically or given with `--images`. |
| **Pascal VOC** | `Annotations/*.xml` + `JPEGImages/`, splits from `ImageSets/Main/{train,val,test}.txt`, or the XML files next to the images in `train/`, `valid/` and `test/`, as Roboflow exports them. Classes come from the XML files or from `--classes`. |
| **CVAT** | `annotations.xml` of "CVAT for images 1.1" or "CVAT for video 1.1", or the unzipped export. Boxes, polygons, ellipses and masks are checked, and a turned box as an oriented box. A skeleton is read as keypoints in the order of its sub-labels (`outside` is missing, `occluded` is hidden), with the box around its labelled points, so `convert --to yolo` gives Ultralytics a pose dataset with `kpt_names` and `flip_idx`. Subsets are the splits. `not-checked` counts what is left out: lines, points, cuboids and image tags. |
| **Label Studio** | The JSON or JSON-MIN export of an image project. It has only the addresses of the images, so give their directory with `--images`; the eight digits that Label Studio puts before the name of an upload may be missing. Boxes (also turned), polygons and ellipses are checked, and `not-checked` counts brush masks, keypoints and the rest. Of several annotations of a task, the oldest is checked, the one that Label Studio's YOLO export keeps. Classes are the labels in use, sorted by name, or the ones from `--classes`. |
| **LabelMe** (also X-AnyLabeling) | One `.json` file per image, next to the images or in a folder of their own. Rectangles, polygons, circles, rotated boxes, and masks by their box, are checked; `not-checked` counts lines, points and regions labelled `__ignore__`. Polygons with the same label and `group_id` are the parts of one object. The image is found by `imagePath`, or by its name when that path is from another computer. Folders named `train`, `val` or `test` are the splits. Classes are the labels in use, sorted by name, or the ones from `labels.txt`, `classes.txt` or `--classes`. |
| **MOT** (tracking: MOT15 to MOT20, DanceTrack, SportsMOT, CVAT's "MOT 1.1" export) | One folder per video with `gt/gt.txt` and its frames in `img1/`, given as the video folder, a folder of videos, or a folder of splits of videos (`MOT17/` reads `train/` and leaves out the test videos, which have no `gt.txt`). `seqinfo.ini` gives the image size, the number of frames and where they are, and `gt/labels.txt` the classes; without it, the classes are MOT's own (1 `pedestrian` to 13 `crowd`). A box that evaluation ignores (flag 0), such as a pole or a crowd, counts as a crowd region. Every check works on the frames, and the track rules check the objects through each video, as they do for CVAT for video. MOT17 draws the whole of a person who is partly out of the picture, so `box-out-of-bounds` reports only boxes that miss the picture altogether, and a sliver at the border is someone walking out, not a `tiny-box`. `split` keeps each video in one split. `fix` leaves the files alone. |
| **[Masks](docs/semantic-segmentation.md)** (semantic segmentation: Ultralytics semantic, ADE20K, MMSegmentation) | A `data.yaml` with `masks_dir` and, when needed, `label_mapping`, or a folder of images and one of masks (`images/` and `masks/`, with or without folders for the splits). A mask has the name of its image, or adds an ending such as `_mask`, `_L` or `_segmentation`; Cityscapes' `leftImg8bit/` and `gtFine/` folders work as they are. A mask is a PNG with one class id per pixel, or, without a `data.yaml`, a GIF; 255 is left out of training. `stats` counts the pixels of each class. `convert` and `fix` leave masks alone. |
| **[Class folders](docs/classification.md)** (classification: torchvision `ImageFolder`, Ultralytics classify) | `<split>/<class>/<image>` with splits `train`, `val`, `valid`, `validation` and `test`, or `<class>/<image>` without splits. Each class folder is read with its subfolders, and class ids follow the sorted folder names. An image outside a class folder is reported as `missing-label`. Tiny ImageNet is read as you download it, with the classes of `val/` from `val_annotations.txt`. `stats` counts the images of each class in each split, and `split --out NEW_DIR` copies the images into new splits. `convert` and `fix` work on detection datasets only. |
| **[CSV](docs/classification.md#labels-in-a-csv-file)** (classification: the layout of many Kaggle competitions) | `train.csv` with a column of images (`image`, `filename`, `id`, ...) and one of classes (`label`, `class`, ..., or `labels` for several, separated by spaces), or with a column of 0 and 1 for every class, as Roboflow and the ISIC challenges write it, and the images in `train/`, `train_images/`, `images/` or the folder given with `--images`. `val.csv` and `test.csv` next to it, a `split` column, or a file in each of the folders `train/`, `valid/` and `test/` give the splits. |
| **CSV boxes** (detection: TensorFlow's tutorials, Roboflow's `_annotations.csv`) | A CSV file with a row for every box: a column of images, one of classes, and `xmin`, `ymin`, `xmax` and `ymax` in pixels, or from 0 to 1 as in Open Images, whose class names are read from its `class-descriptions` file when that lies next to the boxes. Instead of these four, one column `bbox` can hold `[xmin, ymin, width, height]`, as in Kaggle's Global Wheat Detection; without a column of classes, every box is then an `object`. `width` and `height` are the size of the image. `train_labels.csv` and `test_labels.csv` side by side are the splits, and so are a file in each of the folders `train/`, `valid/` and `test/` and the values of a `split` column. The images are found as for a CSV file of classes. A row with only the name of an image is an image without objects. `fix` leaves the file alone. |

Pose datasets (YOLO pose, COCO keypoints, CVAT skeletons) have their own
guide: [docs/pose.md](docs/pose.md) lists the checks, what they found in
Ultralytics' dog-pose, and how to turn a CVAT pose task into a YOLO pose
dataset. So have [datasets of masks](docs/semantic-segmentation.md).

### Rules

| Rule | Severity | What it means |
| --- | --- | --- |
| `parse-error` | error | A label line or annotation record could not be parsed. |
| `mixed-label-rows` | error | YOLO label file mixes box and polygon rows; Ultralytics skips the image. |
| `mixed-label-files` | error | YOLO split has label files with boxes and others with polygons; Ultralytics refuses to train a segment or OBB model. A warning for the files with polygons when most files have boxes, since a detection model can still train. |
| `class-count-mismatch` | error | `nc` in `data.yaml` does not match the number of `names`; Ultralytics refuses the file. |
| `class-id-gap` | error | Class ids in `data.yaml` `names` do not run from 0 to n-1; Ultralytics refuses the file. |
| `wrong-flip-idx` | error | `flip_idx` in `data.yaml` does not pair each keypoint with its mirror twin. Ultralytics refuses a wrong length, stops at an entry that is not a keypoint, and trains flipped images with the keypoints in the wrong places when the pairs are wrong. When the keypoint names (`kpt_names`) say left and right, the message gives the right list. |
| `class-out-of-range` | error | Class id is negative or not defined in the class list, also in the pixels of a mask. |
| `not-normalized` | error | YOLO coordinate outside `[-0.01, 1.01]`; Ultralytics skips the whole image. |
| `binary-mask-255` | error | All masks hold only 0 and 255. Trainers ignore 255, so the object is never learned. A warning without a `data.yaml`, and for a few such masks among others. |
| `color-mask` | error | Mask is a colour picture instead of one class id per pixel. A warning without a `data.yaml`. |
| `lossy-mask` | error | Mask is a JPEG or lossy WebP file, which changes class ids near edges. A warning without a `data.yaml`. |
| `degenerate-box` | error | Box has zero or negative width or height. |
| `missing-image` | error | Annotation refers to an image file that does not exist. |
| `images-not-found` | error | A split or annotation file points to images that cannot be found. A warning for a `test` split, which training does not need. |
| `corrupt-image` | error | Image file cannot be read or decoded. |
| `image-too-small` | error | Image is smaller than 10 pixels; Ultralytics skips it. |
| `size-mismatch` | error | Image size in the annotation differs from the real image. |
| `invalid-reference` | error | COCO file has duplicate ids, dangling references, or a category id that is another class in another file. |
| `class-folders-differ` | error | Class folders differ between splits, so torchvision numbers the classes differently in each split. |
| `split-leakage` | error | The same image (or, with `--deep`, a near-identical one) is in two splits. |
| `empty-class-folder` | error | Class folder has no images; torchvision's ImageFolder refuses to load the split. |
| `box-out-of-bounds` | warning | Box extends beyond the image border. |
| `degenerate-polygon` | warning | Polygon has (almost) zero area, leaving an empty mask. |
| `missing-label` | warning | Image has no label file (trainers treat it as background). |
| `duplicate-box` | warning | Two boxes of the same class cover the same object (IoU ≥ 0.95). |
| `conflicting-labels` | warning | Two boxes of different classes cover the same object, or copies of an image are in different classes (`--deep`). |
| `tiny-box` | warning | Box is smaller than `--min-box` pixels (default 2) in width or height. |
| `vanishing-box` | warning | YOLO box that shrinks to 2 px or less at the size Ultralytics trains at (`--imgsz`, default 640): its augmentation drops such boxes, so the object is trained on rarely or never. In the 548 validation photos of VisDrone, taken from drones, that is 609 of 38,759 boxes at 640, and 48 at 960. |
| `extreme-aspect-ratio` | warning | Box aspect ratio is above `--max-aspect` (default 20). |
| `area-mismatch` | warning | COCO `area` of a box differs from its width x height by more than half; COCO evaluation sorts objects into small, medium and large by `area`. |
| `no-flip-idx` | warning | YOLO pose dataset without `flip_idx` in `data.yaml`: Ultralytics turns off left-right flips, with a warning that is easy to miss. When the keypoint names say left and right, the message gives the list. |
| `keypoint-at-origin` | warning | Keypoint at (0, 0) that counts as labelled. With two values per keypoint (`kpt_shape: [k, 2]`), Ultralytics cannot tell a missing point, so `0 0` trains as a point in the top-left corner; elsewhere, a point at (0, 0) with a visibility above 0. |
| `keypoint-never-labelled` | warning | A keypoint that no object labels (visibility above 0 in none, in any split), so the model never learns it. One issue per dataset, naming the keypoints. |
| `wrong-num-keypoints` | warning | COCO `num_keypoints` of 0 for an object with labelled keypoints (pycocotools leaves it out of keypoint evaluation, MMPose's top-down training skips it), above 0 for one with nothing labelled, or missing (pycocotools stops with a KeyError). |
| `unused-class` | warning | Class is defined but has no annotations. |
| `duplicate-class-name` | warning | Two classes share the same name (ignoring case and outer spaces). |
| `hidden-class-folder` | warning | Hidden folder in a split is a class for torchvision's ImageFolder. |
| `ignored-image-file` | warning | Picture file in a class folder has an extension torchvision's ImageFolder skips. |
| `class-missing-in-split` | warning | Class has boxes (or pixels in masks, or images in a CSV file) in training but none in a validation or test split. |
| `repeated-track-id` | error | A track id is on two boxes of one video frame (MOT, CVAT for video). TrackEval stops with "Ground-truth has the same ID more than once in a single timestep". |
| `track-class-change` | warning | A track changes class from one frame to another: one id is one object. |
| `track-jump` | warning | A track's box lands far from where the track was going, or changes size at once, compared with its steps just before and after: often another object took the id, or a number has a typo. Smooth fast motion is not reported, and a track may come back anywhere after more than 10 frames. |
| `track-gap` | warning | A track vanishes for 1 to 3 labelled frames and comes back: usually a box somebody forgot, since annotators keep drawing an object while it is hidden. A gap that follows a CVAT `outside="1"` frame is not reported, nor are frames that nobody labelled. |
| `duplicate-image` | warning | Near-identical images inside one split (`--deep`). |
| `same-source-in-splits` | warning | Roboflow exports of one source photo appear in more than one split. |
| `unlabeled-object` | warning | A model finds an object where no box is labelled (`--predictions`). |
| `wrong-class` | warning | A model sees a labelled object or image as another class (`--predictions`). |
| `misplaced-box` | warning | A model's box for the same class only partly overlaps the label (`--predictions`). |
| `empty-label` | note | Label file is empty (background image). |
| `no-class-names` | note | Class names not found, so class ids cannot be validated. |
| `not-checked` | note | CVAT, Label Studio or LabelMe annotations that labelint does not check, such as lines and points. |
| `suspect-class` | warning | An object or image looks like those of another class (`--embed`). |
| `unusable-prediction` | note | Predictions that cannot be read or match no image (`--predictions`). |

Skip rules with `--allow missing-label,empty-label`. Thresholds can be changed
with `--iou`, `--min-box`, `--max-aspect`, `--imgsz`, `--bounds-tolerance`,
`--hash-distance` and `--pred-conf`.

### Settings and baselines

Put the options a dataset always needs in `labelint.toml`, next to the dataset
or in any directory above it. `pyproject.toml` works too, with the same tables
under `[tool.labelint]`:

```toml
[lint]                      # defaults for `labelint lint`; flags still win
deep = true
deny-warnings = true
allow = ["unused-class"]
baseline = "labelint-baseline.json"   # relative to this file

[severity]                  # error, warning, note, or off
missing-label = "note"

[[ignore]]                  # drop issues in some files
rules = ["duplicate-image"] # every rule when left out
paths = ["images/train/frame_*", "labels/**/raw_*.txt"]   # relative to this file
```

`labelint init [DIR]` writes a `labelint.toml` with every setting commented
out at its default value and a line on what it does; it does not overwrite an
existing file. The text report names the settings file it used.
`--config FILE` reads another one, and `--no-config` reads none.

A dataset that already has many problems can still fail CI on new ones only.
Record what is there now, commit the file, and lint against it:

```sh
labelint lint data.yaml --deep --write-baseline labelint-baseline.json
labelint lint data.yaml --deep --baseline labelint-baseline.json
```

An issue is known when the baseline has one with the same rule, file and
message; line numbers do not matter. When problems are fixed, the report says
how many baseline entries are gone, and `--write-baseline` shrinks the file.

### In CI

Lint the dataset on every pull request that changes it. The labelint action
downloads the release binary for the runner and runs `labelint lint` with
`--output github`, so the problems show up as annotations on the changed
files. The job fails when there are errors:

```yaml
# .github/workflows/dataset.yml
on:
  pull_request:
    paths: ["datasets/**"]
jobs:
  labelint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: lehuuchinh/labelint-rust@v0.20.0
        with:
          path: datasets/my-data/data.yaml
          args: --deep
```

| Input | Default | Meaning |
| --- | --- | --- |
| `path` | `.` | Dataset directory, `data.yaml` or COCO `.json`, relative to the repository root. |
| `args` | | More flags for `labelint lint`, separated by spaces: `--deep -D --allow missing-label`. |
| `version` | `latest` | The labelint release to run, such as `0.20.0`. Set it to keep the binary fixed when a new release comes out. |
| `summary` | `counts` | What to write to the job summary: `counts` is one line with the number of errors, warnings and notes; `full` is the whole Markdown report, with a table per rule. `full` runs labelint a second time, so with `--deep` it takes about twice as long. A report above 1 MiB, or a labelint before 0.11.0, gets the counts. |

The action works on Linux (x86_64 and ARM64), macOS (Apple silicon) and
Windows (x86_64) runners. GitHub shows at most 10 errors and 10 warnings of a
step as annotations; the log lists all of them, and the job summary has the
counts (or the whole report with `summary: full`). labelint stays on the
`PATH` for later steps, so a failed run can keep
the [HTML report](#review-in-a-browser):

```yaml
      - if: failure()
        run: labelint lint datasets/my-data/data.yaml --deep -o html > labelint.html
      - if: failure()
        uses: actions/upload-artifact@v7
        with:
          path: labelint.html
          archive: false
```

`--output markdown` writes the findings as a pull-request comment: the counts,
then a table per rule with at most `--max-per-rule` rows (20 by default),
collapsed when it lists more than 10. To post it when the job fails, give the
job `pull-requests: write`; GitHub grants it on pull requests from branches of
the repository, not from forks:

```yaml
    permissions:
      contents: read
      pull-requests: write
    steps:
      # ... the steps above, then:
      - if: failure()
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          labelint lint datasets/my-data/data.yaml --deep -o markdown --output-file labelint.md || true
          gh pr comment ${{ github.event.pull_request.number }} --body-file labelint.md
```

`--output sarif` writes [SARIF 2.1.0](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html),
the format GitHub code scanning reads. Uploaded with
`github/codeql-action/upload-sarif`, every finding becomes an alert in the
repository's Security tab, not only the first 10 of a step, and an alert that a
later run no longer finds is closed. Each alert points at the label file and
line, with the image as a related location; an issue about the whole dataset
points at the dataset path. Code scanning is free on public repositories.
Run labelint from the repository root, so that the paths in the report match
the repository's files:

```yaml
    permissions:
      contents: read
      security-events: write
    steps:
      # ... the steps above, then:
      - if: always()
        run: labelint lint datasets/my-data/data.yaml --deep -o sarif --output-file labelint.sarif || [ $? = 1 ]
      - if: always()
        uses: github/codeql-action/upload-sarif@v4
        with:
          sarif_file: labelint.sarif
          category: labelint
```

GitHub takes at most 25,000 results in one run, so a larger report keeps the
first 25,000, errors first, and says so on standard error.

On other CI systems, download a binary as shown in [Install](#install) and run
`labelint lint`. It exits with status 1 when it finds errors.

### pre-commit

To lint the dataset before each commit that changes it, add a hook for
[pre-commit](https://pre-commit.com):

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/lehuuchinh/labelint-rust
    rev: v0.20.0
    hooks:
      - id: labelint
        args: [datasets/my-data/data.yaml]
        files: ^datasets/my-data/
```

The hook runs when a commit changes a label, image or config file that
matches `files`, and lints the whole dataset once. `args` takes the dataset
path and any flags, as on the command line. The `labelint` hook builds labelint
with Cargo the first time, which takes a few minutes; pre-commit uses your Rust
toolchain (1.88 or newer) or installs one. If labelint is already installed,
use the `labelint-system` hook instead, which runs the `labelint` on your
`PATH`.

### DVC

In a [DVC](https://dvc.org) pipeline, lint the dataset in a stage before
training. labelint exits with status 1 when it finds errors, so DVC stops there
and does not train.
[examples/dvc](https://github.com/lehuuchinh/labelint-rust/tree/main/examples/dvc)
has a `dvc.yaml` with the two stages and shows a run that stops and one that
passes.

### Stratified splits without leakage

`labelint split` writes `train.txt` / `val.txt` / `test.txt` image lists that
Ultralytics reads directly. It uses iterative stratification (Sechidis et al.,
2011): the rarest class is placed first, so every split gets its share of
every class, which a random split often misses. The same `--seed` always gives
the same split.

Frames of one video and re-saved copies of one photo must stay on the same
side, or the validation score measures memory. So `split` first compares every
image with the others, as `lint --deep` does, and keeps together near-identical
images, copies that were moved, cropped or zoomed a little, frames of one scene
taken seconds apart, and Roboflow exports of one source image (`--group none`
turns this off). Images that belong together without looking
alike, such as the slices of one scan, can be grouped by name:
`--group-by '^(patient\d+)_'` keeps together the images whose paths give the
same first capture group. Large groups make the ratios approximate, and `split`
says when a split ends up more than 2 points off.

A classification dataset is copied instead, as torchvision and Ultralytics read
class folders and not lists: `labelint split path/to/dataset --out new-dataset`
writes `new-dataset/<split>/<class>/<image>` and leaves the old dataset as it
is. [docs/classification.md](docs/classification.md#make-a-new-split) has the
details.

Validation images with a near-copy in train, as `lint --deep` finds them after
an 80/20 split:

| Dataset | `--group none` | Grouped (default) | Time |
|---|---:|---:|---:|
| tiger-pose, frames of one video (263 images) | 52 of 53 | 0 of 54 | 1.7 s |
| african-wildlife (1,504 images) | 27 of 300 | 0 of 298 | 1.1 s |
| HomeObjects-3K (2,689 images) | 11 of 522 | 0 of 529 | 5.3 s |
| CIFAR-10, class folders (60,000 images) | 424 of 12,000 | 0 of 12,000 | 71 s |
| Caltech-101, class folders (9,144 images) | 99 of 1,829 | 0 of 1,829 | 9 s |

## How well it finds problems

[bench/](https://github.com/lehuuchinh/labelint-rust/blob/main/bench/README.md) has scripts that measure labelint on datasets where
the answer is known. Planted in copies of two Ultralytics datasets
(african-wildlife, HomeObjects-3K), 20 of each kind, labelint 0.10.0 finds:

- all of the label and file problems: boxes past the border, duplicate boxes,
  boxes without width, unknown class ids, pixel coordinates, labels without
  images, images without labels, truncated JPEGs;
- training images copied into val, when the whole picture is kept: 100% of
  exact, resized, recompressed, grey, mirrored, turned and blurred copies, and
  90% of brightened ones;
- copies with 8% cut from every side (68%) or tilted by 3 degrees (68%),
  found by comparing the pixels at a range of shifts and zooms;
- and it raised no false alarm.

On CIFAR-10 and CIFAR-100, it finds 559 of the 1,177 test images that
ciFAIR's hand-checked list gives a near-copy in train (153 in 0.9.0), and
reports 211 that the list misses: 209 of them show the same photo, mirrored,
recoloured or moved, and 2 do not
([bench/README.md](bench/README.md#copies-of-training-images-in-cifars-test-sets)).

On the ground truth of MOT17 and MOT20, with 40 mistakes of each kind planted
in pedestrian tracks three times over, the track rules find 114 and 120 of 120
id swaps (all swaps between people at least one box size apart), 118 and 120
boxes moved out of place, and all boxes of the wrong size, ids given twice in a
frame, tracks that change class and gaps of 1 to 3 boxes. They raise no false
alarm, and on the ground truth as it is they report nothing. Of what the other
rules report there, two tracks on one person (2 frames in MOT17, 20 in MOT20)
and three boxes outside the picture are mistakes in the ground truth
([bench/README.md](bench/README.md#mistakes-in-tracks)).

In clean masks of 1,000 images of Kvasir-SEG, labelint reports nothing, and it
finds all 600 mistakes planted there: masks that are missing, of another size,
turned, smoothed, in colour, saved as JPEG, cut short, or with the wrong ids
([bench/README.md](bench/README.md#mistakes-in-masks)).

On carparts-seg, whose val and test images are cropped, turned and recoloured
copies of training photos, it reports all of them with the help of Roboflow's
file names (59% in 0.10.0), and 14% from the pixels alone. `labelint split`
keeps all of them together. Finding such copies from the pixels is the job of
a planned check on image vectors.

## Performance

labelint loads, parses and checks in parallel. On a laptop (AMD Ryzen 7 6800H,
8 cores, Windows 11, warm file cache), with 5,120 JPEG images (coco128 copied
40 times, mostly 640 px wide) and 37,160 boxes, wall time of the whole process,
best of 3:

| Command | Time |
| --- | --- |
| `labelint lint --no-probe` (labels only) | 0.15 s |
| `labelint lint` (labels + image headers) | 0.22 s |
| `labelint lint --deep` (decode and hash every image) | 2.1 s |

## From Python

`pip install labelint` also installs a module that runs the binary and returns
the JSON report as a dict, so a notebook or a training script can stop on
errors:

```python
import labelint

report = labelint.lint("datasets/coco8/data.yaml", deep=True)
errors = [i for i in report["issues"] if i["severity"] == "error"]
for issue in errors:
    print(issue["rule"], issue.get("file", ""), issue["message"])

print(labelint.stats("datasets/coco8/data.yaml")["images"])
```

`args` passes more options, such as `args=["--allow", "missing-label"]`.
Exit codes 0 and 1 both return the report; anything else raises
`RuntimeError` with the error message. `python -m labelint` is the command
itself. The fields are described in [docs/json-report.md](docs/json-report.md).

## As a library

```rust
use std::path::Path;
use labelint::{LintOptions, LoadOptions, Severity};

fn main() -> Result<(), labelint::Error> {
    let mut ds = labelint::load(Path::new("datasets/coco8/data.yaml"), &LoadOptions::default())?;
    for issue in labelint::lint(&mut ds, &LintOptions::default()) {
        if issue.severity == Severity::Error {
            println!("{}: {}", issue.rule, issue.message);
        }
    }
    Ok(())
}
```

## Roadmap

- More classification datasets: Hugging Face parquet, next to the class
  folders and CSV files read today.
- More from the vectors of `lint --embed`: near-duplicates that differ in more
  than pixels, such as crops and frames a second apart.
- An optional second opinion from a vision-language model, local or through an
  API, on the labels the other checks doubt.
- Video and tracking datasets: track ids that jump, labels that flicker between
  frames, and splits by video.
- Polygon checks: self-intersection and tiny areas.

Ideas and bug reports are welcome, especially false positives. If a rule fires
on something that is fine, please open an issue with a small example.

## Contributing

Pull requests are welcome, and I review most of them within a day. Issues labelled
[good first issue](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
say which files to change and how to test the change. Comment on one to take it.
Those labelled
[no Rust needed](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22no+Rust+needed%22)
take Python, JavaScript, TypeScript, YAML, Docker or a dataset and some time;
[this table](https://github.com/lehuuchinh/labelint-rust/blob/main/CONTRIBUTING.md#contributing-without-rust)
sorts them by what you know.

See [CONTRIBUTING.md](https://github.com/lehuuchinh/labelint-rust/blob/main/CONTRIBUTING.md) for the details. In short: `cargo fmt`,
`cargo clippy --all-targets -- -D warnings`, `cargo test`, and add a test for
any new rule.

### Thanks

- [@sumitkhond111-del](https://github.com/sumitkhond111-del): four checks that
  make labelint agree with Ultralytics' loader: UTF-8 byte order marks (#25),
  truncated JPEGs (#28), images under 10 pixels (#27), and label files that mix
  boxes and polygons (#29); then `nc` that disagrees with `names` (#93), image
  files torchvision skips (#94), `rules --output json` (#95), class balance in
  `stats` (#96) and `labelint init` (#97); then gaps in the class ids of
  `data.yaml` (#115), class names given twice (#116), Roboflow copies of one
  photo across splits (#117), two decimals for the class balance (#118) and
  the Colab notebooks for detection (#119) and classification (#165); then
  fixes to the Pascal VOC writer (#181); then the Python module (#163) and
  the benchmark for class-folder datasets (#164); then keypoint names in the
  `data.yaml` that `convert` writes (#203), keypoint counts in `stats` (#204),
  `degenerate-polygon` (#207) and the count of vanishing boxes in `stats`
  (#226); then the LabelMe (#231) and CSV (#234) readers, `track-gap` (#232),
  `flip_idx` (#227) and track ids (#233) that survive `convert`, a faster
  search for moved copies (#235), fewer false copies among small images (#236)
  and the [introduction in Hindi](docs/i18n/README.hi.md) (#238); then
  `convert --to mot` (#253, #264), LabelMe objects in several parts (#250), CSV
  files with a column for every class (#251) and masks whose names have an
  ending (#252); then the reader for boxes in a CSV file (#268), COCO files
  that know the frames of a video (#265), GIF masks (#266) and split folders
  without a CSV file (#267).
- [@suirindo](https://github.com/suirindo): `stats` counts label files without
  images and versions its JSON (#57).
- [@Aadithya-kl](https://github.com/Aadithya-kl): `--diff` prints the planned
  changes as a unified diff (#60).
- [@yztutu](https://github.com/yztutu): three checks for class-folder
  datasets, hidden folders that torchvision reads as classes (#70), class
  folders without images (#71) and class folders that differ between splits
  (#72); the first version of `conflicting-labels` for copies filed under two
  classes (#73); and the error that names the dataset one folder down (#74).
- [@ngovanquang](https://github.com/ngovanquang): `class-missing-in-split`, a
  class with no boxes in a validation or test split, where its AP is undefined
  (#61).
- [@friedman-max](https://github.com/friedman-max): the guide to class-folder
  datasets, [docs/classification.md](docs/classification.md) (#110), and a
  faster search for moved copies (#120).
- [@viwe-monai](https://github.com/viwe-monai): EXIF orientation when probing
  image sizes (#75), and one `unused-class` issue per dataset instead of one
  per class (#76).
- [@mir-ashiq](https://github.com/mir-ashiq): the progress line for the slow
  steps on big datasets (#31).
- [@ducpt98work](https://github.com/ducpt98work): `show` turns phone photos as
  their EXIF orientation says (#122).
- [@ducpt1409](https://github.com/ducpt1409): `area-mismatch`, a COCO `area`
  far from the size of its box (#123).
- [@duc1409-aiv](https://github.com/duc1409-aiv): `--output markdown`, a report
  to post on a pull request (#124).
- [@flaviomartil](https://github.com/flaviomartil): the audit of tiger-pose
  (#125), the HTML report with the keyboard (#146) and with a button that copies
  the file list (#145), the container image (#147), the full report in the job
  summary (#144) and the FiftyOne example (#149).
- [@jay23606](https://github.com/jay23606): `show --other` draws a duplicate or
  leaked pair side by side (#142), `keypoint-never-labelled`, keypoints that
  no object labels (#222), and `fix` setting a wrong COCO `num_keypoints`
  (#224).
- [@IBCDuc](https://github.com/IBCDuc): the JSON Schema that lets editors complete
  and check `labelint.toml` (#160).
- [@kanalia7355](https://github.com/kanalia7355): `labelint completions`, Tab
  completion for bash, zsh, fish and PowerShell (#168), which also knows the
  rule names (#175).
- [@Thien021103](https://github.com/Thien021103): the example of labelint as a
  DVC stage before the training (#176).
- [@ndp-hust](https://github.com/ndp-hust): `convert --to voc` writes Pascal VOC
  (#178).
- [@namn44241](https://github.com/namn44241): `stats` counts videos, tracks
  and how long the tracks are (#189).
- [@Moaz-Khur](https://github.com/Moaz-Khur): `class-folders-differ` says which
  class ids an extra class folder shifts (#194).
- [@shiwng](https://github.com/shiwng): `convert --to coco` writes keypoint
  visibility as integers, as COCO does (#218).
- [@minutechreview](https://github.com/minutechreview): Tiny ImageNet as a
  classification dataset, with the classes of its `val/` (#249).
- [@MeHalogen](https://github.com/MeHalogen): Roboflow's multi-label export,
  with a `_classes.csv` in the folder of every split (#260).
- [@pkray2012](https://github.com/pkray2012): split folders without a CSV file,
  with a test and a line in the guide (#272).
- [@leofdezzz](https://github.com/leofdezzz): boxes in a `bbox` column of a CSV
  file, as in Kaggle's Global Wheat Detection (#284).
- [@sarthakshetty94](https://github.com/sarthakshetty94): the class names and
  the group boxes of Open Images (#286).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/lehuuchinh/labelint-rust/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/lehuuchinh/labelint-rust/blob/main/LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in labelint
by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
