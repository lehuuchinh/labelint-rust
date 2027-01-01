# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Masks in Cityscapes' layout: images in `leftImg8bit/` and masks in `gtFine/`,
  named with `_gtFine_labelTrainIds` or `_gtFine_labelIds`. `_gtFine_color` and
  `_gtFine_instanceIds` files and the `train_extra` split (which uses coarse
  masks) are left alone.

## [0.20.0] - 2026-12-31

### Added

- Boxes in a CSV file (`--format csvboxes`), as TensorFlow's tutorials write
  them, Roboflow exports them (`_annotations.csv`) and Open Images has them: a
  row for every box with its image, its class and `xmin`, `ymin`, `xmax`,
  `ymax`. All checks for boxes work and name the line, and `convert` writes
  YOLO, COCO or Pascal VOC. A file for each split, `train_labels.csv` and
  `test_labels.csv` or one in each of the folders `train/`, `valid/` and
  `test/`, is read as that split. By @sumitkhond111-del (#268).
- A CSV file of boxes with one column `bbox` that holds
  `[xmin, ymin, width, height]`, as in Kaggle's Global Wheat Detection. Without
  a column of classes, every box gets the class `object`. By @leofdezzz (#284).
- The names of the classes of Open Images. Its box files have codes such as
  `/m/0cmf2`, and the names come from a CSV file next to them with
  `class-descriptions` in its name. A box around a group (`IsGroupOf` is 1) is
  treated like a crowd region of COCO: it is no duplicate of another box, and
  `convert --to yolo` leaves it out. By @sarthakshetty94 (#286).
- Pascal VOC datasets with a folder for every split, as Roboflow exports them
  (`train/`, `valid/`, `test/`), and YOLO datasets like that without a
  `data.yaml`. Before, only one split could be read at a time, so a copy of a
  training image in `valid` was not found.
- The folders that FiftyOne writes: the images of a COCO, Pascal VOC, CVAT or
  mask dataset in `data/`, and XML files and masks in `labels/`.
- `convert --to coco` writes which image is which frame of which video, for
  tools such as MMTracking: a list `videos`, and `video_id` and `frame_id` for
  every image. A dataset without videos keeps its file as it was. By
  @sumitkhond111-del (#265).
- GIF masks, such as those of Carvana, in a folder without a `data.yaml`. The
  palette index of a pixel is its class id. Before, every image was reported as
  unlabelled. By @sumitkhond111-del (#266).
- Roboflow's `_classes.csv` in the folder of every split (`train/`, `valid/`,
  `test/`): given the folder that holds them, labelint reads one from each and
  takes the name of the folder as the split. Before, it could not tell the
  format and named `train` and `valid`, and a copy of a training image in
  `valid` was not found. The class ids follow the columns of the first file.
  By @MeHalogen (#260).
- When the folder of one split has a `_classes.csv` and the folder of another
  has none, each image of the other folder is a `missing-label`. Before,
  nothing was said, and a copy of a training image there was not found. A
  `test/` folder without a CSV file is left alone, as test sets often have no
  labels, and so are images that another CSV file names. By
  @sumitkhond111-del (#267) and @pkray2012 (#272).

### Fixed

- `convert --to mot` takes the length of a CVAT video from its file. Before, it
  was the last frame with an object, and when the video goes on after that,
  TrackEval stopped at the first box a tracker draws there. By
  @sumitkhond111-del (#264).
- A dataset without images is an error. Before, `lint` said `Checked 0 images`
  and ended with status 0, also when a download had failed. A `train` or `val` of
  `data.yaml` without images is `images-not-found`, because Ultralytics stops
  there. For `test`, which training does not need, this is a warning now, and so
  is a folder that does not exist.
- A JSON file with a list of images in the layout of another tool, such as
  BDD100K or Create ML, is an error that says so. Before, labelint took it for a
  Label Studio project without boxes, and found no problems.
- When none of the images of a YOLO dataset has a label file, `lint` says where
  it looked, since it may be another format.
- A Label Studio box that is larger than its image, or has its centre outside,
  is a `box-out-of-bounds`. Before, labelint said nothing about it.

## [0.19.0] - 2026-12-27

### Added

- `convert --to mot` writes the videos of a CVAT for video or MOT dataset as
  MOT Challenge ground truth: for each video `gt/gt.txt` with the track ids as
  they are, `seqinfo.ini`, `gt/labels.txt` and, with `--copy-images`, the
  frames in `img1/`. Frames count from 1 and boxes are not clipped, as in MOT.
  MOT17 and MOT20 written to MOT again keep all 1,541,621 rows, but for the
  visibility, which becomes 1. The `convert` tool for agents writes MOT too. By
  @sumitkhond111-del (#253).
- CSV labels with a column for every class, 1 where it applies and 0 elsewhere:
  Roboflow's `_classes.csv` and the ISIC challenges. By @sumitkhond111-del
  (#251).
- Folders of masks whose names have an ending, such as `0001_mask.png`, `_L`
  (CamVid) or `_segmentation` (ISIC). Before, every image was reported as
  unlabelled. By @sumitkhond111-del (#252).

### Fixed

- A LabelMe object drawn in several parts, polygons with the same label and
  `group_id`, is one object. Before, `stats` counted every part and `convert`
  wrote one car as two. By @sumitkhond111-del (#250).
- Tiny ImageNet is read as a classification dataset: `train/` as class
  folders, and the class of each image of `val/` from
  `val/val_annotations.txt`. Before, `labelint lint tiny-imagenet-200` read it
  as a YOLO dataset and reported every image as unlabelled. `test/`, whose
  classes are not known, is left out. By @minutechreview (#249). In
  docs/audits.md: 27 of its photos are in two classes.

## [0.18.0] - 2026-12-23

### Added

- Semantic segmentation datasets (`--format masks`): a `data.yaml` with
  `masks_dir` and `label_mapping`, as Ultralytics' semantic task reads it, or
  folders of images and masks. Before, labelint said that every image of such a
  dataset had no label. Three new rules: `binary-mask-255`, masks of 0 and 255,
  whose object trainers ignore; `lossy-mask`, masks saved as JPEG; and
  `color-mask`, colour pictures instead of class ids. Masks of another size,
  with ids that are no class, or without an image are reported too, `stats`
  counts the pixels of each class, and `show` and the HTML report lay the mask
  over the image. The guide is docs/semantic-segmentation.md.
- `track-gap`, a warning: a track that vanishes for 1 to 3 labelled frames and
  comes back, usually a box somebody forgot. A gap that follows a CVAT
  `outside="1"` frame is not reported, nor are frames that nobody labelled. In
  MOT17 and MOT20 it finds all 240 planted gaps and reports nothing on the
  ground truth as it is. By @sumitkhond111-del (#232).
- LabelMe datasets (`--format labelme`), as LabelMe and X-AnyLabeling write
  them: rectangles, polygons, circles, rotated boxes, and masks by their box.
  The files may lie next to the images or in a folder of their own, and
  folders named `train`, `val` or `test` are the splits. Lines and points are
  counted under `not-checked`. By @sumitkhond111-del (#231).
- Classification labels in a CSV file (`--format csv`), the layout of many
  Kaggle competitions: `train.csv` with a column of images and one of classes,
  next to the images. A missing image, a row without a class, a class that is
  not in `--classes` and an image listed twice are reported on their lines,
  and `split --out` copies the images into class folders. By
  @sumitkhond111-del (#234).
- `convert --to coco` writes the tracks of MOT and CVAT videos as `track_id`,
  and the COCO reader reads them. Every video counts its tracks from the start
  again, so those of several videos are numbered anew. By @sumitkhond111-del
  (#233).
- An introduction in Hindi. By @sumitkhond111-del (#238).

### Changed

- `class-missing-in-split` also checks the images of a CSV file and masks.
- `lint --deep` and `split` find moved copies about a fifth faster on CIFAR,
  with the same results. By @sumitkhond111-del (#235).
- Images smaller than 32 px, such as Fashion-MNIST's, must also match as a
  whole to be copies. That leaves 814 `duplicate-image` reports there instead
  of 1,895; the 24 closest pairs among those that are gone all show two
  different products. By @sumitkhond111-del (#236).

### Fixed

- `convert --to yolo` lost every label when the names of the images held a
  folder `images`, as in the COCO exports of Label Studio: Ultralytics looked
  for them elsewhere and trained on images without objects. Two images that
  would share a label file, such as `a.jpg` and `a.png`, no longer do (#239).
- `convert --to yolo` keeps the `flip_idx` of the source `data.yaml`; before, a
  pose dataset whose keypoint names do not say left and right lost it. By
  @sumitkhond111-del (#227).

## [0.17.0] - 2026-12-20

### Added

- `--output sarif` writes SARIF 2.1.0 for GitHub code scanning. Uploaded with
  `github/codeql-action/upload-sarif`, every finding becomes an alert in the
  repository's Security tab at its label file and line, with the image as a
  related location, and alerts that a later run no longer finds are closed.
  Paths are relative to the current directory (`%SRCROOT%`); a report keeps at
  most 25,000 results, the most GitHub takes in one run (#82).
- `stats` counts YOLO boxes that shrink to 2 px or less at `--imgsz` (640 by
  default, 0 to turn it off), under `box_sizes.vanishing` in `--output json`
  and as an `At imgsz ...` line after `Box sizes`. By @sumitkhond111-del
  (#226).
- `labelint fix` sets a COCO `num_keypoints` that is wrong for its object
  (`wrong-num-keypoints`) to the number of labelled keypoints. By @jay23606
  (#224).
- `vanishing-box`, a warning: a YOLO box that shrinks to 2 px or less when
  Ultralytics resizes the image to the size it trains at (`--imgsz`, 640 by
  default, 0 to turn it off). Its augmentation then scales the image by 0.5
  to 1.5 and drops every box that ends up 2 px wide or tall or less, so a
  box of 1.33 px or less at that size is never trained on. This happens to
  small objects in large photos, such as drone pictures. Read from
  Ultralytics 8.4.228; no false alarm on eight of its datasets (87,411
  objects).
- CVAT skeletons are read as keypoints, in images and in video tracks, so
  the pose checks and `stats` cover them and `convert` turns a CVAT pose
  task into a YOLO pose dataset for Ultralytics (`kpt_shape`, `kpt_names`,
  and `flip_idx` when the names say left and right) or COCO keypoints with
  the skeleton's edges. A point marked `outside` is missing and an
  `occluded` one hidden, as CVAT reads them back; the box is the one around
  the labelled points. They were counted under `not-checked` before.
- `degenerate-polygon`, a warning: a polygon whose area is zero, or under a
  thousandth of its box, which leaves segmentation an empty mask to train.
  Read from YOLO, COCO, CVAT and Label Studio polygons. No false alarm on
  carparts-seg (32,658 polygons) or package-seg (11,836). By
  @sumitkhond111-del (#207).
- `stats` counts how often each keypoint of a pose dataset is labelled, per
  split, also under `keypoints` in `--output json`. On Ultralytics'
  dog-pose, it shows that four of the 24 keypoints are labelled in none of
  the 8,476 dogs. By @sumitkhond111-del (#204).
- `keypoint-never-labelled`, a warning: a keypoint of a pose dataset that no
  object labels in any split, so a model never learns it. It names the
  keypoints, or counts them from 0 when `kpt_names` is absent. Datasets with
  `kpt_shape: [k, 2]` are not checked, since Ultralytics counts `0 0` as
  labelled there. By @jay23606 (#222).

### Fixed

- `convert --to coco` wrote keypoint visibility as `2.0`; it now writes the
  integers `0`, `1` and `2` of COCO's own files. Coordinates keep their two
  decimals. By @shiwng (#218).

## [0.16.0] - 2026-12-19

### Added

- `stats` counts the videos and tracks of a tracking dataset, per split, and
  gives the shortest, median and longest track in frames, also under `videos`
  in `--output json`. By @namn44241 (#189).
- `class-folders-differ`, an error: a split whose class folders are not those
  of `train`. torchvision numbers the classes of each split on its own, so a
  missing or extra folder shifts the ids of the classes after it, and
  validation is scored against the wrong ids. The message names the first
  class whose id changes, and a folder that differs from a class only by case
  or spaces. By @yztutu (#72); extra folders by @Moaz-Khur (#194).
- A Python module comes with `pip install labelint`: `labelint.lint(path)`
  and `labelint.stats(path)` return the JSON report as a dict, and
  `python -m labelint` runs the command. By @sumitkhond111-del (#163).
- `bench/planted_classes.py` plants mistakes in a copy of a class-folder
  dataset and counts what `lint --deep` finds: 160 of 160 on Imagenette 160,
  with no false alarm. By @sumitkhond111-del (#164).

- Checks for pose datasets:
  - `wrong-flip-idx`, an error: `flip_idx` in `data.yaml` does not pair each
    keypoint with its mirror twin. Ultralytics refuses a wrong length, stops
    at an entry that is not a keypoint, and silently trains flipped images
    with the keypoints in the wrong places when the pairs are wrong. When
    `kpt_names` say left and right, the message gives the list they call for.
  - `no-flip-idx`, a warning: a YOLO pose dataset without `flip_idx`, which
    Ultralytics trains without left-right flips. Ultralytics' own
    `dog-pose.yaml` is one.
  - `keypoint-at-origin`, a warning: a keypoint at (0, 0) that counts as
    labelled. With `kpt_shape: [k, 2]`, Ultralytics cannot tell a missing
    point, so `0 0` trains as a point in the top-left corner.
  - `wrong-num-keypoints`, a warning: a COCO `num_keypoints` of 0 for an
    object with labelled keypoints, which pycocotools leaves out of keypoint
    evaluation and MMPose's top-down training skips; a count above 0 for an
    object with nothing labelled; or no `num_keypoints` at all, on which
    pycocotools stops with a KeyError.
  - A COCO `keypoints` list whose length does not fit the keypoints its
    category names is a `parse-error`.
  - `kpt_names` in `data.yaml` are read, and messages name the keypoints.
    `convert --to yolo` writes them, so the names survive a round trip. By
    @sumitkhond111-del (#203).

### Fixed

- `fix` cleared a keypoint outside the image to `0 0` in a YOLO pose file
  with two values per keypoint. Ultralytics trains `0 0` there as a point in
  the top-left corner, so the keypoint now goes to the nearest point of the
  border.

### Changed

- When the format cannot be detected because the dataset sits one folder
  down, as unpacked zips do, the error names that folder. By @yztutu (#74).

## [0.15.0] - 2026-12-15

### Added

- labelint reads tracking videos in the MOT Challenge format, which MOT15 to
  MOT20, DanceTrack, SportsMOT and CVAT's "MOT 1.1" export use: a folder per
  video with `gt/gt.txt`, the frames in `img1/`, and `seqinfo.ini` and
  `gt/labels.txt` when they are there. Give the video folder, a folder of
  videos, or `MOT17/` with its splits. A box that evaluation ignores (flag 0)
  counts as a crowd region, so `convert` writes it as one. MOT17 draws the
  whole of a person who is partly out of the picture, so in MOT
  `box-out-of-bounds` reports only boxes that miss the picture altogether,
  and a sliver at the border is someone walking out, not a `tiny-box`.
- Three rules check the objects that a video follows, in MOT and in CVAT for
  video, whose track ids labelint now keeps:
  - `repeated-track-id` (error): a track id on two boxes of one frame.
    TrackEval stops at it.
  - `track-class-change`: a track that changes class.
  - `track-jump`: a box that lands far from where its track was going, or
    changes size at once, compared with the steps just before and after.
    Often another object took the id. `show --other` draws both frames.
- `split` keeps the frames of each video in one split.

On the ground truth of MOT17 and MOT20, with 40 mistakes of each kind planted
three times over (`bench/tracks.py`), the track rules find 114 and 120 of 120
id swaps, 118 and 120 boxes moved out of place, and every size typo, repeated
id and class change, with no false alarm. The other rules find two tracks on
one person in both datasets.

### Changed

- `tiny-box` and `extreme-aspect-ratio` leave out crowd regions (COCO
  `iscrowd`), which trainers and evaluation ignore.

## [0.14.0] - 2026-12-15

### Added

- A Colab notebook for classification datasets in class folders,
  `examples/classification.ipynb`. By @sumitkhond111-del (#165).
- `labelint completions <shell>` prints a completion script for bash, zsh,
  fish or PowerShell. By @kanalia7355 (#168).
- Shell completions now offer the rule names after `labelint rules` and
  after `-A`/`--allow`. By @kanalia7355 (#175).
- An example of labelint as a DVC stage before the training, in
  `examples/dvc/`. By @Thien021103 (#176).
- `labelint convert --to voc` writes Pascal VOC: one XML file per image in
  `Annotations/`, the images of each split in `ImageSets/Main/<split>.txt`
  and, with `--copy-images`, the images in `JPEGImages/`. Polygons and
  oriented boxes become their bounding boxes, keypoints are left out, and
  crowd regions are marked `difficult`. By @ndp-hust (#178), with fixes by
  @sumitkhond111-del (#181): splits such as `train2017` go to `train.txt`, the
  name VOC tools look for, and many images with one file name no longer slow
  the writer down.

### Fixed

- `convert` no longer counts a box as clipped, or marks it `truncated` in VOC,
  when it leaves the image by less than the two decimals it is written with.
  The last digit of a YOLO file is often enough: COCO128 has 42 such boxes.
  By @sumitkhond111-del (#181).

## [0.13.1] - 2026-12-13

### Added

- A JSON Schema for `labelint.toml`, in `schemas/labelint.schema.json`. An
  editor that reads it completes the settings and the rule names, shows what
  they mean, and underlines mistakes while you type. In VS Code with Even
  Better TOML, put this line at the top of the file:
  `#:schema https://raw.githubusercontent.com/lehuuchinh/labelint-rust/main/schemas/labelint.schema.json`.
  By @IBCDuc (#160).

### Fixed

- COCO files that give one category id to different classes: when `train` says
  1 is `cat` and `val` says 1 is `dog`, `lint` now reports it
  (`invalid-reference`) with both names and files. labelint used to take the
  first file's name for both, so `stats` counted the dogs as cats and `convert`
  wrote them as `cat` without a warning. Every command now goes by the names.
  Reported by @piigii (#158).

## [0.13.0] - 2026-12-12

### Added

- `lint --embed` finds wrong labels without a trained model (new rule
  `suspect-class`). DINOv2-small turns every labelled object, or every image of
  a class folder, into a vector, and labelint reports those that look like
  another class. In african-wildlife (before its rebuild of 8 December) it
  reports seven boxes, and all seven are wrong; in CIFAR-10 it finds 545 of 600
  images moved to a wrong folder. The model runs on the CPU, inside labelint:
  no Python, no GPU and no other library. labelint does not download the
  weights (88 MB); it finds them in the Hugging Face cache or takes
  `--embed-model FILE`.
- labelint reads the files of two annotation tools, so mistakes can be found
  before the dataset is exported and corrected where they were made:
  `annotations.xml` of CVAT (for images and for video) and the JSON or JSON-MIN
  export of Label Studio. Every command works on them except `fix`, which
  leaves them alone. In coco128, dota8, carparts-seg, crack-seg, package-seg
  and brain-tumor, written in both formats, `lint` finds the same box problems
  as in the YOLO files, and a file with a million boxes takes 1.5 s.
- `labelint convert` writes YOLO OBB from turned boxes. Label Studio's plain
  YOLO export writes a turned box as if it were upright, and for a task with
  several annotations it keeps the oldest without saying so; labelint says it.
- New rule `not-checked` (note): what a CVAT or Label Studio file holds that
  labelint does not check, such as lines and keypoints.
- Oriented boxes (YOLO OBB, a class and four corners) are checked as what they
  are, and not through the upright box around them. Corners on one line are a
  `degenerate-box`, `tiny-box` and `extreme-aspect-ratio` measure the sides of
  the turned box, and `duplicate-box` and `conflicting-labels` compare the
  turned boxes, whatever corner each starts with. A dataset counts as oriented
  when at least 90% of its polygons have four corners.
- New rule `mixed-label-files` (error): a YOLO split has label files with boxes
  and others with polygons. One such file is enough for Ultralytics to refuse
  to train a segment or OBB model, and it says only how many rows there are;
  labelint names the files.
- A label line in DOTA's own format, or with the angle of an oriented box or a
  confidence as a fifth value, now gets a `parse-error` that says what to write
  instead.

### Fixed

- `box-out-of-bounds` is no longer reported for oriented boxes, which keep their
  corners outside the image when an object is cut off at the border: it was
  reported for 17 of the 133 boxes of Ultralytics' dota8. `labelint fix` would
  have cut those corners off.
- Two oriented boxes that cross are no longer a `duplicate-box` because the
  upright boxes around them match.

## [0.12.0] - 2026-12-12

### Added

- `labelint show --other IMAGE` draws a second image to the right of the
  first, at the same height, with both sets of labels, to compare a duplicate
  or leaked pair. `show_image` of `labelint mcp` takes it as `other_image`
  (#142, by @jay23606; closes #54).
- `labelint split` makes new splits of classification datasets: it copies the
  images of class folders to `<out>/<split>/<class>/`, with each class in
  proportion and near-identical images in one split. Every split gets a folder
  for every class, so that torchvision and Ultralytics give the classes the
  same ids. After an 80/20 split of CIFAR-10, `lint --deep` finds no val image
  with a copy in train, and 424 of 12,000 with `--group none`.
- `lint --predictions` works on classification datasets: give it a CSV file
  with the probability of each class, or the files of Ultralytics
  `yolo classify predict save_txt=True`, and it reports images that are
  probably in the wrong class folder (`wrong-class`).
- The HTML report can be reviewed with the keyboard: each picture is a button
  that Tab reaches and Enter or Space opens, the left and right arrow keys (or
  the Previous and Next buttons) step through the pictures of the current
  filter, and closing the enlarged picture puts the focus back on the one that
  was opened (#146, by @flaviomartil; closes #129).
- The HTML report has a "Copy file list" button, which copies the files of all
  issues that match the filters (#145, by @flaviomartil; closes #130).
- A container image for `linux/amd64` and `linux/arm64`,
  `ghcr.io/lehuuchinh/labelint`, is published with each release, starting with
  this one (#147, by @flaviomartil; closes #136).
- The GitHub Action can write the whole Markdown report to the job summary,
  with a table per rule, instead of one line with the counts: set
  `summary: full` (#144, by @flaviomartil; closes #131).
- `examples/fiftyone_tags.py` opens a dataset in FiftyOne with the rule of each
  issue as a tag on its image (#149, by @flaviomartil; closes #139).

### Fixed

- The GitHub Action works on the current Windows runners, which no longer have
  the `unzip` command that it used to unpack labelint.
- A classification dataset with its class folders in `images/`, such as
  CUB-200 and Stanford Dogs, is no longer read as a YOLO dataset without
  labels: labelint says to give it the `images` folder.
- `labelint split` keeps copies that were moved, cropped or zoomed a little on
  one side, as `lint --deep` has reported them as leaks since 0.10.0. On
  tiger-pose, whose images are frames of one video, 42 of the 52 val and test
  images had such a copy in an earlier split; now none has.

## [0.11.0] - 2026-12-12

### Added

- New rule `class-id-gap` (error): class ids in `data.yaml` `names` do not run
  from `0` to `n - 1` (or `names` is empty), which Ultralytics refuses before
  training (#115, by @sumitkhond111-del; closes #100).
- New rule `duplicate-class-name` (warning): reports classes that share the
  same name after trimming spaces and ignoring case (#116, by
  @sumitkhond111-del; closes #101).
- New rule `same-source-in-splits` (warning): reports Roboflow exports of the
  same source photo (`<source>.rf.<hash>.<ext>`) appearing in more than one
  split, even without `--deep` or when augmentation changed the pixels; pairs
  already confirmed as `split-leakage` by `--deep` are not reported twice
  (#117, by @sumitkhond111-del; closes #102).
- [examples/quickstart.ipynb](examples/quickstart.ipynb): a Colab quickstart
  notebook that installs `labelint` via `pip`, lints Ultralytics'
  `african-wildlife` dataset, inspects the JSON report, and renders a finding
  with `labelint show` (#119, by @sumitkhond111-del; closes #106).
- [bench/roboflow.py](bench/roboflow.py) counts `same-source-in-splits` too:
  on carparts-seg with the Roboflow names, labelint now reports all 664 leaked
  val and test images (391 in 0.10.0).
- New rule `area-mismatch` (warning): the `area` of a COCO box differs from
  its width x height by more than half, such as an `area` of 0 or one in
  another unit. COCO evaluation sorts objects into small, medium and large by
  `area`. Polygons and crowd regions, whose `area` is their own, are not
  checked (#123, by @ducpt1409; closes #2).
- `lint --output markdown` writes the findings as a pull-request comment: the
  counts, then a table per rule with each issue's file, line and message,
  collapsed when it lists more than 10. `--max-per-rule` limits the rows
  (#124, by @duc1409-aiv; closes #3).
- On a terminal, `lint`, `fix`, `stats`, `convert` and `split` show how far
  they are on one line of stderr while they read image headers, hash images
  and compare them, such as `comparing images 41,000/60,000`. The line is
  erased when the step ends, and nothing is written when stderr is not a
  terminal (#31, by @mir-ashiq; closes #9).
- [docs/audits.md](docs/audits.md): the audit of Ultralytics' tiger-pose, where
  52 of the 53 val images are a frame or two from a train frame (#125, by
  @flaviomartil).

### Changed

- `lint --deep` reuses block sums and split ranks when looking for moved
  copies, without changing which candidates are checked: on CIFAR-10 it takes
  about 13 s instead of 15 s (#120, by @friedman-max).
- `labelint stats`: format class balance ratios below `10x` with two decimals
  (dropping trailing zeros, e.g. `1.05x`, `1.96x`, `2.03x`, `2x`); ratios
  from `10x` up remain whole numbers (#118, by @sumitkhond111-del; closes
  #103).
- Library: `LintOptions` has a `progress` field (false by default), and
  `lint::probe_sizes`, `phash::find_duplicates` and
  `phash::near_duplicate_links` take a `progress` argument (#31).

### Fixed

- `labelint show` and the `show_image` tool of `labelint mcp` turn the picture
  as its EXIF orientation tag says before drawing the labels, so boxes on
  phone photos stored sideways land where they belong (#122, by @ducpt98work;
  closes #77).

## [0.10.0] - 2026-12-10

### Added

- `lint --deep` finds copies in a later split that were moved, cropped or
  zoomed a little, and perhaps mirrored: candidates are picked by their 8 x 8
  block means, whole or cut to the middle 84%, and confirmed on the pixels at
  about 640 shifts and zooms. On ciFAIR's hand-checked list of the 1,177
  CIFAR-10 and CIFAR-100 test images with a near-copy in train, it finds 559
  (153 before), and it reports 211 that the list misses, 209 of which show
  the same photo (#104). On the planted benchmark, it finds 68% of copies with
  8% cut from every side (0% before) and 68% of copies tilted by 3 degrees
  (13% before), with no false alarm. The search compares every later image
  with every earlier one, so its cost grows with the product of the split
  sizes: on CIFAR, 10,000 test against 50,000 training images, `lint --deep`
  takes 16 s instead of 3.4 s (#112).
- [bench/cifair.py](bench/cifair.py) scores leakage on CIFAR-10 and
  CIFAR-100 against ciFAIR.
- [docs/classification.md](docs/classification.md): a guide to class-folder
  datasets, with a runnable example of `lint` and `stats` (#110, by
  @friedman-max; closes #107).

## [0.9.0] - 2026-12-10

### Added

- New rule `class-count-mismatch` (error): `nc` in `data.yaml` disagrees with
  the number of classes in `names`, which Ultralytics refuses before training
  (#93, by @sumitkhond111-del; closes #78).
- New rule `ignored-image-file` (warning): in a class-folder dataset, warns
  about picture files that torchvision's `ImageFolder` skips (`.heic`, `.avif`,
  `.gif`, `.heif`, `.jfif`, `.dng`, `.mpo`, `.pfm`) (#94, by
  @sumitkhond111-del; closes #79).
- `labelint rules --output json` prints the rule list (or a single rule when
  named) as JSON with `code`, `severity`, `summary`, `advice` and `fixable`
  (#95, by @sumitkhond111-del; closes #80).
- `labelint stats` now reports class balance (`class balance: largest ...`) in
  text output and `class_balance` (`largest`, `smallest`, `ratio`) in JSON
  (#96, by @sumitkhond111-del; closes #81).
- `labelint init [DIR]` writes a starter `labelint.toml` with every setting
  commented out at its default value, and refuses to overwrite an existing file
  (#97, by @sumitkhond111-del; closes #83).
- New rule `class-missing-in-split` (warning): a class that has boxes in one
  split but none in a validation or test split cannot be evaluated there, as
  its AP is undefined and mAP silently leaves it out. Splits with no label
  files at all, such as a test split shipped as images only, are skipped
  (#61, by @ngovanquang; closes #1).

### Changed

- `unused-class` is reported once per dataset instead of once per class:
  "68 of 80 classes have no annotations: bicycle (1), fire hydrant (10), ...",
  so one line per class no longer buries everything else in the report on
  small samples and partial exports (#76, by @viwe-monai; closes #19). The
  text report shortens long class lists at a list separator; the JSON report
  keeps all of them. The baseline key includes the message, so a baseline
  that holds `unused-class` entries needs `--write-baseline` once after this
  change.

### Fixed

- `empty-class-folder` also reports a class folder that holds only pictures
  torchvision's `ImageFolder` skips, such as `.heic` photos: torchvision finds
  no file to load in it and refuses the split. labelint counted them as
  images and said nothing (#98).
- Image size probing now respects the EXIF orientation tag: `size-mismatch`
  and `box-out-of-bounds` no longer fire on phone photos stored with
  orientations 5–8 (width and height swapped) (#75, by @viwe-monai;
  closes #6).

## [0.8.0] - 2026-12-09

### Added

- `--deep` reports `conflicting-labels` when copies of an image in a
  classification dataset are in folders of different classes, and names both
  classes. One of the two labels is wrong, and the model learns it or is
  scored against it. In Imagewoof (imagewoof2-320), six photos are in two
  breed folders each, three of them across train and val: a puppy is a
  Shih-Tzu in val and a Border terrier in train. @yztutu wrote the first
  version of this check in #73 (closes #67).
- `empty-class-folder` reports a class folder with no images in a split,
  which torchvision's `ImageFolder` refuses to load (#71, by @yztutu;
  closes #65).

### Fixed

- `--deep` no longer takes different handwritten digits, sketches and other
  strokes on a dark ground for copies of each other. On MNIST, 0.7.0
  reported 2,689 test images as leaked from train and 13,012 duplicates,
  different digits by different hands, `1`s in nearly half of them; there
  are none now. Images
  that are half dark or more are hashed and compared on thumbnails made with
  a symmetric filter, and a pair of them counts as copies only when their
  strokes correlate 0.99 or more, which also finds their mirrored and
  re-encoded copies: of 40 copies planted in MNIST, 0.7.0 found 22 with 6
  false alarms, and labelint now finds all 40 with none. On brain MRI scans,
  neighbouring slices of one scan are no longer reported as copies. Copies of
  such images tilted by 3 degrees are missed now, as they mostly are on
  other images.
- `--deep` compares images that are half white or more, such as product
  photos and clip art on a white background, the way it compares strokes on
  a dark ground: on their negative, hashed with a symmetric filter and
  confirmed on their ink, the pixels that are not white. Objects of the same
  outline, such as bottles, were taken for copies on the shared white
  around them. In CIFAR-100, judged by eye, 10 such pairs are gone and about
  20 real copies are found that were missed; 5 copies moved by a pixel or
  two are missed now, and different cockroaches with their legs spread the
  same way can still pass. In CIFAR-10, 8 copies are new and 2 are missed.
  Of 456 copies of 76 objects on white, mirrored, enlarged, blurred, made
  30% brighter or re-encoded as JPEG, labelint found 241 before and 421 now.
- A copy of a nearly symmetric image, such as a brain scan, mirrored or
  turned, is found even when its hashes match better unturned: the pixels
  are checked at every turn the hashes allow.

### Changed

- `--deep` is faster and needs far less memory on large sets of look-alike
  images. On MNIST (70,000 images) it takes 45 s instead of 207 s and peaks
  at 462 MB instead of 2.1 GB; on Fashion-MNIST, 59 s and 388 MB instead of
  84 s and 1.1 GB. Each image now looks up and confirms its own candidate
  copies, in parallel, without a table of all candidate pairs.

## [0.7.0] - 2026-12-08

### Added

- Image classification datasets with one folder per class, as torchvision's
  `ImageFolder` and Ultralytics' classify task read them
  (`<split>/<class>/<image>`, or `<class>/<image>` without splits). They are
  detected from the layout or chosen with `--format imagefolder`. The file
  rules, `unused-class`, `--deep` duplicates and leakage, and `show` work on
  them; an image outside a class folder is `missing-label`. `stats` lists the
  images of each class in each split, and its JSON has `images_per_split` for
  every class. The lint summary has `classes`.
- `fix --diff` prints the planned changes as a unified diff, with paths
  relative to the dataset folder, so they can be reviewed or applied with
  `git apply` or `patch -p1`. It keeps CRLF line endings and stays fast on
  large COCO files (#60, by @Aadithya-kl; closes #55).
- `stats` counts YOLO label files that have no image
  (`labels_without_image`), which `lint` reports as `missing-image`, and its
  JSON starts with `schema` and `labelint` like the other reports (#57, by
  @suirindo).
- `hidden-class-folder` warns about hidden folders in a split, such as
  `.ipynb_checkpoints`, which torchvision's `ImageFolder` reads as a class
  (closes #64).
- [bench/](bench/README.md): scripts that measure how many problems labelint
  finds on datasets where the answer is known. `planted.py` plants label and
  file problems and changed copies of training images in a copy of a real
  dataset; `roboflow.py` uses the source-photo names of a Roboflow export as
  the truth for leakage. Results for 0.6.0 are in the README.

### Fixed

- `fix` no longer clips a box that, clipped, would lie on another object of
  its class (IoU 0.5 or more). Such a box was most likely moved from where it
  belongs, and clipping turned it into a box that lints clean but labels the
  wrong object. A Gemini agent using `labelint mcp` found this on a box
  planted in Construction Site Safety; `fix` now leaves it for a person and
  says why.

## [0.6.0] - 2026-12-07

### Added

- `labelint fix` fixes the issues that have one right answer: it removes
  degenerate boxes and the second copy of duplicate boxes, and clips boxes
  that stick out of the image, with their polygons and keypoints. It shows the
  changes first and writes them with `--write`. Only those objects change:
  other YOLO lines, line endings, COCO key order and layout, and VOC comments
  stay as they were. A box on an image whose annotated size differs from its
  real size is not clipped (on CPPE-5 all 22 boxes outside their image are of
  this kind), and a polygon is removed as a duplicate only when it is an exact
  copy. Settings in `labelint.toml` apply. The issues of other rules are
  counted as left for a person to decide. `--output json` writes the plan in
  a versioned format, described in [docs/json-report.md](docs/json-report.md).
- `labelint mcp`, a Model Context Protocol server on standard input and
  output, so that coding agents (Claude Code, Codex, Gemini CLI, Cursor,
  VS Code, Antigravity) can use labelint on their user's plan or key. Its
  tools are `lint`, `explain_rule`, `show_image`, `stats`, `plan_fixes`,
  `apply_fixes`, `split` and `convert`, with read-only and destructive hints.
  Each runs the labelint binary, so its answers are the command line's. Setup
  for each agent and an `AGENTS.md` snippet are in
  [docs/agents.md](docs/agents.md). Built with the official Rust SDK, `rmcp`,
  which makes the binary about 2 MB larger; `--no-default-features` leaves it
  out.
- `labelint show` draws an image with its labels: every object outlined in a
  color of its class and numbered as the reports number them, one highlighted,
  and with `--crop` only the area around it, enlarged.
- `labelint rules <RULE>` explains a rule and how to fix its issues.

### Changed

- Issues found while reading a YOLO label file (`not-normalized`,
  `parse-error`, `mixed-label-rows`) now name their image in the JSON report,
  and `not-normalized` the object, so that an agent can look at it.

## [0.5.0] - 2026-12-07

### Added

- Settings in `labelint.toml`, or under `[tool.labelint]` in `pyproject.toml`,
  found in the dataset's directory or above it: defaults for the flags of
  `lint` (`[lint]`), per-rule severity or `off` (`[severity]`), and issues to
  drop by file glob (`[[ignore]]`). Flags still win. `--config FILE` reads
  another file and `--no-config` none; the text report names the file used.
- The JSON report has a version, `"schema": 1`, and a documented format
  ([docs/json-report.md](docs/json-report.md)): within a version, fields are
  only added. Each issue now also gives its `split`, `image`, `annotation`
  (the object's index in the image) and, for duplicates and leaks,
  `other_image`. The summary names the `settings` file and what the
  `baseline` hid.
- Baselines: `lint --write-baseline FILE` records the issues found, and
  `lint --baseline FILE` (or `baseline` in `[lint]`) hides them, so CI fails
  on new problems only. Issues match on rule, file and message, not line, and
  paths are stored relative to the baseline so it works from any directory.
  The report says how many baseline entries are gone.
- `convert` keeps segmentation polygons and keypoints (#20). YOLO segment and
  pose lines become COCO `segmentation` (with the polygon's area) and
  `keypoints`/`num_keypoints`, with keypoint names on the category, and back.
  Polygons are clipped to the image edge, not just their box. Since a YOLO
  dataset holds one kind of line, the YOLO output is a pose dataset when any
  object has keypoints (with `kpt_shape`, and `flip_idx` when COCO keypoint
  names have `left` and `right` in them) and a segmentation dataset when any
  object has a polygon. There, boxes become rectangles and COCO polygons in
  several parts are joined into one along zero-width seams. On carparts-seg,
  YOLO to COCO and back changes no coordinate by more than 1e-5.
- [Dataset audits](docs/audits.md): what labelint found in public datasets
  (Ultralytics carparts-seg, package-seg, african-wildlife, HomeObjects-3K,
  signature, medical-pills; Hugging Face cppe-5) and where it was reported.
- `LoadOptions::geometry` keeps polygon and keypoint coordinates in
  `Annotation::geometry`. It is off by default, so `lint` uses no more memory.

### Changed

- Library: `report::write_json` takes the dataset, to name each issue's image,
  and `Summary` has `settings` and `baseline`.

### Fixed

- COCO boxes written by `convert` could end 0.01 px past the image edge,
  because the corner and the size were rounded separately.
- A COCO polygon with an odd number of values could crash labelint when its
  first points were the corners of the box.

## [0.4.0] - 2026-12-07

### Added

- Binary wheels for PyPI, built with maturin for Linux (x86_64, aarch64),
  macOS (arm64, x86_64) and Windows (x64), so that `pip install labelint` and
  `uvx labelint` work without Rust (#22).
- A GitHub Action: `uses: lehuuchinh/labelint-rust@v0.4.0` downloads the
  release binary for the runner (Linux x86_64 and ARM64, macOS Apple silicon,
  Windows x86_64), lints the dataset and shows the problems as annotations.
  The job fails when there are errors. Inputs: `path`, `args` and `version`.
- Hooks for [pre-commit](https://pre-commit.com): `labelint` builds labelint
  with Cargo, `labelint-system` runs the one on your `PATH`. They lint the
  dataset when a commit changes one of its files.
- `lint --predictions PATH` compares the labels with a model's predictions and
  reports objects the model finds where nothing is labelled
  (`unlabeled-object`), labels the model sees as another class (`wrong-class`)
  and boxes that only partly overlap the model's box (`misplaced-box`), most
  confident first. It reads a directory of Ultralytics `save_txt` +
  `save_conf` files or a COCO results JSON file. `--pred-conf` sets the
  confidence threshold (default 0.5). The HTML report draws the model's box.
- `lint --output-file FILE` and `stats --output-file FILE` write the report to
  a file, always as UTF-8. Windows PowerShell 5 writes UTF-16 with `>`, which
  doubled the size of an HTML report and broke JSON readers.
- `--deep` finds copies that augmentation rotated by a quarter turn, turned
  upside down or mirrored, and says how the copy was turned. On Ultralytics'
  carparts-seg, where Roboflow file names show which images are copies, 1% of
  the 656 leaked val and test images were found before and 57% now.
- Roboflow exports name every copy after its source image
  (`<source>.rf.<hash>.<ext>`). `--deep` compares copies of one source in two
  splits once more, tilted by up to 30 degrees, and reports them as leakage
  when their pixels match. `split` keeps them in one split.
- `split` keeps frames of one scene taken seconds apart in one split even when
  they are not copies, unless they are scans on a black background, whose
  shared outline would chain different patients into one group. On KITTI, 57
  such pairs were left on both sides before.

### Changed

- `--deep` confirms every pair of close hashes on the pixels of the middle of
  the two images, which must match in grey levels and in fine detail. Concrete
  and crack textures, black corners left by rotation and fixed cameras gave
  unrelated images close hashes: on crack-seg, 58 reported duplicates fall to
  19, all of them copies, and on package-seg 142 leaks between frames far apart
  in the video fall to 38. Messages call a pair a copy or a near-duplicate and
  give the pixel correlation as well as the hash distance.
- `split` stops with an error, before writing any file, when a split would get
  no images (for example because one group of related images holds them all),
  and a ratio of 0 is an error. Ratios that do not add up to 1 are used as
  weights, as before, and `split` now says so.
- `stats --output` accepts only `text` and `json`. `github` printed JSON.

### Fixed

- Pascal VOC: an image listed in two of the `ImageSets/Main` files is reported
  as `split-leakage`, as it is for YOLO and COCO. Only the first listing was
  kept.
- YOLO: when two splits point at the same folder or list (Ultralytics'
  `coco128.yaml` uses `images/train2017` for both), the images are read once
  and one `split-leakage` error names the two splits. Every image and every
  issue was counted twice.
- An image that is a Git LFS pointer file is reported as such, with
  `git lfs pull` as the fix, instead of as an unreadable image.
- A YOLO line with 4 + 3k values in a dataset without `kpt_shape` suggests
  `kpt_shape: [k, 3]`, which is the usual cause when a pose dataset comes
  without its data.yaml.
- `duplicate-box` and `conflicting-labels` report each box once, against the
  first earlier box it matches. They reported every pair, so a label file with
  4,000 copies of one box gave 8 million warnings and a 1.9 GB JSON report.
- `lint -o json | head` no longer ends with "error: The pipe is being closed"
  and status 2: a closed output pipe ends the run quietly.
- A text report without `--deep` and without errors ends with a hint that
  `--deep` also finds corrupt images, duplicates and train/val leakage. "No
  problems found" hid that the leakage check had not run.

## [0.3.0] - 2026-12-06

### Added

- `lint -o html` writes a self-contained HTML report for reviewing a dataset in
  a browser. Each issue shows a thumbnail of its image with the boxes drawn and
  the problem box marked. Leaked and duplicate images are shown next to the
  image they match, and the issues can be filtered by rule, split and file. The
  thumbnails are embedded for the first `--max-per-rule` issues of each rule.

### Fixed

- Paths no longer end in `/.` (`ds/.` is shown as `ds`).
- `split` prints the list paths with forward slashes and without `/./`, as the
  other commands print paths. With `path: .` in data.yaml it showed
  `dir\.\train.txt` on Windows.

## [0.2.0] - 2026-12-06

### Added

- `split` keeps related images on the same side (#21). By default it hashes
  every image, as `lint --deep` does, and keeps near-identical images together:
  frames of one video, re-saved copies. `--group-by REGEX` also keeps together
  images whose paths share a capture group, such as a clip or patient id.
  `split` says how many images it grouped, and when a split's share is more
  than 2 points off the requested ratio. On KITTI, an 80/20 split went from 459
  leaked validation images to none.
- `image-too-small` error rule for images narrower or shorter than 10 pixels,
  which Ultralytics skips (#17).
- `mixed-label-rows` error rule for YOLO label files that mix box and polygon
  rows, which Ultralytics skips (#15).

### Fixed

- YOLO label files starting with a UTF-8 byte order mark (`\u{feff}`) now
  report a `parse-error` on line 1 instead of being silently stripped, matching
  Ultralytics' plain-UTF-8 reader (#18).
- Truncated JPEGs missing the end-of-image marker (`FF D9`) are now reported as
  `corrupt-image` during header probing, while complete JPEGs with trailing
  padding remain accepted (#16).
- `not-normalized` now matches Ultralytics' loader, so it is an error exactly
  when Ultralytics skips the image (#14):
  - values up to 1% outside `[0, 1]` are accepted, and a box that reaches past
    the border is reported as `box-out-of-bounds` instead;
  - polygons and oriented boxes are checked through their bounding box, so a
    vertex past the border (as in DOTA crops) is no longer an error;
  - pose keypoints are checked, which was missed before.

  On Ultralytics' `dota8` sample, this removes all 17 false errors.
- `convert` warns when it writes polygons as boxes or drops keypoints. It
  used to lose them silently when converting segmentation or pose datasets
  (#20).

### Changed

- `split` now decodes every image to group near-duplicates, which takes a few
  seconds per 10,000 images. `--group none` restores the image-by-image split.
- Library: `split::grouped_split`, `split::groups_from_links`,
  `split::name_links` and `phash::near_duplicate_links` are new;
  `stratified_split` is now `grouped_split` with one group per image.
- Library: `Annotation` has a new `shape` field (`Box`, `Polygon` or
  `Keypoints`) that records what the object was drawn as.

## [0.1.2] - 2026-12-06

### Fixed

- `--deep` judges near-duplicates pair by pair. It used to join chains of
  similar images (consecutive video frames, neighbouring scan slices) into one
  group and report every member against the first, at distances far above
  `--hash-distance`.
- `--deep` no longer reports different images with large flat areas as
  duplicates. On a brain-MRI dataset, scans of different patients shared a
  64-bit hash because their black backgrounds agree; such pairs must now also
  match on a 256-bit hash. On Ultralytics' `brain-tumor` dataset this removes
  all 105 false `split-leakage` errors; the leaks found in `african-wildlife`,
  `signature` and `medical-pills` are unchanged.

## [0.1.1] - 2026-12-05

### Fixed

- Paths are shown without `./` components (`ds/images/x.png`, not
  `ds/./images/x.png`).
- Runs shorter than 10 ms report `<0.01s` instead of `0.00s`.

### Changed

- Release archives are named without the version
  (`labelint-x86_64-unknown-linux-gnu.tar.gz`), so
  `releases/latest/download/...` links keep working.

### Added

- Animated demo in the README, with the scripts that build it in `docs/demo/`.

## [0.1.0] - 2026-12-05

First release.

### Added

- `labelint lint` with 20 rules for YOLO, COCO and Pascal VOC datasets, text,
  JSON and GitHub Actions output, `--allow`, `--deny-warnings` and CI exit codes.
- `--deep` mode: decodes every image to find corrupt files, near-duplicate
  images and train/val leakage using 64-bit difference hashes.
- `labelint stats`: class balance, boxes per image, COCO size buckets, image sizes.
- `labelint convert`: YOLO, COCO and VOC to YOLO or COCO, with box clipping and
  optional image copying.
- `labelint split`: reproducible stratified train/val/test splits written as
  Ultralytics image lists.
- `labelint rules`: lists every rule.
