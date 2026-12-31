# The JSON report

`labelint lint --output json` writes one JSON object. Scripts, CI jobs and
coding agents can rely on its format: within a `schema` version, fields are
only added, never removed or changed in meaning. A change that breaks readers
raises `schema` and is listed in the changelog. Rule codes never change.

```json
{
  "schema": 1,
  "labelint": "0.20.0",
  "summary": {
    "format": "yolo",
    "images": 3,
    "annotations": 4,
    "errors": 1,
    "warnings": 1,
    "notes": 0,
    "elapsed_ms": 29
  },
  "issues": [
    {
      "rule": "split-leakage",
      "severity": "error",
      "message": "image in split `val` is a copy of `pets/images/train/cat_001.jpg` in split `train` (hash distance 0, pixel correlation 1.00)",
      "file": "pets/images/val/cat_017.jpg",
      "split": "val",
      "image": "pets/images/val/cat_017.jpg",
      "other_image": "pets/images/train/cat_001.jpg"
    },
    {
      "rule": "tiny-box",
      "severity": "warning",
      "message": "box is only 0.64 x 0.96 px",
      "file": "pets/labels/train/dog_004.txt",
      "line": 2,
      "split": "train",
      "image": "pets/images/train/dog_004.jpg",
      "annotation": 1
    }
  ]
}
```

## Top level

| Field | Type | Meaning |
|---|---|---|
| `schema` | integer | Version of this format, currently 1. |
| `labelint` | string | The labelint version that wrote the report. |
| `summary` | object | Totals, below. |
| `issues` | array | Every issue, errors first, then warnings, then notes. |

## `summary`

| Field | Type | Meaning |
|---|---|---|
| `format` | string | `yolo`, `coco`, `voc`, `cvat`, `labelstudio`, `labelme`, `mot` (tracking videos), `masks` (semantic segmentation), `imagefolder` (classification, one folder per class), `csv` (classification, classes in a CSV file) or `csvboxes` (a row for every box in a CSV file). |
| `images` | integer | Images checked. |
| `annotations` | integer | Objects checked (0 for classification and masks). |
| `classes` | integer | Classes in the class list. |
| `errors`, `warnings`, `notes` | integer | Issues of each severity in `issues`. |
| `elapsed_ms` | integer | Wall time. |
| `settings` | string, optional | The settings file used (`labelint.toml` or `pyproject.toml`). |
| `baseline` | object, optional | `file`, `hidden` (known issues left out of `issues`) and `gone` (baseline entries not found again). |

## Each issue

| Field | Type | Meaning |
|---|---|---|
| `rule` | string | The rule code, as listed by `labelint rules`. |
| `severity` | string | `error`, `warning` or `note`, after any `[severity]` setting. |
| `message` | string | What is wrong, in one sentence. Paths in it are quoted with backticks. |
| `file` | string, optional | The file to open to fix it: a label file, an image or an annotation file. |
| `line` | integer, optional | 1-based line in `file`, for YOLO label files. |
| `split` | string, optional | The split of the image the issue is about. |
| `image` | string, optional | The image the issue is about. |
| `annotation` | integer, optional | 0-based index of the object among the image's objects, in file order. |
| `other_image` | string, optional | The other image of a duplicate or a leak. |
| `region` | object, optional | A box that is not one of the labels, such as the prediction behind `unlabeled-object`: `class_id`, `x0`, `y0`, `x1`, `y1` as fractions of the image size, and `confidence`. For an image in the wrong class folder (`wrong-class`, `suspect-class`) it covers the whole image. For `suspect-class` it is the labelled box, with the class it looks like and how clearly (0.7 to 1). |

Paths are written as given on the command line, with forward slashes. Optional
fields are left out, not set to `null`, when they do not apply.

## `labelint stats --output json`

The stats report includes `schema` (currently 1) and `labelint` (the CLI version).
The statistics remain top-level fields. `missing_images` counts dataset items
whose image files are missing. `labels_without_image` counts orphan YOLO label
files, which do not create dataset items. It is 0 on clean datasets and formats
that do not report orphan labels. The text report shows this separate count
only when it is greater than 0. Each entry of `classes` has `images_per_split`,
the images with the class in each split, by split name. For a classification
dataset, `images` is the number of images of the class and `annotations` is 0,
and `background_images` counts the images that are not in a class folder.
When at least two defined classes have images, `class_balance` gives
`largest` and `smallest` (each with `id`, `name` and `images`) and `ratio`
(`largest.images / smallest.images`).
For a tracking dataset (frames of videos, or boxes with track ids), `videos`
gives `videos` and `tracks`, the same two counts for each split in `splits`
(each with `name`), and `track_length` with `min`, `median` and `max`: the
number of frames in which a track has a box. A track is one id in one video,
so id 1 in two videos counts as two tracks. Other datasets have no `videos`.
For a pose dataset, `keypoints` lists each split with keypoint annotations
(`name`, `objects` with keypoints, and `points`: each keypoint's `name` — from
`kpt_names` or COCO `keypoints`, or its index — and `labelled`, the number of
objects where its visibility is above 0). Datasets without keypoints have no
`keypoints`.
For a dataset of masks, each entry of `classes` has `pixels`, the pixels of the
class in all masks, and `images` is the number of masks that hold it. `masks`
gives the number of `masks` that could be read, those `not_counted` because they
are JPEG files or colour pictures, and the pixels that are no class:
`ignored_pixels` (255), `background_pixels` (0 in a dataset with one class) and
`undefined_pixels`. Other datasets have neither.

## `labelint fix --output json`

`fix` writes the changes it plans, or made with `--write`, in the same way:
one object with a `schema` version, currently 1, whose fields are only added.

```json
{
  "schema": 1,
  "labelint": "0.20.0",
  "written": false,
  "summary": {
    "files": 2,
    "changes": 2,
    "removed": 1,
    "clipped": 1,
    "set": 0,
    "skipped": 0,
    "manual": 3
  },
  "files": [
    {
      "file": "site-cam/labels/train/frame_004.txt",
      "changes": [
        {
          "rule": "duplicate-box",
          "action": "remove",
          "message": "box duplicates line 1 (same class, IoU 1.00)",
          "image": "site-cam/images/train/frame_004.png",
          "annotation": 1,
          "line": 2,
          "before": "0 0.30 0.45 0.20 0.50"
        }
      ]
    },
    {
      "file": "site-cam/labels/train/frame_006.txt",
      "changes": [
        {
          "rule": "box-out-of-bounds",
          "action": "clip",
          "message": "box [272, 72, 336, 168] extends 16 px beyond the 320x240 image",
          "image": "site-cam/images/train/frame_006.png",
          "annotation": 0,
          "line": 1,
          "before": "0 0.95 0.50 0.20 0.40",
          "after": "0 0.925 0.50 0.15 0.40"
        }
      ]
    }
  ],
  "skipped": [],
  "manual": {
    "class-out-of-range": 1,
    "not-normalized": 1,
    "missing-image": 1
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `written` | boolean | Whether the changes were written (`--write`). |
| `summary` | object | `files` and `changes` planned, how many objects are `removed`, `clipped` and `set`, how many issues were `skipped`, and how many are `manual`. |
| `files[].file` | string | A label file to change. |
| `files[].changes[]` | object | One object each: the `rule` and `message` of its issue, the `action` (`remove`, `clip` or `set`), its `image` and `annotation` (as in the lint report), its `line` (YOLO, VOC) or `annotation_id` (COCO), and the object `before` and `after` the change. For YOLO that is the label line; for COCO the box as `[x, y, width, height]`, and for VOC as `[xmin, ymin, xmax, ymax]`. `after` is left out for a removal. For a `set` (COCO `num_keypoints`), `before` is the box, which does not change, and `after` is `num_keypoints N`, where N is the labelled keypoint count the file gets. |
| `skipped[]` | object | An issue of a fixable rule that was left alone: its `rule`, `file`, `line` when known, and the `reason`. |
| `manual` | object | The issues of the other rules, counted by rule. They need someone to decide; `labelint lint` lists them. |

## `labelint rules --output json`

`rules` writes a JSON array with one object per rule, or a single object when a rule name is given:

| Field | Type | Meaning |
|---|---|---|
| `code` | string | The rule code, as in lint reports (for example `box-out-of-bounds`). |
| `severity` | string | Default severity: `error`, `warning` or `note`. |
| `summary` | string | One-line explanation. |
| `advice` | string | How to fix an issue of this rule. |
| `fixable` | boolean | `true` when `labelint fix` fixes this rule. |
