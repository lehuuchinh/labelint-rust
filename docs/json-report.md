# The JSON report

`labelint lint --output json` writes one JSON object. Scripts, CI jobs and
coding agents can rely on its format: within a `schema` version, fields are
only added, never removed or changed in meaning. A change that breaks readers
raises `schema` and is listed in the changelog. Rule codes never change.

```json
{
  "schema": 1,
  "labelint": "0.5.0",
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
| `format` | string | `yolo`, `coco` or `voc`. |
| `images` | integer | Images checked. |
| `annotations` | integer | Objects checked. |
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
| `region` | object, optional | A box that is not one of the labels, such as the prediction behind `unlabeled-object`: `class_id`, `x0`, `y0`, `x1`, `y1` as fractions of the image size, and `confidence`. |

Paths are written as given on the command line, with forward slashes. Optional
fields are left out, not set to `null`, when they do not apply.
