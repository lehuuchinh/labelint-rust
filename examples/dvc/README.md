# labelint as a DVC stage

[DVC](https://dvc.org) runs a training pipeline as stages and reruns a stage
only when what it depends on changes. Put `labelint lint` in a stage before
training: labelint exits with status 1 when the dataset has errors, so DVC
stops there, and the model is never trained on broken labels.

[`dvc.yaml`](dvc.yaml) has two stages:

- `lint` depends on the dataset and writes labelint's JSON report,
  `labelint.json`.
- `train` depends on the dataset and on the report, so it runs after `lint`,
  and only when `lint` passed. [`train.py`](train.py) stands in for your
  training script.

## Try it

You need Python, git, labelint and DVC. From the root of this repository:

```sh
pip install labelint dvc
cp -r examples/dvc ~/dvc-demo
python docs/demo/make_dataset.py ~/dvc-demo/data
cd ~/dvc-demo
git init && dvc init
dvc repro
```

`make_dataset.py` writes a small YOLO dataset to `data/`, with a few mistakes
in it on purpose, so nothing has to be downloaded. In your own project, the
dataset is usually tracked with `dvc add data` or `dvc import`; the stages stay
the same.

### The lint stage stops the pipeline

```text
$ dvc repro
Running stage 'lint':
> labelint lint data/data.yaml --deep --output json --output-file labelint.json
ERROR: failed to reproduce 'lint': failed to run: labelint lint data/data.yaml --deep --output json --output-file labelint.json, exited with 1
```

`train` did not run, and there is no `model/`. DVC keeps the report:
`labelint.json` stays in the folder after the stage fails, so you can read
what is wrong. DVC does not cache it or write `dvc.lock`, so the next
`dvc repro` lints again. To see the issues as text:

```text
$ labelint lint data/data.yaml --deep
...
Issues by rule
        1  error    class-out-of-range
        1  error    not-normalized
        1  error    missing-image
        1  error    split-leakage
        1  warning  box-out-of-bounds
        1  warning  duplicate-box

Checked 10 images and 20 boxes (yolo) in 0.01s: 4 errors, 2 warnings, 0 notes
```

### Fix the errors and run again

Remove the label with an undefined class and the one that is not normalized
(both files keep their first label), the label file without an image, and the
validation image copied from the training split:

```sh
echo "0 0.30 0.45 0.20 0.50" > data/labels/train/frame_003.txt
echo "0 0.30 0.45 0.20 0.50" > data/labels/train/frame_005.txt
rm data/labels/val/frame_011.txt data/images/val/frame_010.png data/labels/val/frame_010.txt
```

The dataset changed, so DVC runs both stages:

```text
$ dvc repro
Running stage 'lint':
> labelint lint data/data.yaml --deep --output json --output-file labelint.json
Generating lock file 'dvc.lock'
Updating lock file 'dvc.lock'

Running stage 'train':
> python train.py data/data.yaml labelint.json
training on data/data.yaml: 9 images, 2 warnings left in the labels
Updating lock file 'dvc.lock'
```

Warnings do not stop the pipeline. To stop on warnings too, add `-D`
(`--deny-warnings`) to the lint command. To leave a rule out, add
`--allow <rule>`, or set it in `labelint.toml`.

Nothing changed since, so a third run does nothing:

```text
$ dvc repro
Stage 'lint' didn't change, skipping
Stage 'train' didn't change, skipping
Data and pipelines are up to date.
```
