# Pose datasets

labelint reads keypoints from three places:

- YOLO pose datasets: `kpt_shape` in `data.yaml`, with `flip_idx` and `kpt_names` when they are there.
- COCO keypoint files: `keypoints` and `num_keypoints` on each annotation, and `keypoints` and `skeleton` on each category.
- CVAT skeletons, in "CVAT for images 1.1" and "CVAT for video 1.1".

Most of these checks follow from how Ultralytics, pycocotools and MMPose read
the files. A wrong entry does not stop them. They train or evaluate the wrong thing without
a word.

## What lint checks

| Check | What goes wrong |
| --- | --- |
| `wrong-flip-idx` (error) | `flip_idx` does not pair each keypoint with its mirror twin. Ultralytics refuses a wrong length and stops at an entry that is not a keypoint. When the pairs are wrong, it trains flipped images with the keypoints in the wrong places. With `kpt_names` that say left and right, the message gives the right list. |
| `no-flip-idx` (warning) | A YOLO pose dataset without `flip_idx`. Ultralytics then turns off left-right flips, with a warning that is easy to miss. |
| `keypoint-at-origin` (warning) | A keypoint at (0, 0) that counts as labelled. With `kpt_shape: [k, 2]`, `0 0` is how exporters write a missing point, but Ultralytics cannot tell, and trains it as a point in the top-left corner. |
| `keypoint-never-labelled` (warning) | A keypoint that no object labels, in any split (visibility 0 everywhere). Ultralytics trains its visibility towards 0, so the model learns it is always hidden. One issue per dataset. |
| `wrong-num-keypoints` (warning) | A COCO `num_keypoints` of 0 for an object with labelled points. pycocotools leaves it out of keypoint evaluation, and MMPose's top-down training skips it. Also a count above 0 with nothing labelled, or no `num_keypoints` at all, which stops pycocotools with a KeyError. |
| `parse-error` | A YOLO line whose length does not fit `kpt_shape`, which Ultralytics rejects with the whole image. Also a COCO `keypoints` list whose length does not fit the keypoints its category names. |

`labelint fix` clips keypoints together with their box. A keypoint outside the
image is marked as missing. With two values per keypoint, which cannot mark
one, it is moved to the border. `fix` also sets a wrong COCO `num_keypoints`
to the number of labelled keypoints.

## What stats shows

`labelint stats` counts, for each split, how many objects label each keypoint.
On Ultralytics' own dog-pose dataset (with the `kpt_names` of its
`dog-pose.yaml`):

```text
Keypoints (train, 6,773 objects)
  front_left_paw     5,973   88%
  ...
  left_ear_tip       4,651   69%
  right_ear_tip      4,576   68%
  left_eye               0    0%
  right_eye              0    0%
  withers                0    0%
  throat                 0    0%
```

Four of its 24 keypoints are labelled in none of the 8,476 dogs, in train or
val. A model trained on it never learns where those four are. `lint` on
the same dataset says it has no `flip_idx`, and gives the one its names call
for:

```text
warning[no-flip-idx]: `dog-pose.yaml` has no `flip_idx`, so Ultralytics turns off left-right flips for this pose dataset; from the keypoint names, it should be `flip_idx: [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 13, 15, 14, 16, 17, 19, 18, 21, 20, 22, 23]`
```

Ultralytics' tiger-pose (263 images, two values per keypoint) has no problem.

## From CVAT to Ultralytics

Label the pose with a skeleton in CVAT and export the task as "CVAT for images 1.1" with
images. Then check and convert it:

```sh
labelint lint my-task/
labelint convert my-task/ --to yolo --out pose-yolo --copy-images
yolo pose train data=pose-yolo/data.yaml model=yolo11n-pose.pt
```

labelint reads each skeleton as keypoints:

- The keypoints come in the order in which the file's `<meta>` lists the
  skeleton's points: the order they were added to the label.
- A point marked *outside* is missing. An *occluded* one is labelled but
  hidden, as CVAT reads its own files back.
- A skeleton has no box, so it gets the one around its labelled points. A
  skeleton with a single labelled point has a box without area, and `lint`
  reports it, since YOLO and COCO need one.

The `data.yaml` it writes has everything Ultralytics needs:

```yaml
kpt_shape: [3, 3]
flip_idx: [0, 2, 1]
kpt_names:
  0:
    - "nose"
    - "left_eye"
    - "right_eye"
names:
  0: "person"
```

`flip_idx` comes from the keypoint names. Name the points of the skeleton with
`left` and `right` (`left_eye`, `right_eye`, or `Left Eye`), and points on the
middle line without them. With names like CVAT's default `1`, `2`, `3`, add
`flip_idx` by hand: `lint` reports `no-flip-idx` until you do.

Give the images a subset in CVAT (`Train`, `Validation`), and the subsets
become the splits. Without one, all images go to one split, used for both
training and validation.

`--to coco` writes COCO keypoints instead, with the skeleton's edges as
`skeleton`.
