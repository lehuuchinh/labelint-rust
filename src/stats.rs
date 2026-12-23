//! Dataset statistics.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::masks::{Mask, Meaning, meaning};
use crate::model::{Dataset, Format, Item};
use crate::rules::Rule;

/// Summary statistics of a dataset.
#[derive(Debug, Clone, Serialize)]
pub struct Stats {
    /// Source format.
    pub format: Format,
    /// Number of images (items).
    pub images: usize,
    /// Number of annotations.
    pub annotations: usize,
    /// Images without any annotation.
    pub background_images: usize,
    /// Images whose file is missing.
    pub missing_images: usize,
    /// YOLO label files that have no corresponding image.
    pub labels_without_image: usize,
    /// Per-split counts.
    pub splits: Vec<SplitStats>,
    /// Per-class counts; ids used but not defined come last.
    pub classes: Vec<ClassStats>,
    /// Largest and smallest defined classes by image count, when at least two
    /// have images.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_balance: Option<ClassBalance>,
    /// Semantic segmentation: the masks, and their pixels that are no class.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub masks: Option<MaskStats>,
    /// Annotations per image.
    pub boxes_per_image: Distribution,
    /// Box sizes in COCO area buckets.
    pub box_sizes: BoxSizes,
    /// Most common image sizes.
    pub image_sizes: Vec<ImageSizeCount>,
    /// Video and track counts, when the dataset has frames or track ids.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub videos: Option<VideoStats>,
    /// Keypoint counts per split, when the dataset has keypoints.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keypoints: Option<Vec<KeypointSplitStats>>,
}

/// Counts for one split.
#[derive(Debug, Clone, Serialize)]
pub struct SplitStats {
    /// Split name (empty when the dataset has no splits).
    pub name: String,
    /// Images in the split.
    pub images: usize,
    /// Annotations in the split.
    pub annotations: usize,
    /// Images without annotations.
    pub background_images: usize,
}

/// Counts for one class.
#[derive(Debug, Clone, Serialize)]
pub struct ClassStats {
    /// Class id.
    pub id: i64,
    /// Class name.
    pub name: String,
    /// Whether the class is in the class list.
    pub defined: bool,
    /// Number of boxes.
    pub annotations: usize,
    /// Number of images with at least one box of the class (classification:
    /// images of the class).
    pub images: usize,
    /// Those images per split, by split name.
    pub images_per_split: BTreeMap<String, usize>,
    /// Semantic segmentation: the pixels of the class in all masks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pixels: Option<u64>,
}

/// The masks of a dataset, and their pixels that are no class.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MaskStats {
    /// Masks that could be read.
    pub masks: usize,
    /// Those that are colour pictures or JPEG files, which do not tell the
    /// class of a pixel, so theirs are not counted.
    pub not_counted: usize,
    /// Pixels of 255, which trainers leave out.
    pub ignored_pixels: u64,
    /// Pixels of 0 in a dataset with one class.
    pub background_pixels: u64,
    /// Pixels of values that are not defined.
    pub undefined_pixels: u64,
}

/// Largest and smallest defined classes by image count.
#[derive(Debug, Clone, Serialize)]
pub struct ClassBalance {
    /// Class with the most images.
    pub largest: ClassCount,
    /// Class with the fewest images (among classes with at least one image).
    pub smallest: ClassCount,
    /// `largest.images / smallest.images`.
    pub ratio: f64,
}

/// A class and its image count, used in [`ClassBalance`].
#[derive(Debug, Clone, Serialize)]
pub struct ClassCount {
    /// Class id.
    pub id: i64,
    /// Class name.
    pub name: String,
    /// Number of images with this class.
    pub images: usize,
}

/// A small summary of a distribution.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Distribution {
    /// Mean.
    pub mean: f64,
    /// Median.
    pub median: f64,
    /// Maximum.
    pub max: usize,
}

/// Box counts by COCO area: small < 32², medium < 96², large otherwise.
#[derive(Debug, Clone, Default, Serialize)]
pub struct BoxSizes {
    /// Area below 32x32 px.
    pub small: usize,
    /// Area between 32x32 and 96x96 px.
    pub medium: usize,
    /// Area above 96x96 px.
    pub large: usize,
    /// Boxes whose image size is unknown.
    pub unknown: usize,
    /// YOLO boxes that shrink to 2 px or less at `--imgsz`.
    pub vanishing: usize,
}

/// How many images have a given size.
#[derive(Debug, Clone, Serialize)]
pub struct ImageSizeCount {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Number of images.
    pub count: usize,
}

/// Video and track statistics for tracking datasets.
#[derive(Debug, Clone, Serialize)]
pub struct VideoStats {
    /// Total number of videos (sequences).
    pub videos: usize,
    /// Total number of tracks.
    pub tracks: usize,
    /// Per-split video and track counts.
    pub splits: Vec<VideoSplitStats>,
    /// Shortest, median and longest track length in frames, when at least one
    /// track exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_length: Option<TrackLength>,
}

/// Video and track counts for one split.
#[derive(Debug, Clone, Serialize)]
pub struct VideoSplitStats {
    /// Split name (empty when the dataset has no splits).
    pub name: String,
    /// Number of videos in the split.
    pub videos: usize,
    /// Number of tracks in the split.
    pub tracks: usize,
}

/// Shortest, median and longest track length, in frames.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TrackLength {
    /// Shortest track, in frames.
    pub min: usize,
    /// Median track length, in frames.
    pub median: f64,
    /// Longest track, in frames.
    pub max: usize,
}

/// Keypoint counts for one split.
#[derive(Debug, Clone, Serialize)]
pub struct KeypointSplitStats {
    /// Split name (empty when the dataset has no splits).
    pub name: String,
    /// Number of objects with keypoints in this split.
    pub objects: usize,
    /// Counts for each keypoint in order.
    pub points: Vec<KeypointCount>,
}

/// How often one keypoint is labelled.
#[derive(Debug, Clone, Serialize)]
pub struct KeypointCount {
    /// Keypoint name (from `kpt_names` or COCO `keypoints`, or its index).
    pub name: String,
    /// Number of objects where this keypoint has visibility above 0.
    pub labelled: usize,
}

/// Whether an image has no object and no class. A mask whose classes cannot
/// be read may hold some.
fn is_background(item: &Item) -> bool {
    item.annotations.is_empty()
        && item.labels.is_empty()
        && item.mask.as_ref().is_none_or(Mask::has_ids)
}

/// Computes statistics. Call [`crate::lint::probe_sizes`] first to know YOLO image sizes.
///
/// `imgsz` is the training size used to count YOLO boxes that vanish (2 px or
/// less on their shorter side); `0` turns this off.
pub fn compute(ds: &Dataset, imgsz: u32) -> Stats {
    let masks = ds.format == Format::Masks;
    let mut classes: BTreeMap<i64, ClassStats> = ds
        .classes
        .iter()
        .map(|c| {
            (
                c.id,
                ClassStats {
                    id: c.id,
                    name: c.name.clone(),
                    defined: ds.classes_known,
                    annotations: 0,
                    images: 0,
                    images_per_split: BTreeMap::new(),
                    pixels: masks.then_some(0),
                },
            )
        })
        .collect();
    let mut splits: Vec<SplitStats> = ds
        .splits()
        .into_iter()
        .map(|name| SplitStats {
            name,
            images: 0,
            annotations: 0,
            background_images: 0,
        })
        .collect();
    let mut sizes = BoxSizes::default();
    let mut image_sizes: HashMap<(u32, u32), usize> = HashMap::new();
    let mut per_image = Vec::with_capacity(ds.items.len());

    for item in &ds.items {
        let n = item.annotations.len();
        // A classified image is not a background image.
        let background = is_background(item);
        per_image.push(n);
        if let Some(split) = splits.iter_mut().find(|s| s.name == item.split) {
            split.images += 1;
            split.annotations += n;
            split.background_images += usize::from(background);
        }
        if let Some(size) = item.size() {
            *image_sizes.entry(size).or_default() += 1;
        }
        let mut seen = Vec::new();
        // Objects count boxes and images; image labels (classification) count images.
        let objects = item.annotations.iter().map(|a| (a.class_id, Some(a)));
        let labels = item.labels.iter().map(|&id| (id, None));
        for (id, ann) in objects.chain(labels) {
            let entry = classes.entry(id).or_insert_with(|| ClassStats {
                id,
                name: String::from("(undefined)"),
                defined: false,
                annotations: 0,
                images: 0,
                images_per_split: BTreeMap::new(),
                pixels: None,
            });
            if !seen.contains(&id) {
                seen.push(id);
                entry.images += 1;
                *entry
                    .images_per_split
                    .entry(item.split.clone())
                    .or_default() += 1;
            }
            let Some(ann) = ann else {
                continue;
            };
            entry.annotations += 1;
            let size = item.size();
            match ann.pixel_bbox(size) {
                Some(b) => {
                    if b.area() < 32.0 * 32.0 {
                        sizes.small += 1;
                    } else if b.area() < 96.0 * 96.0 {
                        sizes.medium += 1;
                    } else {
                        sizes.large += 1;
                    }
                    if ds.format == Format::Yolo
                        && imgsz > 0
                        && let Some(size) = size
                        && crate::lint::vanishes_at_imgsz(b, size, imgsz)
                    {
                        sizes.vanishing += 1;
                    }
                }
                None => sizes.unknown += 1,
            }
        }
    }

    let mut mask_stats = MaskStats::default();
    for mask in ds.items.iter().filter_map(|i| i.mask.as_ref()) {
        mask_stats.masks += 1;
        if !mask.has_ids() {
            mask_stats.not_counted += 1;
            continue;
        }
        for (&value, &n) in &mask.pixels {
            match meaning(ds, value) {
                Meaning::Ignored => mask_stats.ignored_pixels += n,
                Meaning::Background => mask_stats.background_pixels += n,
                Meaning::Undefined => mask_stats.undefined_pixels += n,
                Meaning::Class(id) => {
                    if let Some(class) = classes.get_mut(&id) {
                        *class.pixels.get_or_insert(0) += n;
                    }
                }
            }
        }
    }

    let mut classes: Vec<ClassStats> = classes.into_values().collect();
    classes.sort_by_key(|c| (!c.defined, c.id));
    let class_balance = compute_class_balance(&classes);
    let mut image_sizes: Vec<ImageSizeCount> = image_sizes
        .into_iter()
        .map(|((width, height), count)| ImageSizeCount {
            width,
            height,
            count,
        })
        .collect();
    image_sizes.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then((a.width, a.height).cmp(&(b.width, b.height)))
    });
    image_sizes.truncate(10);

    let videos = compute_videos(ds, &splits);
    let split_names: Vec<String> = splits.iter().map(|s| s.name.clone()).collect();
    let keypoints = compute_keypoints(ds, &split_names);

    Stats {
        format: ds.format,
        images: ds.items.len(),
        annotations: per_image.iter().sum(),
        background_images: ds.items.iter().filter(|i| is_background(i)).count(),
        missing_images: ds.items.iter().filter(|i| !i.image_exists).count(),
        labels_without_image: ds
            .issues
            .iter()
            .filter(|issue| issue.rule == Rule::MissingImage && issue.item.is_none())
            .count(),
        splits,
        classes,
        class_balance,
        masks: masks.then_some(mask_stats),
        boxes_per_image: distribution(&mut per_image),
        box_sizes: sizes,
        image_sizes,
        videos,
        keypoints,
    }
}

fn compute_videos(ds: &Dataset, splits: &[SplitStats]) -> Option<VideoStats> {
    let has_video = ds
        .items
        .iter()
        .any(|i| i.frame.is_some() || i.annotations.iter().any(|a| a.track.is_some()));
    if !has_video {
        return None;
    }

    let mut videos_per_split: HashMap<&str, HashSet<&str>> = HashMap::new();
    let mut tracks_per_split: HashMap<&str, HashSet<(&str, i64)>> = HashMap::new();
    let mut track_frames: HashMap<(&str, &str, i64), HashSet<u64>> = HashMap::new();

    for (idx, item) in ds.items.iter().enumerate() {
        let split = item.split.as_str();
        let seq = match &item.frame {
            Some(f) => {
                videos_per_split
                    .entry(split)
                    .or_default()
                    .insert(f.sequence.as_str());
                f.sequence.as_str()
            }
            None => "",
        };
        let frame_key = item.frame.as_ref().map_or(idx as u64, |f| f.number);
        for ann in &item.annotations {
            let Some(track) = ann.track else {
                continue;
            };
            tracks_per_split
                .entry(split)
                .or_default()
                .insert((seq, track));
            track_frames
                .entry((split, seq, track))
                .or_default()
                .insert(frame_key);
        }
    }

    let split_stats: Vec<VideoSplitStats> = splits
        .iter()
        .map(|sp| VideoSplitStats {
            name: sp.name.clone(),
            videos: videos_per_split
                .get(sp.name.as_str())
                .map_or(0, HashSet::len),
            tracks: tracks_per_split
                .get(sp.name.as_str())
                .map_or(0, HashSet::len),
        })
        .collect();

    let total_videos = split_stats.iter().map(|s| s.videos).sum();
    let total_tracks = track_frames.len();
    let mut lengths: Vec<usize> = track_frames.values().map(HashSet::len).collect();
    let track_length = if lengths.is_empty() {
        None
    } else {
        let d = distribution(&mut lengths);
        Some(TrackLength {
            min: lengths[0],
            median: d.median,
            max: d.max,
        })
    };

    Some(VideoStats {
        videos: total_videos,
        tracks: total_tracks,
        splits: split_stats,
        track_length,
    })
}

/// Counts, per split, the objects with keypoints and how often each keypoint
/// is labelled (visibility above 0). `None` when no object has keypoints.
pub(crate) fn compute_keypoints(
    ds: &Dataset,
    splits: &[String],
) -> Option<Vec<KeypointSplitStats>> {
    let k = ds
        .items
        .iter()
        .flat_map(|i| &i.annotations)
        .filter_map(|a| a.geometry.as_deref())
        .map(|g| g.keypoints.len())
        .max()
        .unwrap_or(0);
    if k == 0 {
        return None;
    }
    let names: Vec<String> = (0..k)
        .map(|i| {
            ds.kpt_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| i.to_string())
        })
        .collect();

    let mut out = Vec::new();
    for sp in splits {
        let mut objects = 0usize;
        let mut counts = vec![0usize; k];
        for item in ds.items.iter().filter(|i| i.split == *sp) {
            for ann in &item.annotations {
                let Some(g) = ann.geometry.as_deref() else {
                    continue;
                };
                if g.keypoints.is_empty() {
                    continue;
                }
                objects += 1;
                for (i, kp) in g.keypoints.iter().enumerate() {
                    if kp[2] > 0.0 {
                        counts[i] += 1;
                    }
                }
            }
        }
        if objects == 0 {
            continue;
        }
        let points = names
            .iter()
            .zip(counts)
            .map(|(name, labelled)| KeypointCount {
                name: name.clone(),
                labelled,
            })
            .collect();
        out.push(KeypointSplitStats {
            name: sp.clone(),
            objects,
            points,
        });
    }
    (!out.is_empty()).then_some(out)
}

fn compute_class_balance(classes: &[ClassStats]) -> Option<ClassBalance> {
    let active: Vec<&ClassStats> = classes
        .iter()
        .filter(|c| c.defined && c.images > 0)
        .collect();
    if active.len() < 2 {
        return None;
    }
    let largest = active.iter().copied().max_by_key(|c| (c.images, c.id))?;
    let smallest = active.iter().copied().min_by_key(|c| (c.images, c.id))?;
    Some(ClassBalance {
        largest: ClassCount {
            id: largest.id,
            name: largest.name.clone(),
            images: largest.images,
        },
        smallest: ClassCount {
            id: smallest.id,
            name: smallest.name.clone(),
            images: smallest.images,
        },
        ratio: largest.images as f64 / smallest.images as f64,
    })
}

fn distribution(values: &mut [usize]) -> Distribution {
    if values.is_empty() {
        return Distribution::default();
    }
    values.sort_unstable();
    let n = values.len();
    let median = if !n.is_multiple_of(2) {
        values[n / 2] as f64
    } else {
        (values[n / 2 - 1] + values[n / 2]) as f64 / 2.0
    };
    Distribution {
        mean: values.iter().sum::<usize>() as f64 / n as f64,
        median,
        max: values[n - 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Annotation, BBox, Class, Item, Space};

    #[test]
    fn counts_classes_and_sizes() {
        let a = |class_id, w| Annotation {
            class_id,
            bbox: BBox::from_xywh(0.0, 0.0, w, w),
            space: Space::Pixel,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: None,
            source_id: None,
            track: None,
        };
        let mut ds = Dataset::new(Format::Coco, ".");
        ds.classes = vec![
            Class {
                id: 1,
                name: "a".into(),
            },
            Class {
                id: 2,
                name: "b".into(),
            },
        ];
        ds.classes_known = true;
        ds.items = vec![
            Item {
                split: "train".into(),
                image_exists: true,
                declared_size: Some((640, 480)),
                annotations: vec![a(1, 10.0), a(1, 50.0), a(9, 200.0)],
                ..Item::default()
            },
            Item {
                split: "val".into(),
                image_exists: true,
                declared_size: Some((640, 480)),
                ..Item::default()
            },
        ];
        let s = compute(&ds, 640);
        assert_eq!(s.annotations, 3);
        assert_eq!(s.background_images, 1);
        assert_eq!(
            (s.box_sizes.small, s.box_sizes.medium, s.box_sizes.large),
            (1, 1, 1)
        );
        assert_eq!(s.classes[0].annotations, 2);
        assert_eq!(s.classes[0].images, 1);
        assert_eq!(s.classes[1].annotations, 0);
        assert!(!s.classes[2].defined);
        assert_eq!(s.boxes_per_image.median, 1.5);
        assert_eq!(s.image_sizes[0].count, 2);
        assert!(s.class_balance.is_none());

        // Adding a second defined class with images computes class_balance,
        // counting images rather than boxes and ignoring unused/undefined ones.
        ds.classes.push(Class {
            id: 3,
            name: "c".into(),
        });
        ds.items.push(Item {
            split: "train".into(),
            image_exists: true,
            declared_size: Some((640, 480)),
            annotations: vec![a(3, 10.0)],
            ..Item::default()
        });
        ds.items.push(Item {
            split: "train".into(),
            image_exists: true,
            declared_size: Some((640, 480)),
            annotations: vec![a(3, 10.0)],
            ..Item::default()
        });
        let s = compute(&ds, 640);
        let b = s.class_balance.expect("class_balance");
        assert_eq!(b.largest.name, "c");
        assert_eq!(b.largest.images, 2);
        assert_eq!(b.smallest.name, "a");
        assert_eq!(b.smallest.images, 1);
        assert!((b.ratio - 2.0).abs() < 1e-12);
        assert!(s.videos.is_none());
    }

    #[test]
    fn counts_videos_and_track_lengths() {
        use crate::model::Frame;

        let tracked = |track| Annotation {
            class_id: 1,
            bbox: BBox::from_xywh(0.0, 0.0, 10.0, 10.0),
            space: Space::Pixel,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: None,
            source_id: None,
            track: Some(track),
        };
        let mut ds = Dataset::new(Format::Mot, ".");
        // train / SEQ-01: track 1 has 2 frames (duplicate box in frame 1 still counts as 1 frame),
        // track 2 has 4 frames.
        for f in 1..=4 {
            let mut anns = vec![tracked(2)];
            if f <= 2 {
                anns.push(tracked(1));
            }
            if f == 1 {
                anns.push(tracked(1));
            }
            ds.items.push(Item {
                split: "train".into(),
                frame: Some(Frame {
                    sequence: "SEQ-01".into(),
                    number: f,
                }),
                annotations: anns,
                ..Item::default()
            });
        }
        // val / SEQ-02: track 1 has 6 frames.
        for f in 1..=6 {
            ds.items.push(Item {
                split: "val".into(),
                frame: Some(Frame {
                    sequence: "SEQ-02".into(),
                    number: f,
                }),
                annotations: vec![tracked(1)],
                ..Item::default()
            });
        }

        let s = compute(&ds, 640);
        let v = s.videos.expect("video stats");
        assert_eq!(v.videos, 2);
        assert_eq!(v.tracks, 3);
        assert_eq!(v.splits.len(), 2);
        assert_eq!(
            (
                v.splits[0].name.as_str(),
                v.splits[0].videos,
                v.splits[0].tracks
            ),
            ("train", 1, 2)
        );
        assert_eq!(
            (
                v.splits[1].name.as_str(),
                v.splits[1].videos,
                v.splits[1].tracks
            ),
            ("val", 1, 1)
        );
        let tl = v.track_length.expect("track_length");
        assert_eq!(tl.min, 2);
        assert_eq!(tl.median, 4.0);
        assert_eq!(tl.max, 6);
    }

    #[test]
    fn counts_vanishing_boxes_for_yolo_only() {
        let yolo_box = |w: f64, h: f64| Annotation {
            class_id: 0,
            bbox: BBox::from_xywh(0.5 - w / 2.0, 0.5 - h / 2.0, w, h),
            space: Space::Normalized,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: None,
            source_id: None,
            track: None,
        };
        let mut ds = Dataset::new(Format::Yolo, ".");
        ds.items = vec![
            Item {
                image_exists: true,
                declared_size: Some((2000, 100)),
                // 4 x 50 px -> 1.28 x 16 px at imgsz 640 (vanishes), 40 x 50 px -> 12.8 x 16 px (kept).
                annotations: vec![yolo_box(0.002, 0.5), yolo_box(0.02, 0.5)],
                ..Item::default()
            },
            Item {
                image_exists: true,
                // Unknown image size: never counted as vanishing.
                annotations: vec![yolo_box(0.001, 0.5)],
                ..Item::default()
            },
        ];

        assert_eq!(compute(&ds, 640).box_sizes.vanishing, 1);
        assert_eq!(compute(&ds, 1280).box_sizes.vanishing, 0);
        assert_eq!(compute(&ds, 0).box_sizes.vanishing, 0);

        // Non-YOLO datasets do not count vanishing boxes.
        ds.format = Format::Coco;
        assert_eq!(compute(&ds, 640).box_sizes.vanishing, 0);
    }
}
