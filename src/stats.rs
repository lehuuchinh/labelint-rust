//! Dataset statistics.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::model::{Dataset, Format};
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
    /// Annotations per image.
    pub boxes_per_image: Distribution,
    /// Box sizes in COCO area buckets.
    pub box_sizes: BoxSizes,
    /// Most common image sizes.
    pub image_sizes: Vec<ImageSizeCount>,
    /// Videos and their tracks, for a dataset of video frames (MOT, CVAT for
    /// video).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub videos: Option<VideoStats>,
}

/// Videos and tracks of a dataset of video frames.
#[derive(Debug, Clone, Serialize)]
pub struct VideoStats {
    /// Number of videos.
    pub videos: usize,
    /// Number of tracks: one per track id and video.
    pub tracks: usize,
    /// Track lengths, in frames from the first box of a track to its last,
    /// when there are tracks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_frames: Option<TrackLengths>,
    /// Per-split counts.
    pub splits: Vec<VideoSplitStats>,
}

/// Videos and tracks of one split.
#[derive(Debug, Clone, Serialize)]
pub struct VideoSplitStats {
    /// Split name (empty when the dataset has no splits).
    pub name: String,
    /// Number of videos in the split.
    pub videos: usize,
    /// Number of tracks in the split.
    pub tracks: usize,
}

/// The shortest, median and longest track, in frames.
#[derive(Debug, Clone, Serialize)]
pub struct TrackLengths {
    /// Shortest track.
    pub shortest: u64,
    /// Median track.
    pub median: f64,
    /// Longest track.
    pub longest: u64,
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

/// Computes statistics. Call [`crate::lint::probe_sizes`] first to know YOLO image sizes.
pub fn compute(ds: &Dataset) -> Stats {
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
        let background = n == 0 && item.labels.is_empty();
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
            match ann.pixel_bbox(item.size()) {
                Some(b) if b.area() < 32.0 * 32.0 => sizes.small += 1,
                Some(b) if b.area() < 96.0 * 96.0 => sizes.medium += 1,
                Some(_) => sizes.large += 1,
                None => sizes.unknown += 1,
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

    Stats {
        format: ds.format,
        images: ds.items.len(),
        annotations: per_image.iter().sum(),
        background_images: ds
            .items
            .iter()
            .filter(|i| i.annotations.is_empty() && i.labels.is_empty())
            .count(),
        missing_images: ds.items.iter().filter(|i| !i.image_exists).count(),
        labels_without_image: ds
            .issues
            .iter()
            .filter(|issue| issue.rule == Rule::MissingImage && issue.item.is_none())
            .count(),
        splits,
        classes,
        class_balance,
        boxes_per_image: distribution(&mut per_image),
        box_sizes: sizes,
        image_sizes,
        videos: compute_videos(ds),
    }
}

/// The first and last frame of each track id in one video.
type TrackSpans = HashMap<i64, (u64, u64)>;

/// Counts videos and tracks, when the dataset has video frames.
fn compute_videos(ds: &Dataset) -> Option<VideoStats> {
    // Keyed by (split, video).
    let mut videos: BTreeMap<(&str, &str), TrackSpans> = BTreeMap::new();
    for item in &ds.items {
        let Some(frame) = &item.frame else {
            continue;
        };
        let tracks = videos
            .entry((item.split.as_str(), frame.sequence.as_str()))
            .or_default();
        for track in item.annotations.iter().filter_map(|a| a.track) {
            let span = tracks.entry(track).or_insert((frame.number, frame.number));
            span.0 = span.0.min(frame.number);
            span.1 = span.1.max(frame.number);
        }
    }
    if videos.is_empty() {
        return None;
    }
    let mut splits: Vec<VideoSplitStats> = ds
        .splits()
        .into_iter()
        .map(|name| VideoSplitStats {
            name,
            videos: 0,
            tracks: 0,
        })
        .collect();
    let mut lengths = Vec::new();
    for ((split, _), tracks) in &videos {
        if let Some(sp) = splits.iter_mut().find(|s| s.name == *split) {
            sp.videos += 1;
            sp.tracks += tracks.len();
        }
        lengths.extend(tracks.values().map(|(first, last)| last - first + 1));
    }
    lengths.sort_unstable();
    let track_frames = (!lengths.is_empty()).then(|| {
        let n = lengths.len();
        let median = if !n.is_multiple_of(2) {
            lengths[n / 2] as f64
        } else {
            (lengths[n / 2 - 1] + lengths[n / 2]) as f64 / 2.0
        };
        TrackLengths {
            shortest: lengths[0],
            median,
            longest: lengths[n - 1],
        }
    });
    Some(VideoStats {
        videos: videos.len(),
        tracks: lengths.len(),
        track_frames,
        splits,
    })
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
        let s = compute(&ds);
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
        let s = compute(&ds);
        let b = s.class_balance.expect("class_balance");
        assert_eq!(b.largest.name, "c");
        assert_eq!(b.largest.images, 2);
        assert_eq!(b.smallest.name, "a");
        assert_eq!(b.smallest.images, 1);
        assert!((b.ratio - 2.0).abs() < 1e-12);
        assert!(s.videos.is_none());
    }

    #[test]
    fn counts_videos_and_tracks() {
        use crate::model::Frame;
        let a = |track| Annotation {
            class_id: 1,
            bbox: BBox::from_xywh(0.0, 0.0, 5.0, 5.0),
            space: Space::Pixel,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            line: None,
            source_id: None,
            track: Some(track),
        };
        let frame = |split: &str, sequence: &str, number, tracks: &[i64]| Item {
            split: split.into(),
            image_exists: true,
            annotations: tracks.iter().map(|&t| a(t)).collect(),
            frame: Some(Frame {
                sequence: sequence.into(),
                number,
            }),
            ..Item::default()
        };
        let mut ds = Dataset::new(Format::Mot, ".");
        ds.items = vec![
            // Track 1 of A runs over frames 1 to 4 with a gap; track 2 is one frame.
            frame("train", "A", 1, &[1]),
            frame("train", "A", 2, &[1, 2]),
            frame("train", "A", 4, &[1]),
            // Track 1 of B is another object than track 1 of A.
            frame("train", "B", 7, &[1]),
            frame("train", "B", 8, &[1]),
            // A video without boxes still counts.
            frame("test", "C", 1, &[]),
        ];
        let v = compute(&ds).videos.expect("videos");
        assert_eq!((v.videos, v.tracks), (3, 3));
        let t = v.track_frames.expect("track_frames");
        assert_eq!((t.shortest, t.median, t.longest), (1, 2.0, 4));
        let splits: Vec<_> = v
            .splits
            .iter()
            .map(|s| (s.name.as_str(), s.videos, s.tracks))
            .collect();
        assert_eq!(splits, [("train", 2, 3), ("test", 1, 0)]);
    }
}
