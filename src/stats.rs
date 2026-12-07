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
    /// Annotations per image.
    pub boxes_per_image: Distribution,
    /// Box sizes in COCO area buckets.
    pub box_sizes: BoxSizes,
    /// Most common image sizes.
    pub image_sizes: Vec<ImageSizeCount>,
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
    /// Number of images with at least one box of the class.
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
        per_image.push(n);
        if let Some(split) = splits.iter_mut().find(|s| s.name == item.split) {
            split.images += 1;
            split.annotations += n;
            split.background_images += usize::from(n == 0);
        }
        if let Some(size) = item.size() {
            *image_sizes.entry(size).or_default() += 1;
        }
        let mut seen = Vec::new();
        for ann in &item.annotations {
            let entry = classes.entry(ann.class_id).or_insert_with(|| ClassStats {
                id: ann.class_id,
                name: String::from("(undefined)"),
                defined: false,
                annotations: 0,
                images: 0,
            });
            entry.annotations += 1;
            if !seen.contains(&ann.class_id) {
                seen.push(ann.class_id);
                entry.images += 1;
            }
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
        background_images: per_image.iter().filter(|&&n| n == 0).count(),
        missing_images: ds.items.iter().filter(|i| !i.image_exists).count(),
        labels_without_image: ds
            .issues
            .iter()
            .filter(|issue| issue.rule == Rule::MissingImage && issue.item.is_none())
            .count(),
        splits,
        classes,
        boxes_per_image: distribution(&mut per_image),
        box_sizes: sizes,
        image_sizes,
    }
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
    }
}
