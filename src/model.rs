//! A format-independent view of a dataset.
//!
//! Every loader (YOLO, COCO, Pascal VOC, CVAT, ...) produces a [`Dataset`];
//! every check, statistic and converter works on this model only. Detection
//! datasets have objects ([`Item::annotations`]), classification datasets
//! have classes for the whole image ([`Item::labels`]), and semantic
//! segmentation datasets have a mask for each image ([`Item::mask`]).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::masks::{Mask, MaskValues};
use crate::rules::Issue;

/// The on-disk annotation format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// Ultralytics / Darknet `.txt` files with normalized `class cx cy w h`.
    Yolo,
    /// A COCO `instances_*.json` file.
    Coco,
    /// Pascal VOC `.xml` files, one per image.
    Voc,
    /// Semantic segmentation: an image of class ids for every image, as
    /// Ultralytics' semantic task and MMSegmentation read them.
    Masks,
    /// Image classification with one folder per class
    /// (`train/<class>/x.jpg`), as read by torchvision's `ImageFolder` and
    /// Ultralytics' classify task.
    #[serde(rename = "imagefolder")]
    ImageFolder,
    /// Classification labels in a CSV file next to an image folder (Kaggle layout).
    Csv,
    /// Object boxes in a CSV file (TensorFlow Object Detection, Roboflow `_annotations.csv`).
    #[serde(rename = "csvboxes")]
    CsvBoxes,
    /// CVAT's own `annotations.xml` ("CVAT for images" or "for video" 1.1).
    Cvat,
    /// A JSON or JSON-MIN export of Label Studio.
    LabelStudio,
    /// LabelMe JSON files, one per image.
    #[serde(rename = "labelme")]
    LabelMe,
    /// MOT Challenge tracking ground truth: one `gt/gt.txt` per video, with
    /// its frames in `img1/`.
    Mot,
}

impl Format {
    /// Lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Yolo => "yolo",
            Format::Coco => "coco",
            Format::Voc => "voc",
            Format::Masks => "masks",
            Format::ImageFolder => "imagefolder",
            Format::Csv => "csv",
            Format::CsvBoxes => "csvboxes",
            Format::Cvat => "cvat",
            Format::LabelStudio => "labelstudio",
            Format::LabelMe => "labelme",
            Format::Mot => "mot",
        }
    }

    /// Whether the format labels whole images (classification) rather than
    /// objects in them.
    pub fn is_classification(self) -> bool {
        matches!(self, Format::ImageFolder | Format::Csv)
    }
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A class (category) of the dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Class {
    /// The id used in annotations (YOLO index, COCO `category_id`).
    pub id: i64,
    /// Human-readable name.
    pub name: String,
}

/// The coordinate space of a [`BBox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Space {
    /// Fractions of the image width and height, as in YOLO.
    Normalized,
    /// Pixels, as in COCO and VOC.
    Pixel,
}

/// An axis-aligned box given by its corners.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BBox {
    /// Left edge.
    pub x0: f64,
    /// Top edge.
    pub y0: f64,
    /// Right edge.
    pub x1: f64,
    /// Bottom edge.
    pub y1: f64,
}

impl BBox {
    /// Builds a box from a YOLO-style center, width and height.
    pub fn from_cxcywh(cx: f64, cy: f64, w: f64, h: f64) -> Self {
        BBox {
            x0: cx - w / 2.0,
            y0: cy - h / 2.0,
            x1: cx + w / 2.0,
            y1: cy + h / 2.0,
        }
    }

    /// Builds a box from a COCO-style top-left corner, width and height.
    pub fn from_xywh(x: f64, y: f64, w: f64, h: f64) -> Self {
        BBox {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        }
    }

    /// Width (may be negative for malformed boxes).
    pub fn width(&self) -> f64 {
        self.x1 - self.x0
    }

    /// Height (may be negative for malformed boxes).
    pub fn height(&self) -> f64 {
        self.y1 - self.y0
    }

    /// Area, or 0 for degenerate boxes.
    pub fn area(&self) -> f64 {
        self.width().max(0.0) * self.height().max(0.0)
    }

    /// Multiplies x by `sx` and y by `sy`.
    pub fn scale(&self, sx: f64, sy: f64) -> Self {
        BBox {
            x0: self.x0 * sx,
            y0: self.y0 * sy,
            x1: self.x1 * sx,
            y1: self.y1 * sy,
        }
    }

    /// Clips the box to `[0, w] x [0, h]`.
    pub fn clip(&self, w: f64, h: f64) -> Self {
        BBox {
            x0: self.x0.clamp(0.0, w),
            y0: self.y0.clamp(0.0, h),
            x1: self.x1.clamp(0.0, w),
            y1: self.y1.clamp(0.0, h),
        }
    }

    /// Intersection over union with another box in the same space.
    pub fn iou(&self, other: &BBox) -> f64 {
        let iw = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let ih = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        let inter = iw * ih;
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
}

/// One object annotation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Annotation {
    /// Class id as written in the source (not an index into [`Dataset::classes`]).
    pub class_id: i64,
    /// The box.
    pub bbox: BBox,
    /// The coordinate space of `bbox`.
    pub space: Space,
    /// COCO `iscrowd` flag.
    pub crowd: bool,
    /// What the object was drawn as.
    pub shape: Shape,
    /// The polygon or keypoints, in the space of `bbox`. Loaded only when
    /// [`LoadOptions::geometry`](crate::LoadOptions::geometry) is set, since
    /// the checks need only the box, and for the four corners of an
    /// [oriented box](Shape::OrientedBox).
    #[serde(skip)]
    pub geometry: Option<Box<Geometry>>,
    /// Whether a polygon annotation's area is (almost) zero compared to its box.
    #[serde(skip)]
    pub degenerate_polygon: bool,
    /// 1-based line in the label file (YOLO, VOC, CVAT).
    pub line: Option<usize>,
    /// Annotation id (COCO), object index (VOC) or region index (Label Studio).
    pub source_id: Option<i64>,
    /// The object's track id in a video (MOT, CVAT for video): the same id in
    /// two frames of one sequence is the same object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track: Option<i64>,
}

/// The points of a polygon or pose annotation, in the space of its box.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Geometry {
    /// Polygon rings, each a flat `x y x y ...` list. A YOLO segment line
    /// gives one ring; a COCO `segmentation` can give several.
    pub polygons: Vec<Vec<f64>>,
    /// Keypoints as `[x, y, visibility]`. Visibility is 0 for a point that is
    /// not labelled, 1 for a labelled but hidden one and 2 for a visible one.
    /// A YOLO pose file with two values per point gives 2, or 0 for `0 0`.
    pub keypoints: Vec<[f64; 3]>,
}

/// What an annotation was drawn as in its source file. Checks use its box
/// ([`Annotation::bbox`]); for a polygon, that is its bounding box. Only
/// oriented boxes are checked by their corners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    /// A box.
    #[default]
    Box,
    /// A segmentation polygon (YOLO segment line, COCO `segmentation`).
    Polygon,
    /// A turned rectangle, given by its four corners in
    /// [`Annotation::geometry`]. A YOLO row with four corners can be either
    /// this or a polygon; it is taken for an oriented box when at least 90% of
    /// the polygons of the dataset have four corners.
    OrientedBox,
    /// A box with keypoints (YOLO pose line, COCO `keypoints`).
    Keypoints,
}

impl Annotation {
    /// Returns the box in pixels, if it can be computed.
    pub fn pixel_bbox(&self, size: Option<(u32, u32)>) -> Option<BBox> {
        match self.space {
            Space::Pixel => Some(self.bbox),
            Space::Normalized => size.map(|(w, h)| self.bbox.scale(f64::from(w), f64::from(h))),
        }
    }
}

/// One image and its annotations.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Item {
    /// Split name (`train`, `val`, ...); empty when the dataset has no splits.
    pub split: String,
    /// Image path relative to its split's image directory (or the COCO `file_name`).
    pub rel_name: String,
    /// Where the image is, or should be.
    pub image_path: PathBuf,
    /// Whether `image_path` exists.
    pub image_exists: bool,
    /// When `true`, nobody knows where the image should be, so a missing image
    /// is not reported per item (an `images-not-found` issue is reported instead).
    pub image_unresolved: bool,
    /// The file the annotations come from (YOLO `.txt`, VOC `.xml`, COCO `.json`).
    pub label_path: Option<PathBuf>,
    /// YOLO: the image has no label file. Label Studio: the task has no
    /// annotation.
    pub label_missing: bool,
    /// YOLO: the label file exists but holds no objects and no errors.
    pub label_empty: bool,
    /// COCO / CVAT image id, VOC file stem or Label Studio task id, used in
    /// messages.
    pub source_id: Option<String>,
    /// Width and height written in the annotation (all formats but YOLO).
    pub declared_size: Option<(u32, u32)>,
    /// Width and height read from the image header.
    pub actual_size: Option<(u32, u32)>,
    /// The objects in the image.
    pub annotations: Vec<Annotation>,
    /// Classification: the classes of the whole image (one for single-label
    /// datasets). Semantic segmentation: the classes in the mask. Empty for
    /// detection datasets.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<i64>,
    /// Semantic segmentation: what the mask of the image holds.
    #[serde(skip)]
    pub mask: Option<Mask>,
    /// The video and frame number, for a frame of a video (MOT, CVAT for
    /// video).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<Frame>,
}

/// Where a frame is in its video.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize)]
pub struct Frame {
    /// The video: a MOT sequence folder or a CVAT task.
    pub sequence: String,
    /// The frame number, as written in the annotations.
    pub number: u64,
}

impl Item {
    /// The best known image size: the real one, else the declared one.
    pub fn size(&self) -> Option<(u32, u32)> {
        self.actual_size.or(self.declared_size)
    }

    /// The image path as displayed to users.
    pub fn image_display(&self) -> String {
        display_path(&self.image_path)
    }

    /// The label path as displayed to users, falling back to the image.
    pub fn label_display(&self) -> String {
        match &self.label_path {
            Some(p) => display_path(p),
            None => self.image_display(),
        }
    }
}

/// A loaded dataset.
#[derive(Debug, Clone, Serialize)]
pub struct Dataset {
    /// Source format.
    pub format: Format,
    /// The directory the dataset lives in.
    pub root: PathBuf,
    /// Known classes, sorted by id.
    pub classes: Vec<Class>,
    /// Whether `classes` comes from the dataset (as opposed to being unknown).
    pub classes_known: bool,
    /// YOLO pose datasets: keypoints per object and values per keypoint.
    pub kpt_shape: Option<(usize, usize)>,
    /// Keypoint names, from the COCO category that has them.
    pub kpt_names: Vec<String>,
    /// Left-right keypoint mirror indices, from YOLO `flip_idx`.
    pub flip_idx: Vec<usize>,
    /// Keypoint connections as 1-based index pairs (COCO `skeleton`).
    pub kpt_skeleton: Vec<[i64; 2]>,
    /// Semantic segmentation: how the values of masks become class ids.
    pub mask_values: MaskValues,
    /// All images.
    pub items: Vec<Item>,
    /// Frames where CVAT marked a track `outside="1"` (`(sequence, track_id, frame)`),
    /// so a gap there is intentional.
    pub track_outside: HashSet<(String, i64, u64)>,
    /// Number of frames of each video sequence, when known from the source
    /// (for example CVAT's `<stop_frame> + 1`).
    pub video_lengths: HashMap<String, u64>,
    /// Problems found while loading.
    pub issues: Vec<Issue>,
}

impl Dataset {
    /// Creates an empty dataset.
    pub fn new(format: Format, root: impl Into<PathBuf>) -> Self {
        Dataset {
            format,
            root: root.into(),
            classes: Vec::new(),
            classes_known: false,
            kpt_shape: None,
            kpt_names: Vec::new(),
            flip_idx: Vec::new(),
            kpt_skeleton: Vec::new(),
            mask_values: MaskValues::default(),
            items: Vec::new(),
            track_outside: HashSet::new(),
            video_lengths: HashMap::new(),
            issues: Vec::new(),
        }
    }

    /// Maps class ids to their index in [`Dataset::classes`].
    pub fn class_index(&self) -> HashMap<i64, usize> {
        self.classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id, i))
            .collect()
    }

    /// Split names in order of first appearance.
    pub fn splits(&self) -> Vec<String> {
        let mut seen = Vec::<String>::new();
        for item in &self.items {
            if !seen.contains(&item.split) {
                seen.push(item.split.clone());
            }
        }
        seen
    }

    /// Total number of annotations.
    pub fn annotation_count(&self) -> usize {
        self.items.iter().map(|i| i.annotations.len()).sum()
    }
}

/// Formats a path the way users typed it, with forward slashes.
pub fn display_path(path: &Path) -> String {
    let mut s = path.to_string_lossy().replace('\\', "/");
    while s.contains("/./") {
        s = s.replace("/./", "/");
    }
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    while let Some(rest) = s.strip_suffix("/.").filter(|r| !r.is_empty()) {
        s = rest.to_string();
    }
    s
}

#[cfg(test)]
mod display_path_tests {
    use super::display_path;
    use std::path::Path;

    #[test]
    fn removes_current_dir_components() {
        assert_eq!(display_path(Path::new("./a/b.txt")), "a/b.txt");
        assert_eq!(
            display_path(Path::new("ds/./images/./x.png")),
            "ds/images/x.png"
        );
        assert_eq!(display_path(Path::new("ds\\.\\x.png")), "ds/x.png");
        assert_eq!(display_path(Path::new("../a/b")), "../a/b");
        assert_eq!(display_path(Path::new("ds/.")), "ds");
        assert_eq!(display_path(Path::new(".")), ".");
    }
}

/// Image file extensions accepted by Ultralytics.
pub const IMAGE_EXTENSIONS: [&str; 11] = [
    "bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp", "pfm", "heic",
];

/// Whether `path` has an image extension (case-insensitive).
pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_of_identical_boxes_is_one() {
        let a = BBox::from_xywh(10.0, 10.0, 20.0, 20.0);
        assert!((a.iou(&a) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn iou_of_disjoint_boxes_is_zero() {
        let a = BBox::from_xywh(0.0, 0.0, 10.0, 10.0);
        let b = BBox::from_xywh(20.0, 20.0, 10.0, 10.0);
        assert_eq!(a.iou(&b), 0.0);
    }

    #[test]
    fn iou_of_half_overlap() {
        let a = BBox::from_xywh(0.0, 0.0, 10.0, 10.0);
        let b = BBox::from_xywh(5.0, 0.0, 10.0, 10.0);
        assert!((a.iou(&b) - 50.0 / 150.0).abs() < 1e-12);
    }

    #[test]
    fn cxcywh_round_trip() {
        let b = BBox::from_cxcywh(0.5, 0.5, 0.2, 0.4);
        assert!((b.x0 - 0.4).abs() < 1e-12 && (b.y1 - 0.7).abs() < 1e-12);
    }

    #[test]
    fn image_extensions_are_case_insensitive() {
        assert!(is_image(Path::new("a/B.JPG")));
        assert!(!is_image(Path::new("a/b.txt")));
    }

    #[test]
    fn display_uses_forward_slashes() {
        assert_eq!(display_path(Path::new("./a\\b/c.txt")), "a/b/c.txt");
    }
}
