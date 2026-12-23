//! Lint rules, severities and the [`Issue`] type.

use std::fmt;
use std::str::FromStr;

use serde::Serialize;

/// How serious an issue is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// Worth knowing, usually intentional.
    Note,
    /// Probably a mistake; training still works but results may suffer.
    Warning,
    /// Definitely wrong; trainers will crash, silently drop data or learn garbage.
    Error,
}

impl Severity {
    /// Lowercase name used in every output format.
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Note => "note",
            Severity::Warning => "warning",
            Severity::Error => "error",
        }
    }
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every check labelint performs.
///
/// The kebab-case name (for example `box-out-of-bounds`) is the stable
/// identifier used on the command line (`--allow`) and in JSON output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Rule {
    /// A label line or annotation record could not be parsed.
    ParseError,
    /// A YOLO label file mixes box and polygon rows.
    MixedLabelRows,
    /// A YOLO split has label files with boxes and label files with polygons.
    MixedLabelFiles,
    /// `nc` in `data.yaml` does not match the number of entries in `names`.
    ClassCountMismatch,
    /// Class ids in `data.yaml` `names` do not run from 0 to n-1 (or `names` is empty).
    ClassIdGap,
    /// `flip_idx` in data.yaml does not pair each keypoint with its mirror twin.
    WrongFlipIdx,
    /// A YOLO pose dataset has no `flip_idx`, so Ultralytics trains it without
    /// left-right flips.
    NoFlipIdx,
    /// A class id is negative or not defined in the class list.
    ClassOutOfRange,
    /// A YOLO coordinate is outside the range Ultralytics accepts (`[-0.01, 1.01]`).
    NotNormalized,
    /// The masks hold only 0 and 255, and trainers ignore 255.
    #[serde(rename = "binary-mask-255")]
    BinaryMask255,
    /// A mask is a colour picture, not one class id per pixel.
    ColorMask,
    /// A mask is saved in a lossy format, which changes class ids.
    LossyMask,
    /// A box has zero or negative width or height.
    DegenerateBox,
    /// A polygon has (almost) zero area, so its mask is empty.
    DegeneratePolygon,
    /// A box extends beyond the image border.
    BoxOutOfBounds,
    /// An annotation refers to an image file that does not exist.
    MissingImage,
    /// No image directory could be found for a COCO annotation file.
    ImagesNotFound,
    /// An image file cannot be read or decoded.
    CorruptImage,
    /// An image is smaller than 10 pixels in width or height.
    ImageTooSmall,
    /// The image size written in the annotation differs from the real image.
    SizeMismatch,
    /// A COCO file has duplicate ids or dangling references, or gives a
    /// category id to another class than an earlier file does.
    InvalidReference,
    /// An image has no label file.
    MissingLabel,
    /// A label file exists but contains no objects.
    EmptyLabel,
    /// Two boxes of the same class cover the same object.
    DuplicateBox,
    /// Two boxes of different classes cover the same object.
    ConflictingLabels,
    /// A box is only a pixel or two wide or tall.
    TinyBox,
    /// A box shrinks to 2 px or less when Ultralytics resizes the image to
    /// the training size, and its augmentation then drops it.
    VanishingBox,
    /// A box is extremely thin.
    ExtremeAspectRatio,
    /// A COCO annotation's `area` is far from its box's width x height.
    AreaMismatch,
    /// A keypoint at (0, 0) counts as labelled: a missing point written as a
    /// real one.
    KeypointAtOrigin,
    /// A COCO `num_keypoints` of 0 for an object with labelled points (or the
    /// other way round), or no `num_keypoints` at all.
    WrongNumKeypoints,
    /// A keypoint that no object labels (visibility above 0 in none), so the
    /// model never learns it.
    KeypointNeverLabelled,
    /// A class is defined but never used.
    UnusedClass,
    /// Two classes share the same name (ignoring case and outer spaces).
    DuplicateClassName,
    /// A hidden folder inside a split is a class for torchvision's ImageFolder.
    HiddenClassFolder,
    /// A picture file in a class folder has an extension torchvision's ImageFolder skips.
    IgnoredImageFile,
    /// A class folder holds no images, so torchvision's ImageFolder refuses
    /// to load the split.
    EmptyClassFolder,
    /// A class has boxes in some split but none in an evaluation split.
    ClassMissingInSplit,
    /// A track id is on two boxes of one video frame.
    RepeatedTrackId,
    /// A track changes class from one frame to another.
    TrackClassChange,
    /// A track's box jumps far, or changes size at once, between two frames.
    TrackJump,
    /// A track vanishes for a few frames and comes back.
    TrackGap,
    /// Class names could not be found, so class ids cannot be validated.
    NoClassNames,
    /// A CVAT, Label Studio or LabelMe file holds things labelint does not
    /// check, such as lines and points.
    NotChecked,
    /// Two images in the same split are (near-)identical.
    DuplicateImage,
    /// The same image appears in two different splits.
    SplitLeakage,
    /// Roboflow exports of one source photo appear in more than one split.
    SameSourceInSplits,
    /// The class folders of a split are not the same as those of the training
    /// split, so torchvision numbers the classes differently in each split.
    ClassFoldersDiffer,
    /// A model finds an object where no box is labelled (`--predictions`).
    UnlabeledObject,
    /// A model sees a labelled object or image as another class (`--predictions`).
    WrongClass,
    /// A model's box for the same class only partly overlaps the label (`--predictions`).
    MisplacedBox,
    /// An object or image looks like those of another class (`--embed`).
    SuspectClass,
    /// Predictions that cannot be read or match no image (`--predictions`).
    UnusablePrediction,
}

impl Rule {
    /// All rules, in documentation order.
    pub const ALL: [Rule; 53] = [
        Rule::ParseError,
        Rule::MixedLabelRows,
        Rule::MixedLabelFiles,
        Rule::ClassCountMismatch,
        Rule::ClassIdGap,
        Rule::WrongFlipIdx,
        Rule::NoFlipIdx,
        Rule::ClassOutOfRange,
        Rule::NotNormalized,
        Rule::BinaryMask255,
        Rule::ColorMask,
        Rule::LossyMask,
        Rule::DegenerateBox,
        Rule::DegeneratePolygon,
        Rule::BoxOutOfBounds,
        Rule::MissingImage,
        Rule::ImagesNotFound,
        Rule::CorruptImage,
        Rule::ImageTooSmall,
        Rule::SizeMismatch,
        Rule::InvalidReference,
        Rule::MissingLabel,
        Rule::EmptyLabel,
        Rule::DuplicateBox,
        Rule::ConflictingLabels,
        Rule::TinyBox,
        Rule::VanishingBox,
        Rule::ExtremeAspectRatio,
        Rule::AreaMismatch,
        Rule::KeypointAtOrigin,
        Rule::WrongNumKeypoints,
        Rule::KeypointNeverLabelled,
        Rule::UnusedClass,
        Rule::DuplicateClassName,
        Rule::HiddenClassFolder,
        Rule::IgnoredImageFile,
        Rule::EmptyClassFolder,
        Rule::ClassMissingInSplit,
        Rule::RepeatedTrackId,
        Rule::TrackClassChange,
        Rule::TrackJump,
        Rule::TrackGap,
        Rule::NoClassNames,
        Rule::NotChecked,
        Rule::DuplicateImage,
        Rule::SplitLeakage,
        Rule::SameSourceInSplits,
        Rule::ClassFoldersDiffer,
        Rule::UnlabeledObject,
        Rule::WrongClass,
        Rule::MisplacedBox,
        Rule::SuspectClass,
        Rule::UnusablePrediction,
    ];

    /// The stable kebab-case identifier.
    pub fn code(self) -> &'static str {
        match self {
            Rule::ParseError => "parse-error",
            Rule::MixedLabelRows => "mixed-label-rows",
            Rule::MixedLabelFiles => "mixed-label-files",
            Rule::ClassCountMismatch => "class-count-mismatch",
            Rule::ClassIdGap => "class-id-gap",
            Rule::WrongFlipIdx => "wrong-flip-idx",
            Rule::NoFlipIdx => "no-flip-idx",
            Rule::ClassOutOfRange => "class-out-of-range",
            Rule::NotNormalized => "not-normalized",
            Rule::BinaryMask255 => "binary-mask-255",
            Rule::ColorMask => "color-mask",
            Rule::LossyMask => "lossy-mask",
            Rule::DegenerateBox => "degenerate-box",
            Rule::DegeneratePolygon => "degenerate-polygon",
            Rule::BoxOutOfBounds => "box-out-of-bounds",
            Rule::MissingImage => "missing-image",
            Rule::ImagesNotFound => "images-not-found",
            Rule::CorruptImage => "corrupt-image",
            Rule::ImageTooSmall => "image-too-small",
            Rule::SizeMismatch => "size-mismatch",
            Rule::InvalidReference => "invalid-reference",
            Rule::MissingLabel => "missing-label",
            Rule::EmptyLabel => "empty-label",
            Rule::DuplicateBox => "duplicate-box",
            Rule::ConflictingLabels => "conflicting-labels",
            Rule::TinyBox => "tiny-box",
            Rule::VanishingBox => "vanishing-box",
            Rule::ExtremeAspectRatio => "extreme-aspect-ratio",
            Rule::AreaMismatch => "area-mismatch",
            Rule::KeypointAtOrigin => "keypoint-at-origin",
            Rule::WrongNumKeypoints => "wrong-num-keypoints",
            Rule::KeypointNeverLabelled => "keypoint-never-labelled",
            Rule::UnusedClass => "unused-class",
            Rule::DuplicateClassName => "duplicate-class-name",
            Rule::HiddenClassFolder => "hidden-class-folder",
            Rule::IgnoredImageFile => "ignored-image-file",
            Rule::EmptyClassFolder => "empty-class-folder",
            Rule::ClassMissingInSplit => "class-missing-in-split",
            Rule::RepeatedTrackId => "repeated-track-id",
            Rule::TrackClassChange => "track-class-change",
            Rule::TrackJump => "track-jump",
            Rule::TrackGap => "track-gap",
            Rule::NoClassNames => "no-class-names",
            Rule::NotChecked => "not-checked",
            Rule::DuplicateImage => "duplicate-image",
            Rule::SplitLeakage => "split-leakage",
            Rule::SameSourceInSplits => "same-source-in-splits",
            Rule::ClassFoldersDiffer => "class-folders-differ",
            Rule::UnlabeledObject => "unlabeled-object",
            Rule::WrongClass => "wrong-class",
            Rule::MisplacedBox => "misplaced-box",
            Rule::SuspectClass => "suspect-class",
            Rule::UnusablePrediction => "unusable-prediction",
        }
    }

    /// The severity used when the rule fires.
    pub fn severity(self) -> Severity {
        match self {
            Rule::ParseError
            | Rule::MixedLabelRows
            | Rule::MixedLabelFiles
            | Rule::ClassCountMismatch
            | Rule::ClassIdGap
            | Rule::WrongFlipIdx
            | Rule::ClassOutOfRange
            | Rule::NotNormalized
            | Rule::BinaryMask255
            | Rule::ColorMask
            | Rule::LossyMask
            | Rule::DegenerateBox
            | Rule::MissingImage
            | Rule::ImagesNotFound
            | Rule::CorruptImage
            | Rule::EmptyClassFolder
            | Rule::ImageTooSmall
            | Rule::SizeMismatch
            | Rule::InvalidReference
            | Rule::RepeatedTrackId
            | Rule::SplitLeakage
            | Rule::ClassFoldersDiffer => Severity::Error,
            Rule::BoxOutOfBounds
            | Rule::DegeneratePolygon
            | Rule::MissingLabel
            | Rule::DuplicateBox
            | Rule::ConflictingLabels
            | Rule::TinyBox
            | Rule::VanishingBox
            | Rule::ExtremeAspectRatio
            | Rule::AreaMismatch
            | Rule::KeypointAtOrigin
            | Rule::WrongNumKeypoints
            | Rule::KeypointNeverLabelled
            | Rule::NoFlipIdx
            | Rule::UnusedClass
            | Rule::DuplicateClassName
            | Rule::HiddenClassFolder
            | Rule::IgnoredImageFile
            | Rule::ClassMissingInSplit
            | Rule::TrackClassChange
            | Rule::TrackJump
            | Rule::TrackGap
            | Rule::DuplicateImage
            | Rule::SameSourceInSplits
            | Rule::UnlabeledObject
            | Rule::WrongClass
            | Rule::MisplacedBox
            | Rule::SuspectClass => Severity::Warning,
            Rule::EmptyLabel | Rule::NoClassNames | Rule::NotChecked | Rule::UnusablePrediction => {
                Severity::Note
            }
        }
    }

    /// One-line explanation, shown by `labelint rules`.
    pub fn summary(self) -> &'static str {
        match self {
            Rule::ParseError => "A label line or annotation record could not be parsed.",
            Rule::MixedLabelRows => {
                "YOLO label file mixes box and polygon rows; Ultralytics skips the image."
            }
            Rule::MixedLabelFiles => {
                "YOLO split has label files with boxes and others with polygons; Ultralytics refuses to train a segment or OBB model."
            }
            Rule::ClassCountMismatch => {
                "`nc` in data.yaml does not match the number of names; Ultralytics refuses the file."
            }
            Rule::ClassIdGap => {
                "Class ids in data.yaml `names` do not run from 0 to n-1; Ultralytics refuses the file."
            }
            Rule::WrongFlipIdx => {
                "`flip_idx` in data.yaml does not pair each keypoint with its mirror twin; Ultralytics refuses it or trains flipped images with keypoints in the wrong places."
            }
            Rule::ClassOutOfRange => "Class id is negative or not defined in the class list.",
            Rule::NotNormalized => {
                "YOLO coordinate outside [-0.01, 1.01]; Ultralytics skips the whole image."
            }
            Rule::BinaryMask255 => {
                "Masks hold only 0 and 255, and trainers ignore 255, so the object is never learned."
            }
            Rule::ColorMask => "Mask is a colour picture instead of one class id per pixel.",
            Rule::LossyMask => {
                "Mask is a JPEG or lossy WebP file, which changes class ids near edges."
            }
            Rule::DegenerateBox => "Box has zero or negative width or height.",
            Rule::DegeneratePolygon => "Polygon has (almost) zero area, leaving an empty mask.",
            Rule::BoxOutOfBounds => "Box extends beyond the image border.",
            Rule::MissingImage => "Annotation refers to an image file that does not exist.",
            Rule::ImagesNotFound => {
                "A split or annotation file points to images that cannot be found."
            }
            Rule::CorruptImage => "Image file cannot be read or decoded.",
            Rule::ImageTooSmall => "Image is smaller than 10 pixels; Ultralytics skips it.",
            Rule::SizeMismatch => "Image size in the annotation differs from the real image.",
            Rule::InvalidReference => {
                "COCO file has duplicate ids, dangling references, or a category id that is another class in another file."
            }
            Rule::MissingLabel => "Image has no label file (trainers treat it as background).",
            Rule::EmptyLabel => "Label file is empty (background image).",
            Rule::DuplicateBox => "Two boxes of the same class cover the same object.",
            Rule::ConflictingLabels => {
                "Two boxes of different classes cover the same object, or copies of an image are in different classes (--deep)."
            }
            Rule::TinyBox => "Box is smaller than --min-box pixels in width or height.",
            Rule::VanishingBox => {
                "Box shrinks to 2 px or less at the training size (--imgsz, 640), so Ultralytics trains on it rarely or never."
            }
            Rule::ExtremeAspectRatio => "Box aspect ratio is above --max-aspect.",
            Rule::AreaMismatch => {
                "COCO `area` of a box differs from its width x height by more than half."
            }
            Rule::NoFlipIdx => {
                "YOLO pose dataset has no `flip_idx` in data.yaml, so Ultralytics trains it without left-right flips."
            }
            Rule::KeypointAtOrigin => {
                "Keypoint at (0, 0) counts as labelled, so the model learns a point in the top-left corner."
            }
            Rule::WrongNumKeypoints => {
                "COCO `num_keypoints` is 0 for an object with labelled keypoints, or the other way round, or missing."
            }
            Rule::KeypointNeverLabelled => {
                "Keypoint that no object labels (visibility above 0 in none), so the model never learns it."
            }
            Rule::UnusedClass => "Class is defined but has no annotations.",
            Rule::DuplicateClassName => {
                "Two classes share the same name (ignoring case and outer spaces)."
            }
            Rule::HiddenClassFolder => {
                "Hidden folder in a split is a class for torchvision's ImageFolder."
            }
            Rule::IgnoredImageFile => {
                "Picture file in a class folder has an extension torchvision's ImageFolder skips."
            }
            Rule::EmptyClassFolder => {
                "Class folder has no images; torchvision's ImageFolder refuses to load the split."
            }
            Rule::ClassMissingInSplit => {
                "Class has boxes in training but none in a validation or test split."
            }
            Rule::RepeatedTrackId => {
                "Track id is on two boxes of one video frame; TrackEval refuses the file."
            }
            Rule::TrackClassChange => "Track changes class from one frame to another.",
            Rule::TrackJump => {
                "Track's box jumps far, or changes size at once, between two frames."
            }
            Rule::TrackGap => "Track vanishes for 1 to 3 frames and comes back.",
            Rule::NoClassNames => "Class names not found, so class ids cannot be validated.",
            Rule::NotChecked => {
                "CVAT, Label Studio or LabelMe annotations that labelint does not check, such as lines and points."
            }
            Rule::DuplicateImage => "Near-identical images inside one split (--deep).",
            Rule::SplitLeakage => {
                "The same image (or, with --deep, a near-identical one) is in two splits."
            }
            Rule::SameSourceInSplits => {
                "Roboflow exports of one source photo appear in more than one split."
            }
            Rule::ClassFoldersDiffer => {
                "Class folders differ between splits, so torchvision numbers the classes differently in each split."
            }
            Rule::UnlabeledObject => {
                "A model finds an object where no box is labelled (--predictions)."
            }
            Rule::WrongClass => {
                "A model sees a labelled object or image as another class (--predictions)."
            }
            Rule::MisplacedBox => {
                "A model's box for the same class only partly overlaps the label (--predictions)."
            }
            Rule::SuspectClass => "An object or image looks like those of another class (--embed).",
            Rule::UnusablePrediction => {
                "Predictions that cannot be read or match no image (--predictions)."
            }
        }
    }
}

impl Rule {
    /// How to fix an issue of this rule, shown by `labelint rules <RULE>`.
    pub fn advice(self) -> &'static str {
        match self {
            Rule::ParseError => {
                "Open the file at the line shown and correct it. A YOLO line is `class cx cy w h`, or `class x1 y1 x2 y2 ...` for a polygon, with numbers separated by spaces. A COCO annotation needs a numeric `category_id` and `bbox` as [x, y, width, height]. A VOC <object> needs a <name> and a <bndbox> with xmin, ymin, xmax and ymax."
            }
            Rule::MixedLabelRows => {
                "Use one kind of row in each file: for a detection dataset, replace the polygons with their bounding boxes; for a segmentation dataset, write the boxes as four-corner polygons."
            }
            Rule::MixedLabelFiles => {
                "Use one kind of label in the whole split. For a segment or OBB model, label the listed images again, or write each box as its four corners: `class x1 y1 x2 y2 x3 y3 x4 y4`. For a detection model, replace the polygons with their bounding boxes. A single file with boxes is enough to stop the training of a segment or OBB model."
            }
            Rule::ClassCountMismatch => {
                "Update `nc` in data.yaml to match the number of classes in `names`, or remove `nc` (Ultralytics infers it from `names`)."
            }
            Rule::ClassIdGap => {
                "Renumber the mapping keys in `names` from 0 to n-1 without gaps (or list the names as a YAML array), and update the class ids in the label files to match."
            }
            Rule::WrongFlipIdx => {
                "When Ultralytics flips an image left to right, point i of each object becomes point flip_idx[i] of the original, so the left eye of a flipped person is where the right eye was. Give `flip_idx` one entry per keypoint (as many as the first number of `kpt_shape`), and pair every point that has a mirror twin with it (`left_eye` with `right_eye`) and every point on the middle line with itself. When the keypoint names say left and right, the message gives the list they call for."
            }
            Rule::ClassOutOfRange => {
                "Add the class to the class list (`names` in data.yaml, classes.txt or the COCO categories), or give the object a class that exists. YOLO class ids start at 0."
            }
            Rule::NotNormalized => {
                "YOLO values are fractions of the image size. A value a little above 1 is often a typo (1.08 for 0.08): look at the image and the other values of the line. Values far above 1 are usually pixels: divide x and width by the image width, y and height by its height. Ultralytics skips the whole image until this is fixed."
            }
            Rule::BinaryMask255 => {
                "Write the object as 1: `mask = (mask > 127).astype('uint8')`. Class ids count from 0, and 255 marks pixels to leave out in Ultralytics, MMSegmentation and many others, so with 0 and 255 nothing but background is trained; PyTorch's cross-entropy stops with `Target 255 is out of bounds` instead. For Ultralytics, `label_mapping: {255: 1}` in data.yaml does the same without new files. When your own training code turns the masks into 0 and 1, allow this rule."
            }
            Rule::ColorMask => {
                "Replace each colour with its class id and save a PNG with one channel. A palette PNG (mode P in Pillow) is fine: it shows colours but keeps the ids, unless something converts it to RGB. Ultralytics turns a colour picture into grey levels and takes those for class ids."
            }
            Rule::LossyMask => {
                "Save masks as PNG. JPEG changes pixels near edges, so a mask of 0 and 1 also holds 2 and 3, and classes appear that are not in the picture. Export the masks again; when only the JPEG is left, set every pixel to the nearest id before saving it as PNG (for 0 and 255, above 127 is the object). To resize a mask, use nearest-neighbour, since smoothing mixes ids as well."
            }
            Rule::DegenerateBox => {
                "The box has no area, so it labels nothing. Remove it, or draw it again if there is an object. `labelint fix` removes it."
            }
            Rule::DegeneratePolygon => {
                "The polygon's points lie on one line or have fewer than three distinct points, so the object is trained with a box and an empty mask. Remove it or draw the polygon again."
            }
            Rule::BoxOutOfBounds => {
                "Clip the box to the image. `labelint fix` does that, together with the polygon and keypoints (a keypoint outside the image is marked as missing, or, with two values per keypoint, which cannot mark one, moved to the border), unless the annotation gives the image another size than the file has: then the image was probably resized after labelling, and `size-mismatch` must be fixed first."
            }
            Rule::MissingImage => {
                "Restore the image, or remove the label file or annotation if the image was deleted on purpose."
            }
            Rule::ImagesNotFound => {
                "Point labelint at the images: correct `path`, `train` and `val` in data.yaml, or pass `--images DIR` with a COCO, CVAT or Label Studio file."
            }
            Rule::CorruptImage => {
                "Download or export the image again. A Git LFS pointer means the images were never fetched: run `git lfs pull`."
            }
            Rule::ImageTooSmall => {
                "Remove the image or put back the full-size one. Ultralytics skips images under 10 pixels."
            }
            Rule::SizeMismatch => {
                "Find out which size is right. If the image was resized after labelling, scale the boxes by the ratio of the sizes or export the labels again. If the size in the annotation is wrong (EXIF rotation is a common cause), correct its width and height."
            }
            Rule::InvalidReference => {
                "Give every image and annotation its own id, and remove annotations that point at an image or category that does not exist. Give each class the same category id in every file: trainers read the ids, so a class with another id in the validation file is scored as another class. `labelint convert` goes by the names and writes one class list for all splits."
            }
            Rule::MissingLabel => {
                "If the image shows none of the dataset's objects, this is fine: trainers use it as a background image (create an empty label file, or allow the rule). Otherwise, label it."
            }
            Rule::EmptyLabel => {
                "Background images are normal. Check that the image really shows none of the dataset's objects."
            }
            Rule::DuplicateBox => {
                "Remove the extra box. `labelint fix` removes the second copy of a box, and of a polygon or pose object when it is an exact copy."
            }
            Rule::ConflictingLabels => {
                "Look at the object, decide which class is right and remove the other box. In a classification dataset, copies of one image are in folders of different classes: look at the image, keep one copy in the folder of the right class and delete the others. If an object can belong to two classes, allow the rule."
            }
            Rule::TinyBox => {
                "Check whether there is an object. Boxes this small are often slips of the mouse: remove them, or draw the object again."
            }
            Rule::VanishingBox => {
                "Ultralytics resizes each training image so that its long side is `imgsz`, scales it at random by 0.5 to 1.5, and drops every box that ends up 2 px wide or tall or less. A box of 1.33 px or less at `imgsz` is never trained on, and one of 2 px about half of the time. Train at a larger `imgsz`, or with `tile=True` where your Ultralytics version has it: it trains on windows of the image at full size. Lint with the `--imgsz` you train at; if the objects are too small to matter, allow the rule."
            }
            Rule::ExtremeAspectRatio => {
                "Check the box: very thin boxes are often a drag that went wrong. Draw it again or remove it. If such objects are expected (poles, cables), raise --max-aspect or allow the rule."
            }
            Rule::AreaMismatch => {
                "COCO evaluation sorts objects into small, medium and large by `area`, so this object may be counted in the wrong one. Set `area` to the box's width x height; an exporter that writes 0 or another unit usually does it for every box."
            }
            Rule::NoFlipIdx => {
                "Ultralytics flips half of the training images left to right, but not those of a pose dataset without `flip_idx`, because it cannot know which keypoint becomes which: it turns flips off with a warning that is easy to miss in the log. Add `flip_idx` to data.yaml, with one entry per keypoint: the number of its mirror twin (`left_eye` for `right_eye`), or its own number for a point on the middle line. When the keypoint names say left and right, the message gives the list. If flipped pictures would be wrong for the dataset (text, for example), allow the rule."
            }
            Rule::KeypointAtOrigin => {
                "A point that was not labelled must be marked as missing. In YOLO, write three values per keypoint (`kpt_shape: [k, 3]`) and give a missing point `0 0 0`: with two values per keypoint, Ultralytics cannot tell that `0 0` is missing and trains on a point in the top-left corner. In COCO, a missing point is `0, 0, 0`; a point with visibility 1 or 2 is labelled, and evaluation compares predictions with it."
            }
            Rule::WrongNumKeypoints => {
                "Set `num_keypoints` to the number of keypoints with visibility above 0. COCO evaluation (pycocotools) leaves out every object whose `num_keypoints` is 0, and MMPose's top-down training skips it, so an object with labelled points but `num_keypoints: 0` is neither trained nor evaluated. pycocotools needs the field on every object: without it, keypoint evaluation stops with a KeyError. An exporter that gets it wrong usually does so for every object."
            }
            Rule::KeypointNeverLabelled => {
                "Label the points, or take them out of `kpt_shape`, `flip_idx`, `kpt_names` and every label line: a model trained on a point that no object labels learns that it is always hidden."
            }
            Rule::UnusedClass => {
                "Remove the class from the list (YOLO ids after it then shift by one), or label objects of that class."
            }
            Rule::DuplicateClassName => {
                "Merge the duplicate classes into one id and update the annotations to use it, or rename one of the classes if they are distinct."
            }
            Rule::HiddenClassFolder => {
                "Delete the hidden folder or move it out of the dataset. torchvision's ImageFolder takes every subfolder of a split as a class, hidden ones included, so `.ipynb_checkpoints` becomes class 0 and shifts every real class by one."
            }
            Rule::IgnoredImageFile => {
                "Convert the file to JPEG or PNG (or another extension torchvision's ImageFolder reads: .jpg, .jpeg, .png, .ppm, .bmp, .pgm, .tif, .tiff, .webp), or remove it if it is not meant to be trained on."
            }
            Rule::EmptyClassFolder => {
                "Add images of that class to the folder, or remove the folder. A folder counts as empty when torchvision's ImageFolder loads none of its files: when they are not images, or only pictures it skips, such as `.heic` (convert those to JPEG or PNG)."
            }
            Rule::ClassMissingInSplit => {
                "The class cannot be evaluated on that split: its AP is undefined and mAP silently leaves it out. Move or label some images with the class in the split, or split again with `labelint split`. If the class is not meant to be evaluated, allow the rule."
            }
            Rule::RepeatedTrackId => {
                "A track id stands for one object, so it can have one box per frame. Give one of the two boxes the id of the object it is on, or a new id, or delete it if it is a copy. TrackEval stops with \"Ground-truth has the same ID more than once in a single timestep\" until this is fixed, and trackers learn two objects as one."
            }
            Rule::TrackClassChange => {
                "An object keeps its class through the video. Give the whole track the right class; when a different object took the id, give that part of the track a new id instead. `labelint show` draws the frame."
            }
            Rule::TrackJump => {
                "Draw both frames with `labelint show --other` and look at the box. When it is on another object, the id was switched: give the boxes from that frame on (or this one box) the right ids. When it is a typo in the position or size, correct it. A real fast move or a cut in the video is fine: allow the issue in a baseline. The check compares each step of a track with the steps just before and after it, so smooth fast motion is not reported, and a track that comes back after more than 10 frames may start anywhere."
            }
            Rule::TrackGap => {
                "Draw both frames with `labelint show --other`. A short gap of 1 to 3 frames is usually a box that was missed while the object was still there or occluded, which teaches a tracker that the object disappeared. Add the missing boxes, or allow the issue in a baseline if the object truly left the frame."
            }
            Rule::NoClassNames => {
                "Add a data.yaml with `names`, or a classes.txt, or pass `--classes FILE`, so that class ids can be checked."
            }
            Rule::NotChecked => {
                "labelint checks boxes, polygons, ellipses, and the masks of CVAT and LabelMe by their box, and leaves everything else in the file alone. When a Label Studio task has annotations by several people, it checks the oldest one, which is the only one that Label Studio's YOLO export keeps: pick the right one there before you export."
            }
            Rule::DuplicateImage => {
                "Keep one copy, or make sure the copies have the same labels. Copies inside one split mostly cost training time, but different labels on them teach the model two answers."
            }
            Rule::SplitLeakage => {
                "Put both copies in the same split, or split again with `labelint split`, which keeps related images together. Until then, validation scores are too high."
            }
            Rule::SameSourceInSplits => {
                "Put every copy of the same source photo in one split, or split again with `labelint split`, which keeps Roboflow source groups together. If two unrelated photos happened to share a file name before upload, allow the rule."
            }
            Rule::ClassFoldersDiffer => {
                "Make every split hold the same class folders. torchvision numbers the classes of each split on its own, from the sorted folder names, so a missing folder shifts the ids of the classes after it. Folders that differ only by case or spaces are two different classes: rename one."
            }
            Rule::UnlabeledObject => {
                "Look at the image. If the model is right, add the missing box; if it is wrong, leave the labels as they are."
            }
            Rule::WrongClass => {
                "Look at the object and correct its class if the label is wrong. In a classification dataset, move the image to the folder of its class."
            }
            Rule::MisplacedBox => {
                "Compare the label with the model's box, and draw the label again if it is off."
            }
            Rule::SuspectClass => {
                "Look at the object and correct its class if the label is wrong. If the same two classes come up again and again, they may overlap: write down where one ends and the other begins, or merge them."
            }
            Rule::UnusablePrediction => {
                "Check the predictions: their file names must match the images, and YOLO prediction lines need a confidence column (`save_conf=True`). For a classification dataset, the CSV columns must have the names of the class folders."
            }
        }
    }
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for Rule {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Rule::ALL
            .into_iter()
            .find(|r| r.code() == s)
            .ok_or_else(|| {
                let names: Vec<&str> = Rule::ALL.iter().map(|r| r.code()).collect();
                format!("unknown rule `{s}`; known rules: {}", names.join(", "))
            })
    }
}

/// A box an issue is about that is not one of the image's labels, such as a
/// model's prediction. Coordinates are fractions of the image size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Region {
    /// The class of the box.
    pub class_id: i64,
    /// Left edge.
    pub x0: f64,
    /// Top edge.
    pub y0: f64,
    /// Right edge.
    pub x1: f64,
    /// Bottom edge.
    pub y1: f64,
    /// The model's confidence.
    pub confidence: f64,
}

/// One problem found in a dataset.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Issue {
    /// Which check fired.
    pub rule: Rule,
    /// How serious it is.
    pub severity: Severity,
    /// Human-readable explanation.
    pub message: String,
    /// File the issue points at, as it should be displayed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based line number inside `file`, when meaningful.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    /// Index in [`Dataset::items`](crate::Dataset::items) of the image the
    /// issue is about, when the check knows it.
    #[serde(skip)]
    pub item: Option<usize>,
    /// Index in that image's annotations of the object the issue is about.
    #[serde(skip)]
    pub annotation: Option<usize>,
    /// Another image the issue involves: the earlier copy of a duplicate or
    /// leaked image.
    #[serde(skip)]
    pub other: Option<usize>,
    /// A box that is not one of the image's labels, such as the prediction an
    /// issue is about.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<Region>,
    /// Within a rule, issues with a higher rank are listed first (for example
    /// the more confident predictions). Most rules leave it at 0.
    #[serde(skip)]
    pub rank: u32,
}

impl Issue {
    /// Creates an issue with the rule's default severity and no location.
    pub fn new(rule: Rule, message: impl Into<String>) -> Self {
        Issue {
            rule,
            severity: rule.severity(),
            message: message.into(),
            file: None,
            line: None,
            item: None,
            annotation: None,
            other: None,
            region: None,
            rank: 0,
        }
    }

    /// Sets the image the issue is about (an index into the dataset's items).
    pub fn on(mut self, item: usize) -> Self {
        self.item = Some(item);
        self
    }

    /// Sets the object the issue is about (an index into the image's annotations).
    pub fn annotation(mut self, index: usize) -> Self {
        self.annotation = Some(index);
        self
    }

    /// Sets the other image the issue involves.
    pub fn other(mut self, item: usize) -> Self {
        self.other = Some(item);
        self
    }

    /// Sets the box the issue is about when it is not one of the labels.
    pub fn region(mut self, region: Region) -> Self {
        self.region = Some(region);
        self
    }

    /// Sets the rank: within a rule, higher ranks are listed first.
    pub fn rank(mut self, rank: u32) -> Self {
        self.rank = rank;
        self
    }

    /// Sets the file the issue points at.
    pub fn file(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }

    /// Sets the file and, if known, the line.
    pub fn at(mut self, file: impl Into<String>, line: Option<usize>) -> Self {
        self.file = Some(file.into());
        self.line = line;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_match_serde_names() {
        for rule in Rule::ALL {
            let json = serde_json::to_string(&rule).unwrap();
            assert_eq!(json, format!("\"{}\"", rule.code()));
            assert_eq!(rule.code().parse::<Rule>().unwrap(), rule);
        }
    }

    #[test]
    fn unknown_rule_lists_known_ones() {
        let err = "nope".parse::<Rule>().unwrap_err();
        assert!(err.contains("missing-image"));
    }

    #[test]
    fn severities_are_ordered() {
        assert!(Severity::Error > Severity::Warning);
        assert!(Severity::Warning > Severity::Note);
    }
}
