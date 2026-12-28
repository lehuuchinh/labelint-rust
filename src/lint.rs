//! The checks.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::model::{Annotation, BBox, Class, Dataset, Format, Item, Shape, Space};
use crate::obb;
use crate::progress::Progress;
use crate::rules::{Issue, Rule};

/// Tunable thresholds and switches for [`lint`].
#[derive(Debug, Clone)]
pub struct LintOptions {
    /// Read image headers to learn real image sizes (needed for most pixel checks).
    pub probe_images: bool,
    /// Decode every image: finds corrupt files, duplicates and split leakage.
    pub deep: bool,
    /// IoU at or above which two boxes count as the same object.
    pub iou_threshold: f64,
    /// Boxes narrower or shorter than this many pixels are reported.
    pub min_box_px: f64,
    /// Boxes with a larger width/height (or height/width) ratio are reported.
    pub max_aspect: f64,
    /// The size Ultralytics trains at (`imgsz`). In a YOLO dataset, boxes
    /// that shrink to 2 px or less at this size are reported
    /// (`vanishing-box`); `None` turns the check off.
    pub imgsz: Option<u32>,
    /// How many pixels a box may stick out of the image before it is reported.
    pub bounds_tolerance_px: f64,
    /// Maximum Hamming distance between perceptual hashes of duplicate images.
    pub hash_distance: u32,
    /// Draw a one-line progress on stderr during the slow phases. The CLI
    /// sets it when stderr is a terminal; the library stays quiet (#9).
    pub progress: bool,
}

impl Default for LintOptions {
    fn default() -> Self {
        LintOptions {
            probe_images: true,
            deep: false,
            iou_threshold: 0.95,
            min_box_px: 2.0,
            max_aspect: 20.0,
            imgsz: Some(640),
            bounds_tolerance_px: 1.0,
            hash_distance: 4,
            progress: false,
        }
    }
}

/// Runs every check on `ds` and returns the issues, most severe first.
///
/// Image sizes learned while probing are stored in the dataset.
pub fn lint(ds: &mut Dataset, opts: &LintOptions) -> Vec<Issue> {
    let mut issues = ds.issues.clone();
    if opts.probe_images {
        issues.extend(probe_sizes(ds, opts.progress));
    }
    let ds: &Dataset = ds;
    let ctx = Ctx {
        ds,
        index: ds.class_index(),
        opts,
    };
    let checking = Progress::new("checking items", ds.items.len(), opts.progress);
    let per_item: Vec<Issue> = ds
        .items
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, item)| {
            let found = check_item(&ctx, item);
            checking.step();
            found.into_iter().map(move |x| x.on(i))
        })
        .collect();
    checking.finish();
    issues.extend(per_item);
    issues.extend(check_mixed_label_files(ds));
    issues.extend(check_keypoints_never_labelled(ds));
    issues.extend(check_classes(ds));
    issues.extend(check_duplicate_class_names(ds));
    issues.extend(check_classes_in_splits(ds));
    issues.extend(check_repeated_images(ds));
    issues.extend(crate::track::check_tracks(ds));
    issues.extend(crate::masks::check(ds));
    if opts.deep {
        issues.extend(crate::phash::find_duplicates(
            ds,
            opts.hash_distance,
            opts.probe_images,
            opts.progress,
        ));
    } else {
        issues.extend(crate::phash::find_same_source_in_splits(ds));
    }
    sort_issues(&mut issues);
    issues
}

/// Reads the header of every existing image to fill [`Item::actual_size`].
/// Returns `corrupt-image` issues for unreadable headers. `progress` draws a
/// one-line progress on stderr.
pub fn probe_sizes(ds: &mut Dataset, progress: bool) -> Vec<Issue> {
    let probing = Progress::new("reading image headers", ds.items.len(), progress);
    let issues = ds
        .items
        .par_iter_mut()
        .enumerate()
        .filter_map(|(i, item)| {
            let found = probe_one(item);
            probing.step();
            found.map(|x| x.on(i))
        })
        .collect();
    probing.finish();
    issues
}

fn probe_one(item: &mut Item) -> Option<Issue> {
    if !item.image_exists || item.actual_size.is_some() {
        return None;
    }
    match imagesize::size(&item.image_path) {
        Ok(s) if s.width > 0 && s.height > 0 => {
            let mut w = u32::try_from(s.width).unwrap_or(u32::MAX);
            let mut h = u32::try_from(s.height).unwrap_or(u32::MAX);
            // Trainers display the image as the EXIF orientation tag says, so
            // for orientations 5-8 (width and height swapped) the dimensions
            // the annotations refer to are the swapped ones.
            if matches!(jpeg_exif_orientation(&item.image_path), Some(5..=8)) {
                std::mem::swap(&mut w, &mut h);
            }
            item.actual_size = Some((w, h));
            if is_truncated_jpeg(&item.image_path) {
                Some(
                    Issue::new(
                        Rule::CorruptImage,
                        "JPEG is truncated: no end-of-image marker",
                    )
                    .file(item.image_display()),
                )
            } else {
                None
            }
        }
        Err(_) if is_lfs_pointer(&item.image_path) => {
            Some(Issue::new(Rule::CorruptImage, LFS_POINTER).file(item.image_display()))
        }
        // Formats imagesize does not know (e.g. PFM) are not reported.
        _ if !header_is_checkable(item) => None,
        Ok(_) => Some(
            Issue::new(Rule::CorruptImage, "image header reports a zero size")
                .file(item.image_display()),
        ),
        Err(e) => Some(
            Issue::new(Rule::CorruptImage, format!("cannot read image header: {e}"))
                .file(item.image_display()),
        ),
    }
}

/// Grows `data` to at least `needed` bytes, reading from `f`. Returns `None`
/// when the file ends first.
fn fill_to(f: &mut std::fs::File, data: &mut Vec<u8>, needed: usize) -> Option<()> {
    while data.len() < needed {
        let mut more = Vec::new();
        (&mut *f)
            .take((needed - data.len()) as u64)
            .read_to_end(&mut more)
            .ok()?;
        if more.is_empty() {
            return None;
        }
        data.extend_from_slice(&more);
    }
    Some(())
}

/// Reads the EXIF orientation tag (0x0112) from a JPEG's APP1 segment.
/// Only 4 KiB are read up front (the tag sits in IFD0, almost always within
/// the first few hundred bytes of the APP1 payload); the read is extended
/// only as far as a segment's own length says it runs. Returns `None` when
/// the file is not a JPEG, has no EXIF block, or carries no orientation tag.
fn jpeg_exif_orientation(path: &Path) -> Option<u8> {
    const CHUNK: usize = 4 * 1024;
    let mut f = std::fs::File::open(path).ok()?;
    let mut data = Vec::with_capacity(CHUNK);
    (&mut f).take(CHUNK as u64).read_to_end(&mut data).ok()?;
    if data.len() < 4 || data[..2] != [0xFF, 0xD8] {
        return None;
    }
    // Walk the marker segments looking for an APP1 "Exif" payload.
    let mut pos = 2;
    loop {
        fill_to(&mut f, &mut data, pos + 4)?;
        if data[pos] != 0xFF {
            return None;
        }
        let marker = data[pos + 1];
        let len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        if marker == 0xDA {
            return None; // start of scan: no EXIF after this
        }
        if len < 2 {
            return None;
        }
        let body_start = pos + 4;
        let body_end = pos + 2 + len;
        // The segment length tells how far the segment runs, so read exactly
        // as far as it goes instead of a fixed-size head.
        fill_to(&mut f, &mut data, body_end)?;
        if marker == 0xE1 && data[body_start..body_end].starts_with(b"Exif\0\0") {
            return tiff_orientation(&data[body_start + 6..body_end]);
        }
        pos = body_end;
    }
}

/// Reads the orientation tag (0x0112) from the first IFD of a TIFF header.
fn tiff_orientation(tiff: &[u8]) -> Option<u8> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |d: &[u8], at: usize| -> Option<u16> {
        let b = d.get(at..at + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |d: &[u8], at: usize| -> Option<u32> {
        let b = d.get(at..at + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if u16_at(tiff, 2)? != 42 {
        return None;
    }
    let ifd = u32_at(tiff, 4)? as usize;
    let count = u16_at(tiff, ifd)? as usize;
    for i in 0..count {
        let entry = ifd + 2 + i * 12;
        if u16_at(tiff, entry)? == 0x0112 && u16_at(tiff, entry + 2)? == 3 {
            // SHORT values sit in the first two bytes of the value field.
            let v = u16_at(tiff, entry + 8)?;
            return u8::try_from(v).ok().filter(|v| (1..=8).contains(v));
        }
    }
    None
}

/// Message for an image that is a Git LFS pointer file.
pub(crate) const LFS_POINTER: &str = "this is a Git LFS pointer file, not the image: run `git lfs pull` (in GitHub Actions, check out with `lfs: true`)";

/// Whether `path` is a Git LFS pointer, which stands in for the real file
/// when a checkout skips LFS.
pub(crate) fn is_lfs_pointer(path: &Path) -> bool {
    const MAGIC: &[u8] = b"version https://git-lfs.github.com/spec/";
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; MAGIC.len()];
    f.read_exact(&mut head).is_ok() && head == MAGIC
}

fn is_truncated_jpeg(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 2];
    if f.read_exact(&mut head).is_err() || head != [0xFF, 0xD8] {
        return false;
    }
    let mut tail = [0u8; 2];
    if f.seek(SeekFrom::End(-2)).is_ok() && f.read_exact(&mut tail).is_ok() && tail == [0xFF, 0xD9]
    {
        return false;
    }
    let Ok(data) = std::fs::read(path) else {
        return false;
    };
    !jpeg_has_eoi(&data)
}

/// Returns `true` if `data` (starting with SOI `FF D8`) contains a JPEG EOI
/// marker (`FF D9`) at the end of its image stream, ignoring any trailing
/// padding after EOI.
fn jpeg_has_eoi(data: &[u8]) -> bool {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return true;
    }
    if data.ends_with(&[0xFF, 0xD9]) {
        return true;
    }
    let mut i = 2;
    let mut in_scan = false;
    while i < data.len() {
        if in_scan {
            let Some(rel) = data[i..].iter().position(|&b| b == 0xFF) else {
                return false;
            };
            i += rel;
        } else if data[i] != 0xFF {
            return false;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            return false;
        }
        let marker = data[i];
        i += 1;
        if in_scan && (marker == 0x00 || (0xD0..=0xD7).contains(&marker)) {
            continue;
        }
        in_scan = false;
        match marker {
            0x00 | 0x01 | 0xD0..=0xD8 => {}
            0xD9 => return true,
            _ => {
                if i + 2 > data.len() {
                    return false;
                }
                let len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                if len < 2 || i + len > data.len() {
                    return false;
                }
                i += len;
                if marker == 0xDA {
                    in_scan = true;
                }
            }
        }
    }
    false
}

fn header_is_checkable(item: &Item) -> bool {
    item.image_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .is_some_and(|e| {
            matches!(
                e.as_str(),
                "jpg" | "jpeg" | "png" | "bmp" | "webp" | "tif" | "tiff" | "gif"
            )
        })
}

struct Ctx<'a> {
    ds: &'a Dataset,
    index: HashMap<i64, usize>,
    opts: &'a LintOptions,
}

impl Ctx<'_> {
    fn class_label(&self, id: i64) -> String {
        match self.index.get(&id) {
            Some(&i) if self.ds.classes_known => {
                format!("{id} (`{}`)", self.ds.classes[i].name)
            }
            _ => id.to_string(),
        }
    }

    fn describe_classes(&self) -> String {
        let ids: Vec<i64> = self.ds.classes.iter().map(|c| c.id).collect();
        match (ids.first(), ids.last()) {
            (Some(0), Some(&last)) if last == ids.len() as i64 - 1 => {
                format!("valid ids are 0..={last}")
            }
            (None, _) => String::from("no classes are defined"),
            _ if ids.len() <= 12 => format!(
                "valid ids are {}",
                ids.iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            _ => format!("{} classes are defined", ids.len()),
        }
    }
}

/// How an annotation is referred to in messages.
pub(crate) struct Where {
    pub(crate) file: String,
    pub(crate) line: Option<usize>,
    /// Message prefix for formats without line numbers (COCO).
    pub(crate) prefix: String,
    /// Short reference used by other messages ("line 3", "annotation 17").
    pub(crate) name: String,
}

pub(crate) fn locate(format: Format, item: &Item, ann: &Annotation) -> Where {
    let file = item.label_display();
    match format {
        Format::Coco => {
            let name = match ann.source_id {
                Some(id) => format!("annotation {id}"),
                None => String::from("annotation"),
            };
            Where {
                file,
                line: None,
                prefix: format!("{name} on `{}`: ", item.rel_name),
                name,
            }
        }
        Format::LabelStudio => {
            let name = format!("region {}", ann.source_id.unwrap_or_default());
            Where {
                file,
                line: None,
                prefix: format!(
                    "task {}, {name} on `{}`: ",
                    item.source_id.as_deref().unwrap_or("?"),
                    item.rel_name
                ),
                name,
            }
        }
        Format::Yolo
        | Format::Masks
        | Format::Voc
        | Format::Cvat
        | Format::ImageFolder
        | Format::Csv
        | Format::CsvBoxes
        | Format::LabelMe
        | Format::Mot => Where {
            file,
            line: ann.line,
            prefix: String::new(),
            name: match ann.line {
                Some(l) => format!("line {l}"),
                None => String::from("another box"),
            },
        },
    }
}

/// The four corners of an oriented box, scaled to pixels when the image size
/// is known.
fn corners(ann: &Annotation, size: Option<(u32, u32)>) -> Option<Vec<obb::Point>> {
    if ann.shape != Shape::OrientedBox {
        return None;
    }
    let ring = ann.geometry.as_ref()?.polygons.first()?;
    let (sx, sy) = scale(ann, size);
    (ring.len() == 8).then(|| obb::points(ring, sx, sy))
}

/// What turns the coordinates of `ann` into pixels.
fn scale(ann: &Annotation, size: Option<(u32, u32)>) -> (f64, f64) {
    match (ann.space, size) {
        (Space::Normalized, Some((w, h))) => (f64::from(w), f64::from(h)),
        _ => (1.0, 1.0),
    }
}

/// An annotation that can be compared with the others of its image.
struct Valid<'a> {
    index: usize,
    ann: &'a Annotation,
    at: Where,
    /// The corners and area, when the image has oriented boxes.
    hull: Option<(Vec<obb::Point>, f64)>,
}

impl Valid<'_> {
    /// Intersection over union with another annotation, at least when it
    /// reaches `min`: below that, the result can be 0.
    fn iou(&self, other: &Valid<'_>, min: f64) -> f64 {
        let (Some((a, area_a)), Some((b, area_b))) = (&self.hull, &other.hull) else {
            return self.ann.bbox.iou(&other.ann.bbox);
        };
        // Two boxes of very different size cannot reach `min`.
        if area_a.min(*area_b) < min * area_a.max(*area_b)
            || self.ann.bbox.iou(&other.ann.bbox) <= 0.0
        {
            return 0.0;
        }
        let shared = obb::intersection(a, b);
        shared / (area_a + area_b - shared)
    }
}

fn check_item(ctx: &Ctx<'_>, item: &Item) -> Vec<Issue> {
    let mut out = Vec::new();
    let opts = ctx.opts;

    if !item.image_exists && !item.image_unresolved {
        out.push(
            Issue::new(
                Rule::MissingImage,
                format!("image `{}` does not exist", item.image_display()),
            )
            .file(item.label_display()),
        );
    }
    if let Some((w, h)) = item.actual_size
        && (w < 10 || h < 10)
    {
        out.push(
            Issue::new(
                Rule::ImageTooSmall,
                format!("image is {w}x{h} px; Ultralytics skips images under 10 px"),
            )
            .file(item.image_display()),
        );
    }
    if let (Some(d), Some(a)) = (item.declared_size, item.actual_size)
        && d != a
    {
        let hint = if (d.1, d.0) == a {
            " (width and height swapped: EXIF rotation?)"
        } else {
            ""
        };
        let says = if ctx.ds.format == Format::Masks {
            "mask is"
        } else {
            "annotation says"
        };
        let skipped = if ctx.ds.mask_values.ultralytics {
            "; Ultralytics skips the image"
        } else {
            ""
        };
        out.push(
            Issue::new(
                Rule::SizeMismatch,
                format!(
                    "{says} {}x{} but image `{}` is {}x{}{hint}{skipped}",
                    d.0, d.1, item.rel_name, a.0, a.1
                ),
            )
            .file(item.label_display()),
        );
    }
    if item.label_missing {
        let msg = match ctx.ds.format {
            // Tiny ImageNet has the classes of `val/` in a file.
            Format::ImageFolder if item.label_path.is_some() => {
                "image is not listed in val_annotations.txt, so it has no class"
            }
            Format::ImageFolder => "image is not in a class folder, so it has no class",
            Format::Csv if item.label_path.is_none() => {
                "split folder has no CSV file with classes, so this image has no class"
            }
            Format::Csv => "image is not listed in the CSV file, so it has no class",
            Format::Masks if ctx.ds.mask_values.ultralytics => {
                "image has no mask, so Ultralytics skips it"
            }
            Format::Masks => "image has no mask",
            Format::LabelStudio => {
                "task has no annotation; a YOLO export writes an empty label file for it, so it trains as an image without objects"
            }
            _ => "image has no label file",
        };
        out.push(Issue::new(Rule::MissingLabel, msg).file(item.image_display()));
    } else if item.label_empty {
        out.push(
            Issue::new(Rule::EmptyLabel, "label file has no objects").file(item.label_display()),
        );
    }

    let size = item.size();
    let mut valid = Vec::with_capacity(item.annotations.len());
    for (k, ann) in item.annotations.iter().enumerate() {
        let at = locate(ctx.ds.format, item, ann);
        let issue = |rule: Rule, msg: String| {
            Issue::new(rule, format!("{}{msg}", at.prefix))
                .at(at.file.clone(), at.line)
                .annotation(k)
        };

        let undefined = ctx.ds.classes_known && !ctx.index.contains_key(&ann.class_id);
        if ann.class_id < 0 || undefined {
            let msg = if ctx.ds.classes_known {
                format!(
                    "class id {} is not defined; {}",
                    ann.class_id,
                    ctx.describe_classes()
                )
            } else {
                format!("class id {} is negative", ann.class_id)
            };
            out.push(issue(Rule::ClassOutOfRange, msg));
        }
        if let Some(msg) = keypoints_at_origin(ctx.ds, ann) {
            out.push(issue(Rule::KeypointAtOrigin, msg));
        }

        let b = ann.bbox;
        if !(b.width() > 0.0 && b.height() > 0.0) {
            // A CVAT skeleton has no box: it gets the one around its points.
            let msg = if ctx.ds.format == Format::Cvat && ann.shape == Shape::Keypoints {
                format!(
                    "the labelled points of this skeleton span no area ({} x {}), so the box around them, which YOLO and COCO need, is empty",
                    fmt_num(b.width()),
                    fmt_num(b.height())
                )
            } else {
                format!(
                    "box has zero or negative size ({} x {})",
                    fmt_num(b.width()),
                    fmt_num(b.height())
                )
            };
            out.push(issue(Rule::DegenerateBox, msg));
            continue;
        }
        if ann.shape == Shape::Polygon && ann.degenerate_polygon {
            out.push(issue(
                Rule::DegeneratePolygon,
                String::from(
                    "polygon has no area: the object is trained with a box and an empty mask",
                ),
            ));
        }

        let turned = corners(ann, size).map(obb::hull);
        if let Some(hull) = &turned {
            // Corners written with six decimals are a little off the line.
            let (long, short) = obb::sides(hull);
            if short < long * 1e-4 {
                out.push(issue(
                    Rule::DegenerateBox,
                    String::from(
                        "oriented box has no area: its corners are on one line, and Ultralytics trains on a box of size 0",
                    ),
                ));
                continue;
            }
        } else if let Some(msg) = out_of_bounds(ctx.ds.format, ann, size, opts.bounds_tolerance_px)
        {
            // An oriented box at the border keeps its corners outside the
            // image: clipped, it would not be a rectangle anymore. MOT17 draws
            // the whole of a person who is partly out of the picture, so in
            // MOT only a box that misses the picture altogether is wrong.
            if ctx.ds.format != Format::Mot || wholly_outside(ann, size) {
                out.push(issue(Rule::BoxOutOfBounds, msg));
            }
        }

        let pixels = match &turned {
            Some(hull) => (size.is_some() || ann.space == Space::Pixel).then(|| obb::sides(hull)),
            None => ann.pixel_bbox(size).map(|b| (b.width(), b.height())),
        };
        // Trainers and evaluation leave out crowd regions (COCO `iscrowd`, the
        // MOT boxes that evaluation ignores, such as poles), so their shape
        // does not matter. A video follows an object until it has left the
        // picture, so in MOT a sliver at the border is someone walking out.
        let sliver = ctx.ds.format == Format::Mot && at_border(ann, size);
        if let Some((w, h)) = pixels.filter(|_| !ann.crowd && !sliver) {
            if w < opts.min_box_px || h < opts.min_box_px {
                out.push(issue(
                    Rule::TinyBox,
                    format!("box is only {} x {} px", fmt_num(w), fmt_num(h)),
                ));
            } else if let (Format::Yolo, Some(imgsz), Some(size), Some(b)) =
                (ctx.ds.format, opts.imgsz, size, ann.pixel_bbox(size))
                && let Some(msg) = vanishing(b, size, imgsz)
            {
                out.push(issue(Rule::VanishingBox, msg));
            }
            let ratio = (w / h).max(h / w);
            if ratio > opts.max_aspect {
                out.push(issue(
                    Rule::ExtremeAspectRatio,
                    format!(
                        "box is {} x {} px (aspect ratio {ratio:.0}:1)",
                        fmt_num(w),
                        fmt_num(h)
                    ),
                ));
            }
        }
        if !ann.crowd {
            valid.push(Valid {
                index: k,
                ann,
                at,
                hull: turned.map(|hull| {
                    let area = obb::area(&hull);
                    (hull, area)
                }),
            });
        }
    }
    // An upright box next to oriented ones is compared as one of them.
    if valid.iter().any(|v| v.hull.is_some()) {
        for v in valid.iter_mut().filter(|v| v.hull.is_none()) {
            let (sx, sy) = scale(v.ann, size);
            let b = v.ann.bbox.scale(sx, sy);
            let ring = [b.x0, b.y0, b.x1, b.y0, b.x1, b.y1, b.x0, b.y1];
            v.hull = Some((obb::hull(obb::points(&ring, 1.0, 1.0)), b.area()));
        }
    }

    // Each box is reported once per rule, against the first earlier box it
    // matches: ten copies of one box are nine issues, not 45 pairs.
    for j in 1..valid.len() {
        let b = &valid[j];
        let mut duplicate = None;
        let mut conflict = None;
        for a in &valid[..j] {
            if duplicate.is_some() && conflict.is_some() {
                break;
            }
            let iou = a.iou(b, opts.iou_threshold);
            if iou < opts.iou_threshold {
                continue;
            }
            if a.ann.class_id == b.ann.class_id {
                duplicate.get_or_insert((a, iou));
            } else {
                conflict.get_or_insert((a, iou));
            }
        }
        let mut report = |rule, msg: String| {
            out.push(
                Issue::new(rule, format!("{}{msg}", b.at.prefix))
                    .at(b.at.file.clone(), b.at.line)
                    .annotation(b.index),
            );
        };
        if let Some((a, iou)) = duplicate {
            report(
                Rule::DuplicateBox,
                format!("box duplicates {} (same class, IoU {iou:.2})", a.at.name),
            );
        }
        if let Some((a, iou)) = conflict {
            report(
                Rule::ConflictingLabels,
                format!(
                    "box of class {} overlaps {} of class {} (IoU {iou:.2})",
                    ctx.class_label(b.ann.class_id),
                    a.at.name,
                    ctx.class_label(a.ann.class_id)
                ),
            );
        }
    }
    out
}

/// Keypoints of `ann` at (0, 0) that count as labelled. With two values per
/// keypoint (`kpt_shape: [k, 2]`), Ultralytics takes every point for a
/// labelled one, so `0 0`, where exporters leave a missing point, becomes a
/// point in the top-left corner; labelint reads it as missing. Otherwise a
/// point is labelled when its visibility is above 0.
fn keypoints_at_origin(ds: &Dataset, ann: &Annotation) -> Option<String> {
    let points = &ann.geometry.as_ref()?.keypoints;
    let two = ds.format == Format::Yolo && ds.kpt_shape.is_some_and(|(_, d)| d == 2);
    let at: Vec<usize> = points
        .iter()
        .enumerate()
        .filter(|(_, p)| p[0] == 0.0 && p[1] == 0.0 && (two || p[2] > 0.0))
        .map(|(i, _)| i)
        .collect();
    let (first, rest) = at.split_first()?;
    let named = ds.kpt_names.len() == points.len();
    let name = |i: usize| match named {
        true => format!("`{}`", ds.kpt_names[i]),
        false => i.to_string(),
    };
    let list = match rest.split_last() {
        None => name(*first),
        Some((last, middle)) => {
            let mut s = name(*first);
            for &i in middle {
                s.push_str(", ");
                s.push_str(&name(i));
            }
            format!("{s} and {}", name(*last))
        }
    };
    let one = rest.is_empty();
    let what = match (one, named) {
        (true, true) => format!("keypoint {list} is"),
        (true, false) => format!("keypoint {list} (counting from 0) is"),
        (false, true) => format!("keypoints {list} are"),
        (false, false) => format!("keypoints {list} (counting from 0) are"),
    };
    Some(if two {
        let k = points.len();
        let (it, points) = if one {
            ("it", "a point")
        } else {
            ("them", "points")
        };
        format!(
            "{what} `0 0`; with 2 values per keypoint (`kpt_shape: [{k}, 2]`) Ultralytics cannot tell a missing point, so it trains {it} as {points} in the top-left corner"
        )
    } else {
        let v = points[*first][2];
        format!(
            "{what} at (0, 0) with visibility {}, so trainers and evaluation take {} for labelled; a missing point has visibility 0",
            fmt_num(v),
            if one { "it" } else { "them" }
        )
    })
}

/// Whether the box reaches the border of the image.
fn at_border(ann: &Annotation, size: Option<(u32, u32)>) -> bool {
    match (ann.pixel_bbox(size), size) {
        (Some(b), Some((w, h))) => {
            b.x0 <= 1.0 || b.y0 <= 1.0 || b.x1 >= f64::from(w) - 1.0 || b.y1 >= f64::from(h) - 1.0
        }
        _ => false,
    }
}

/// Whether the box has no part inside the image.
fn wholly_outside(ann: &Annotation, size: Option<(u32, u32)>) -> bool {
    match (ann.pixel_bbox(size), size) {
        (Some(b), Some((w, h))) => {
            b.x1 <= 0.0 || b.y1 <= 0.0 || b.x0 >= f64::from(w) || b.y0 >= f64::from(h)
        }
        _ => false,
    }
}

fn out_of_bounds(
    format: Format,
    ann: &Annotation,
    size: Option<(u32, u32)>,
    tol_px: f64,
) -> Option<String> {
    let b = ann.bbox;
    if format == Format::Yolo {
        // Boxes Ultralytics rejects (pixel coordinates, for example) are
        // already reported as `not-normalized`. The ones it accepts, a little
        // past the border, are reported here.
        let (cx, cy) = ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
        if crate::io::box_out_of_range(cx, cy, b.width(), b.height()).is_some() {
            return None;
        }
    }
    match (ann.pixel_bbox(size), size) {
        (Some(p), Some((w, h))) => {
            let (w, h) = (f64::from(w), f64::from(h));
            let over = (-p.x0).max(-p.y0).max(p.x1 - w).max(p.y1 - h);
            (over > tol_px).then(|| {
                format!(
                    "box [{}, {}, {}, {}] extends {} px beyond the {}x{} image",
                    fmt_num(p.x0),
                    fmt_num(p.y0),
                    fmt_num(p.x1),
                    fmt_num(p.y1),
                    fmt_num(over),
                    w,
                    h
                )
            })
        }
        (Some(p), None) => {
            let over = (-p.x0).max(-p.y0);
            (over > tol_px).then(|| format!("box starts {} px outside the image", fmt_num(over)))
        }
        (None, _) => {
            let over = (-b.x0).max(-b.y0).max(b.x1 - 1.0).max(b.y1 - 1.0);
            (over > 1e-3).then(|| {
                format!(
                    "box extends {:.1}% of the image size beyond the border",
                    over * 100.0
                )
            })
        }
    }
}

/// Label files with only boxes in a split whose other files have polygons, and
/// the other way round. Ultralytics adds up the rows of a split: when they are
/// not all polygons, it refuses to train a segment or OBB model and says only
/// how many there are. A detection model uses the boxes and ignores the
/// polygons, so polygons among boxes are less serious.
fn check_mixed_label_files(ds: &Dataset) -> Vec<Issue> {
    if ds.format != Format::Yolo {
        return Vec::new();
    }
    // Per split, the items with only boxes and the items with only polygons.
    // A file with both is skipped by Ultralytics and is `mixed-label-rows`.
    let mut splits: BTreeMap<&str, [Vec<usize>; 2]> = BTreeMap::new();
    for (i, item) in ds.items.iter().enumerate() {
        let corners = |a: &Annotation| matches!(a.shape, Shape::Polygon | Shape::OrientedBox);
        let anns = &item.annotations;
        let kind = if anns.is_empty() {
            continue;
        } else if anns.iter().all(|a| a.shape == Shape::Box) {
            0
        } else if anns.iter().all(corners) {
            1
        } else {
            continue;
        };
        splits.entry(&item.split).or_default()[kind].push(i);
    }
    let oriented = ds
        .items
        .iter()
        .flat_map(|i| &i.annotations)
        .any(|a| a.shape == Shape::OrientedBox);
    let (what, model) = if oriented {
        ("oriented boxes", "an OBB")
    } else {
        ("polygons", "a segment")
    };
    let mut out = Vec::new();
    for (split, [boxes, polygons]) in splits {
        if boxes.is_empty() || polygons.is_empty() {
            continue;
        }
        let total = boxes.len() + polygons.len();
        let place = if split.is_empty() {
            String::from("the dataset")
        } else {
            format!("split `{split}`")
        };
        let polygons_are_rare = polygons.len() < boxes.len();
        let others = boxes.len().max(polygons.len());
        let (rare, message) = if polygons_are_rare {
            (
                polygons,
                format!(
                    "label file has {what}, but {others} of the {total} labelled images in {place} have boxes; Ultralytics uses only the boxes to train a detection model, and refuses to train a segment or OBB model"
                ),
            )
        } else {
            (
                boxes,
                format!(
                    "label file has boxes, but {others} of the {total} labelled images in {place} have {what}; Ultralytics refuses to train {model} model on a split that has both"
                ),
            )
        };
        for i in rare {
            let item = &ds.items[i];
            let mut issue = Issue::new(Rule::MixedLabelFiles, message.clone())
                .at(item.label_display(), item.annotations[0].line)
                .on(i)
                .annotation(0);
            if polygons_are_rare {
                issue.severity = crate::rules::Severity::Warning;
            }
            out.push(issue);
        }
    }
    out
}

/// A keypoint that no object labels in any split: the model never learns it,
/// and Ultralytics trains its visibility towards 0. One issue per dataset, as
/// for `unused-class`. A keypoint labelled in some split only is not reported.
/// With `kpt_shape: [k, 2]` there is no visibility and Ultralytics counts `0 0`
/// as labelled, so the only candidates are `0 0` points, which
/// `keypoint-at-origin` reports; this check then stays silent.
fn check_keypoints_never_labelled(ds: &Dataset) -> Vec<Issue> {
    if ds.format == Format::Yolo && ds.kpt_shape.is_some_and(|(_, d)| d == 2) {
        return Vec::new();
    }
    let Some(splits) = crate::stats::compute_keypoints(ds, &ds.splits()) else {
        return Vec::new();
    };
    let objects: usize = splits.iter().map(|s| s.objects).sum();
    let Some(first) = splits.first() else {
        return Vec::new();
    };
    let never: Vec<usize> = (0..first.points.len())
        .filter(|&i| splits.iter().all(|s| s.points[i].labelled == 0))
        .collect();
    if never.is_empty() {
        return Vec::new();
    }
    let named = ds.kpt_names.len() == first.points.len();
    let name = |i: usize| match named {
        true => format!("`{}`", ds.kpt_names[i]),
        false => i.to_string(),
    };
    // A run of consecutive numbers reads as `20 to 23`; anything else as a list.
    let contiguous = never.len() > 1 && never.windows(2).all(|w| w[1] == w[0] + 1);
    let numbers = match (contiguous, never.as_slice()) {
        (true, [first, .., last]) => format!("{first} to {last}"),
        _ => never
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", "),
    };
    let list = match never.split_last() {
        Some((last, middle)) if !middle.is_empty() => {
            let head: Vec<String> = middle.iter().map(|&i| name(i)).collect();
            format!("{} and {}", head.join(", "), name(*last))
        }
        _ => name(never[0]),
    };
    let message = match (never.len(), named) {
        (1, true) => format!(
            "keypoint {list} ({numbers}) is labelled in none of the {} objects, so a model never learns it",
            crate::report::group_digits(objects)
        ),
        (1, false) => format!(
            "keypoint {numbers} (counting from 0) is labelled in none of the {} objects, so a model never learns it",
            crate::report::group_digits(objects)
        ),
        (_, true) => format!(
            "keypoints {list} ({numbers}) are labelled in none of the {} objects, so a model never learns them",
            crate::report::group_digits(objects)
        ),
        (_, false) => format!(
            "keypoints {numbers} (counting from 0) are labelled in none of the {} objects, so a model never learns them",
            crate::report::group_digits(objects)
        ),
    };
    vec![Issue::new(Rule::KeypointNeverLabelled, message)]
}

fn check_classes(ds: &Dataset) -> Vec<Issue> {
    if !ds.classes_known || !crate::masks::classes_are_clear(ds) {
        return Vec::new();
    }
    let used: BTreeSet<i64> = ds
        .items
        .iter()
        .flat_map(|i| {
            i.annotations
                .iter()
                .map(|a| a.class_id)
                .chain(i.labels.iter().copied())
        })
        .collect();
    let what = match ds.format {
        Format::Masks => "no pixels",
        f if f.is_classification() => "no images",
        _ => "no annotations",
    };
    let unused: Vec<&Class> = ds
        .classes
        .iter()
        .filter(|c| !used.contains(&c.id))
        .collect();
    if unused.is_empty() {
        return Vec::new();
    }
    // One issue per dataset: one line per class floods the report on small
    // samples and partial exports and buries everything else (#19).
    let list: Vec<String> = unused
        .iter()
        .map(|c| format!("{} ({})", c.name, c.id))
        .collect();
    vec![Issue::new(
        Rule::UnusedClass,
        format!(
            "{} of {} classes have {what}: {}",
            unused.len(),
            ds.classes.len(),
            list.join(", ")
        ),
    )]
}

fn check_duplicate_class_names(ds: &Dataset) -> Vec<Issue> {
    if !ds.classes_known {
        return Vec::new();
    }
    let mut by_name: BTreeMap<String, Vec<&Class>> = BTreeMap::new();
    for c in &ds.classes {
        by_name
            .entry(c.name.trim().to_lowercase())
            .or_default()
            .push(c);
    }
    let mut groups: Vec<Vec<&Class>> = by_name.into_values().filter(|g| g.len() >= 2).collect();
    groups.sort_by_key(|g| g[0].id);
    groups
        .into_iter()
        .map(|group| {
            let parts: Vec<String> = group
                .iter()
                .map(|c| format!("{} `{}`", c.id, c.name))
                .collect();
            let listed = match parts.as_slice() {
                [first @ .., last] => format!("{} and {last}", first.join(", ")),
                [] => unreachable!(),
            };
            Issue::new(
                Rule::DuplicateClassName,
                format!("classes {listed} have the same name; merge them or rename one"),
            )
        })
        .collect()
}

/// Classes with boxes in some split but none in an evaluation split (any
/// split whose name does not contain `train`, in any case). Masks and the
/// images of a CSV file are checked in the same way; the splits of class
/// folders have a check of their own (`class-folders-differ`). A class with no
/// boxes at all is `unused-class`, not this. A split where no image has a
/// label file is unlabelled (a test split shipped as images only, already
/// reported as `missing-label`) and is skipped; a split whose label files are
/// all empty is labelled and checked.
fn check_classes_in_splits(ds: &Dataset) -> Vec<Issue> {
    let splits = ds.splits();
    if splits.len() < 2 || !crate::masks::classes_are_clear(ds) {
        return Vec::new();
    }
    let (what, by_image) = match ds.format {
        Format::Masks => ("pixels", true),
        Format::Csv => ("images", true),
        _ => ("boxes", false),
    };
    let mut per_split: BTreeMap<&str, BTreeSet<i64>> = BTreeMap::new();
    let mut labelled: BTreeSet<&str> = BTreeSet::new();
    for item in &ds.items {
        let classes = per_split.entry(&item.split).or_default();
        classes.extend(item.annotations.iter().map(|a| a.class_id));
        if by_image {
            classes.extend(item.labels.iter().copied());
        }
        // The masks of a test split can be all 255, and its rows in a CSV file
        // without a class, to keep the labels secret.
        let is_labelled = match ds.format {
            Format::Masks => crate::masks::is_labelled(ds, item),
            Format::Csv => !item.labels.is_empty(),
            _ => item.label_path.is_some(),
        };
        if is_labelled {
            labelled.insert(&item.split);
        }
    }
    let known: BTreeSet<i64> = ds.classes.iter().map(|c| c.id).collect();
    let used: BTreeSet<i64> = per_split
        .values()
        .flatten()
        .copied()
        // Ids outside the class list are already `class-out-of-range`.
        .filter(|id| !ds.classes_known || known.contains(id))
        .collect();
    let label = |id: i64| match ds.classes.iter().find(|c| c.id == id) {
        Some(c) => format!("{} (`{}`)", c.id, c.name),
        None => id.to_string(),
    };
    splits
        .iter()
        .filter(|s| !s.to_ascii_lowercase().contains("train"))
        .filter(|s| labelled.contains(s.as_str()))
        .filter_map(|split| {
            let present = &per_split[split.as_str()];
            let missing: Vec<String> = used
                .iter()
                .filter(|id| !present.contains(id))
                .map(|&id| label(id))
                .collect();
            if missing.is_empty() {
                return None;
            }
            let noun = if missing.len() == 1 {
                "class"
            } else {
                "classes"
            };
            Some(Issue::new(
                Rule::ClassMissingInSplit,
                format!(
                    "split `{split}` has no {what} of {noun} {}",
                    missing.join(", ")
                ),
            ))
        })
        .collect()
}

/// The same image file listed in more than one split.
fn check_repeated_images(ds: &Dataset) -> Vec<Issue> {
    // For each file: its splits, each with the first item that lists it.
    let mut splits: HashMap<&PathBuf, Vec<(&str, usize)>> = HashMap::new();
    for (i, item) in ds.items.iter().enumerate().filter(|(_, i)| i.image_exists) {
        let list = splits.entry(&item.image_path).or_default();
        if !list.iter().any(|(s, _)| *s == item.split) {
            list.push((&item.split, i));
        }
    }
    let mut out: Vec<Issue> = splits
        .into_iter()
        .filter(|(_, s)| s.len() > 1)
        .map(|(path, s)| {
            let names: Vec<&str> = s.iter().map(|(name, _)| *name).collect();
            Issue::new(
                Rule::SplitLeakage,
                format!("image is listed in splits `{}`", names.join("`, `")),
            )
            .file(crate::model::display_path(path))
            .on(s[1].1)
            .other(s[0].1)
        })
        .collect();
    out.sort_by(|a, b| a.file.cmp(&b.file));
    out
}

/// Sorts most severe first, then by rule, rank (highest first), file and line.
pub fn sort_issues(issues: &mut [Issue]) {
    issues.sort_by(|a, b| {
        (
            Reverse(a.severity),
            a.rule,
            Reverse(a.rank),
            &a.file,
            a.line,
            &a.message,
        )
            .cmp(&(
                Reverse(b.severity),
                b.rule,
                Reverse(b.rank),
                &b.file,
                b.line,
                &b.message,
            ))
    });
}

/// Whether box `b` of an image of `size` shrinks to 2 px or less on its
/// shorter side when Ultralytics resizes the long side to `imgsz`.
pub(crate) fn vanishes_at_imgsz(b: BBox, size: (u32, u32), imgsz: u32) -> bool {
    scaled_at_imgsz(b, size, imgsz).is_some_and(|(w, h)| w.min(h) <= 2.0)
}

/// The size of box `b` once Ultralytics resizes the long side of its image
/// (`size`) to `imgsz`, or `None` when either is 0.
fn scaled_at_imgsz(b: BBox, size: (u32, u32), imgsz: u32) -> Option<(f64, f64)> {
    let long = size.0.max(size.1);
    if long == 0 || imgsz == 0 {
        return None;
    }
    let r = f64::from(imgsz) / f64::from(long);
    Some((b.width() * r, b.height() * r))
}

/// Why Ultralytics' augmentation drops box `b` of an image of `size` when it
/// trains at `imgsz`, or `None` if it keeps it.
///
/// Ultralytics resizes a training image so that its long side is `imgsz`
/// (`BaseDataset.load_image`), then scales it at random by 0.5 to 1.5 (the
/// default `scale=0.5`) and keeps only the boxes that end up more than 2 px
/// wide and tall (`RandomPerspective.box_candidates`). The axis-aligned box
/// is the one measured, for polygons and oriented boxes too.
fn vanishing(b: BBox, size: (u32, u32), imgsz: u32) -> Option<String> {
    let (w, h) = scaled_at_imgsz(b, size, imgsz)?;
    let short = w.min(h);
    if short > 2.0 {
        return None;
    }
    let how_often = if short * 1.5 <= 2.0 {
        "never trains on it"
    } else {
        "trains on it at most half of the time"
    };
    Some(format!(
        "box is {} x {} px, which is {} x {} px at imgsz {imgsz}; Ultralytics drops boxes that end up 2 px or less after scaling the image by 0.5 to 1.5, so it {how_often}",
        fmt_num(b.width()),
        fmt_num(b.height()),
        fmt_num(w),
        fmt_num(h),
    ))
}

/// Formats a number with at most two decimals, without trailing zeros.
pub(crate) fn fmt_num(v: f64) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        String::from("0")
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BBox, Class};

    fn dataset(format: Format, items: Vec<Item>) -> Dataset {
        let mut ds = Dataset::new(format, ".");
        ds.classes = vec![
            Class {
                id: 0,
                name: "cat".into(),
            },
            Class {
                id: 1,
                name: "dog".into(),
            },
        ];
        ds.classes_known = true;
        ds.items = items;
        ds
    }

    fn ann(class_id: i64, bbox: BBox, space: Space, line: usize) -> Annotation {
        Annotation {
            class_id,
            bbox,
            space,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: Some(line),
            source_id: None,
            track: None,
        }
    }

    fn rules(issues: &[Issue]) -> Vec<Rule> {
        issues.iter().map(|i| i.rule).collect()
    }

    fn opts() -> LintOptions {
        LintOptions {
            probe_images: false,
            ..LintOptions::default()
        }
    }

    #[test]
    fn copies_of_a_box_are_reported_once_each() {
        let b = BBox::from_cxcywh(0.5, 0.5, 0.2, 0.2);
        let mut annotations: Vec<Annotation> = (1..=10)
            .map(|line| ann(0, b, Space::Normalized, line))
            .collect();
        annotations.push(ann(1, b, Space::Normalized, 11));
        let item = Item {
            image_exists: true,
            annotations,
            ..Item::default()
        };
        let mut ds = dataset(Format::Yolo, vec![item]);
        let issues = lint(&mut ds, &opts());
        let count = |rule| issues.iter().filter(|i| i.rule == rule).count();
        // Lines 2-10 each duplicate line 1; line 11 conflicts with line 1.
        assert_eq!(count(Rule::DuplicateBox), 9);
        assert_eq!(count(Rule::ConflictingLabels), 1);
        assert!(
            issues
                .iter()
                .filter(|i| i.rule == Rule::DuplicateBox)
                .all(|i| i.message.contains("duplicates line 1"))
        );
    }

    #[test]
    fn finds_box_problems() {
        let item = Item {
            image_exists: true,
            actual_size: Some((100, 100)),
            label_path: Some("l.txt".into()),
            annotations: vec![
                ann(
                    0,
                    BBox::from_cxcywh(0.5, 0.5, 0.2, 0.2),
                    Space::Normalized,
                    1,
                ),
                ann(
                    0,
                    BBox::from_cxcywh(0.5, 0.5, 0.2, 0.2),
                    Space::Normalized,
                    2,
                ),
                ann(
                    1,
                    BBox::from_cxcywh(0.5, 0.5, 0.2, 0.2),
                    Space::Normalized,
                    3,
                ),
                ann(
                    7,
                    BBox::from_cxcywh(0.3, 0.3, 0.1, 0.1),
                    Space::Normalized,
                    4,
                ),
                ann(
                    0,
                    BBox::from_cxcywh(0.5, 0.5, 0.0, 0.1),
                    Space::Normalized,
                    5,
                ),
                ann(
                    0,
                    BBox::from_cxcywh(0.05, 0.5, 0.2, 0.2),
                    Space::Normalized,
                    6,
                ),
                ann(
                    0,
                    BBox::from_cxcywh(0.5, 0.5, 0.01, 0.9),
                    Space::Normalized,
                    7,
                ),
            ],
            ..Item::default()
        };
        let mut ds = dataset(Format::Yolo, vec![item]);
        let issues = lint(&mut ds, &opts());
        let found = rules(&issues);
        assert!(found.contains(&Rule::DuplicateBox));
        assert!(found.contains(&Rule::ConflictingLabels));
        assert!(found.contains(&Rule::ClassOutOfRange));
        assert!(found.contains(&Rule::DegenerateBox));
        assert!(found.contains(&Rule::BoxOutOfBounds));
        assert!(found.contains(&Rule::TinyBox));
        assert!(found.contains(&Rule::ExtremeAspectRatio));
        let dup = issues
            .iter()
            .find(|i| i.rule == Rule::DuplicateBox)
            .unwrap();
        assert_eq!(dup.line, Some(2));
        assert!(dup.message.contains("line 1"));
    }

    #[test]
    fn clean_item_has_no_issues() {
        let item = Item {
            image_exists: true,
            actual_size: Some((640, 480)),
            label_path: Some("l.txt".into()),
            annotations: vec![
                ann(
                    0,
                    BBox::from_cxcywh(0.3, 0.3, 0.2, 0.2),
                    Space::Normalized,
                    1,
                ),
                ann(
                    1,
                    BBox::from_cxcywh(0.7, 0.7, 0.2, 0.2),
                    Space::Normalized,
                    2,
                ),
            ],
            ..Item::default()
        };
        let mut ds = dataset(Format::Yolo, vec![item]);
        assert!(lint(&mut ds, &opts()).is_empty());
    }

    #[test]
    fn coco_messages_name_the_annotation() {
        let mut a = ann(0, BBox::from_xywh(-20.0, 10.0, 30.0, 30.0), Space::Pixel, 0);
        a.line = None;
        a.source_id = Some(42);
        let b = ann(1, BBox::from_xywh(50.0, 50.0, 10.0, 10.0), Space::Pixel, 0);
        let item = Item {
            rel_name: "img.jpg".into(),
            image_exists: true,
            declared_size: Some((100, 80)),
            actual_size: Some((100, 100)),
            label_path: Some("ann.json".into()),
            annotations: vec![a, b],
            ..Item::default()
        };
        let mut ds = dataset(Format::Coco, vec![item]);
        let issues = lint(&mut ds, &opts());
        let oob = issues
            .iter()
            .find(|i| i.rule == Rule::BoxOutOfBounds)
            .unwrap();
        assert!(oob.message.starts_with("annotation 42 on `img.jpg`: "));
        assert!(rules(&issues).contains(&Rule::SizeMismatch));
    }

    #[test]
    fn unused_classes_and_repeated_images() {
        let item = |split: &str| Item {
            split: split.into(),
            image_path: "same.jpg".into(),
            image_exists: true,
            actual_size: Some((10, 10)),
            label_path: Some("l.txt".into()),
            annotations: vec![ann(
                0,
                BBox::from_cxcywh(0.5, 0.5, 0.5, 0.5),
                Space::Normalized,
                1,
            )],
            ..Item::default()
        };
        let mut ds = dataset(Format::Yolo, vec![item("train"), item("val")]);
        let found = rules(&lint(&mut ds, &opts()));
        assert!(found.contains(&Rule::UnusedClass));
        assert!(found.contains(&Rule::SplitLeakage));
    }

    #[test]
    fn class_missing_in_an_evaluation_split() {
        let item = |split: &str, name: &str, classes: &[i64]| Item {
            split: split.into(),
            image_path: name.into(),
            image_exists: true,
            label_path: Some("l.txt".into()),
            annotations: classes
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    ann(
                        c,
                        BBox::from_cxcywh(0.2 + 0.3 * i as f64, 0.5, 0.2, 0.2),
                        Space::Normalized,
                        i + 1,
                    )
                })
                .collect(),
            ..Item::default()
        };
        let missing = |ds: &mut Dataset| -> Vec<String> {
            lint(ds, &opts())
                .into_iter()
                .filter(|i| i.rule == Rule::ClassMissingInSplit)
                .map(|i| i.message)
                .collect()
        };

        // `dog` is in train but not in val; test has both.
        let mut ds = dataset(
            Format::Yolo,
            vec![
                item("train", "a.jpg", &[0, 1]),
                item("val", "b.jpg", &[0]),
                item("test", "c.jpg", &[0, 1]),
            ],
        );
        assert_eq!(
            missing(&mut ds),
            ["split `val` has no boxes of class 1 (`dog`)"]
        );

        // Every class in every split: nothing to report.
        let mut ds = dataset(
            Format::Yolo,
            vec![
                item("train", "a.jpg", &[0, 1]),
                item("val", "b.jpg", &[1, 0]),
            ],
        );
        assert!(missing(&mut ds).is_empty());

        // A train split is never an evaluation split, and a class with no
        // boxes anywhere is `unused-class` only.
        let mut ds = dataset(
            Format::Yolo,
            vec![item("train", "a.jpg", &[0]), item("val", "b.jpg", &[0])],
        );
        let issues = lint(&mut ds, &opts());
        assert!(rules(&issues).contains(&Rule::UnusedClass));
        assert!(!rules(&issues).contains(&Rule::ClassMissingInSplit));

        // One split: nothing to compare with.
        let mut ds = dataset(Format::Yolo, vec![item("", "a.jpg", &[0])]);
        assert!(missing(&mut ds).is_empty());

        // A val split of background images (label files, all empty) is
        // labelled, so every class that has boxes is missing from it.
        let background = |name: &str| Item {
            label_empty: true,
            ..item("val", name, &[])
        };
        let mut ds = dataset(
            Format::Yolo,
            vec![
                item("train", "a.jpg", &[0, 1]),
                background("b.jpg"),
                background("c.jpg"),
            ],
        );
        assert_eq!(
            missing(&mut ds),
            ["split `val` has no boxes of classes 0 (`cat`), 1 (`dog`)"]
        );

        // A test split with no label files at all is unlabelled: each image
        // is already `missing-label`, so the split is not reported.
        let unlabelled = |name: &str| Item {
            label_path: None,
            label_missing: true,
            ..item("test", name, &[])
        };
        let mut ds = dataset(
            Format::Yolo,
            vec![
                item("train", "a.jpg", &[0, 1]),
                item("val", "b.jpg", &[0, 1]),
                unlabelled("c.jpg"),
                unlabelled("d.jpg"),
            ],
        );
        let issues = lint(&mut ds, &opts());
        assert!(rules(&issues).contains(&Rule::MissingLabel));
        assert!(!rules(&issues).contains(&Rule::ClassMissingInSplit));

        // Split names are matched without regard to case.
        let mut ds = dataset(
            Format::Yolo,
            vec![item("Train", "a.jpg", &[0, 1]), item("Val", "b.jpg", &[0])],
        );
        assert_eq!(
            missing(&mut ds),
            ["split `Val` has no boxes of class 1 (`dog`)"]
        );
    }

    #[test]
    fn detects_truncated_jpeg_without_eoi() {
        let mut buf = Vec::new();
        let img = image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 7) as u8, 128])
        });
        image::DynamicImage::ImageRgb8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut buf),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        assert!(jpeg_has_eoi(&buf));

        // Truncated JPEG (cut in half) has no EOI marker.
        assert!(!jpeg_has_eoi(&buf[..buf.len() / 2]));

        // Complete JPEG with trailing padding is still accepted.
        let mut padded = buf.clone();
        padded.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        assert!(jpeg_has_eoi(&padded));
    }

    #[test]
    fn flags_images_smaller_than_ten_pixels() {
        let item = |w, h| Item {
            image_exists: true,
            actual_size: Some((w, h)),
            label_path: Some("l.txt".into()),
            annotations: vec![ann(
                0,
                BBox::from_cxcywh(0.5, 0.5, 0.5, 0.5),
                Space::Normalized,
                1,
            )],
            ..Item::default()
        };
        let mut small = dataset(Format::Yolo, vec![item(8, 12)]);
        assert!(rules(&lint(&mut small, &opts())).contains(&Rule::ImageTooSmall));

        let mut ok = dataset(Format::Yolo, vec![item(10, 10)]);
        assert!(!rules(&lint(&mut ok, &opts())).contains(&Rule::ImageTooSmall));
    }

    #[test]
    fn number_formatting() {
        assert_eq!(fmt_num(1.0), "1");
        assert_eq!(fmt_num(1.25), "1.25");
        assert_eq!(fmt_num(-0.001), "0");
    }

    /// Builds a minimal JPEG (SOF0 header only, 3x2) with an optional EXIF
    /// orientation tag in an APP1 segment.
    fn tiny_jpeg(orientation: Option<u8>) -> Vec<u8> {
        let mut jpg = vec![0xFF, 0xD8];
        if let Some(o) = orientation {
            // APP1 segment holding a TIFF header (little-endian) whose first
            // IFD has one entry: orientation (0x0112), type SHORT.
            jpg.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x22]);
            jpg.extend_from_slice(b"Exif\0\0");
            jpg.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0]);
            jpg.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0, o, 0, 0, 0]);
            jpg.extend_from_slice(&[0, 0, 0, 0]);
        }
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x02, 0x00, 0x03, 0x01, 0x01, 0x11, 0x00,
        ]);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn exif_orientation_five_to_eight_swap_width_and_height() {
        let probe = |orientation: Option<u8>| {
            let path = std::env::temp_dir().join(format!(
                "labelint-exif-{}-{orientation:?}.jpg",
                std::process::id()
            ));
            std::fs::write(&path, tiny_jpeg(orientation)).unwrap();
            let item = Item {
                image_exists: true,
                image_path: path.clone(),
                ..Item::default()
            };
            let mut ds = dataset(Format::Yolo, vec![item]);
            probe_sizes(&mut ds, false);
            std::fs::remove_file(&path).unwrap();
            ds.items[0].actual_size
        };
        // Orientations 5-8 display the image with width and height swapped.
        assert_eq!(probe(Some(5)), Some((2, 3)));
        assert_eq!(probe(Some(6)), Some((2, 3)));
        assert_eq!(probe(Some(7)), Some((2, 3)));
        assert_eq!(probe(Some(8)), Some((2, 3)));
        // 1-4 and a missing tag keep the raw header size.
        assert_eq!(probe(Some(1)), Some((3, 2)));
        assert_eq!(probe(Some(3)), Some((3, 2)));
        assert_eq!(probe(None), Some((3, 2)));
    }

    /// Builds a JPEG whose EXIF APP1 segment starts past the first 4 KiB,
    /// behind a large padding APP0 segment.
    fn padded_jpeg(orientation: u8) -> Vec<u8> {
        let mut jpg = vec![0xFF, 0xD8];
        // APP0 padding: length field 0x1402 covers 5120 payload bytes.
        jpg.extend_from_slice(&[0xFF, 0xE0, 0x14, 0x02]);
        jpg.extend_from_slice(&vec![0u8; 5120]);
        // The same one-entry EXIF APP1 as tiny_jpeg.
        jpg.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x22]);
        jpg.extend_from_slice(b"Exif\0\0");
        jpg.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0]);
        jpg.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0]);
        jpg.extend_from_slice(&[0, 0, 0, 0]);
        jpg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x02, 0x00, 0x03, 0x01, 0x01, 0x11, 0x00,
        ]);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn exif_orientation_is_read_past_the_first_four_kib() {
        let path =
            std::env::temp_dir().join(format!("labelint-exif-pad-{}.jpg", std::process::id()));
        std::fs::write(&path, padded_jpeg(6)).unwrap();
        let got = jpeg_exif_orientation(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(got, Some(6));
    }

    #[test]
    fn unused_classes_are_reported_as_one_issue_per_dataset() {
        let item = |class_id| Item {
            image_exists: true,
            actual_size: Some((10, 10)),
            label_path: Some("l.txt".into()),
            annotations: vec![ann(
                class_id,
                BBox::from_cxcywh(0.5, 0.5, 0.5, 0.5),
                Space::Normalized,
                1,
            )],
            ..Item::default()
        };
        let mut ds = dataset(Format::Yolo, vec![item(0)]);
        ds.classes.push(Class {
            id: 2,
            name: "bird".into(),
        });
        let issues = lint(&mut ds, &opts());
        let unused: Vec<&Issue> = issues
            .iter()
            .filter(|i| i.rule == Rule::UnusedClass)
            .collect();
        // One issue for the dataset, not one per class.
        assert_eq!(unused.len(), 1);
        assert_eq!(
            unused[0].message,
            "2 of 3 classes have no annotations: dog (1), bird (2)"
        );

        // A class with annotations is not listed.
        let mut ds2 = dataset(Format::Yolo, vec![item(0), item(2)]);
        ds2.classes.push(Class {
            id: 2,
            name: "bird".into(),
        });
        let issues2 = lint(&mut ds2, &opts());
        let unused2: Vec<&Issue> = issues2
            .iter()
            .filter(|i| i.rule == Rule::UnusedClass)
            .collect();
        assert_eq!(unused2.len(), 1);
        assert_eq!(
            unused2[0].message,
            "1 of 3 classes have no annotations: dog (1)"
        );
    }

    #[test]
    fn boxes_that_vanish_at_the_training_size() {
        // A 4000 x 3000 photo is trained at 640 x 480: every length is 0.16
        // of what it was.
        let boxes = [
            (8.0, 30.0),  // 1.28 px wide at 640: never trained on
            (12.0, 30.0), // 1.92 px: at most half of the time
            (40.0, 30.0), // 6.4 x 4.8 px: kept
            (1.0, 30.0),  // 1 px wide already: tiny-box, not both
        ];
        let item = |format: Format| Item {
            image_exists: true,
            actual_size: Some((4000, 3000)),
            annotations: boxes
                .iter()
                .enumerate()
                .map(|(i, &(w, h))| {
                    let (bbox, space) = if format == Format::Yolo {
                        (
                            BBox::from_cxcywh(0.5, 0.5, w / 4000.0, h / 3000.0),
                            Space::Normalized,
                        )
                    } else {
                        (BBox::from_cxcywh(2000.0, 1500.0, w, h), Space::Pixel)
                    };
                    ann(0, bbox, space, i + 1)
                })
                .collect(),
            ..Item::default()
        };
        let found = |format: Format, imgsz: Option<u32>| {
            let mut ds = dataset(format, vec![item(format)]);
            let issues = lint(&mut ds, &LintOptions { imgsz, ..opts() });
            issues
                .into_iter()
                .filter(|i| matches!(i.rule, Rule::VanishingBox | Rule::TinyBox))
                .map(|i| (i.rule, i.line, i.message))
                .collect::<Vec<_>>()
        };

        let mut yolo = found(Format::Yolo, Some(640));
        yolo.sort_by_key(|(_, line, _)| *line);
        assert_eq!(
            yolo.iter().map(|(r, l, _)| (*r, *l)).collect::<Vec<_>>(),
            [
                (Rule::VanishingBox, Some(1)),
                (Rule::VanishingBox, Some(2)),
                (Rule::TinyBox, Some(4)),
            ]
        );
        assert_eq!(
            yolo[0].2,
            "box is 8 x 30 px, which is 1.28 x 4.8 px at imgsz 640; Ultralytics drops boxes that end up 2 px or less after scaling the image by 0.5 to 1.5, so it never trains on it"
        );
        assert!(
            yolo[1].2.contains("1.92 x 4.8 px at imgsz 640"),
            "{}",
            yolo[1].2
        );
        assert!(
            yolo[1].2.ends_with("at most half of the time"),
            "{}",
            yolo[1].2
        );

        // Trained at 1280, the boxes are twice as big and all kept.
        let rules_at = |format, imgsz| -> Vec<Rule> {
            found(format, imgsz)
                .into_iter()
                .map(|(r, _, _)| r)
                .collect()
        };
        assert_eq!(rules_at(Format::Yolo, Some(1280)), [Rule::TinyBox]);
        // Off, and only for the format Ultralytics trains on.
        assert_eq!(rules_at(Format::Yolo, None), [Rule::TinyBox]);
        assert_eq!(rules_at(Format::Coco, Some(640)), [Rule::TinyBox]);
    }
}
