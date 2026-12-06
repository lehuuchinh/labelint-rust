//! The checks.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::model::{Annotation, Dataset, Format, Item, Space};
use crate::report::group_digits;
use crate::rules::{Issue, Rule};

/// A one-line stderr progress for one phase, redrawn with `\r` while stderr
/// is a terminal: `hashing images 41,000/120,000`. The line is padded to the
/// width of the completed one so every redraw covers the last, and `finish`
/// blanks it: the line is transient and leaves no blank gap above the report.
/// A pipe or a redirect (or `--output json`, whose stdout stays clean) gets
/// nothing at all — the line is only ever written to stderr, and only when
/// the caller asked for it (#9).
pub(crate) struct Progress {
    label: &'static str,
    total: usize,
    done: AtomicUsize,
    draw: bool,
    /// Width of the completed line, the widest one.
    width: usize,
}

impl Progress {
    pub(crate) fn new(label: &'static str, total: usize, draw: bool) -> Self {
        Progress {
            label,
            total,
            done: AtomicUsize::new(0),
            draw,
            width: format!("{label} {}/{}", group_digits(total), group_digits(total)).len(),
        }
    }

    /// Counts one finished item; every 128th one redraws the line, so a
    /// 100k-image dataset does not spend more time writing than hashing.
    /// Counted after the work, so the line only reaches the total once the
    /// last item is done.
    pub(crate) fn step(&self) {
        let n = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if self.draw && (n == 1 || n == self.total || n.is_multiple_of(128)) {
            let mut err = std::io::stderr().lock();
            self.draw_at(n, &mut err);
        }
    }

    /// Blanks the line: spaces over it and a `\r`, with no `\n`, so the
    /// progress disappears instead of scrolling the report down.
    pub(crate) fn finish(&self) {
        if self.draw {
            let _ = write!(std::io::stderr(), "\r{}\r", " ".repeat(self.width));
        }
    }

    /// Draws `label done/total`, padded to the width of the completed line so
    /// a redraw out of order still covers every earlier one. The writer is a
    /// parameter so a test can assert the exact bytes.
    fn draw_at(&self, n: usize, out: &mut impl Write) {
        let _ = write!(
            out,
            "\r{:<width$}",
            format!(
                "{} {}/{}",
                self.label,
                group_digits(n),
                group_digits(self.total)
            ),
            width = self.width,
        );
    }
}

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
    /// How many pixels a box may stick out of the image before it is reported.
    pub bounds_tolerance_px: f64,
    /// Maximum Hamming distance between perceptual hashes of duplicate images.
    pub hash_distance: u32,
    /// Draw a one-line stderr progress per phase. The CLI sets it when
    /// stderr is a terminal; the library stays quiet unless asked to (#9).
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
        .flat_map_iter(|item| {
            let issues = check_item(&ctx, item);
            checking.step();
            issues
        })
        .collect();
    checking.finish();
    issues.extend(per_item);
    issues.extend(check_classes(ds));
    issues.extend(check_repeated_images(ds));
    if opts.deep {
        issues.extend(crate::phash::find_duplicates(
            ds,
            opts.hash_distance,
            opts.probe_images,
            opts.progress,
        ));
    }
    sort_issues(&mut issues);
    issues
}

/// Reads the header of every existing image to fill [`Item::actual_size`].
/// Returns `corrupt-image` issues where unreadable headers.
pub fn probe_sizes(ds: &mut Dataset, progress: bool) -> Vec<Issue> {
    let probing = Progress::new("probing sizes", ds.items.len(), progress);
    let issues = ds
        .items
        .par_iter_mut()
        .filter_map(|item| {
            let issue = (|| {
                if !item.image_exists || item.actual_size.is_some() {
                    return None;
                }
                match imagesize::size(&item.image_path) {
                    Ok(s) if s.width > 0 && s.height > 0 => {
                        let w = u32::try_from(s.width).unwrap_or(u32::MAX);
                        let h = u32::try_from(s.height).unwrap_or(u32::MAX);
                        item.actual_size = Some((w, h));
                        None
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
            })();
            probing.step();
            issue
        })
        .collect();
    probing.finish();
    issues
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
struct Where {
    file: String,
    line: Option<usize>,
    /// Message prefix for formats without line numbers (COCO).
    prefix: String,
    /// Short reference used by other messages ("line 3", "annotation 17").
    name: String,
}

fn locate(format: Format, item: &Item, ann: &Annotation) -> Where {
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
        Format::Yolo | Format::Voc => Where {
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
    if let (Some(d), Some(a)) = (item.declared_size, item.actual_size)
        && d != a
    {
        let hint = if (d.1, d.0) == a {
            " (width and height swapped: EXIF rotation?)"
        } else {
            ""
        };
        out.push(
            Issue::new(
                Rule::SizeMismatch,
                format!(
                    "annotation says {}x{} but image `{}` is {}x{}{hint}",
                    d.0, d.1, item.rel_name, a.0, a.1
                ),
            )
            .file(item.label_display()),
        );
    }
    if item.label_missing {
        out.push(
            Issue::new(Rule::MissingLabel, "image has no label file").file(item.image_display()),
        );
    } else if item.label_empty {
        out.push(
            Issue::new(Rule::EmptyLabel, "label file has no objects").file(item.label_display()),
        );
    }

    let size = item.size();
    let mut valid = Vec::with_capacity(item.annotations.len());
    for ann in &item.annotations {
        let at = locate(ctx.ds.format, item, ann);
        let issue = |rule: Rule, msg: String| {
            Issue::new(rule, format!("{}{msg}", at.prefix)).at(at.file.clone(), at.line)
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

        let b = ann.bbox;
        if !(b.width() > 0.0 && b.height() > 0.0) {
            out.push(issue(
                Rule::DegenerateBox,
                format!(
                    "box has zero or negative size ({} x {})",
                    fmt_num(b.width()),
                    fmt_num(b.height())
                ),
            ));
            continue;
        }

        if let Some(msg) = out_of_bounds(ann, size, opts.bounds_tolerance_px) {
            out.push(issue(Rule::BoxOutOfBounds, msg));
        }

        if let Some(pb) = ann.pixel_bbox(size) {
            let (w, h) = (pb.width(), pb.height());
            if w < opts.min_box_px || h < opts.min_box_px {
                out.push(issue(
                    Rule::TinyBox,
                    format!("box is only {} x {} px", fmt_num(w), fmt_num(h)),
                ));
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
            valid.push((ann, at));
        }
    }

    for j in 1..valid.len() {
        for i in 0..j {
            let (a, a_at) = &valid[i];
            let (b, b_at) = &valid[j];
            let iou = a.bbox.iou(&b.bbox);
            if iou < opts.iou_threshold {
                continue;
            }
            let (rule, msg) = if a.class_id == b.class_id {
                (
                    Rule::DuplicateBox,
                    format!("box duplicates {} (same class, IoU {iou:.2})", a_at.name),
                )
            } else {
                (
                    Rule::ConflictingLabels,
                    format!(
                        "box of class {} overlaps {} of class {} (IoU {iou:.2})",
                        ctx.class_label(b.class_id),
                        a_at.name,
                        ctx.class_label(a.class_id)
                    ),
                )
            };
            out.push(
                Issue::new(rule, format!("{}{msg}", b_at.prefix)).at(b_at.file.clone(), b_at.line),
            );
        }
    }
    out
}

fn out_of_bounds(ann: &Annotation, size: Option<(u32, u32)>, tol_px: f64) -> Option<String> {
    let b = ann.bbox;
    if ann.space == Space::Normalized {
        // Raw values outside [0, 1] are already reported as `not-normalized`.
        let (cx, cy) = ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
        if [cx, cy, b.width(), b.height()]
            .iter()
            .any(|v| !(0.0..=1.0).contains(v))
        {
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

fn check_classes(ds: &Dataset) -> Vec<Issue> {
    if !ds.classes_known {
        return Vec::new();
    }
    let used: BTreeSet<i64> = ds
        .items
        .iter()
        .flat_map(|i| i.annotations.iter().map(|a| a.class_id))
        .collect();
    ds.classes
        .iter()
        .filter(|c| !used.contains(&c.id))
        .map(|c| {
            Issue::new(
                Rule::UnusedClass,
                format!("class {} (`{}`) has no annotations", c.id, c.name),
            )
        })
        .collect()
}

/// The same image file listed in more than one split.
fn check_repeated_images(ds: &Dataset) -> Vec<Issue> {
    let mut splits: HashMap<&PathBuf, Vec<&str>> = HashMap::new();
    for item in ds.items.iter().filter(|i| i.image_exists) {
        let list = splits.entry(&item.image_path).or_default();
        if !list.contains(&item.split.as_str()) {
            list.push(&item.split);
        }
    }
    let mut out: Vec<Issue> = splits
        .into_iter()
        .filter(|(_, s)| s.len() > 1)
        .map(|(path, s)| {
            Issue::new(
                Rule::SplitLeakage,
                format!("image is listed in splits `{}`", s.join("`, `")),
            )
            .file(crate::model::display_path(path))
        })
        .collect();
    out.sort_by(|a, b| a.file.cmp(&b.file));
    out
}

/// Sorts most severe first, then by rule, file and line.
pub fn sort_issues(issues: &mut [Issue]) {
    issues.sort_by(|a, b| {
        (Reverse(a.severity), a.rule, &a.file, a.line, &a.message).cmp(&(
            Reverse(b.severity),
            b.rule,
            &b.file,
            b.line,
            &b.message,
        ))
    });
}

/// Formats a number with at most two decimals, without trailing zeros.
fn fmt_num(v: f64) -> String {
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
    #[test]
    fn group_digits_groups_by_three() {
        use crate::report::group_digits;
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(41000), "41,000");
        assert_eq!(group_digits(120000), "120,000");
        assert_eq!(group_digits(1000000), "1,000,000");
    }

    // On a pipe (every test run), a Progress writes nothing, however many
    // steps it takes: `--output json` must stay the only stdout noise, and a
    // redirected stderr must not collect 100k carriage returns.
    #[test]
    fn progress_off_stays_silent() {
        let p = Progress::new("hashing images", 3, false);
        p.step();
        p.step();
        p.step();
        p.finish();
        assert_eq!(p.done.load(std::sync::atomic::Ordering::Relaxed), 3);
    }

    // The drawn line is padded to the width of the completed one, so a redraw
    // out of order cannot leave stale characters at the end of the line.
    #[test]
    fn progress_draws_the_exact_padded_line() {
        let p = Progress::new("hashing images", 3, true);
        let mut buf: Vec<u8> = Vec::new();
        p.draw_at(1, &mut buf);
        assert_eq!(String::from_utf8(buf).unwrap(), "\rhashing images 1/3");
        let mut buf: Vec<u8> = Vec::new();
        p.draw_at(3, &mut buf);
        assert_eq!(String::from_utf8(buf).unwrap(), "\rhashing images 3/3");
        // A total with more digits than the count pads the line with spaces:
        // `896` drawn after `1,024` must cover it completely.
        let p = Progress::new("hashing images", 1200, true);
        let mut buf: Vec<u8> = Vec::new();
        p.draw_at(1, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "\rhashing images 1/1,200    "
        );
        let mut buf: Vec<u8> = Vec::new();
        p.draw_at(896, &mut buf);
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "\rhashing images 896/1,200  "
        );
    }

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
            line: Some(line),
            source_id: None,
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
    fn number_formatting() {
        assert_eq!(fmt_num(1.0), "1");
        assert_eq!(fmt_num(1.25), "1.25");
        assert_eq!(fmt_num(-0.001), "0");
    }
}
