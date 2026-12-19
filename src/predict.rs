//! Checks labels against a detector's predictions (`lint --predictions`).
//!
//! A model trained on similar data gives a second opinion on every label.
//! Where it confidently disagrees, the label is often wrong:
//!
//! - [`Rule::UnlabeledObject`]: the model finds an object where nothing is
//!   labelled.
//! - [`Rule::WrongClass`]: the model sees a labelled object as another class.
//! - [`Rule::MisplacedBox`]: the model's box for the same class only partly
//!   overlaps the label, so the label may be too loose, too tight or shifted.
//!
//! The model can be wrong too, so these are warnings, listed most confident
//! first. The predictions should come from a model that did not train on the
//! images it checks (the validation split, or cross-validation folds): a model
//! that has learned a wrong label repeats it.
//!
//! Predictions are matched to images by file name without the extension. Two
//! formats are read:
//!
//! - a directory of YOLO `.txt` files with `class cx cy w h conf` lines, as
//!   written by Ultralytics `predict(save_txt=True, save_conf=True)`;
//! - a COCO results JSON file, `[{"image_id", "category_id", "bbox", "score"}]`,
//!   as written by Ultralytics `val(save_json=True)`, Detectron2 and MMDetection.
//!   For a COCO dataset, `category_id` is the dataset's category id. For a
//!   YOLO or VOC dataset it is the class index plus 1, as Ultralytics writes
//!   it, unless some `category_id` is 0 (then it is the class index itself),
//!   or the dataset has the 80 COCO classes and the ids are COCO's 1 to 90.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{Annotation, BBox, Dataset, Format, Item, Space, display_path};
use crate::rules::{Issue, Region, Rule};

/// IoU at or above which a prediction and a label are the same object.
pub const MATCH_IOU: f64 = 0.5;
/// A prediction whose IoU with every label is below this is an unlabeled object.
pub const UNLABELED_IOU: f64 = 0.2;
/// The lowest IoU between a label and the model's box of the same class that
/// counts as a misplaced label rather than two different objects.
pub const MISPLACED_MIN_IOU: f64 = 0.25;

/// One predicted box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// The predicted class id.
    pub class_id: i64,
    /// The box.
    pub bbox: BBox,
    /// The coordinate space of `bbox`.
    pub space: Space,
    /// The model's confidence, from 0 to 1.
    pub confidence: f64,
}

/// Predictions matched to the images of a dataset.
#[derive(Debug, Default)]
pub struct Predictions {
    /// Predictions by index into [`Dataset::items`].
    pub by_item: HashMap<usize, Vec<Prediction>>,
    /// Problems found while reading the predictions.
    pub issues: Vec<Issue>,
}

/// Reads predictions from a directory of YOLO `.txt` files or a COCO results
/// JSON file and matches them to the images of `ds` by file name.
///
/// Fails when the path cannot be read, or when no prediction matches an image.
pub fn load(path: &Path, ds: &Dataset) -> Result<Predictions> {
    let index = ImageIndex::new(ds);
    let mut out = Predictions::default();
    let mut tally = Tally::default();
    if path.is_dir() {
        load_yolo_dir(path, ds, &index, &mut out, &mut tally);
    } else {
        load_json(path, ds, &index, &mut out, &mut tally)?;
    }
    if tally.matched == 0 {
        return Err(Error::Invalid(format!(
            "no prediction in `{}` matches an image of the dataset; predictions are matched to images by file name",
            display_path(path)
        )));
    }
    tally.report(path, &mut out.issues);
    Ok(out)
}

/// Counts of how prediction sources (files or image ids) matched images.
#[derive(Default)]
struct Tally {
    matched: usize,
    unmatched: Vec<String>,
    ambiguous: Vec<String>,
}

impl Tally {
    fn record(&mut self, key: &str, m: Match) -> Option<usize> {
        match m {
            Match::One(i) => {
                self.matched += 1;
                Some(i)
            }
            Match::Many => {
                self.ambiguous.push(key.to_string());
                None
            }
            Match::None => {
                self.unmatched.push(key.to_string());
                None
            }
        }
    }

    fn report(&self, path: &Path, issues: &mut Vec<Issue>) {
        let disp = display_path(path);
        let examples = |keys: &[String]| {
            let mut shown: Vec<&str> = keys.iter().take(3).map(String::as_str).collect();
            if keys.len() > 3 {
                shown.push("...");
            }
            shown.join(", ")
        };
        if !self.unmatched.is_empty() {
            issues.push(
                Issue::new(
                    Rule::UnusablePrediction,
                    format!(
                        "{} of the predicted images match no image of the dataset ({}); their predictions are ignored",
                        self.unmatched.len(),
                        examples(&self.unmatched)
                    ),
                )
                .file(disp.clone()),
            );
        }
        if !self.ambiguous.is_empty() {
            issues.push(
                Issue::new(
                    Rule::UnusablePrediction,
                    format!(
                        "{} of the predicted images match several images with the same file name ({}); their predictions are ignored",
                        self.ambiguous.len(),
                        examples(&self.ambiguous)
                    ),
                )
                .file(disp),
            );
        }
    }
}

/// How a prediction's image name matched the dataset's images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Match {
    One(usize),
    Many,
    None,
}

/// Finds images by file stem, by stem without leading zeros (Ultralytics
/// writes `int(stem)` as the COCO `image_id`), and by COCO image id.
struct ImageIndex {
    by_stem: HashMap<String, Vec<usize>>,
    by_number: HashMap<String, Vec<usize>>,
    by_coco_id: HashMap<String, usize>,
}

impl ImageIndex {
    fn new(ds: &Dataset) -> Self {
        let mut by_stem: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_number: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_coco_id = HashMap::new();
        for (i, item) in ds.items.iter().enumerate() {
            let stem = image_stem(item);
            if let Some(n) = numeric_key(&stem) {
                by_number.entry(n).or_default().push(i);
            }
            by_stem.entry(stem).or_default().push(i);
            if ds.format == Format::Coco
                && let Some(id) = &item.source_id
            {
                by_coco_id.insert(id.clone(), i);
            }
        }
        ImageIndex {
            by_stem,
            by_number,
            by_coco_id,
        }
    }

    fn find(&self, key: &str) -> Match {
        if let Some(&i) = self.by_coco_id.get(key) {
            return Match::One(i);
        }
        let hits = self
            .by_stem
            .get(key)
            .or_else(|| numeric_key(key).and_then(|n| self.by_number.get(&n)));
        match hits.map(Vec::as_slice) {
            Some([i]) => Match::One(*i),
            Some([]) | None => Match::None,
            Some(_) => Match::Many,
        }
    }
}

fn image_stem(item: &Item) -> String {
    item.image_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// For an all-digit name, the number without leading zeros.
fn numeric_key(s: &str) -> Option<String> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let t = s.trim_start_matches('0');
    Some(if t.is_empty() { "0" } else { t }.to_string())
}

fn load_yolo_dir(
    dir: &Path,
    ds: &Dataset,
    index: &ImageIndex,
    out: &mut Predictions,
    tally: &mut Tally,
) {
    let files: Vec<PathBuf> = walk_files(dir)
        .into_iter()
        .filter(|p| {
            p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt"))
                && p.file_name().is_some_and(|n| n != "classes.txt")
        })
        .collect();
    for file in files {
        let stem = file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Some(item) = tally.record(&stem, index.find(&stem)) else {
            continue;
        };
        let disp = display_path(&file);
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) => {
                out.issues.push(
                    Issue::new(
                        Rule::UnusablePrediction,
                        format!("cannot read predictions: {e}"),
                    )
                    .file(disp),
                );
                continue;
            }
        };
        let list = out.by_item.entry(item).or_default();
        for (i, line) in text.lines().enumerate() {
            let t = line.trim().trim_start_matches('\u{feff}');
            if t.is_empty() {
                continue;
            }
            match parse_yolo_line(t, ds.kpt_shape) {
                Ok(p) => list.push(p),
                Err(msg) => out.issues.push(
                    Issue::new(Rule::UnusablePrediction, format!("prediction: {msg}"))
                        .at(disp.clone(), Some(i + 1)),
                ),
            }
        }
    }
}

/// Parses one line of an Ultralytics prediction file: a box, a polygon or a
/// pose line, followed by the confidence. Without a confidence column the
/// confidence is taken as 1.
pub fn parse_yolo_line(
    line: &str,
    kpt_shape: Option<(usize, usize)>,
) -> std::result::Result<Prediction, String> {
    let mut tokens = line.split_whitespace();
    let class_tok = tokens.next().ok_or_else(|| String::from("empty line"))?;
    let class: f64 = class_tok
        .parse()
        .map_err(|_| format!("class id `{class_tok}` is not a number"))?;
    if !class.is_finite() || class.fract() != 0.0 {
        return Err(format!("class id `{class_tok}` is not an integer"));
    }
    let mut v = Vec::with_capacity(5);
    for tok in tokens {
        let x: f64 = tok
            .parse()
            .map_err(|_| format!("value `{tok}` is not a number"))?;
        if !x.is_finite() {
            return Err(format!("value `{tok}` is not a finite number"));
        }
        v.push(x);
    }
    let n = v.len();
    let pose = kpt_shape.map(|(k, d)| 4 + k * d);
    let cxcywh = |v: &[f64]| BBox::from_cxcywh(v[0], v[1], v[2], v[3]);
    let (bbox, confidence) = match n {
        _ if pose == Some(n) && n > 4 => (cxcywh(&v), 1.0),
        _ if pose.is_some_and(|p| n == p + 1) && n > 5 => (cxcywh(&v), v[n - 1]),
        4 => (cxcywh(&v), 1.0),
        5 => (cxcywh(&v), v[4]),
        _ if n >= 7 && n % 2 == 1 => (polygon_box(&v[..n - 1]), v[n - 1]),
        _ if n >= 6 && n.is_multiple_of(2) => (polygon_box(&v), 1.0),
        _ => {
            return Err(format!(
                "expected `class cx cy w h conf` or a polygon with a confidence, found {n} values after the class id"
            ));
        }
    };
    if !(0.0..=1.0).contains(&confidence) {
        return Err(format!("confidence {confidence} is not between 0 and 1"));
    }
    Ok(Prediction {
        class_id: class as i64,
        bbox,
        space: Space::Normalized,
        confidence,
    })
}

fn polygon_box(v: &[f64]) -> BBox {
    let xs = v.iter().step_by(2).copied();
    let ys = v.iter().skip(1).step_by(2).copied();
    BBox {
        x0: xs.clone().fold(f64::INFINITY, f64::min),
        y0: ys.clone().fold(f64::INFINITY, f64::min),
        x1: xs.fold(f64::NEG_INFINITY, f64::max),
        y1: ys.fold(f64::NEG_INFINITY, f64::max),
    }
}

/// One record of a COCO results file. Extra fields (`segmentation`,
/// `keypoints`) are ignored.
#[derive(Deserialize)]
struct CocoResult {
    image_id: serde_json::Value,
    category_id: i64,
    bbox: [f64; 4],
    score: f64,
}

/// The ids of the 80 COCO classes in the 91-id numbering that COCO results
/// files use. Ultralytics writes these ids for datasets it recognises as COCO,
/// even when the dataset itself numbers the classes 0 to 79.
const COCO_IDS: [i64; 80] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
];

/// How the `category_id` of a results file maps to the dataset's class ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassMap {
    /// The ids are the dataset's own (a COCO dataset, or 0-based results).
    Same,
    /// Ultralytics numbers the classes of other datasets from 1.
    FromOne,
    /// The 80 COCO classes in COCO's 91-id numbering, for a dataset that
    /// numbers them 0 to 79.
    Coco91,
}

impl ClassMap {
    fn detect(ds: &Dataset, records: &[CocoResult]) -> ClassMap {
        if ds.format == Format::Coco {
            return ClassMap::Same;
        }
        let ids = || records.iter().map(|r| r.category_id);
        if ids().any(|id| id == 0) {
            ClassMap::Same
        } else if ds.classes.len() == 80
            && ids().any(|id| id > 80)
            && ids().all(|id| COCO_IDS.contains(&id))
        {
            ClassMap::Coco91
        } else {
            ClassMap::FromOne
        }
    }

    fn class_id(self, category_id: i64) -> i64 {
        match self {
            ClassMap::Same => category_id,
            ClassMap::FromOne => category_id - 1,
            ClassMap::Coco91 => COCO_IDS
                .iter()
                .position(|&id| id == category_id)
                .map_or(category_id, |p| p as i64),
        }
    }
}

fn load_json(
    path: &Path,
    ds: &Dataset,
    index: &ImageIndex,
    out: &mut Predictions,
    tally: &mut Tally,
) -> Result<()> {
    let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
    let records: Vec<CocoResult> =
        serde_json::from_slice(&bytes).map_err(|source| Error::Json {
            path: path.to_path_buf(),
            source,
        })?;
    let classes = ClassMap::detect(ds, &records);
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    for r in records {
        let key = match &r.image_id {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let item = *seen
            .entry(key.clone())
            .or_insert_with(|| tally.record(&key, index.find(&key)));
        let Some(item) = item else {
            continue;
        };
        let class_id = classes.class_id(r.category_id);
        let [x, y, w, h] = r.bbox;
        if !(0.0..=1.0).contains(&r.score)
            || !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite())
        {
            out.issues.push(
                Issue::new(
                    Rule::UnusablePrediction,
                    format!("prediction for image {key}: score must be between 0 and 1 and the box must be finite"),
                )
                .file(display_path(path)),
            );
            continue;
        }
        out.by_item.entry(item).or_default().push(Prediction {
            class_id,
            bbox: BBox::from_xywh(x, y, w, h),
            space: Space::Pixel,
            confidence: r.score,
        });
    }
    Ok(())
}

/// Compares the labels of every image that has predictions with the
/// predictions at or above `min_confidence`.
pub fn check(ds: &Dataset, preds: &Predictions, min_confidence: f64) -> Vec<Issue> {
    let index = ds.class_index();
    let name = |id: i64| match index.get(&id) {
        Some(&i) if ds.classes_known => format!("{id} (`{}`)", ds.classes[i].name),
        _ => id.to_string(),
    };
    let mut items: Vec<_> = preds.by_item.iter().collect();
    items.sort_by_key(|(i, _)| **i);
    let mut out = Vec::new();
    for (&i, list) in items {
        let item = &ds.items[i];
        let Some(frame) = Frame::of(item, list) else {
            continue;
        };
        let labels: Vec<(usize, &Annotation, BBox)> = item
            .annotations
            .iter()
            .enumerate()
            .filter_map(|(k, a)| frame.place(a.bbox, a.space).map(|b| (k, a, b)))
            .collect();
        let preds: Vec<(Prediction, BBox)> = list
            .iter()
            .filter(|p| p.confidence >= min_confidence)
            .filter_map(|p| frame.place(p.bbox, p.space).map(|b| (*p, b)))
            .collect();
        // The label each prediction overlaps most (any class).
        let best_label: Vec<Option<(usize, f64)>> = preds
            .iter()
            .map(|(_, pb)| {
                labels
                    .iter()
                    .enumerate()
                    .map(|(j, (_, _, lb))| (j, pb.iou(lb)))
                    .filter(|&(_, iou)| iou > 0.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
            })
            .collect();
        let rank = |p: &Prediction| (p.confidence * 1e6).round() as u32;
        let region = |p: &Prediction, b: BBox| frame.region(p, b);

        for (j, (k, ann, lb)) in labels.iter().enumerate() {
            if ann.crowd {
                continue;
            }
            let ours = |pi: usize| best_label[pi].is_some_and(|(bj, _)| bj == j);
            let best_same = preds
                .iter()
                .enumerate()
                .filter(|(_, (p, _))| p.class_id == ann.class_id)
                .map(|(pi, (p, pb))| (pi, p, pb.iou(lb)))
                .max_by(|a, b| a.2.total_cmp(&b.2));
            if best_same.is_some_and(|(_, _, iou)| iou >= MATCH_IOU) {
                continue;
            }
            let at = crate::lint::locate(ds.format, item, ann);
            let other = preds
                .iter()
                .enumerate()
                .filter(|&(pi, (p, _))| p.class_id != ann.class_id && ours(pi))
                .map(|(pi, (p, pb))| (pi, p, pb.iou(lb)))
                .max_by(|a, b| a.2.total_cmp(&b.2));
            if let Some((pi, p, iou)) = other.filter(|o| o.2 >= MATCH_IOU) {
                let mut issue = Issue::new(
                    Rule::WrongClass,
                    format!(
                        "{}labelled {}, but the model predicts {} for this object (confidence {:.2}, IoU {:.2})",
                        at.prefix,
                        name(ann.class_id),
                        name(p.class_id),
                        p.confidence,
                        iou
                    ),
                )
                .at(at.file, at.line)
                .annotation(*k)
                .rank(rank(p));
                if let Some(r) = region(p, preds[pi].1) {
                    issue = issue.region(r);
                }
                out.push(issue.on(i));
                continue;
            }
            if let Some((pi, p, iou)) =
                best_same.filter(|&(pi, _, iou)| iou >= MISPLACED_MIN_IOU && ours(pi))
            {
                let mut issue = Issue::new(
                    Rule::MisplacedBox,
                    format!(
                        "{}the box may not fit its object: the model's {} box overlaps it only by IoU {:.2} (confidence {:.2})",
                        at.prefix,
                        name(p.class_id),
                        iou,
                        p.confidence
                    ),
                )
                .at(at.file, at.line)
                .annotation(*k)
                .rank(rank(p));
                if let Some(r) = region(p, preds[pi].1) {
                    issue = issue.region(r);
                }
                out.push(issue.on(i));
            }
        }

        // Confident predictions far from every label, one per object.
        let mut order: Vec<usize> = (0..preds.len()).collect();
        order.sort_by(|&a, &b| preds[b].0.confidence.total_cmp(&preds[a].0.confidence));
        let mut reported: Vec<BBox> = Vec::new();
        for pi in order {
            let (p, pb) = &preds[pi];
            let overlaps = labels.iter().any(|(_, a, lb)| {
                let iou = pb.iou(lb);
                // A crowd region covers whatever lies mostly inside it.
                iou >= UNLABELED_IOU || (a.crowd && inside(pb, lb) >= 0.5)
            });
            if overlaps || reported.iter().any(|r| r.iou(pb) >= MATCH_IOU) {
                continue;
            }
            reported.push(*pb);
            let file = if item.label_path.is_some() {
                item.label_display()
            } else {
                item.image_display()
            };
            let prefix = if ds.format == Format::Coco {
                format!("`{}`: ", item.rel_name)
            } else {
                String::new()
            };
            let mut issue = Issue::new(
                Rule::UnlabeledObject,
                format!(
                    "{prefix}the model finds {} at {} (confidence {:.2}), but no box is labelled there",
                    name(p.class_id),
                    frame.describe(pb),
                    p.confidence
                ),
            )
            .file(file)
            .rank(rank(p));
            if let Some(r) = region(p, *pb) {
                issue = issue.region(r);
            }
            out.push(issue.on(i));
        }
    }
    out
}

/// The share of `a`'s area that lies inside `b`.
pub(crate) fn inside(a: &BBox, b: &BBox) -> f64 {
    let iw = (a.x1.min(b.x1) - a.x0.max(b.x0)).max(0.0);
    let ih = (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
    if a.area() <= 0.0 {
        0.0
    } else {
        iw * ih / a.area()
    }
}

/// The coordinate space one image is compared in: pixels when its size is
/// known, else normalized coordinates if labels and predictions both use them.
struct Frame {
    space: Space,
    size: Option<(f64, f64)>,
}

impl Frame {
    fn of(item: &Item, preds: &[Prediction]) -> Option<Frame> {
        if let Some((w, h)) = item.size() {
            return Some(Frame {
                space: Space::Pixel,
                size: Some((f64::from(w), f64::from(h))),
            });
        }
        let all_normalized = item
            .annotations
            .iter()
            .all(|a| a.space == Space::Normalized)
            && preds.iter().all(|p| p.space == Space::Normalized);
        all_normalized.then_some(Frame {
            space: Space::Normalized,
            size: None,
        })
    }

    fn place(&self, b: BBox, space: Space) -> Option<BBox> {
        match (self.space, space, self.size) {
            (a, b_space, _) if a == b_space => Some(b),
            (Space::Pixel, Space::Normalized, Some((w, h))) => Some(b.scale(w, h)),
            _ => None,
        }
    }

    fn region(&self, p: &Prediction, b: BBox) -> Option<Region> {
        let n = match (self.space, self.size) {
            (Space::Normalized, _) => b,
            (Space::Pixel, Some((w, h))) if w > 0.0 && h > 0.0 => b.scale(1.0 / w, 1.0 / h),
            _ => return None,
        };
        Some(Region {
            class_id: p.class_id,
            x0: n.x0,
            y0: n.y0,
            x1: n.x1,
            y1: n.y1,
            confidence: p.confidence,
        })
    }

    fn describe(&self, b: &BBox) -> String {
        match self.space {
            Space::Pixel => format!("x {:.0}-{:.0}, y {:.0}-{:.0} px", b.x0, b.x1, b.y0, b.y1),
            Space::Normalized => format!("x {:.3}-{:.3}, y {:.3}-{:.3}", b.x0, b.x1, b.y0, b.y1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Class;

    fn pred(class_id: i64, b: [f64; 4], confidence: f64) -> Prediction {
        Prediction {
            class_id,
            bbox: BBox {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            },
            space: Space::Pixel,
            confidence,
        }
    }

    fn label(class_id: i64, b: [f64; 4], line: usize) -> Annotation {
        Annotation {
            class_id,
            bbox: BBox {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            },
            space: Space::Pixel,
            crowd: false,
            shape: crate::model::Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: Some(line),
            source_id: None,
            track: None,
        }
    }

    fn dataset(labels: Vec<Annotation>) -> Dataset {
        let mut ds = Dataset::new(Format::Yolo, ".");
        ds.classes = ["cat", "dog"]
            .iter()
            .enumerate()
            .map(|(i, n)| Class {
                id: i as i64,
                name: n.to_string(),
            })
            .collect();
        ds.classes_known = true;
        ds.items.push(Item {
            rel_name: "a.jpg".into(),
            image_path: PathBuf::from("images/a.jpg"),
            image_exists: true,
            label_path: Some(PathBuf::from("labels/a.txt")),
            actual_size: Some((100, 100)),
            annotations: labels,
            ..Item::default()
        });
        ds
    }

    fn run(labels: Vec<Annotation>, preds: Vec<Prediction>) -> Vec<Issue> {
        let ds = dataset(labels);
        let mut p = Predictions::default();
        p.by_item.insert(0, preds);
        check(&ds, &p, 0.5)
    }

    fn rules(issues: &[Issue]) -> Vec<Rule> {
        issues.iter().map(|i| i.rule).collect()
    }

    #[test]
    fn agreeing_predictions_report_nothing() {
        let issues = run(
            vec![label(0, [10., 10., 50., 50.], 1)],
            vec![pred(0, [12., 11., 51., 52.], 0.9)],
        );
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn finds_an_unlabeled_object_once() {
        let issues = run(
            vec![label(0, [10., 10., 30., 30.], 1)],
            vec![
                pred(0, [11., 10., 30., 31.], 0.9),
                pred(1, [60., 60., 90., 90.], 0.8),
                // The same object predicted as the other class too.
                pred(0, [61., 60., 90., 91.], 0.6),
            ],
        );
        assert_eq!(rules(&issues), vec![Rule::UnlabeledObject]);
        assert!(
            issues[0].message.contains("1 (`dog`)"),
            "{}",
            issues[0].message
        );
        let r = issues[0].region.unwrap();
        assert_eq!((r.class_id, r.x0, r.y1), (1, 0.6, 0.9));
    }

    #[test]
    fn low_confidence_predictions_are_ignored() {
        let issues = run(vec![], vec![pred(1, [60., 60., 90., 90.], 0.3)]);
        assert!(issues.is_empty());
    }

    #[test]
    fn finds_a_wrong_class() {
        let issues = run(
            vec![label(0, [10., 10., 50., 50.], 3)],
            vec![pred(1, [11., 10., 50., 52.], 0.95)],
        );
        assert_eq!(rules(&issues), vec![Rule::WrongClass]);
        assert_eq!(issues[0].line, Some(3));
        assert_eq!(issues[0].annotation, Some(0));
        assert!(issues[0].message.contains("labelled 0 (`cat`)"));
        assert!(issues[0].message.contains("predicts 1 (`dog`)"));
    }

    #[test]
    fn finds_a_misplaced_box() {
        // The label covers only the left half of what the model sees.
        let issues = run(
            vec![label(0, [10., 10., 40., 50.], 1)],
            vec![pred(0, [10., 10., 80., 50.], 0.9)],
        );
        assert_eq!(rules(&issues), vec![Rule::MisplacedBox]);
        assert!(
            issues[0].message.contains("IoU 0.43"),
            "{}",
            issues[0].message
        );
    }

    #[test]
    fn a_prediction_belongs_to_the_label_it_overlaps_most() {
        // Two labelled cats side by side; the dog prediction sits on the second.
        let issues = run(
            vec![
                label(0, [0., 0., 40., 40.], 1),
                label(0, [50., 0., 90., 40.], 2),
            ],
            vec![
                pred(0, [0., 0., 40., 41.], 0.9),
                pred(1, [50., 0., 90., 40.], 0.9),
            ],
        );
        assert_eq!(rules(&issues), vec![Rule::WrongClass]);
        assert_eq!(issues[0].line, Some(2));
    }

    #[test]
    fn crowd_regions_cover_their_objects() {
        let mut crowd = label(0, [0., 0., 100., 100.], 1);
        crowd.crowd = true;
        let issues = run(vec![crowd], vec![pred(0, [10., 10., 20., 20.], 0.9)]);
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn parses_ultralytics_prediction_lines() {
        let p = parse_yolo_line("2 0.5 0.5 0.2 0.4 0.87", None).unwrap();
        assert_eq!((p.class_id, p.confidence), (2, 0.87));
        assert!((p.bbox.x0 - 0.4).abs() < 1e-9 && (p.bbox.y1 - 0.7).abs() < 1e-9);
        assert_eq!(
            parse_yolo_line("1 0.5 0.5 0.2 0.4", None)
                .unwrap()
                .confidence,
            1.0
        );
        let seg = parse_yolo_line("0 0.1 0.2 0.3 0.2 0.3 0.4 0.6", None).unwrap();
        assert_eq!(seg.confidence, 0.6);
        assert!((seg.bbox.x1 - 0.3).abs() < 1e-9 && (seg.bbox.y1 - 0.4).abs() < 1e-9);
        let pose =
            parse_yolo_line("0 0.5 0.5 0.2 0.2 0.5 0.5 2 0.6 0.6 1 0.9", Some((2, 3))).unwrap();
        assert_eq!(pose.confidence, 0.9);
        assert!(parse_yolo_line("0 0.5 0.5 0.2 0.2 1.7", None).is_err());
        assert!(parse_yolo_line("0 0.5 0.5", None).is_err());
    }

    #[test]
    fn maps_result_category_ids_to_class_ids() {
        let rec = |category_id| CocoResult {
            image_id: serde_json::Value::from(1),
            category_id,
            bbox: [0.0; 4],
            score: 1.0,
        };
        let yolo = dataset(vec![]);
        let detect = |ids: &[i64]| {
            let recs: Vec<CocoResult> = ids.iter().map(|&i| rec(i)).collect();
            ClassMap::detect(&yolo, &recs)
        };
        assert_eq!(detect(&[1, 2]), ClassMap::FromOne);
        assert_eq!(detect(&[0, 1]), ClassMap::Same);
        assert_eq!(ClassMap::FromOne.class_id(2), 1);
        assert_eq!(ClassMap::Coco91.class_id(90), 79);
        assert_eq!(ClassMap::Coco91.class_id(27), 24);
        let mut coco = dataset(vec![]);
        coco.format = Format::Coco;
        assert_eq!(ClassMap::detect(&coco, &[rec(3)]), ClassMap::Same);
    }

    #[test]
    fn numeric_names_match_without_leading_zeros() {
        assert_eq!(numeric_key("000000000139").as_deref(), Some("139"));
        assert_eq!(numeric_key("000").as_deref(), Some("0"));
        assert_eq!(numeric_key("img_01"), None);
    }
}
