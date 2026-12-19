//! Fixes for the issues that have one right answer.
//!
//! [`plan`] turns the issues found by [`crate::lint()`] into changes to the
//! label files, and [`apply`] writes them. Three rules are fixed:
//!
//! - `degenerate-box`: the box has no area, so it is removed;
//! - `duplicate-box`: the later copy is removed and the first one kept. A
//!   polygon or pose object is removed only when an earlier one is the same
//!   to the point, since two different shapes can have the same box;
//! - `box-out-of-bounds`: the box is clipped to the image, and so are its
//!   polygon and keypoints. An object with nothing left inside the image is
//!   removed. A box that would lie on another object of its class once
//!   clipped is left alone: it was more likely moved than drawn too large.
//!
//! Everything else in a label file stays as it was: other lines, line endings,
//! the order of JSON keys, and the comments and indentation of an XML file.
//! A COCO file is written back with the same indentation, so numbers that are
//! not changed keep their value but may be spelled differently (`2.50` is
//! written as `2.5`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use roxmltree::{Document, Node};
use serde::Serialize;
use serde_json::Value;

use crate::convert::{clip_ring, ring_area};
use crate::error::{Error, Result};
use crate::model::{Annotation, BBox, Dataset, Format, Item, Shape, Space, display_path};
use crate::report::{Palette, plural};
use crate::rules::{Issue, Rule};

/// The rules [`plan`] can fix.
pub const FIXABLE: [Rule; 4] = [
    Rule::DegenerateBox,
    Rule::DuplicateBox,
    Rule::BoxOutOfBounds,
    Rule::KeypointAtOrigin,
];

/// Version of the JSON written by [`write_json`].
pub const JSON_SCHEMA: u32 = 1;

/// What happens to an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    /// The object is deleted.
    Remove,
    /// The object is clipped to the image.
    Clip,
}

/// One change to one object.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Change {
    /// The rule whose issue this fixes.
    pub rule: Rule,
    /// What is done to the object.
    pub action: Action,
    /// The issue's message.
    pub message: String,
    /// The image the object belongs to.
    pub image: String,
    /// The object's 0-based index among the image's objects, as in the lint
    /// report and `labelint show`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation: Option<usize>,
    /// 1-based line in the label file (YOLO, VOC).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    /// The annotation id (COCO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation_id: Option<i64>,
    /// The object before the change: the YOLO line, or the box as
    /// `[x, y, width, height]` (COCO) or `[xmin, ymin, xmax, ymax]` (VOC).
    pub before: String,
    /// The object after a clip, written like `before`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// The object's number in its file (COCO id, VOC object index + 1).
    #[serde(skip)]
    source: Option<i64>,
    #[serde(skip)]
    edit: Edit,
}

/// How a file is changed for one object.
#[derive(Debug, Clone, PartialEq)]
enum Edit {
    /// Delete the object.
    Remove,
    /// Replace a YOLO line with this text.
    Line(String),
    /// Clip a COCO annotation (box, polygons, keypoints) to an image this size.
    CocoClip { width: f64, height: f64 },
    /// Write these VOC corners.
    VocBox([f64; 4]),
}

/// The changes to one label file.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FileFix {
    /// The file, as displayed.
    pub file: String,
    /// The changes, in file order.
    pub changes: Vec<Change>,
    #[serde(skip)]
    path: PathBuf,
    #[serde(skip)]
    format: Format,
}

/// An issue that a fixable rule found but that cannot be fixed safely.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Skipped {
    /// The rule.
    pub rule: Rule,
    /// The label file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// The line in it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    /// Why it was not fixed.
    pub reason: String,
}

/// The changes [`apply`] would make.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Plan {
    /// The files to change, sorted by path.
    pub files: Vec<FileFix>,
    /// Issues left alone.
    pub skipped: Vec<Skipped>,
    /// Issues of the other rules, counted by rule: deciding how to fix them
    /// takes a person, or an agent that looks at the images.
    pub manual: BTreeMap<Rule, usize>,
    #[serde(skip)]
    root: PathBuf,
}

impl Plan {
    /// Every change, file by file.
    pub fn changes(&self) -> impl Iterator<Item = &Change> {
        self.files.iter().flat_map(|f| &f.changes)
    }

    /// The number of objects changed with `action`.
    pub fn count(&self, action: Action) -> usize {
        self.changes().filter(|c| c.action == action).count()
    }

    /// Whether there is nothing to change.
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

/// Plans the fixes for the `issues` of `ds` whose rule is in `rules`.
///
/// `ds` should be loaded with
/// [`LoadOptions::geometry`](crate::LoadOptions::geometry), so that polygons
/// and keypoints are clipped along with their box, and linted with image
/// probing, so that boxes can be clipped to the real image size. Issues of
/// other rules are only counted, in [`Plan::manual`].
pub fn plan(ds: &Dataset, issues: &[Issue], rules: &[Rule]) -> Plan {
    let mut out = Plan {
        root: ds.root.clone(),
        ..Plan::default()
    };
    for issue in issues {
        if !(rules.contains(&issue.rule) && FIXABLE.contains(&issue.rule)) {
            *out.manual.entry(issue.rule).or_default() += 1;
        }
    }
    let upgrade_kpt = rules.contains(&Rule::KeypointAtOrigin)
        && ds.format == Format::Yolo
        && matches!(ds.kpt_shape, Some((_, 2)))
        && issues.iter().any(|i| i.rule == Rule::KeypointAtOrigin);

    // One action per object: removing it wins over clipping it.
    let mut wanted: BTreeMap<(usize, usize), &Issue> = BTreeMap::new();
    for issue in issues
        .iter()
        .filter(|i| rules.contains(&i.rule) && FIXABLE.contains(&i.rule))
    {
        if issue.rule == Rule::KeypointAtOrigin && !upgrade_kpt {
            let reason = if ds.format == Format::Coco
                || (ds.format == Format::Yolo && ds.kpt_shape.is_some_and(|(_, d)| d == 3))
            {
                "the keypoint already has a visibility value, so whether it is missing or at (0, 0) is a judgement call; look at the image"
            } else {
                "only YOLO pose datasets with kpt_shape: [k, 2] are rewritten to 3 values per keypoint"
            };
            out.skipped.push(skip(issue, reason));
            continue;
        }
        let (Some(item), Some(ann)) = (issue.item, issue.annotation) else {
            out.skipped
                .push(skip(issue, "the issue does not name one object"));
            continue;
        };
        let slot = wanted.entry((item, ann)).or_insert(issue);
        if action_of(slot.rule) == Action::Clip && action_of(issue.rule) == Action::Remove {
            *slot = issue;
        }
    }

    if upgrade_kpt {
        for (i, item) in ds.items.iter().enumerate() {
            for (k, ann) in item.annotations.iter().enumerate() {
                if ann.shape != Shape::Keypoints {
                    continue;
                }
                if let Some(first) = issues.iter().find(|iss| {
                    iss.rule == Rule::KeypointAtOrigin
                        && iss.item == Some(i)
                        && iss.annotation == Some(k)
                }) {
                    wanted.entry((i, k)).or_insert(first);
                } else if !wanted.contains_key(&(i, k))
                    && let Some(first) =
                        issues.iter().find(|iss| iss.rule == Rule::KeypointAtOrigin)
                {
                    wanted.insert((i, k), first);
                }
            }
        }
    }

    let mut files: BTreeMap<PathBuf, FileFix> = BTreeMap::new();
    let mut texts: HashMap<PathBuf, Option<Vec<String>>> = HashMap::new();
    for ((i, k), issue) in wanted {
        let Some((item, ann)) = ds
            .items
            .get(i)
            .and_then(|item| Some((item, item.annotations.get(k)?)))
        else {
            out.skipped
                .push(skip(issue, "the object is not in the dataset"));
            continue;
        };
        let Some(path) = item.label_path.clone() else {
            out.skipped
                .push(skip(issue, "the object has no label file"));
            continue;
        };
        if issue.rule == Rule::DuplicateBox && !has_copy(item, k) {
            out.skipped.push(skip(
                issue,
                "the boxes match but the polygons or keypoints differ, so which one to keep is a judgement call; look at the image",
            ));
            continue;
        }
        if action_of(issue.rule) == Action::Clip
            && let Some((other, iou)) = clip_lands_on(item, k)
        {
            out.skipped.push(skip(
                issue,
                &format!(
                    "clipped, the box would lie on object {other} of the same class (IoU {iou:.2}), so it is more likely shifted than too large and clipping would hide that; look at the image"
                ),
            ));
            continue;
        }
        let change = match ds.format {
            Format::Yolo => {
                let lines = texts
                    .entry(path.clone())
                    .or_insert_with(|| read_lines(&path))
                    .as_deref();
                yolo_change(ds, item, ann, issue, lines, upgrade_kpt, k)
            }
            Format::Coco => coco_change(item, ann, issue),
            Format::Voc => voc_change(item, ann, issue),
            // Classification datasets have no objects, so no box issues.
            Format::ImageFolder => Ok(None),
            Format::Cvat | Format::LabelStudio => Err(String::from(
                "labelint does not change the files of annotation tools; correct it there and export again",
            )),
            Format::Mot => Err(String::from(
                "labelint does not change MOT files; correct the line of gt.txt",
            )),
        };
        match change {
            Ok(Some(change)) => files
                .entry(path.clone())
                .or_insert_with(|| FileFix {
                    file: display_path(&path),
                    changes: Vec::new(),
                    path,
                    format: ds.format,
                })
                .changes
                .push(change),
            Ok(None) => {}
            Err(reason) => out.skipped.push(skip(issue, &reason)),
        }
    }
    if upgrade_kpt {
        plan_kpt_shape_yaml(ds, &mut files, &mut out.skipped);
    }
    for f in files.values_mut() {
        f.changes.sort_by_key(|c| (c.line, c.source));
        // An image listed in two splits shares its label file.
        f.changes.dedup_by_key(|c| (c.line, c.source));
    }
    out.files = files.into_values().collect();
    out
}

/// Whether removing object `k` as a duplicate loses nothing: it is a box, or
/// an earlier object of its class has the same polygon or keypoints.
fn has_copy(item: &Item, k: usize) -> bool {
    let b = &item.annotations[k];
    if b.shape == Shape::Box {
        return true;
    }
    let Some(gb) = &b.geometry else {
        return false;
    };
    let close = |x: &[f64], y: &[f64]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| (p - q).abs() < 1e-9)
    };
    item.annotations[..k].iter().any(|a| {
        a.class_id == b.class_id
            && a.shape == b.shape
            && a.geometry.as_ref().is_some_and(|ga| {
                ga.polygons.len() == gb.polygons.len()
                    && ga
                        .polygons
                        .iter()
                        .zip(&gb.polygons)
                        .all(|(p, q)| close(p, q))
                    && ga.keypoints.len() == gb.keypoints.len()
                    && ga
                        .keypoints
                        .iter()
                        .zip(&gb.keypoints)
                        .all(|(p, q)| close(p, q))
            })
    })
}

fn action_of(rule: Rule) -> Action {
    match rule {
        Rule::BoxOutOfBounds | Rule::KeypointAtOrigin => Action::Clip,
        _ => Action::Remove,
    }
}

fn skip(issue: &Issue, reason: &str) -> Skipped {
    Skipped {
        rule: issue.rule,
        file: issue.file.clone(),
        line: issue.line,
        reason: reason.to_string(),
    }
}

fn read_lines(path: &Path) -> Option<Vec<String>> {
    let text = fs::read_to_string(path).ok()?;
    let body = text.trim_start_matches('\u{feff}');
    Some(body.lines().map(|l| l.trim().to_string()).collect())
}

fn new_change(issue: &Issue, item: &Item, action: Action, before: String, edit: Edit) -> Change {
    Change {
        rule: issue.rule,
        action,
        message: issue.message.clone(),
        image: item.image_display(),
        annotation: issue.annotation,
        line: issue.line,
        annotation_id: None,
        before,
        after: None,
        source: None,
        edit,
    }
}

fn yolo_change(
    ds: &Dataset,
    item: &Item,
    ann: &Annotation,
    issue: &Issue,
    lines: Option<&[String]>,
    upgrade_kpt: bool,
    ann_index: usize,
) -> std::result::Result<Option<Change>, String> {
    let lines = lines.ok_or("the label file cannot be read")?;
    let line_no = ann.line.ok_or("the object has no line number")?;
    let text = lines
        .get(line_no.wrapping_sub(1))
        .ok_or("the label file has fewer lines than when it was read")?;
    if action_of(issue.rule) == Action::Remove {
        return Ok(Some(new_change(
            issue,
            item,
            Action::Remove,
            text.clone(),
            Edit::Remove,
        )));
    }
    let dims = ds.kpt_shape.map(|(_, d)| d);
    Ok(match clip_yolo_line(text, ann.shape, dims, upgrade_kpt) {
        None => Some(new_change(
            issue,
            item,
            Action::Remove,
            text.clone(),
            Edit::Remove,
        )),
        Some(new) if new == *text => None,
        Some(new) => {
            let mut c = new_change(
                issue,
                item,
                Action::Clip,
                text.clone(),
                Edit::Line(new.clone()),
            );
            c.annotation = Some(ann_index);
            c.line = Some(line_no);
            if upgrade_kpt && issue.rule == Rule::KeypointAtOrigin && issue.line != Some(line_no) {
                let k = ds.kpt_shape.map_or(0, |(k, _)| k);
                c.message = format!("write 3 values per keypoint for `kpt_shape: [{k}, 3]`");
            }
            c.after = Some(new);
            Some(c)
        }
    })
}

/// The YOLO line clipped to the image, or `None` when nothing of the object
/// is left inside it. Values that do not change keep their spelling.
fn clip_yolo_line(
    line: &str,
    shape: Shape,
    kpt_dims: Option<usize>,
    upgrade_kpt: bool,
) -> Option<String> {
    let mut tokens: Vec<String> = line.split_whitespace().map(str::to_string).collect();
    let values: Vec<f64> = tokens
        .iter()
        .skip(1)
        .map(|t| t.parse().unwrap_or(0.0))
        .collect();
    match shape {
        Shape::Polygon | Shape::OrientedBox => {
            let ring = clip_ring(&values, 1.0, 1.0);
            if ring == values {
                return Some(tokens.join(" "));
            }
            if ring.len() < 6 || ring_area(&ring) < 1e-12 {
                return None;
            }
            tokens.truncate(1);
            tokens.extend(ring.iter().map(|&v| num(v)));
        }
        Shape::Box | Shape::Keypoints => {
            if values.len() < 4 {
                return Some(tokens.join(" "));
            }
            for axis in 0..2 {
                let (c, s) = (values[axis], values[axis + 2]);
                let (a, b) = (c - s / 2.0, c + s / 2.0);
                let (na, nb) = (a.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
                if (na, nb) == (a, b) {
                    continue;
                }
                if nb - na < 1e-6 {
                    return None;
                }
                tokens[1 + axis] = num((na + nb) / 2.0);
                tokens[3 + axis] = num(nb - na);
            }
            if let (Shape::Keypoints, Some(d)) = (shape, kpt_dims) {
                for (k, p) in values[4..].chunks(d).enumerate() {
                    let labelled = match p.get(2) {
                        Some(&v) => v > 0.0,
                        None => !(p[0] == 0.0 && p[1] == 0.0),
                    };
                    let inside = (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]);
                    if labelled && !inside {
                        for j in 0..p.len() {
                            tokens[5 + k * d + j] = String::from("0");
                        }
                    }
                }
                if upgrade_kpt && d == 2 {
                    upgrade_pose_tokens(&mut tokens);
                }
            }
        }
    }
    Some(tokens.join(" "))
}

fn upgrade_pose_tokens(tokens: &mut Vec<String>) {
    if tokens.len() <= 5 {
        return;
    }
    let mut out = Vec::with_capacity(5 + (tokens.len() - 5) / 2 * 3);
    out.extend_from_slice(&tokens[..5]);
    for pair in tokens[5..].chunks(2) {
        if pair.len() < 2 {
            out.extend_from_slice(pair);
            continue;
        }
        let is_origin =
            pair[0].parse::<f64>().ok() == Some(0.0) && pair[1].parse::<f64>().ok() == Some(0.0);
        if is_origin {
            out.push(String::from("0"));
            out.push(String::from("0"));
            out.push(String::from("0"));
        } else {
            out.push(pair[0].clone());
            out.push(pair[1].clone());
            out.push(String::from("2"));
        }
    }
    *tokens = out;
}

fn plan_kpt_shape_yaml(
    ds: &Dataset,
    files: &mut BTreeMap<PathBuf, FileFix>,
    skipped: &mut Vec<Skipped>,
) {
    let yaml_path = if ds.root.is_file() {
        Some(ds.root.clone())
    } else {
        crate::io::yolo::find_data_yaml(&ds.root)
    };
    let Some(path) = yaml_path else {
        return;
    };
    let Ok(text) = fs::read_to_string(&path) else {
        skipped.push(Skipped {
            rule: Rule::KeypointAtOrigin,
            file: Some(display_path(&path)),
            line: None,
            reason: String::from("data.yaml cannot be read"),
        });
        return;
    };
    let body = text.trim_start_matches('\u{feff}');
    for (i, piece) in body.split_inclusive('\n').enumerate() {
        let content = piece.strip_suffix('\n').unwrap_or(piece);
        let content = content.strip_suffix('\r').unwrap_or(content);
        if let Some(new_line) = rewrite_kpt_shape_line(content) {
            let k = ds.kpt_shape.map_or(0, |(k, _)| k);
            let disp = display_path(&path);
            files
                .entry(path.clone())
                .or_insert_with(|| FileFix {
                    file: disp.clone(),
                    changes: Vec::new(),
                    path,
                    format: Format::Yolo,
                })
                .changes
                .push(Change {
                    rule: Rule::KeypointAtOrigin,
                    action: Action::Clip,
                    message: format!("change `kpt_shape` from [{k}, 2] to [{k}, 3]"),
                    image: disp,
                    annotation: None,
                    line: Some(i + 1),
                    annotation_id: None,
                    before: content.trim().to_string(),
                    after: Some(new_line.trim().to_string()),
                    source: None,
                    edit: Edit::Line(new_line),
                });
            return;
        }
    }
}

fn rewrite_kpt_shape_line(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("kpt_shape:")?;
    let open = rest.find('[')?;
    let close = rest[open..].find(']')? + open;
    let inside = &rest[open + 1..close];
    let (first, second) = inside.split_once(',')?;
    if second.trim() != "2" {
        return None;
    }
    let replaced_second = second.replacen('2', "3", 1);
    let prefix_len = line.len() - trimmed.len() + "kpt_shape:".len() + open + 1;
    let suffix_start = prefix_len + first.len() + 1 + second.len();
    Some(format!(
        "{}{first},{replaced_second}{}",
        &line[..prefix_len],
        &line[suffix_start..]
    ))
}

/// The image size to clip to; unknown sides do not limit the box.
fn bounds(item: &Item, ann: &Annotation) -> (f64, f64) {
    match (ann.space, item.size()) {
        (Space::Normalized, _) => (1.0, 1.0),
        (Space::Pixel, Some((w, h))) => (f64::from(w), f64::from(h)),
        (Space::Pixel, None) => (f64::INFINITY, f64::INFINITY),
    }
}

/// Refuses to clip a box to an image whose size differs from the one the
/// annotation gives: the image was most likely resized or rotated after
/// labelling, so the box fits the old size and clipping would cut it.
fn check_size(item: &Item, issue: &Issue) -> std::result::Result<(), String> {
    match (item.declared_size, item.actual_size) {
        (Some(d), Some(a)) if d != a && action_of(issue.rule) == Action::Clip => Err(format!(
            "the annotation says the image is {}x{} but it is {}x{} (size-mismatch); fix that first, since the box may fit the size in the annotation",
            d.0, d.1, a.0, a.1
        )),
        _ => Ok(()),
    }
}

/// The object of the same class that object `k` would cover once clipped,
/// with the IoU, when it covers one by half or more. A box that sticks out of
/// the image and lands on another object when clipped was most likely moved
/// from where it belongs (a Gemini agent found one such box, which clipping
/// had turned into a box that lints clean but labels the wrong object).
fn clip_lands_on(item: &Item, k: usize) -> Option<(usize, f64)> {
    let a = &item.annotations[k];
    let (w, h) = bounds(item, a);
    let clipped = clip_box(&a.bbox, w, h)?;
    item.annotations
        .iter()
        .enumerate()
        .filter(|&(j, b)| j != k && b.class_id == a.class_id && b.space == a.space)
        .map(|(j, b)| (j, clipped.iou(&b.bbox)))
        .filter(|&(_, iou)| iou >= 0.5)
        .max_by(|x, y| x.1.total_cmp(&y.1))
}

/// The box clipped to `w` x `h`, or `None` when nothing is left inside.
fn clip_box(b: &BBox, w: f64, h: f64) -> Option<BBox> {
    let c = b.clip(w, h);
    (c.width() > 0.0 && c.height() > 0.0).then_some(c)
}

fn coco_change(
    item: &Item,
    ann: &Annotation,
    issue: &Issue,
) -> std::result::Result<Option<Change>, String> {
    let id = ann
        .source_id
        .ok_or("the annotation has no numeric `id`, so it cannot be found again")?;
    check_size(item, issue)?;
    let b = ann.bbox;
    let xywh = |b: &BBox| list(&[b.x0, b.y0, b.width(), b.height()]);
    let (w, h) = bounds(item, ann);
    let clipped = clip_box(&b, w, h).filter(|_| {
        // A polygon with nothing left inside the image is removed too.
        ann.shape != Shape::Polygon
            || ann.geometry.as_ref().is_none_or(|g| {
                g.polygons.iter().any(|r| {
                    let c = clip_ring(r, w, h);
                    c.len() >= 6 && ring_area(&c) > 1e-9
                })
            })
    });
    let mut change = match (action_of(issue.rule), clipped) {
        (Action::Clip, Some(c)) => {
            let mut change = new_change(
                issue,
                item,
                Action::Clip,
                xywh(&b),
                Edit::CocoClip {
                    width: w,
                    height: h,
                },
            );
            change.after = Some(xywh(&c));
            change
        }
        _ => new_change(issue, item, Action::Remove, xywh(&b), Edit::Remove),
    };
    change.annotation_id = Some(id);
    change.source = Some(id);
    Ok(Some(change))
}

fn voc_change(
    item: &Item,
    ann: &Annotation,
    issue: &Issue,
) -> std::result::Result<Option<Change>, String> {
    let index = ann.source_id.ok_or("the object has no index")?;
    check_size(item, issue)?;
    let b = ann.bbox;
    let corners = |b: &BBox| list(&[b.x0, b.y0, b.x1, b.y1]);
    let (w, h) = bounds(item, ann);
    let mut change = match (action_of(issue.rule), clip_box(&b, w, h)) {
        (Action::Clip, Some(c)) => {
            let mut change = new_change(
                issue,
                item,
                Action::Clip,
                corners(&b),
                Edit::VocBox([c.x0, c.y0, c.x1, c.y1]),
            );
            change.after = Some(corners(&c));
            change
        }
        _ => new_change(issue, item, Action::Remove, corners(&b), Edit::Remove),
    };
    change.source = Some(index);
    Ok(Some(change))
}

/// Formats a value with at most six decimals and no trailing zeros.
fn num(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" || s.is_empty() {
        String::from("0")
    } else {
        s.to_string()
    }
}

fn list(values: &[f64]) -> String {
    let parts: Vec<String> = values.iter().map(|&v| num(v)).collect();
    format!("[{}]", parts.join(", "))
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// What [`apply`] did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Applied {
    /// Files written.
    pub files: usize,
    /// Objects changed.
    pub changes: usize,
    /// Changes that could not be made after all, for example because the
    /// file changed after it was read.
    pub skipped: Vec<Skipped>,
}

fn rewrite_file(f: &FileFix) -> Result<(String, String, usize, Vec<Skipped>)> {
    let text = fs::read_to_string(&f.path).map_err(|e| Error::io(&f.path, e))?;
    let mut skipped = Vec::new();
    let (new, changed) = match f.format {
        Format::Yolo => rewrite_yolo(&text, f, &mut skipped),
        Format::Coco => rewrite_coco(&text, f, &mut skipped)?,
        Format::Voc => rewrite_voc(&text, f, &mut skipped)?,
        Format::ImageFolder | Format::Cvat | Format::LabelStudio | Format::Mot => (text.clone(), 0),
    };
    Ok((text, new, changed, skipped))
}

/// Writes the changes of `plan` to the label files.
///
/// Each file is written to a temporary file next to it and then renamed over
/// it, so an interrupted run leaves either the old or the new file.
pub fn apply(plan: &Plan) -> Result<Applied> {
    let mut done = Applied::default();
    for f in &plan.files {
        let (text, new, changed, skipped) = rewrite_file(f)?;
        done.skipped.extend(skipped);
        if changed > 0 && new != text {
            write_atomic(&f.path, &new)?;
            done.files += 1;
            done.changes += changed;
        }
    }
    Ok(done)
}

/// Writes the planned rewrites of `plan` as a unified diff without modifying
/// any files. Returns any changes that could not be rewritten.
pub fn write_diff(w: &mut dyn Write, plan: &Plan, p: &Palette) -> Result<Vec<Skipped>> {
    let mut all_skipped = Vec::new();
    for f in &plan.files {
        let (old, new, changed, skipped) = rewrite_file(f)?;
        all_skipped.extend(skipped);
        if changed == 0 || new == old {
            continue;
        }
        let rel = diff_path(&f.path, &plan.root, &f.file);
        write_file_diff(w, &rel, &old, &new, p).map_err(|e| Error::io(&f.path, e))?;
    }
    Ok(all_skipped)
}

/// A concise one-line summary of `plan` for `stderr` when `--diff` runs.
pub fn diff_summary(plan: &Plan, extra_skipped: usize) -> String {
    let skipped = plan.skipped.len() + extra_skipped;
    let manual: usize = plan.manual.values().sum();
    let mut out = if plan.is_empty() {
        String::from("Nothing to fix")
    } else {
        format!(
            "Would fix {} in {} ({} clipped, {} removed)",
            plural(plan.changes().count(), "object", "objects"),
            plural(plan.files.len(), "file", "files"),
            plan.count(Action::Clip),
            plan.count(Action::Remove),
        )
    };
    if skipped > 0 {
        out.push_str(&format!("; {skipped} skipped"));
    }
    if manual > 0 {
        out.push_str(&format!("; {manual} manual"));
    }
    out.push('.');
    out
}

fn diff_path(path: &Path, root: &Path, fallback: &str) -> String {
    if !root.as_os_str().is_empty() {
        if let Ok(rel) = path.strip_prefix(root) {
            return display_path(rel);
        }
        if let (Ok(abs_path), Ok(abs_root)) = (std::path::absolute(path), std::path::absolute(root))
            && let Ok(rel) = abs_path.strip_prefix(&abs_root)
        {
            return display_path(rel);
        }
    }
    fallback.to_string()
}

fn not_done(f: &FileFix, c: &Change, reason: &str) -> Skipped {
    Skipped {
        rule: c.rule,
        file: Some(f.file.clone()),
        line: c.line,
        reason: reason.to_string(),
    }
}

fn rewrite_yolo(text: &str, f: &FileFix, skipped: &mut Vec<Skipped>) -> (String, usize) {
    let body = text.trim_start_matches('\u{feff}');
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..text.len() - body.len()]);
    let by_line: HashMap<usize, &Change> = f
        .changes
        .iter()
        .filter_map(|c| Some((c.line?, c)))
        .collect();
    let mut changed = 0;
    // `split_inclusive` yields the lines `str::lines` numbers, with their ends.
    for (i, piece) in body.split_inclusive('\n').enumerate() {
        let content = piece.strip_suffix('\n').unwrap_or(piece);
        let content = content.strip_suffix('\r').unwrap_or(content);
        let ending = &piece[content.len()..];
        let Some(c) = by_line.get(&(i + 1)) else {
            out.push_str(piece);
            continue;
        };
        if content.trim() != c.before {
            skipped.push(not_done(f, c, "the line changed after it was read"));
            out.push_str(piece);
            continue;
        }
        changed += 1;
        if let Edit::Line(new) = &c.edit {
            out.push_str(new);
            out.push_str(ending);
        }
    }
    (out, changed)
}

fn rewrite_coco(text: &str, f: &FileFix, skipped: &mut Vec<Skipped>) -> Result<(String, usize)> {
    let mut doc: Value = serde_json::from_str(text).map_err(|e| Error::Json {
        path: f.path.clone(),
        source: e,
    })?;
    let Some(anns) = doc.get_mut("annotations").and_then(Value::as_array_mut) else {
        return Err(Error::Invalid(format!(
            "{}: no `annotations` list",
            f.path.display()
        )));
    };
    let mut index: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, a) in anns.iter().enumerate() {
        if let Some(id) = a.get("id").and_then(Value::as_i64) {
            index.entry(id).or_default().push(i);
        }
    }
    let mut remove = vec![false; anns.len()];
    let mut changed = 0;
    for c in &f.changes {
        let found = c.source.and_then(|id| index.get(&id)).map(Vec::as_slice);
        let i = match found {
            Some(&[i]) => i,
            Some(_) => {
                skipped.push(not_done(f, c, "more than one annotation has this id"));
                continue;
            }
            None => {
                skipped.push(not_done(f, c, "the annotation is no longer in the file"));
                continue;
            }
        };
        changed += 1;
        match c.edit {
            Edit::CocoClip { width, height } => clip_coco(&mut anns[i], width, height),
            _ => remove[i] = true,
        }
    }
    let mut k = 0;
    anns.retain(|_| {
        k += 1;
        !remove[k - 1]
    });
    Ok((json_like(&doc, text), changed))
}

/// Clips a COCO annotation's box, polygons and keypoints to `w` x `h`, and
/// updates `area` and `num_keypoints` to match.
fn clip_coco(a: &mut Value, w: f64, h: f64) {
    let crowd = match a.get("iscrowd") {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        _ => false,
    };
    let mut box_area = None;
    if let Some(bbox) = a.get_mut("bbox").and_then(Value::as_array_mut)
        && bbox.len() == 4
        && let Some(v) = bbox.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>()
    {
        let ints = bbox.iter().all(|n| n.is_i64() || n.is_u64());
        let (x, bw) = clip_span(v[0], v[2], w);
        let (y, bh) = clip_span(v[1], v[3], h);
        for (slot, (old, new)) in bbox.iter_mut().zip(v.iter().zip([x, y, bw, bh])) {
            if *old != new {
                *slot = json_num(new, ints);
            }
        }
        box_area = Some(bw * bh);
    }
    let mut poly_area = None;
    if !crowd && let Some(Value::Array(rings)) = a.get_mut("segmentation") {
        let mut area = 0.0;
        let mut kept = Vec::with_capacity(rings.len());
        for ring in rings.drain(..) {
            let Some(values) = ring.as_array() else {
                kept.push(ring);
                continue;
            };
            let ints = values.iter().all(|n| n.is_i64() || n.is_u64());
            let Some(pts) = values
                .iter()
                .map(Value::as_f64)
                .collect::<Option<Vec<f64>>>()
            else {
                kept.push(ring);
                continue;
            };
            let clipped = clip_ring(&pts, w, h);
            if clipped == pts {
                area += ring_area(&pts);
                kept.push(ring);
            } else if clipped.len() >= 6 && ring_area(&clipped) > 1e-9 {
                area += ring_area(&clipped);
                kept.push(Value::Array(
                    clipped.iter().map(|&p| json_num(p, ints)).collect(),
                ));
            }
        }
        *rings = kept;
        poly_area = (!rings.is_empty()).then_some(area);
    }
    if let Some(points) = a.get_mut("keypoints").and_then(Value::as_array_mut) {
        let mut labelled = 0;
        for p in points.chunks_mut(3) {
            let v: Vec<f64> = p.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
            if v.len() < 3 || v[2] <= 0.0 {
                continue;
            }
            if (0.0..=w).contains(&v[0]) && (0.0..=h).contains(&v[1]) {
                labelled += 1;
            } else {
                for x in p.iter_mut() {
                    *x = Value::from(0);
                }
            }
        }
        if let Some(obj) = a.as_object_mut()
            && obj.contains_key("num_keypoints")
        {
            obj.insert(String::from("num_keypoints"), Value::from(labelled));
        }
    }
    if !crowd
        && let Some(area) = poly_area.or(box_area)
        && let Some(slot) = a.get_mut("area")
    {
        let int = slot.is_i64() || slot.is_u64();
        *slot = json_num(round6(area), int);
    }
}

/// Clips the span starting at `x` with length `len` to `[0, max]`, returning
/// the new start and length. An unchanged span is returned exactly.
fn clip_span(x: f64, len: f64, max: f64) -> (f64, f64) {
    let (a, b) = (x, x + len);
    let (na, nb) = (a.clamp(0.0, max), b.clamp(0.0, max));
    if (na, nb) == (a, b) {
        (x, len)
    } else {
        (round6(na), round6(nb - na))
    }
}

fn json_num(v: f64, int: bool) -> Value {
    if int && v.fract() == 0.0 && v.abs() < 9e15 {
        Value::from(v as i64)
    } else {
        Value::from(round6(v))
    }
}

/// Serializes `doc` the way `original` is written: indented with the same
/// characters, or on one line with or without a space after `,` and `:` (as
/// Python's `json.dump` and most other writers do), with non-ASCII characters
/// escaped when the original has none, and with the same line endings.
fn json_like(doc: &Value, original: &str) -> String {
    use serde_json::ser::{CompactFormatter, PrettyFormatter};
    let ascii = original.is_ascii();
    let mut buf = Vec::new();
    let written = match indent_of(original) {
        Some(indent) => write_with(
            &mut buf,
            doc,
            Like {
                inner: PrettyFormatter::with_indent(indent.as_bytes()),
                ascii,
            },
        ),
        None if spaced(original) => write_with(
            &mut buf,
            doc,
            Like {
                inner: Spaced,
                ascii,
            },
        ),
        None => write_with(
            &mut buf,
            doc,
            Like {
                inner: CompactFormatter,
                ascii,
            },
        ),
    };
    if written.is_err() {
        return String::new();
    }
    let mut out = String::from_utf8(buf).unwrap_or_default();
    if original.contains("\r\n") {
        out = out.replace('\n', "\r\n");
    }
    if original.ends_with("\r\n") {
        out.push_str("\r\n");
    } else if original.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn write_with<F: serde_json::ser::Formatter>(
    buf: &mut Vec<u8>,
    doc: &Value,
    fmt: F,
) -> serde_json::Result<()> {
    let mut ser = serde_json::Serializer::with_formatter(buf, fmt);
    doc.serialize(&mut ser)
}

/// The indentation of a pretty-printed JSON object, or `None` for one on a
/// single line.
fn indent_of(text: &str) -> Option<String> {
    let body = text
        .trim_start_matches('\u{feff}')
        .trim_start()
        .strip_prefix('{')?;
    let newline = body.find('\n')?;
    if body.find('"').is_some_and(|q| q < newline) {
        return None;
    }
    let indent: String = body[newline + 1..]
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .collect();
    (!indent.is_empty()).then_some(indent)
}

/// Whether a JSON object on one line puts a space after its first key's `:`.
fn spaced(text: &str) -> bool {
    let Some(body) = text
        .trim_start_matches('\u{feff}')
        .trim_start()
        .strip_prefix('{')
        .and_then(|b| b.trim_start().strip_prefix('"'))
    else {
        return false;
    };
    let mut escaped = false;
    for (i, c) in body.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return body[i + 1..].starts_with(": "),
            _ => {}
        }
    }
    false
}

/// One line with `, ` and `: ` between values.
struct Spaced;

impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

/// A formatter that can also escape every non-ASCII character as `\uXXXX`.
struct Like<F> {
    inner: F,
    ascii: bool,
}

impl<F: serde_json::ser::Formatter> serde_json::ser::Formatter for Like<F> {
    fn begin_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.begin_array(w)
    }

    fn end_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_array(w)
    }

    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.inner.begin_array_value(w, first)
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_array_value(w)
    }

    fn begin_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.begin_object(w)
    }

    fn end_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_object(w)
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.inner.begin_object_key(w, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.begin_object_value(w)
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_object_value(w)
    }

    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        w: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        if !self.ascii || fragment.is_ascii() {
            return w.write_all(fragment.as_bytes());
        }
        let mut units = [0u16; 2];
        for c in fragment.chars() {
            if c.is_ascii() {
                w.write_all(&[c as u8])?;
            } else {
                for u in c.encode_utf16(&mut units) {
                    write!(w, "\\u{u:04x}")?;
                }
            }
        }
        Ok(())
    }
}

fn rewrite_voc(text: &str, f: &FileFix, skipped: &mut Vec<Skipped>) -> Result<(String, usize)> {
    let doc = Document::parse(text)
        .map_err(|e| Error::Invalid(format!("{}: invalid XML: {e}", f.path.display())))?;
    let objects: Vec<Node> = doc
        .root_element()
        .children()
        .filter(|n| n.has_tag_name("object"))
        .collect();
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    let mut changed = 0;
    for c in &f.changes {
        let obj = c
            .source
            .and_then(|n| usize::try_from(n - 1).ok())
            .and_then(|k| objects.get(k));
        let Some(obj) = obj else {
            skipped.push(not_done(f, c, "the object is no longer in the file"));
            continue;
        };
        match &c.edit {
            Edit::VocBox(corners) => {
                let Some(bndbox) = obj.children().find(|n| n.has_tag_name("bndbox")) else {
                    skipped.push(not_done(f, c, "the object has no <bndbox>"));
                    continue;
                };
                for (name, &value) in ["xmin", "ymin", "xmax", "ymax"].iter().zip(corners) {
                    let Some(el) = bndbox.children().find(|n| n.has_tag_name(*name)) else {
                        continue;
                    };
                    let old = el.text().map(str::trim).unwrap_or_default();
                    if old.parse::<f64>().ok() == Some(value) {
                        continue;
                    }
                    let new = if value.fract() == 0.0 {
                        format!("{}", value as i64)
                    } else {
                        num(value)
                    };
                    edits.push((el.range(), format!("<{name}>{new}</{name}>")));
                }
            }
            _ => edits.push((whole_lines(text, obj.range()), String::new())),
        }
        changed += 1;
    }
    edits.sort_by_key(|(r, _)| std::cmp::Reverse(r.start));
    let mut out = text.to_string();
    for (range, new) in edits {
        out.replace_range(range, &new);
    }
    Ok((out, changed))
}

/// Widens `range` to whole lines when nothing else shares them: the
/// indentation before it and the line end after it.
fn whole_lines(text: &str, range: Range<usize>) -> Range<usize> {
    let before = &text[..range.start];
    let indent = before.len() - before.trim_end_matches([' ', '\t']).len();
    let start = range.start - indent;
    if start > 0 && !text[..start].ends_with('\n') {
        return range;
    }
    let after = &text[range.end..];
    let trailing = after.len() - after.trim_start_matches([' ', '\t']).len();
    let rest = &after[trailing..];
    let end = if rest.starts_with("\r\n") {
        range.end + trailing + 2
    } else if rest.starts_with('\n') {
        range.end + trailing + 1
    } else if rest.is_empty() {
        range.end + trailing
    } else {
        return range;
    };
    start..end
}

fn write_atomic(path: &Path, text: &str) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.labelint-tmp"));
    fs::write(&tmp, text).map_err(|e| Error::io(&tmp, e))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Error::io(path, e)
    })
}

/// Writes `plan` for people: each change with the lines or boxes before and
/// after it. `applied` is what [`apply`] did, if it ran.
pub fn write_text(
    w: &mut dyn Write,
    plan: &Plan,
    applied: Option<&Applied>,
    p: &Palette,
) -> io::Result<()> {
    let (bold, arrow) = (p.bold, p.arrow);
    for f in &plan.files {
        for c in &f.changes {
            let (s, verb) = match c.action {
                Action::Remove => (p.error, "remove"),
                Action::Clip => (p.warning, "clip"),
            };
            writeln!(w, "{s}{verb}[{}]{s:#}{bold}: {}{bold:#}", c.rule, c.message)?;
            match c.line {
                Some(line) => writeln!(w, "  {arrow}-->{arrow:#} {}:{line}", f.file)?,
                None => writeln!(w, "  {arrow}-->{arrow:#} {}", f.file)?,
            }
            let (minus, plus) = (p.error, p.ok);
            writeln!(w, "  {minus}-{minus:#} {}", c.before)?;
            if let Some(after) = &c.after {
                writeln!(w, "  {plus}+{plus:#} {after}")?;
            }
            writeln!(w)?;
        }
    }
    let skipped: Vec<&Skipped> = plan
        .skipped
        .iter()
        .chain(applied.iter().flat_map(|a| &a.skipped))
        .collect();
    for s in &skipped {
        let note = p.note;
        writeln!(w, "{note}skipped[{}]{note:#}: {}", s.rule, s.reason)?;
        match (&s.file, s.line) {
            (Some(file), Some(line)) => writeln!(w, "  {arrow}-->{arrow:#} {file}:{line}")?,
            (Some(file), None) => writeln!(w, "  {arrow}-->{arrow:#} {file}")?,
            _ => {}
        }
        writeln!(w)?;
    }

    let manual: usize = plan.manual.values().sum();
    let manual_note = |w: &mut dyn Write| {
        if manual == 0 {
            return Ok(());
        }
        let rules: Vec<String> = plan
            .manual
            .iter()
            .map(|(rule, n)| format!("{rule} {n}"))
            .collect();
        writeln!(
            w,
            "Left for you to decide: {} ({}); `labelint lint` lists them.",
            plural(manual, "issue", "issues"),
            rules.join(", ")
        )
    };
    if plan.is_empty() {
        let ok = p.ok;
        let rules: Vec<&str> = FIXABLE.iter().map(|r| r.code()).collect();
        writeln!(
            w,
            "{ok}Nothing to fix{ok:#}: no {} issues{}",
            rules.join(", "),
            if skipped.is_empty() {
                ""
            } else {
                " that can be fixed safely"
            }
        )?;
        return manual_note(w);
    }
    let counts = format!(
        "{} in {}: {} clipped, {} removed",
        plural(plan.changes().count(), "object", "objects"),
        plural(plan.files.len(), "file", "files"),
        plan.count(Action::Clip),
        plan.count(Action::Remove),
    );
    match applied {
        Some(a) => {
            let ok = p.ok;
            writeln!(
                w,
                "{ok}Fixed{ok:#} {}",
                if a.changes == plan.changes().count() {
                    counts
                } else {
                    format!(
                        "{} in {}",
                        plural(a.changes, "object", "objects"),
                        plural(a.files, "file", "files")
                    )
                }
            )?;
            writeln!(w, "Run `labelint lint` again to check the result.")?;
        }
        None => {
            writeln!(w, "Would fix {counts}.")?;
            writeln!(
                w,
                "Nothing was written: run again with {bold}--write{bold:#} to apply these changes."
            )?;
        }
    }
    manual_note(w)
}

/// The JSON written by `labelint fix --output json`.
#[derive(Serialize)]
struct JsonPlan<'a> {
    schema: u32,
    labelint: &'a str,
    written: bool,
    summary: JsonSummary,
    files: &'a [FileFix],
    skipped: Vec<&'a Skipped>,
    manual: &'a BTreeMap<Rule, usize>,
}

#[derive(Serialize)]
struct JsonSummary {
    files: usize,
    changes: usize,
    removed: usize,
    clipped: usize,
    skipped: usize,
    manual: usize,
}

/// Writes `plan` as JSON. `applied` is what [`apply`] did, if it ran.
pub fn write_json(w: &mut dyn Write, plan: &Plan, applied: Option<&Applied>) -> io::Result<()> {
    let skipped: Vec<&Skipped> = plan
        .skipped
        .iter()
        .chain(applied.iter().flat_map(|a| &a.skipped))
        .collect();
    let report = JsonPlan {
        schema: JSON_SCHEMA,
        labelint: env!("CARGO_PKG_VERSION"),
        written: applied.is_some(),
        summary: JsonSummary {
            files: plan.files.len(),
            changes: plan.changes().count(),
            removed: plan.count(Action::Remove),
            clipped: plan.count(Action::Clip),
            skipped: skipped.len(),
            manual: plan.manual.values().sum(),
        },
        files: &plan.files,
        skipped,
        manual: &plan.manual,
    };
    serde_json::to_writer_pretty(&mut *w, &report)?;
    writeln!(w)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp<'a> {
    Keep(&'a str),
    Delete(&'a str),
    Insert(&'a str),
}

fn is_sync(old: &[&str], i: usize, new: &[&str], j: usize) -> bool {
    let rem_old = old.len() - i;
    let rem_new = new.len() - j;
    if rem_old == 0 && rem_new == 0 {
        return true;
    }
    if rem_old >= 3 && rem_new >= 3 {
        old[i..i + 3] == new[j..j + 3]
    } else {
        rem_old == rem_new && old[i..] == new[j..]
    }
}

fn find_sync(old: &[&str], i: usize, new: &[&str], j: usize) -> (usize, usize) {
    let max_d = 128.min((old.len() - i) + (new.len() - j));
    for d in 1..=max_d {
        for di in 0..=d.min(old.len() - i) {
            let dj = d - di;
            if j + dj <= new.len() && is_sync(old, i + di, new, j + dj) {
                return (i + di, j + dj);
            }
        }
    }

    let mut window = 4096usize;
    loop {
        let old_end = (i + window).min(old.len());
        let new_end = (j + window).min(new.len());
        let mut map: HashMap<(&str, &str, &str), usize> = HashMap::new();
        for nj in j..new_end.saturating_sub(2) {
            map.entry((new[nj], new[nj + 1], new[nj + 2])).or_insert(nj);
        }
        for oi in i..old_end.saturating_sub(2) {
            if let Some(&nj) = map.get(&(old[oi], old[oi + 1], old[oi + 2])) {
                return (oi, nj);
            }
        }
        if old_end == old.len() && new_end == new.len() {
            break;
        }
        window *= 4;
    }

    let mut oi = old.len();
    let mut nj = new.len();
    while oi > i && nj > j && old[oi - 1] == new[nj - 1] {
        oi -= 1;
        nj -= 1;
    }
    (oi, nj)
}

fn diff_lines<'a>(old: &[&'a str], new: &[&'a str]) -> Vec<DiffOp<'a>> {
    const MAX_MYERS_WINDOW: usize = 512;
    let mut ops = Vec::with_capacity(old.len().max(new.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < old.len() && j < new.len() {
        if old[i] == new[j] {
            ops.push(DiffOp::Keep(old[i]));
            i += 1;
            j += 1;
            continue;
        }
        let (next_i, next_j) = find_sync(old, i, new, j);
        let a = &old[i..next_i];
        let b = &new[j..next_j];
        if a.is_empty() {
            ops.extend(b.iter().copied().map(DiffOp::Insert));
        } else if b.is_empty() {
            ops.extend(a.iter().copied().map(DiffOp::Delete));
        } else if a.len() + b.len() <= MAX_MYERS_WINDOW {
            ops.extend(myers_ops(a, b));
        } else {
            ops.extend(a.iter().copied().map(DiffOp::Delete));
            ops.extend(b.iter().copied().map(DiffOp::Insert));
        }
        i = next_i;
        j = next_j;
    }
    ops.extend(old[i..].iter().copied().map(DiffOp::Delete));
    ops.extend(new[j..].iter().copied().map(DiffOp::Insert));

    // Keep '-' lines before '+' lines in each contiguous edit block.
    let mut idx = 0;
    while idx < ops.len() {
        if matches!(ops[idx], DiffOp::Keep(_)) {
            idx += 1;
            continue;
        }
        let start = idx;
        while idx < ops.len() && !matches!(ops[idx], DiffOp::Keep(_)) {
            idx += 1;
        }
        ops[start..idx].sort_by_key(|op| match op {
            DiffOp::Delete(_) => 0,
            DiffOp::Insert(_) => 1,
            DiffOp::Keep(_) => 2,
        });
    }
    ops
}

fn myers_ops<'a>(a: &[&'a str], b: &[&'a str]) -> Vec<DiffOp<'a>> {
    let n = a.len();
    let m = b.len();
    let max = n + m;
    let offset = max as isize;
    let idx = |k: isize| -> usize { (k + offset) as usize };
    let mut v = vec![0usize; 2 * max + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();

    'search: for d in 0..=max as isize {
        trace.push(v.clone());
        for k in (-d..=d).step_by(2) {
            let mut x = if k == -d || (k != d && v[idx(k - 1)] < v[idx(k + 1)]) {
                v[idx(k + 1)]
            } else {
                v[idx(k - 1)] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[idx(k)] = x;
            if x >= n && y >= m {
                break 'search;
            }
        }
    }

    let mut ops = Vec::new();
    let (mut x, mut y) = (n, m);
    for (d, v) in trace.iter().enumerate().rev() {
        let d = d as isize;
        if d == 0 {
            while x > 0 && y > 0 {
                x -= 1;
                y -= 1;
                ops.push(DiffOp::Keep(a[x]));
            }
            break;
        }
        let k = x as isize - y as isize;
        let prev_k = if k == -d || (k != d && v[idx(k - 1)] < v[idx(k + 1)]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = v[idx(prev_k)];
        let prev_y = (prev_x as isize - prev_k) as usize;
        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push(DiffOp::Keep(a[x]));
        }
        if x == prev_x {
            y -= 1;
            ops.push(DiffOp::Insert(b[y]));
        } else {
            x -= 1;
            ops.push(DiffOp::Delete(a[x]));
        }
    }
    ops.reverse();
    ops
}

fn hunk_range(start_0based: usize, count: usize) -> String {
    if count == 0 {
        format!("{start_0based},0")
    } else if count == 1 {
        format!("{}", start_0based + 1)
    } else {
        format!("{},{count}", start_0based + 1)
    }
}

fn write_file_diff(
    w: &mut dyn Write,
    file: &str,
    old_text: &str,
    new_text: &str,
    p: &Palette,
) -> io::Result<()> {
    const CONTEXT: usize = 3;
    let old_lines: Vec<&str> = old_text.split_inclusive('\n').collect();
    let new_lines: Vec<&str> = new_text.split_inclusive('\n').collect();
    let ops = diff_lines(&old_lines, &new_lines);
    let edits: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, DiffOp::Keep(_))).then_some(i))
        .collect();
    if edits.is_empty() {
        return Ok(());
    }

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    let mut start = edits[0].saturating_sub(CONTEXT);
    let mut prev = edits[0];
    for &idx in &edits[1..] {
        if idx <= prev + 2 * CONTEXT {
            prev = idx;
        } else {
            hunks.push((start, (prev + 1 + CONTEXT).min(ops.len())));
            start = idx.saturating_sub(CONTEXT);
            prev = idx;
        }
    }
    hunks.push((start, (prev + 1 + CONTEXT).min(ops.len())));

    let bold = p.bold;
    writeln!(w, "{bold}--- a/{file}{bold:#}")?;
    writeln!(w, "{bold}+++ b/{file}{bold:#}")?;

    for (h_start, h_end) in hunks {
        let mut old_start = 0usize;
        let mut new_start = 0usize;
        for op in &ops[..h_start] {
            match op {
                DiffOp::Keep(_) => {
                    old_start += 1;
                    new_start += 1;
                }
                DiffOp::Delete(_) => old_start += 1,
                DiffOp::Insert(_) => new_start += 1,
            }
        }
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for op in &ops[h_start..h_end] {
            match op {
                DiffOp::Keep(_) => {
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(_) => old_count += 1,
                DiffOp::Insert(_) => new_count += 1,
            }
        }
        let note = p.note;
        writeln!(
            w,
            "{note}@@ -{} +{} @@{note:#}",
            hunk_range(old_start, old_count),
            hunk_range(new_start, new_count),
        )?;
        let (minus, plus) = (p.error, p.ok);
        for op in &ops[h_start..h_end] {
            let (prefix, style, raw) = match op {
                DiffOp::Keep(line) => (' ', anstyle::Style::new(), *line),
                DiffOp::Delete(line) => ('-', minus, *line),
                DiffOp::Insert(line) => ('+', plus, *line),
            };
            let (body, has_nl) = match raw.strip_suffix('\n') {
                Some(b) => (b, true),
                None => (raw, false),
            };
            writeln!(w, "{style}{prefix}{body}{style:#}")?;
            if !has_nl {
                writeln!(w, "\\ No newline at end of file")?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_lose_trailing_zeros() {
        assert_eq!(num(0.5), "0.5");
        assert_eq!(num(1.0), "1");
        assert_eq!(num(-0.0000001), "0");
        assert_eq!(num(0.1234567), "0.123457");
    }

    #[test]
    fn box_lines_are_clipped_and_keep_unchanged_values() {
        // x from 0.9 to 1.1 becomes 0.9 to 1; y is untouched.
        let new = clip_yolo_line("3 1.0 0.50 0.2 0.25", Shape::Box, None, false).unwrap();
        assert_eq!(new, "3 0.95 0.50 0.1 0.25");
        // Wholly outside: nothing is left.
        assert_eq!(
            clip_yolo_line("0 1.2 0.5 0.1 0.1", Shape::Box, None, false),
            None
        );
    }

    #[test]
    fn polygon_lines_are_clipped() {
        let new = clip_yolo_line(
            "1 0.5 0.5 1.5 0.5 1.5 0.9 0.5 0.9",
            Shape::Polygon,
            None,
            false,
        );
        assert_eq!(new.as_deref(), Some("1 0.5 0.5 1 0.5 1 0.9 0.5 0.9"));
        let outside = clip_yolo_line("1 1.2 0.5 1.5 0.5 1.5 0.9", Shape::Polygon, None, false);
        assert_eq!(outside, None);
    }

    #[test]
    fn pose_keypoints_outside_the_image_are_cleared() {
        let line = "0 0.5 0.5 1.2 0.4 0.2 0.3 2 1.05 0.5 2 0 0 0";
        let new = clip_yolo_line(line, Shape::Keypoints, Some(3), false).unwrap();
        assert_eq!(new, "0 0.5 0.5 1 0.4 0.2 0.3 2 0 0 0 0 0 0");
        let two = clip_yolo_line(
            "0 0.5 0.5 0.4 0.4 1.1 0.5 0.3 0.3",
            Shape::Keypoints,
            Some(2),
            false,
        );
        assert_eq!(two.as_deref(), Some("0 0.5 0.5 0.4 0.4 0 0 0.3 0.3"));
        let upgraded = clip_yolo_line(
            "0 0.5 0.5 0.4 0.4 0.5 0.4 0 0",
            Shape::Keypoints,
            Some(2),
            true,
        );
        assert_eq!(
            upgraded.as_deref(),
            Some("0 0.5 0.5 0.4 0.4 0.5 0.4 2 0 0 0")
        );
    }

    #[test]
    fn spans_are_clipped_exactly() {
        assert_eq!(clip_span(10.5, 20.25, 640.0), (10.5, 20.25));
        assert_eq!(clip_span(-3.2, 100.5, 640.0), (0.0, 97.3));
        assert_eq!(clip_span(600.0, 50.0, 640.0), (600.0, 40.0));
    }

    #[test]
    fn json_indentation_is_detected() {
        assert_eq!(indent_of("{\"a\": 1}"), None);
        assert_eq!(indent_of("{\n  \"a\": 1\n}\n").as_deref(), Some("  "));
        assert_eq!(indent_of("{\n\t\"a\": 1\n}").as_deref(), Some("\t"));
        let doc: Value = serde_json::from_str("{\"b\": 1, \"a\": [1, 2]}").unwrap();
        assert_eq!(
            json_like(&doc, "{\"b\": 1}\n"),
            "{\"b\": 1, \"a\": [1, 2]}\n"
        );
        let text: Value = serde_json::from_str("{\"name\": \"caf\u{e9} \u{1F600}\"}").unwrap();
        assert_eq!(
            json_like(&text, "{\"name\": \"x\"}"),
            "{\"name\": \"caf\\u00e9 \\ud83d\\ude00\"}"
        );
        assert_eq!(
            json_like(&text, "{\"name\": \"\u{e9}\"}"),
            "{\"name\": \"caf\u{e9} \u{1F600}\"}"
        );
        assert_eq!(
            json_like(&doc, "{\"b\":1}\r\n"),
            "{\"b\":1,\"a\":[1,2]}\r\n"
        );
        assert_eq!(
            json_like(&doc, "{\n    \"b\": 1\n}"),
            "{\n    \"b\": 1,\n    \"a\": [\n        1,\n        2\n    ]\n}"
        );
    }

    #[test]
    fn coco_annotations_are_clipped_with_their_polygon_and_area() {
        let mut a: Value = serde_json::from_str(
            r#"{"id": 7, "bbox": [600, 10, 60, 20], "area": 1200,
                "segmentation": [[600, 10, 660, 10, 660, 30, 600, 30]],
                "keypoints": [610, 20, 2, 650, 20, 2], "num_keypoints": 2}"#,
        )
        .unwrap();
        clip_coco(&mut a, 640.0, 480.0);
        assert_eq!(a["bbox"], serde_json::json!([600, 10, 40, 20]));
        assert_eq!(a["area"], serde_json::json!(800));
        assert_eq!(
            a["segmentation"],
            serde_json::json!([[600, 10, 640, 10, 640, 30, 600, 30]])
        );
        assert_eq!(a["keypoints"], serde_json::json!([610, 20, 2, 0, 0, 0]));
        assert_eq!(a["num_keypoints"], serde_json::json!(1));
    }

    #[test]
    fn xml_objects_are_removed_with_their_lines() {
        let text = "<a>\n  <object>x</object>\n  <object>y</object>\n</a>\n";
        let start = text.find("<object>y").unwrap();
        let end = start + "<object>y</object>".len();
        let r = whole_lines(text, start..end);
        let mut out = text.to_string();
        out.replace_range(r, "");
        assert_eq!(out, "<a>\n  <object>x</object>\n</a>\n");
        // Sharing a line with something else: only the element goes.
        let inline = "<a><object>x</object></a>";
        assert_eq!(whole_lines(inline, 3..21), 3..21);
    }

    #[test]
    fn unified_diff_splits_distant_hunks_with_context() {
        let old = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n";
        let new = "1\n2-edit\n3\n4\n5\n6\n7\n8\n9\n10\n11-edit\n12\n";
        let mut buf = Vec::new();
        write_file_diff(&mut buf, "labels/a.txt", old, new, &Palette::plain()).unwrap();
        let diff = String::from_utf8(buf).unwrap();
        let expected = "\
--- a/labels/a.txt
+++ b/labels/a.txt
@@ -1,5 +1,5 @@
 1
-2
+2-edit
 3
 4
 5
@@ -8,5 +8,5 @@
 8
 9
 10
-11
+11-edit
 12
";
        assert_eq!(diff, expected);
    }

    #[test]
    fn unified_diff_preserves_crlf_and_missing_eof_newline() {
        let old = "a\r\nb\r\nc";
        let new = "a\r\nx\r\nc";
        let mut buf = Vec::new();
        write_file_diff(&mut buf, "a.txt", old, new, &Palette::plain()).unwrap();
        let diff = String::from_utf8(buf).unwrap();
        let expected = "\
--- a/a.txt
+++ b/a.txt
@@ -1,3 +1,3 @@
 a\r
-b\r
+x\r
 c
\\ No newline at end of file
";
        assert_eq!(diff, expected);

        let old2 = "a\nb";
        let new2 = "a\nc";
        let mut buf2 = Vec::new();
        write_file_diff(&mut buf2, "b.txt", old2, new2, &Palette::plain()).unwrap();
        let diff2 = String::from_utf8(buf2).unwrap();
        let expected2 = "\
--- a/b.txt
+++ b/b.txt
@@ -1,2 +1,2 @@
 a
-b
\\ No newline at end of file
+c
\\ No newline at end of file
";
        assert_eq!(diff2, expected2);
    }

    #[test]
    fn unified_diff_handles_large_files_with_distant_edits_and_big_gaps() {
        let mut old_lines: Vec<String> = (1..=10_000).map(|i| format!("line {i}")).collect();
        let mut new_lines = old_lines.clone();
        new_lines[4] = "line 5 edited".to_string();
        new_lines[9994] = "line 9995 edited".to_string();
        // Also delete a 300-line block in the middle (> 128-line diagonal window).
        new_lines.drain(4000..4300);

        let old = old_lines.join("\n") + "\n";
        let new = new_lines.join("\n") + "\n";
        let mut buf = Vec::new();
        write_file_diff(&mut buf, "big.json", &old, &new, &Palette::plain()).unwrap();
        let diff = String::from_utf8(buf).unwrap();
        assert!(diff.contains("-line 5\n+line 5 edited\n"), "{diff}");
        assert!(diff.contains("-line 4001\n"), "{diff}");
        assert!(diff.contains("-line 4300\n"), "{diff}");
        assert!(diff.contains("-line 9995\n+line 9995 edited\n"), "{diff}");
        assert_eq!(diff.matches("@@ ").count(), 3, "{diff}");
        old_lines.clear();
    }
}
