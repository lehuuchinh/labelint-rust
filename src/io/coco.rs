//! COCO object-detection files (`instances_*.json`, Roboflow `_annotations.coco.json`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

use super::{LoadOptions, files_with_extension, parent_dir, parent_of_dir, read_class_names};
use crate::convert::ring_area;
use crate::error::{Error, Result};
use crate::lint::fmt_num;
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Geometry, Item, Shape, Space, display_path,
};
use crate::rules::{Issue, Rule};

#[derive(Deserialize)]
struct CocoFile {
    #[serde(default)]
    images: Vec<CocoImage>,
    #[serde(default)]
    annotations: Vec<CocoAnnotation>,
    #[serde(default)]
    categories: Vec<CocoCategory>,
}

#[derive(Deserialize)]
struct CocoImage {
    id: CocoId,
    file_name: String,
    width: Option<f64>,
    height: Option<f64>,
}

#[derive(Deserialize)]
struct CocoAnnotation {
    id: Option<CocoId>,
    image_id: CocoId,
    category_id: CocoId,
    bbox: Option<Value>,
    area: Option<Value>,
    iscrowd: Option<Value>,
    segmentation: Option<Value>,
    keypoints: Option<Value>,
    num_keypoints: Option<Value>,
    track_id: Option<CocoId>,
}

#[derive(Deserialize)]
struct CocoCategory {
    id: i64,
    name: String,
    keypoints: Option<Value>,
    skeleton: Option<Value>,
}

/// COCO ids are integers, but some exporters write strings.
#[derive(Deserialize, Clone, PartialEq, Eq, Hash)]
#[serde(untagged)]
enum CocoId {
    Int(i64),
    Str(String),
}

impl CocoId {
    fn as_i64(&self) -> Option<i64> {
        match self {
            CocoId::Int(i) => Some(*i),
            CocoId::Str(s) => s.trim().parse().ok(),
        }
    }
}

impl fmt::Display for CocoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CocoId::Int(i) => write!(f, "{i}"),
            CocoId::Str(s) => write!(f, "\"{s}\""),
        }
    }
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let (root, files) = if path.is_file() {
        (parent_dir(path), vec![path.to_path_buf()])
    } else {
        (path.to_path_buf(), find_json_files(path))
    };
    if files.is_empty() {
        return Err(Error::Invalid(format!(
            "no COCO .json files found in `{}`",
            path.display()
        )));
    }

    let mut ds = Dataset::new(Format::Coco, root);
    let mut categories = Categories::default();
    for file in &files {
        load_file(&mut ds, file, opts, &mut categories)?;
    }
    ds.classes = if let Some(class_file) = &opts.classes_file {
        // An explicit class list replaces the categories, ids taken by position.
        read_class_names(class_file)?
            .into_iter()
            .enumerate()
            .map(|(i, name)| Class { id: i as i64, name })
            .collect()
    } else {
        categories.finish(&mut ds.items)
    };
    ds.classes_known = !ds.classes.is_empty();
    if !ds.classes_known {
        ds.issues.push(Issue::new(
            Rule::NoClassNames,
            "the COCO file has no `categories`, so class ids are not checked",
        ));
    }
    Ok(ds)
}

/// The categories of all files. Each COCO file defines its own ids, so two
/// files can give one id to two classes. The first file keeps the id, and the
/// later file's annotations follow the name.
#[derive(Default)]
struct Categories {
    /// The name of each id, and the file it comes from.
    by_id: BTreeMap<i64, (String, String)>,
    /// Names whose id another file has taken. Their annotations hold a
    /// [`placeholder`] until every file is read and free ids are known.
    moved: Vec<String>,
}

impl Categories {
    /// Adds the categories of one file. Returns the ids that are another class
    /// in an earlier file, each with the id to use instead.
    fn add(
        &mut self,
        file: &str,
        categories: Vec<CocoCategory>,
        issues: &mut Vec<Issue>,
    ) -> HashMap<i64, i64> {
        let mut own: HashMap<i64, String> = HashMap::new();
        let mut instead = HashMap::new();
        // Earlier file -> what its ids are in this file and in that one.
        let mut clashes: BTreeMap<String, Vec<(i64, String, String)>> = BTreeMap::new();
        for CocoCategory { id, name, .. } in categories {
            if let Some(first) = own.get(&id) {
                if !same_name(first, &name) {
                    issues.push(
                        Issue::new(
                            Rule::InvalidReference,
                            format!("category id {id} is both `{first}` and `{name}`"),
                        )
                        .file(file),
                    );
                }
                continue;
            }
            own.insert(id, name.clone());
            match self.by_id.get(&id) {
                None => {
                    self.by_id.insert(id, (name, file.to_string()));
                }
                Some((other, _)) if same_name(other, &name) => {}
                Some((other, earlier)) => {
                    clashes.entry(earlier.clone()).or_default().push((
                        id,
                        name.clone(),
                        other.clone(),
                    ));
                    let k = match self.moved.iter().position(|m| same_name(m, &name)) {
                        Some(k) => k,
                        None => {
                            self.moved.push(name);
                            self.moved.len() - 1
                        }
                    };
                    instead.insert(id, placeholder(k));
                }
            }
        }
        for (earlier, ids) in clashes {
            issues.push(
                Issue::new(Rule::InvalidReference, describe_clashes(&earlier, &ids)).file(file),
            );
        }
        instead
    }

    /// The classes of the dataset. Replaces the placeholders in `items` with
    /// the id another file has for the name, or else with a new one.
    fn finish(self, items: &mut [Item]) -> Vec<Class> {
        let mut classes: Vec<Class> = self
            .by_id
            .into_iter()
            .map(|(id, (name, _))| Class { id, name })
            .collect();
        let mut ids: HashMap<i64, i64> = HashMap::new();
        for (k, name) in self.moved.into_iter().enumerate() {
            let id = match classes.iter().find(|c| same_name(&c.name, &name)) {
                Some(c) => c.id,
                None => {
                    let id = classes.last().map_or(0, |c| c.id.saturating_add(1));
                    classes.push(Class { id, name });
                    id
                }
            };
            ids.insert(placeholder(k), id);
        }
        if !ids.is_empty() {
            for ann in items.iter_mut().flat_map(|i| &mut i.annotations) {
                if let Some(&id) = ids.get(&ann.class_id) {
                    ann.class_id = id;
                }
            }
        }
        classes
    }
}

/// A class id no dataset uses, for the `k`-th entry of [`Categories::moved`].
fn placeholder(k: usize) -> i64 {
    i64::MIN + k as i64
}

/// Whether two names are one class (`duplicate-class-name` compares the same way).
fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

/// Names up to three ids that are other classes in an earlier file.
fn describe_clashes(earlier: &str, ids: &[(i64, String, String)]) -> String {
    if let [(id, here, there)] = ids {
        return format!("category id {id} is `{here}` here, but `{there}` in `{earlier}`");
    }
    let mut list: Vec<String> = ids
        .iter()
        .take(3)
        .map(|(id, here, there)| format!("{id} is `{here}`, not `{there}`"))
        .collect();
    if ids.len() > 3 {
        list.push(format!("and {} more", ids.len() - 3));
    }
    format!(
        "{} category ids are other classes here than in `{earlier}`: {}",
        ids.len(),
        list.join("; ")
    )
}

/// COCO files in `annotations/`, else in the directory, else one level down
/// (Roboflow puts `_annotations.coco.json` inside each split directory).
fn find_json_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = files_with_extension(&dir.join("annotations"), "json").collect();
    if files.is_empty() {
        files = files_with_extension(dir, "json").collect();
    }
    if files.is_empty() {
        files = nested_json(dir);
    }
    files.sort();
    files
}

/// JSON files one directory below `dir`.
fn nested_json(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .flat_map(|sub| files_with_extension(&sub, "json").collect::<Vec<_>>())
        .collect()
}

/// Whether the JSON file starts like a COCO dataset.
pub(crate) fn is_coco(path: &Path) -> bool {
    let keys = ["images", "annotations", "categories", "info", "licenses"];
    super::file_start(path).is_some_and(|s| {
        s.trim_start().starts_with('{') && keys.iter().any(|k| s.contains(&format!("\"{k}\"")))
    })
}

/// `instances_val2017.json` -> `val2017`; `train/_annotations.coco.json` -> `train`.
fn split_name(file: &Path) -> String {
    let stem = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = stem.trim_end_matches(".json").trim_end_matches(".coco");
    if stem.starts_with("_annotations") || stem == "annotations" || stem.is_empty() {
        return parent_dir(file)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    for prefix in ["instances_", "annotations_", "person_keypoints_"] {
        if let Some(rest) = stem.strip_prefix(prefix) {
            return rest.to_string();
        }
    }
    stem.to_string()
}

fn load_file(
    ds: &mut Dataset,
    file: &Path,
    opts: &LoadOptions,
    categories: &mut Categories,
) -> Result<()> {
    let text = fs::read_to_string(file).map_err(|e| Error::io(file, e))?;
    let coco: CocoFile = serde_json::from_str(&text).map_err(|e| {
        let what = if super::labelstudio::is_create_ml(&text) {
            "is a file of Create ML, which labelint does not read yet; export the dataset as COCO or YOLO"
        } else if text.trim_start().starts_with('[') {
            "holds a list, and a COCO file has `images` and `annotations`; the boxes that a model found go to --predictions"
        } else {
            return Error::Json {
                path: file.to_path_buf(),
                source: e,
            };
        };
        Error::Invalid(format!("`{}` {what}", file.display()))
    })?;
    if coco.images.is_empty() && coco.annotations.is_empty() {
        return Err(Error::Invalid(format!(
            "{} has no `images` or `annotations`; is it a COCO annotation file?",
            file.display()
        )));
    }
    let disp = display_path(file);
    let split = split_name(file);

    for c in &coco.categories {
        if ds.kpt_names.is_empty()
            && let Some(names) = c.keypoints.as_ref().and_then(Value::as_array)
        {
            ds.kpt_names = names
                .iter()
                .map(|n| match n {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect();
            ds.kpt_skeleton = c
                .skeleton
                .as_ref()
                .and_then(Value::as_array)
                .map(|pairs| {
                    pairs
                        .iter()
                        .filter_map(|p| match p.as_array()?.as_slice() {
                            [a, b] => Some([a.as_i64()?, b.as_i64()?]),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
        }
    }
    // How many keypoints each category names, to check the length of
    // `keypoints` against.
    let named_points: HashMap<i64, (String, usize)> = coco
        .categories
        .iter()
        .filter_map(|c| {
            let names = c.keypoints.as_ref()?.as_array()?;
            (!names.is_empty()).then(|| (c.id, (c.name.clone(), names.len())))
        })
        .collect();
    let mut instead = categories.add(&disp, coco.categories, &mut ds.issues);
    if opts.classes_file.is_some() {
        // The class list says what each id is, whatever the file calls it.
        instead.clear();
    }

    let image_dir = locate_images(file, &split, &coco.images, opts.images_dir.as_deref());
    if image_dir.is_none() && !coco.images.is_empty() {
        ds.issues.push(
            Issue::new(
                Rule::ImagesNotFound,
                "could not find the image directory for this file; pass --images DIR",
            )
            .file(disp.clone()),
        );
    }

    let mut by_id: HashMap<CocoId, usize> = HashMap::new();
    for img in coco.images {
        if by_id.contains_key(&img.id) {
            ds.issues.push(
                Issue::new(
                    Rule::InvalidReference,
                    format!("duplicate image id {} (`{}`)", img.id, img.file_name),
                )
                .file(disp.clone()),
            );
            continue;
        }
        let image_path = match &image_dir {
            Some(d) => d.join(&img.file_name),
            None => PathBuf::from(&img.file_name),
        };
        let declared_size = match (img.width, img.height) {
            (Some(w), Some(h)) if w >= 1.0 && h >= 1.0 => {
                Some((w.round() as u32, h.round() as u32))
            }
            _ => None,
        };
        by_id.insert(img.id.clone(), ds.items.len());
        ds.items.push(Item {
            split: split.clone(),
            rel_name: img.file_name.replace('\\', "/"),
            image_exists: image_dir.is_some() && image_path.is_file(),
            image_unresolved: image_dir.is_none(),
            image_path,
            label_path: Some(file.to_path_buf()),
            source_id: Some(img.id.to_string()),
            declared_size,
            ..Item::default()
        });
    }

    let mut seen_ann_ids = HashSet::new();
    let mut without_count = 0usize;
    for ann in coco.annotations {
        let ann_name = match &ann.id {
            Some(id) => format!("annotation {id}"),
            None => String::from("annotation without id"),
        };
        if let Some(id) = &ann.id
            && !seen_ann_ids.insert(id.clone())
        {
            ds.issues.push(
                Issue::new(
                    Rule::InvalidReference,
                    format!("duplicate annotation id {id}"),
                )
                .file(disp.clone()),
            );
        }
        let Some(&idx) = by_id.get(&ann.image_id) else {
            ds.issues.push(
                Issue::new(
                    Rule::InvalidReference,
                    format!(
                        "{ann_name} refers to image id {}, which is not in `images`",
                        ann.image_id
                    ),
                )
                .file(disp.clone()),
            );
            continue;
        };
        let Some(class_id) = ann.category_id.as_i64() else {
            ds.issues.push(
                Issue::new(
                    Rule::ParseError,
                    format!(
                        "{ann_name}: category_id {} is not an integer",
                        ann.category_id
                    ),
                )
                .file(disp.clone()),
            );
            continue;
        };
        let named = named_points.get(&class_id);
        let class_id = instead.get(&class_id).copied().unwrap_or(class_id);
        let Some(bbox) = parse_bbox(ann.bbox.as_ref()) else {
            ds.issues.push(
                Issue::new(
                    Rule::ParseError,
                    format!(
                        "{ann_name} on `{}`: `bbox` must be [x, y, width, height]",
                        ds.items[idx].rel_name
                    ),
                )
                .file(disp.clone()),
            );
            continue;
        };
        let crowd = match &ann.iscrowd {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
            _ => false,
        };
        let shape = coco_shape(&ann, &bbox, crowd);
        if let Some(what) = keypoint_count_problem(&ann, named) {
            ds.issues.push(
                Issue::new(
                    Rule::ParseError,
                    format!("{ann_name} on `{}`: {what}", ds.items[idx].rel_name),
                )
                .file(disp.clone())
                .on(idx)
                .annotation(ds.items[idx].annotations.len()),
            );
        }
        match num_keypoints_problem(&ann) {
            Some(Ok(what)) => ds.issues.push(
                Issue::new(
                    Rule::WrongNumKeypoints,
                    format!("{ann_name} on `{}`: {what}", ds.items[idx].rel_name),
                )
                .file(disp.clone())
                .on(idx)
                .annotation(ds.items[idx].annotations.len()),
            ),
            Some(Err(())) => without_count += 1,
            None => {}
        }
        if let Some(what) = area_mismatch(&ann, &bbox, crowd) {
            ds.issues.push(
                Issue::new(
                    Rule::AreaMismatch,
                    format!("{ann_name} on `{}`: {what}", ds.items[idx].rel_name),
                )
                .file(disp.clone())
                .on(idx)
                .annotation(ds.items[idx].annotations.len()),
            );
        }
        let (geometry, degenerate_polygon) = if opts.geometry {
            let g = coco_geometry(&ann, shape, crowd);
            let deg = shape == Shape::Polygon
                && g.as_ref()
                    .is_some_and(|g| super::polygon_is_degenerate(&g.polygons, bbox));
            (g.map(Box::new), deg)
        } else if shape == Shape::Keypoints {
            // The keypoint checks need the points; polygons are left out to
            // save memory.
            let g = keypoint_triples(&ann).map(|keypoints| {
                Box::new(Geometry {
                    polygons: Vec::new(),
                    keypoints,
                })
            });
            (g, false)
        } else if shape == Shape::Polygon {
            let rings = polygon_rings(&ann, crowd);
            (None, super::polygon_is_degenerate(&rings, bbox))
        } else {
            (None, false)
        };
        ds.items[idx].annotations.push(Annotation {
            class_id,
            bbox,
            space: Space::Pixel,
            crowd,
            shape,
            geometry,
            degenerate_polygon,
            line: None,
            source_id: ann.id.as_ref().and_then(CocoId::as_i64),
            track: ann.track_id.as_ref().and_then(CocoId::as_i64),
        });
    }
    if without_count > 0 {
        let (n, have) = match without_count {
            1 => (String::from("1 annotation with keypoints"), "has"),
            n => (format!("{n} annotations with keypoints"), "have"),
        };
        ds.issues.push(
            Issue::new(
                Rule::WrongNumKeypoints,
                format!(
                    "{n} {have} no `num_keypoints`; pycocotools' keypoint evaluation stops with a KeyError on the first one"
                ),
            )
            .file(disp.clone()),
        );
    }
    Ok(())
}

/// Says what is wrong with the length of `keypoints`, when its category
/// names its keypoints and a labelled point is there to compare. Each
/// keypoint takes three values, x, y and visibility. pycocotools compares
/// the points of a prediction and its object one by one, and fails when
/// their numbers differ; an object without a labelled point is compared with
/// its box instead, so its list is not used.
fn keypoint_count_problem(ann: &CocoAnnotation, named: Option<&(String, usize)>) -> Option<String> {
    let (name, k) = named?;
    let values = ann.keypoints.as_ref()?.as_array()?;
    if values.len() == 3 * k || values.is_empty() {
        return None;
    }
    let labelled = values
        .iter()
        .skip(2)
        .step_by(3)
        .any(|v| v.as_f64().is_some_and(|v| v > 0.0));
    if !labelled && values.len().is_multiple_of(3) {
        return None;
    }
    Some(format!(
        "`keypoints` has {} values, but category `{name}` names {k} keypoints, which take {} (x, y and visibility for each)",
        values.len(),
        3 * k
    ))
}

/// Says what is wrong with `num_keypoints`, the number of labelled points
/// (visibility above 0), when that matters: pycocotools leaves every object
/// with `num_keypoints: 0` out of keypoint evaluation, and MMPose's top-down
/// training skips it, so an object whose points are labelled is lost; one
/// with nothing labelled is evaluated against its box. `Err` when the field
/// is missing: pycocotools then stops with a KeyError.
fn num_keypoints_problem(ann: &CocoAnnotation) -> Option<std::result::Result<String, ()>> {
    let points = keypoint_triples(ann)?;
    let Some(given) = ann.num_keypoints.as_ref() else {
        return Some(Err(()));
    };
    let given = given.as_f64()?;
    let labelled = points.iter().filter(|p| p[2] > 0.0).count();
    let what = match (given == 0.0, labelled) {
        (true, 0) | (false, 1..) => return None,
        (true, n) => format!(
            "`num_keypoints` is 0, but {n} {} labelled, so COCO evaluation leaves the object out, and so does MMPose's top-down training",
            if n == 1 {
                "keypoint is"
            } else {
                "keypoints are"
            }
        ),
        (false, 0) => format!(
            "`num_keypoints` is {}, but no keypoint is labelled, so COCO evaluation expects a prediction for the object and scores it against the box",
            fmt_num(given)
        ),
    };
    Some(Ok(what))
}

/// What a COCO annotation was drawn as: keypoints when any keypoint is
/// labelled, a polygon when `segmentation` holds one, otherwise a box. Some
/// exporters write the box's four corners as the segmentation of a box
/// dataset; that counts as a box.
fn coco_shape(ann: &CocoAnnotation, bbox: &BBox, crowd: bool) -> Shape {
    if keypoint_triples(ann).is_some_and(|k| k.iter().any(|p| p[2] > 0.0)) {
        Shape::Keypoints
    } else if has_polygon(ann, bbox, crowd) {
        Shape::Polygon
    } else {
        Shape::Box
    }
}

/// Says how far `area` is off, when it differs by more than half from what
/// the object covers. COCO evaluation sorts objects into small, medium and
/// large by `area`. A box covers its width x height, and a box whose
/// segmentation is its own corners covers those corners: for a box a few
/// pixels wide, that can be a small polygon of its own. Polygons and crowd
/// masks have an `area` of their own and are not checked.
fn area_mismatch(ann: &CocoAnnotation, bbox: &BBox, crowd: bool) -> Option<String> {
    let area = ann.area.as_ref().and_then(Value::as_f64)?;
    if crowd || has_polygon(ann, bbox, crowd) {
        return None;
    }
    let corners = polygon_rings(ann, crowd);
    let covered: f64 = if corners.is_empty() {
        bbox.width() * bbox.height()
    } else {
        corners.iter().map(|r| ring_area(r)).sum()
    };
    if covered <= 0.0 || (area - covered).abs() <= 0.5 * covered {
        return None;
    }
    let what = if corners.is_empty() {
        format!(
            "the box is {} x {} = {} px",
            fmt_num(bbox.width()),
            fmt_num(bbox.height()),
            fmt_num(covered)
        )
    } else {
        format!(
            "its segmentation, the box's corners, covers {} px",
            fmt_num(covered)
        )
    };
    Some(format!("`area` is {}, but {what}", fmt_num(area)))
}

/// Whether `segmentation` holds a polygon other than the box's own corners.
fn has_polygon(ann: &CocoAnnotation, bbox: &BBox, crowd: bool) -> bool {
    let rings = polygon_rings(ann, crowd);
    let near = |v: f64, a: f64, b: f64| (v - a).abs() <= 1.0 || (v - b).abs() <= 1.0;
    let box_outline = |r: &Vec<f64>| {
        r.len() <= 8
            && r.chunks(2)
                .all(|p| near(p[0], bbox.x0, bbox.x1) && near(p[1], bbox.y0, bbox.y1))
    };
    match rings.as_slice() {
        [] => false,
        [only] if box_outline(only) => false,
        _ => true,
    }
}

/// The polygon rings of a `segmentation` with at least three points each.
/// Crowd regions are RLE masks, and an RLE `segmentation` has no rings.
fn polygon_rings(ann: &CocoAnnotation, crowd: bool) -> Vec<Vec<f64>> {
    match ann.segmentation.as_ref().and_then(Value::as_array) {
        Some(rings) if !crowd => rings
            .iter()
            .filter_map(|r| r.as_array()?.iter().map(Value::as_f64).collect())
            .filter(|r: &Vec<f64>| r.len() >= 6 && r.len().is_multiple_of(2))
            .collect(),
        _ => Vec::new(),
    }
}

/// `keypoints` as `[x, y, visibility]` triples, when it is a list of numbers
/// whose length is a multiple of 3.
fn keypoint_triples(ann: &CocoAnnotation) -> Option<Vec<[f64; 3]>> {
    let values: Vec<f64> = ann
        .keypoints
        .as_ref()?
        .as_array()?
        .iter()
        .map(Value::as_f64)
        .collect::<Option<_>>()?;
    if values.is_empty() || !values.len().is_multiple_of(3) {
        return None;
    }
    Some(values.chunks(3).map(|p| [p[0], p[1], p[2]]).collect())
}

/// The polygon and keypoints of an annotation, if it has any. A person whose
/// keypoints are all unlabelled keeps them, so that a pose dataset converts
/// with every object.
fn coco_geometry(ann: &CocoAnnotation, shape: Shape, crowd: bool) -> Option<Geometry> {
    let polygons = if shape == Shape::Box {
        Vec::new()
    } else {
        polygon_rings(ann, crowd)
    };
    let keypoints = keypoint_triples(ann).unwrap_or_default();
    (!polygons.is_empty() || !keypoints.is_empty()).then_some(Geometry {
        polygons,
        keypoints,
    })
}

fn parse_bbox(v: Option<&Value>) -> Option<BBox> {
    let arr = v?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let mut n = [0.0f64; 4];
    for (slot, value) in n.iter_mut().zip(arr) {
        let f = value.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        *slot = f;
    }
    Some(BBox::from_xywh(n[0], n[1], n[2], n[3]))
}

/// Picks the directory where most of the first images exist.
fn locate_images(
    file: &Path,
    split: &str,
    images: &[CocoImage],
    explicit: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir.to_path_buf());
    }
    let dir = parent_dir(file);
    // `data` is FiftyOne's.
    let mut candidates = vec![
        dir.clone(),
        dir.join("images"),
        dir.join(split),
        dir.join("data"),
    ];
    if let Some(up) = parent_of_dir(&dir) {
        candidates.extend([
            up.join("images").join(split),
            up.join(split),
            up.join("images"),
            up,
        ]);
    }
    let sample: Vec<&str> = images
        .iter()
        .take(25)
        .map(|i| i.file_name.as_str())
        .collect();
    let mut best: Option<(usize, PathBuf)> = None;
    for cand in candidates.into_iter().filter(|c| c.is_dir()) {
        let hits = sample.iter().filter(|f| cand.join(f).is_file()).count();
        if hits > 0 && best.as_ref().is_none_or(|(b, _)| hits > *b) {
            best = Some((hits, cand));
        }
    }
    best.map(|(_, dir)| dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_names() {
        assert_eq!(split_name(Path::new("a/instances_val2017.json")), "val2017");
        assert_eq!(
            split_name(Path::new("ds/train/_annotations.coco.json")),
            "train"
        );
        assert_eq!(split_name(Path::new("x/custom.json")), "custom");
    }

    #[test]
    fn bbox_parsing() {
        let v: Value = serde_json::json!([1, 2, 3.5, 4]);
        assert_eq!(
            parse_bbox(Some(&v)),
            Some(BBox::from_xywh(1.0, 2.0, 3.5, 4.0))
        );
        let bad: Value = serde_json::json!([1, 2, 3]);
        assert_eq!(parse_bbox(Some(&bad)), None);
        assert_eq!(parse_bbox(None), None);
    }

    #[test]
    fn string_ids() {
        let id: CocoId = serde_json::from_str("\"17\"").unwrap();
        assert_eq!(id.as_i64(), Some(17));
    }

    fn shape_of(extra: &str, crowd: bool) -> Shape {
        let json =
            format!(r#"{{"image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]{extra}}}"#);
        let ann: CocoAnnotation = serde_json::from_str(&json).unwrap();
        coco_shape(&ann, &BBox::from_xywh(10.0, 20.0, 30.0, 40.0), crowd)
    }

    #[test]
    fn tells_polygons_and_keypoints_from_boxes() {
        assert_eq!(shape_of("", false), Shape::Box);
        assert_eq!(shape_of(r#", "segmentation": []"#, false), Shape::Box);
        // The box's own corners, as some exporters write for box datasets.
        let outline = r#", "segmentation": [[10, 20, 40, 20, 40, 60, 10, 60]]"#;
        assert_eq!(shape_of(outline, false), Shape::Box);
        let polygon = r#", "segmentation": [[10, 20, 40, 30, 25, 60]]"#;
        assert_eq!(shape_of(polygon, false), Shape::Polygon);
        // Crowd regions are RLE masks, not polygons.
        let rle = r#", "segmentation": {"counts": [1, 2], "size": [100, 100]}"#;
        assert_eq!(shape_of(rle, true), Shape::Box);
        let kpts = r#", "keypoints": [15, 25, 2, 0, 0, 0]"#;
        assert_eq!(shape_of(kpts, false), Shape::Keypoints);
        // A person with no labelled keypoint keeps only its box.
        assert_eq!(
            shape_of(r#", "keypoints": [0, 0, 0, 0, 0, 0]"#, false),
            Shape::Box
        );
        // A ring with an odd number of values is not a polygon (and used to
        // panic when its first points were the box corners).
        let odd = r#", "segmentation": [[10, 20, 40, 20, 40, 60, 10]]"#;
        assert_eq!(shape_of(odd, false), Shape::Box);
    }

    fn geometry_of(extra: &str) -> Option<Geometry> {
        let json =
            format!(r#"{{"image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]{extra}}}"#);
        let ann: CocoAnnotation = serde_json::from_str(&json).unwrap();
        let shape = coco_shape(&ann, &BBox::from_xywh(10.0, 20.0, 30.0, 40.0), false);
        coco_geometry(&ann, shape, false)
    }

    #[test]
    fn keeps_every_ring_and_keypoint() {
        let two = r#", "segmentation": [[10, 20, 20, 20, 15, 30], [30, 40, 40, 40, 35, 60]]"#;
        let g = geometry_of(two).unwrap();
        assert_eq!(g.polygons.len(), 2);
        assert_eq!(g.polygons[1], vec![30.0, 40.0, 40.0, 40.0, 35.0, 60.0]);
        assert!(g.keypoints.is_empty());

        let pose =
            r#", "keypoints": [15, 25, 2, 0, 0, 0], "segmentation": [[10, 20, 40, 30, 25, 60]]"#;
        let g = geometry_of(pose).unwrap();
        assert_eq!(g.keypoints, vec![[15.0, 25.0, 2.0], [0.0, 0.0, 0.0]]);
        assert_eq!(g.polygons.len(), 1);

        // A box, and the box's own outline, have no geometry.
        assert_eq!(geometry_of(""), None);
        let outline = r#", "segmentation": [[10, 20, 40, 20, 40, 60, 10, 60]]"#;
        assert_eq!(geometry_of(outline), None);
    }
}
