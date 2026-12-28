//! Label Studio's JSON export (`JSON` and `JSON-MIN`): one file with a list
//! of tasks.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use super::{
    LoadOptions, Unchecked, files_with_extension, find_image_dir, parent_dir, read_class_names,
    turned_box,
};
use crate::error::{Error, Result};
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Geometry, Item, Shape, Space, display_path, is_image,
};
use crate::rules::{Issue, Rule};

/// Whether the JSON file is a list of Label Studio tasks. A COCO file is an
/// object. A file of COCO results is a list too, and so is one of Create ML,
/// with the `coordinates` of every box.
pub(crate) fn is_label_studio(path: &Path) -> bool {
    super::file_start(path).is_some_and(|s| {
        s.trim_start().starts_with('[')
            && !s.contains("\"category_id\"")
            && !is_create_ml(&s)
            && ["\"annotations\"", "\"completions\"", "\"data\"", "labels\""]
                .iter()
                .any(|key| s.contains(key))
    })
}

/// Whether a JSON file that starts like this is one of Create ML:
/// `[{"image": "a.jpg", "annotations": [{"label": "cat", "coordinates": ...`.
pub(crate) fn is_create_ml(start: &str) -> bool {
    start.trim_start().starts_with('[')
        && start.contains("\"coordinates\"")
        && start.contains("\"label\"")
        && !start.contains("\"data\"")
        && !start.contains("labels\"")
}

/// The Label Studio exports directly in `dir`.
pub(crate) fn find_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = files_with_extension(dir, "json")
        .filter(|p| is_label_studio(p))
        .collect();
    files.sort();
    files
}

type Object = Map<String, Value>;

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let file = if path.is_file() {
        path.to_path_buf()
    } else {
        super::only_file(path, find_files(path), "Label Studio .json")?
    };
    let text = fs::read_to_string(&file).map_err(|e| Error::io(&file, e))?;
    let tasks = read_tasks(text.trim_start_matches('\u{feff}'), opts.geometry)
        .map_err(|source| Error::Json {
            path: file.clone(),
            source,
        })?
        .ok_or_else(|| {
            Error::Invalid(format!(
                "`{}` holds a list in a layout that labelint does not know; it reads COCO, and the JSON and JSON-MIN exports of Label Studio",
                file.display()
            ))
        })?;
    drop(text);

    let disp = display_path(&file);
    let mut ds = Dataset::new(Format::LabelStudio, parent_dir(&file));
    let mut unchecked = Unchecked::default();
    // Class names per annotation, resolved to ids once all names are known.
    let mut names: Vec<Vec<String>> = Vec::new();
    // What to look for in the image directories, per item.
    let mut wanted: Vec<Vec<String>> = Vec::new();
    for task in &tasks {
        // Skipped by every annotator: not in any export.
        if !task.versions.is_empty() && task.versions.iter().all(|v| v.skipped) {
            continue;
        }
        let versions: Vec<&Version> = task.versions.iter().filter(|v| !v.skipped).collect();
        if versions.len() > 1 {
            unchecked.add("further annotations of a task", "");
        }
        let regions = match oldest(&versions) {
            Some(v) => v.regions.as_slice(),
            None => &[],
        };
        let labelled: BTreeSet<&str> = regions
            .iter()
            .filter(|r| !r.labels.is_empty())
            .filter_map(|r| r.id.as_deref())
            .collect();

        // A task can show several images, each under its own control or page.
        let mut items: BTreeMap<(&str, u64), usize> = BTreeMap::new();
        let mut new_item = |ds: &mut Dataset, names: &mut Vec<Vec<String>>, to: (&str, u64)| {
            let url = image_url(&task.data, to);
            let files = url.map(file_names).unwrap_or_default();
            ds.items.push(Item {
                rel_name: match files.first() {
                    Some(f) => f.clone(),
                    None => format!("task-{}", task.id),
                },
                label_path: Some(file.clone()),
                source_id: Some(task.id.clone()),
                label_missing: versions.is_empty(),
                ..Item::default()
            });
            wanted.push(files);
            names.push(Vec::new());
            ds.items.len() - 1
        };
        if regions.is_empty() {
            new_item(&mut ds, &mut names, ("", 0));
        }
        for (k, region) in regions.iter().enumerate() {
            let to = (region.to_name.as_str(), region.page);
            let i = *items
                .entry(to)
                .or_insert_with(|| new_item(&mut ds, &mut names, to));
            let item = &mut ds.items[i];
            item.declared_size = item.declared_size.or(region.size);
            let id = region.id.as_deref();
            let problem = match &region.drawn {
                Drawn::Nothing => None,
                Drawn::Unchecked(what) => {
                    unchecked.add(what, "");
                    None
                }
                // The same region is listed again with its label.
                _ if region.labels.is_empty() && id.is_some_and(|id| labelled.contains(id)) => None,
                _ if region.labels.is_empty() => {
                    Some("has no label, so a YOLO export leaves it out")
                }
                Drawn::Bad(problem) => Some(*problem),
                Drawn::Object(shape, bbox, geometry, degenerate_polygon) => {
                    // With several labels, every export writes one object each.
                    for label in &region.labels {
                        names[i].push(label.clone());
                        item.annotations.push(Annotation {
                            class_id: -1,
                            bbox: *bbox,
                            space: Space::Normalized,
                            crowd: false,
                            shape: *shape,
                            geometry: geometry.clone().map(Box::new),
                            degenerate_polygon: *degenerate_polygon,
                            line: None,
                            source_id: Some(k as i64 + 1),
                            track: None,
                        });
                    }
                    None
                }
            };
            if let Some(problem) = problem {
                let message = format!(
                    "task {}, region {} on `{}`: {problem}",
                    task.id,
                    k + 1,
                    item.rel_name
                );
                ds.issues.push(
                    Issue::new(Rule::ParseError, message)
                        .file(disp.clone())
                        .on(i),
                );
            }
        }
    }
    if ds.items.is_empty() || wanted.iter().all(Vec::is_empty) {
        return Err(Error::Invalid(format!(
            "{} has no task with an image and an annotation",
            file.display()
        )));
    }

    find_images(&mut ds, &wanted, &file, opts);
    let classes = match &opts.classes_file {
        Some(f) => read_class_names(f)?,
        // The export does not hold the labelling setup. Label Studio's own
        // exports sort the names too, but also number the labels nobody used.
        None => {
            let used: BTreeSet<&String> = names.iter().flatten().collect();
            used.into_iter().cloned().collect()
        }
    };
    let ids = classes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i64))
        .collect();
    super::resolve_classes(&mut ds, &names, &ids);
    ds.classes = classes
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;
    ds.issues.extend(unchecked.issue(&file));
    Ok(ds)
}

struct Task {
    id: String,
    /// The values of the task, such as the address of its image.
    data: Object,
    versions: Vec<Version>,
    /// From a JSON-MIN export, which has one entry per annotation.
    min: bool,
    /// Has lists of objects, and none of them is a region of Label Studio.
    foreign: bool,
}

/// One person's annotation of a task.
struct Version {
    created_at: String,
    /// The annotator pressed "Skip".
    skipped: bool,
    regions: Vec<Region>,
}

/// One entry of the result list: a drawn region, or a choice, a text, ...
struct Region {
    id: Option<String>,
    to_name: String,
    /// The index of the image in a task with a list of images.
    page: u64,
    labels: Vec<String>,
    drawn: Drawn,
    /// The image size, if the entry has it.
    size: Option<(u32, u32)>,
}

/// The version to check. With several, Label Studio's YOLO export writes one
/// after the other to the same file, and the oldest is the last.
fn oldest<'a>(versions: &[&'a Version]) -> Option<&'a Version> {
    versions
        .iter()
        .rev()
        .min_by_key(|v| v.created_at.as_str())
        .copied()
}

/// Reads the tasks of either export; `None` when it is something else. Large
/// exports are read task by task, as the whole tree takes ten times the size
/// of the file.
fn read_tasks(text: &str, geometry: bool) -> serde_json::Result<Option<Vec<Task>>> {
    let raw: Vec<&RawValue> = match serde_json::from_str(text) {
        Ok(raw) => raw,
        Err(e) if e.is_data() => return Ok(None),
        Err(e) => return Err(e),
    };
    let read: Option<Vec<Task>> = raw
        .par_iter()
        .enumerate()
        .map(|(k, t)| read_task(k, serde_json::from_str(t.get()).ok()?, geometry))
        .collect();
    let Some(read) = read else {
        return Ok(None);
    };
    // Many tools write a list of images with a list of objects each, BDD100K
    // for one. Read as Label Studio's, they would have no boxes and no problems.
    let has_regions = |t: &Task| t.versions.iter().any(|v| !v.regions.is_empty());
    if read.iter().any(|t| t.foreign) && !read.iter().any(has_regions) {
        return Ok(None);
    }
    let mut tasks: Vec<Task> = Vec::with_capacity(read.len());
    let mut by_id: HashMap<String, usize> = HashMap::new();
    for task in read {
        if task.min {
            if let Some(&i) = by_id.get(&task.id) {
                tasks[i].versions.extend(task.versions);
                continue;
            }
            by_id.insert(task.id.clone(), tasks.len());
        }
        tasks.push(task);
    }
    Ok(Some(tasks))
}

fn read_task(k: usize, mut task: Object, geometry: bool) -> Option<Task> {
    let id = match task.get("id") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => format!("#{}", k + 1),
    };
    let versions = task.get("annotations").or_else(|| task.get("completions"));
    if let (Some(Value::Object(_)), Some(Value::Array(versions))) = (task.get("data"), versions) {
        let versions = versions
            .iter()
            .filter_map(Value::as_object)
            .map(|v| read_version(v, geometry))
            .collect();
        let Some(Value::Object(data)) = task.remove("data") else {
            return None;
        };
        return Some(Task {
            id,
            data,
            versions,
            min: false,
            foreign: false,
        });
    }
    // JSON-MIN: the data, and the results by the name of their control.
    let objects = task.values().filter_map(Value::as_array).flatten();
    let (results, others): (Vec<&Object>, Vec<&Object>) = objects
        .filter_map(Value::as_object)
        .partition(|r| r.contains_key("original_width") || !labels_of(r).is_empty());
    let foreign = results.is_empty() && !others.is_empty();
    let regions = results
        .into_iter()
        .map(|r| read_entry(r, r, geometry))
        .collect();
    let version = Version {
        created_at: text(&task, "created_at").to_string(),
        skipped: false,
        regions,
    };
    task.retain(|_, v| match v {
        Value::Array(list) => list.iter().all(Value::is_string),
        _ => true,
    });
    Some(Task {
        id,
        data: task,
        versions: vec![version],
        min: true,
        foreign,
    })
}

fn text<'a>(object: &'a Object, key: &str) -> &'a str {
    object.get(key).and_then(Value::as_str).unwrap_or_default()
}

fn read_version(version: &Object, geometry: bool) -> Version {
    let is = |key| version.get(key).and_then(Value::as_bool).unwrap_or(false);
    Version {
        created_at: text(version, "created_at").to_string(),
        skipped: is("was_cancelled") || is("skipped"),
        regions: version
            .get("result")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter_map(|r| Some(read_entry(r, r.get("value")?.as_object()?, geometry)))
            .collect(),
    }
}

fn read_entry(entry: &Object, value: &Object, geometry: bool) -> Region {
    let dim = |key| {
        let v = entry.get(key)?.as_f64()?;
        (v >= 1.0).then_some(v.round() as u32)
    };
    let size = dim("original_width").zip(dim("original_height"));
    Region {
        id: entry.get("id").and_then(Value::as_str).map(str::to_string),
        to_name: text(entry, "to_name").to_string(),
        page: entry.get("item_index").and_then(Value::as_u64).unwrap_or(0),
        labels: labels_of(value),
        // `rectanglelabels`, `choices`, ...; JSON-MIN does not have it.
        drawn: read_region(text(entry, "type"), value, size, geometry),
        size,
    }
}

/// The labels of a region, whatever control it was drawn with: the list under
/// `rectanglelabels`, `polygonlabels`, `labels`, ...
fn labels_of(value: &Object) -> Vec<String> {
    value
        .iter()
        .filter(|(key, _)| key.ends_with("labels"))
        .filter_map(|(_, v)| v.as_array())
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

#[derive(Debug, PartialEq)]
enum Drawn {
    Object(Shape, BBox, Option<Geometry>, bool),
    /// A kind of region that labelint does not check, in the plural.
    Unchecked(&'static str),
    Bad(&'static str),
    /// Not a region: a text, a rating, a relation, ...
    Nothing,
}

/// Reads a region. Label Studio writes percentages of the image size; boxes
/// and polygons come out as fractions of it.
fn read_region(kind: &str, v: &Object, size: Option<(u32, u32)>, geometry: bool) -> Drawn {
    match kind {
        // A question about a region repeats the region's coordinates.
        "choices" if !v.contains_key("x") && !v.contains_key("points") => {
            return Drawn::Unchecked("image choices");
        }
        "choices" | "textarea" | "taxonomy" | "rating" | "number" | "datetime" | "relation" => {
            return Drawn::Nothing;
        }
        _ => {}
    }
    let num = |key: &str| v.get(key).and_then(Value::as_f64);
    // Turning works in pixels: a percent is not as wide as it is high.
    let (w, h) = match size {
        Some((w, h)) => (f64::from(w) / 100.0, f64::from(h) / 100.0),
        None => (1.0, 1.0),
    };
    let rotation = num("rotation").unwrap_or(0.0);
    let turned = rotation % 360.0 != 0.0;
    let fractions = |bbox: BBox, mut ring: Vec<f64>| {
        let (sx, sy) = (1.0 / (100.0 * w), 1.0 / (100.0 * h));
        for p in ring.chunks_mut(2) {
            p[0] *= sx;
            p[1] *= sy;
        }
        (
            bbox.scale(sx, sy),
            Geometry {
                polygons: vec![ring],
                keypoints: Vec::new(),
            },
        )
    };
    const NO_SIZE: Drawn = Drawn::Bad(
        "is turned, but has no original_width and original_height to turn it with, so a YOLO OBB export leaves it out",
    );

    if let Some(points) = v.get("points").and_then(Value::as_array) {
        let ring: Option<Vec<f64>> = points
            .iter()
            .flat_map(|p| [p.get(0), p.get(1)])
            .map(|c| c?.as_f64())
            .collect();
        return match ring {
            Some(ring) if ring.len() >= 6 => {
                let ring: Vec<f64> = ring.iter().map(|c| c / 100.0).collect();
                let bbox = super::ring_bbox(&ring);
                let degenerate = super::polygon_is_degenerate(std::slice::from_ref(&ring), bbox);
                let geometry = geometry.then(|| Geometry {
                    polygons: vec![ring],
                    keypoints: Vec::new(),
                });
                Drawn::Object(Shape::Polygon, bbox, geometry, degenerate)
            }
            Some(_) => Drawn::Bad("is a polygon with fewer than three points"),
            None => Drawn::Bad("has points that are not pairs of numbers"),
        };
    }
    if let (Some(rx), Some(ry)) = (num("radiusX"), num("radiusY")) {
        let (Some(x), Some(y)) = (num("x"), num("y")) else {
            return Drawn::Bad("is an ellipse without a centre");
        };
        if turned && size.is_none() {
            return NO_SIZE;
        }
        let (bbox, ring) = super::ellipse([x * w, y * h], [rx * w, ry * h], rotation);
        let (bbox, ring) = fractions(bbox, ring);
        let degenerate = super::polygon_is_degenerate(&ring.polygons, bbox);
        return Drawn::Object(Shape::Polygon, bbox, geometry.then_some(ring), degenerate);
    }
    if v.contains_key("rle") || kind.starts_with("bitmask") {
        return Drawn::Unchecked("brush masks");
    }
    if v.contains_key("vertices") || kind.starts_with("vector") {
        return Drawn::Unchecked("vectors");
    }
    if v.contains_key("sequence") {
        return Drawn::Unchecked("video regions");
    }
    if kind.starts_with("keypoint") || v.contains_key("keypointlabels") {
        return Drawn::Unchecked("keypoints");
    }
    let (Some(x), Some(y), Some(bw), Some(bh)) = (num("x"), num("y"), num("width"), num("height"))
    else {
        return if kind.starts_with("rectangle") {
            Drawn::Bad("needs the numbers x, y, width and height")
        } else {
            Drawn::Nothing
        };
    };
    let b = BBox::from_xywh(x, y, bw, bh);
    if !turned {
        return Drawn::Object(Shape::Box, b.scale(0.01, 0.01), None, false);
    }
    if size.is_none() {
        return NO_SIZE;
    }
    // Label Studio turns a box around its top left corner.
    let b = b.scale(w, h);
    let (bbox, ring) = turned_box(&b, [b.x0, b.y0], rotation);
    let (bbox, ring) = fractions(bbox, ring);
    Drawn::Object(Shape::OrientedBox, bbox, Some(ring), false)
}

/// The address of the image a region is on. The name of the control (`image`)
/// is usually also the name of the task's value, and otherwise the value that
/// looks like an image is taken.
fn image_url<'a>(data: &'a Object, (to_name, page): (&str, u64)) -> Option<&'a str> {
    let url = |v: &'a Value| match v {
        Value::String(s) => Some(s.as_str()).filter(|s| !s.is_empty()),
        Value::Array(list) => list.get(page as usize)?.as_str(),
        _ => None,
    };
    let looks_right =
        |s: &&str| is_image(Path::new(s.split(['?', '#']).next().unwrap_or_default()));
    [to_name, "image", "img", "image_url", "url"]
        .iter()
        .find_map(|key| url(data.get(*key)?))
        .or_else(|| data.values().filter_map(url).find(looks_right))
}

/// The names an image can have on disk, best first. An address ends with the
/// path of the file, of which any part can be missing on disk, and Label
/// Studio puts eight hex digits before the name of an uploaded file.
fn file_names(url: &str) -> Vec<String> {
    if url.starts_with("data:") {
        return Vec::new();
    }
    let path = if let Some((_, d)) = url.split_once("/data/local-files/?d=") {
        percent_decode(d)
    } else if let Some((_, upload)) = url.split_once("/data/upload/") {
        // The number of the project comes first.
        percent_decode(upload.split_once('/').map_or(upload, |(_, f)| f))
    } else if let Some((_, rest)) = url.split_once("://") {
        let path = rest.split_once('/').map_or(rest, |(_, p)| p);
        percent_decode(path.split(['?', '#']).next().unwrap_or_default())
    } else {
        url.replace('\\', "/")
    };
    let path = path.trim_start_matches('/');
    let mut names = vec![path.to_string()];
    let mut rest = path;
    while let Some((_, tail)) = rest.split_once('/') {
        names.push(tail.to_string());
        rest = tail;
    }
    if let Some((prefix, name)) = rest.split_once('-')
        && prefix.len() == 8
        && prefix.bytes().all(|b| b.is_ascii_hexdigit())
    {
        names.push(name.to_string());
    }
    names.retain(|n| !n.is_empty());
    names
}

/// Replaces `%20` and the like.
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = s.get(i + 1..i + 3).filter(|_| bytes[i] == b'%');
        match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(b) => {
                out.push(b);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn find_images(ds: &mut Dataset, wanted: &[Vec<String>], file: &Path, opts: &LoadOptions) {
    let image_in = |dir: &Path, names: &[String]| {
        names
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file() && is_image(p))
    };
    let dir = find_image_dir(file, opts.images_dir.as_deref(), |dir| {
        wanted
            .iter()
            .take(25)
            .filter(|names| image_in(dir, names).is_some())
            .count()
    });
    for (item, names) in ds.items.iter_mut().zip(wanted) {
        let found = dir.as_ref().and_then(|d| image_in(d, names));
        item.image_exists = found.is_some();
        item.image_unresolved = dir.is_none() || names.is_empty();
        item.image_path = match (found, &dir) {
            (Some(path), _) => path,
            (None, Some(dir)) => dir.join(&item.rel_name),
            (None, None) => PathBuf::from(&item.rel_name),
        };
    }
    if dir.is_none() {
        ds.issues.push(
            Issue::new(
                Rule::ImagesNotFound,
                "could not find the images of this export; a JSON export has only their addresses, so pass --images DIR",
            )
            .file(display_path(file)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read(entry: Value) -> Drawn {
        let entry = entry.as_object().unwrap();
        read_entry(entry, entry["value"].as_object().unwrap(), true).drawn
    }

    #[test]
    fn boxes_turn_around_their_top_left_corner_in_pixels() {
        let region = |rotation: f64| {
            read(json!({
                "type": "rectanglelabels",
                "original_width": 200, "original_height": 100,
                "value": {"x": 50, "y": 50, "width": 20, "height": 10,
                          "rotation": rotation, "rectanglelabels": ["a"]}
            }))
        };
        let Drawn::Object(Shape::Box, b, None, _) = region(0.0) else {
            panic!("not a box");
        };
        assert!((b.x0 - 0.5).abs() < 1e-9 && (b.x1 - 0.7).abs() < 1e-9);
        // 40 x 10 px at (100, 50), turned a quarter: 10 x 40 px to its left.
        let Drawn::Object(Shape::OrientedBox, b, Some(g), _) = region(90.0) else {
            panic!("not turned");
        };
        for (v, want) in [(b.x0, 0.45), (b.y0, 0.5), (b.x1, 0.5), (b.y1, 0.9)] {
            assert!((v - want).abs() < 1e-9, "{b:?}");
        }
        assert_eq!(&g.polygons[0][..2], [0.5, 0.5]);
    }

    #[test]
    fn other_regions() {
        let kind = |entry| match read(entry) {
            Drawn::Object(shape, b, _, _) => {
                format!("{shape:?} {:.2} {:.2} {:.2} {:.2}", b.x0, b.y0, b.x1, b.y1)
            }
            other => format!("{other:?}"),
        };
        assert_eq!(
            kind(json!({"value": {"points": [[10, 20], [30, 20], [30, 60]]}})),
            "Polygon 0.10 0.20 0.30 0.60"
        );
        assert_eq!(
            kind(json!({"value": {"x": 50, "y": 50, "radiusX": 10, "radiusY": 20}})),
            "Polygon 0.40 0.30 0.60 0.70"
        );
        assert!(kind(json!({"value": {"points": [[10, 20], [30, 20]]}})).contains("fewer"));
        assert!(kind(json!({"value": {"points": [[10], [30, 20], [1, 2]]}})).contains("pairs"));
        let turned = json!({"value": {"x": 1, "y": 1, "width": 2, "height": 3, "rotation": 5}});
        assert!(kind(turned).contains("original_width"));
        let brush = json!({"type": "brushlabels", "value": {"format": "rle", "rle": [0, 1]}});
        assert_eq!(read(brush), Drawn::Unchecked("brush masks"));
        let point = json!({"type": "keypointlabels", "value": {"x": 1, "y": 1, "width": 0.3}});
        assert_eq!(read(point), Drawn::Unchecked("keypoints"));
        let about = json!({"id": "a", "type": "choices",
                           "value": {"x": 1, "y": 1, "width": 2, "height": 3, "choices": ["b"]}});
        assert_eq!(read(about), Drawn::Nothing);
    }

    #[test]
    fn names_of_an_image_on_disk() {
        let names = |url| file_names(url).join(" ");
        assert_eq!(
            names("/data/upload/12/1a2b3c4d-my%20cat.jpg"),
            "1a2b3c4d-my cat.jpg my cat.jpg"
        );
        assert_eq!(
            names("/data/local-files/?d=set%2Fa/b.jpg"),
            "set/a/b.jpg a/b.jpg b.jpg"
        );
        assert_eq!(names("s3://bucket/a/b.jpg"), "a/b.jpg b.jpg");
        assert_eq!(names("https://host/b.jpg?sig=a/b"), "b.jpg");
        assert_eq!(names("b-c.jpg"), "b-c.jpg");
        assert_eq!(names("data:image/png;base64,AAAA"), "");
        assert_eq!(percent_decode("50%-é%C3%A9%"), "50%-éé%");
    }

    #[test]
    fn picks_the_oldest_version() {
        let json = json!([{
            "id": 7, "data": {"image": "a.jpg"},
            "annotations": [
                {"created_at": "2026-02-01", "result": []},
                {"created_at": "2026-01-01", "was_cancelled": true, "result": []},
                {"created_at": "2026-01-05", "result": [{"value": {"x": 1}}]},
            ]
        }]);
        let read = |json: &Value| read_tasks(&json.to_string(), true).unwrap();
        let tasks = read(&json).unwrap();
        let versions: Vec<_> = tasks[0].versions.iter().filter(|v| !v.skipped).collect();
        assert_eq!(oldest(&versions).unwrap().created_at, "2026-01-05");
        assert!(read(&json!({"images": []})).is_none());
        assert!(read_tasks("[{", true).is_err());
    }
}
