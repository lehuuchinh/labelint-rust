//! LabelMe datasets: one `.json` file per image, as LabelMe and
//! X-AnyLabeling write them.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use rayon::prelude::*;
use serde::Deserialize;

use super::folder::SPLIT_NAMES;
use super::{
    LoadOptions, Unchecked, extension, files_with_extension, parent_dir, polygon_is_degenerate,
    read_class_names, ring_bbox,
};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Geometry, IMAGE_EXTENSIONS, Item, Shape, Space,
    display_path,
};
use crate::rules::{Issue, Rule};

/// The first two lines of the `labels.txt` that LabelMe's converters read:
/// the label of regions to leave out, and the background. Neither is a class.
const NO_CLASS: [&str; 2] = ["__ignore__", "_background_"];

/// Whether the JSON file looks like a LabelMe annotation: an object with
/// `shapes`, not a COCO dataset.
pub(crate) fn is_labelme(path: &Path) -> bool {
    super::file_start(path).is_some_and(|s| {
        s.trim_start().starts_with('{')
            && ["\"shapes\"", "\"imagePath\"", "\"imageData\""]
                .iter()
                .any(|key| s.contains(key))
            && !s.contains("\"annotations\"")
    })
}

/// Whether `dir` directly contains a LabelMe `.json` file.
pub(crate) fn has_labelme_json(dir: &Path) -> bool {
    files_with_extension(dir, "json")
        .take(10)
        .any(|p| is_labelme(&p))
}

/// Whether an image of the same name lies next to the file. A label file that
/// was cut short does not look like LabelMe's, but should be reported.
fn is_beside_image(json: &Path) -> bool {
    IMAGE_EXTENSIONS
        .iter()
        .any(|ext| json.with_extension(ext).is_file())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelMeFile {
    image_path: Option<String>,
    image_width: Option<f64>,
    image_height: Option<f64>,
    shapes: Option<Vec<LabelMeShape>>,
}

#[derive(Deserialize)]
struct LabelMeShape {
    label: Option<String>,
    #[serde(default)]
    points: Vec<Vec<f64>>,
    shape_type: Option<String>,
    group_id: Option<serde_json::Value>,
}

/// Key for grouping polygons of the same object; `null` and blank strings do
/// not group.
fn group_key(group_id: Option<&serde_json::Value>) -> Option<String> {
    match group_id? {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) if s.trim().is_empty() => None,
        serde_json::Value::String(s) => Some(format!("s:{s}")),
        other => Some(format!("v:{other}")),
    }
}

/// What one file holds.
#[derive(Default)]
struct Loaded {
    item: Item,
    /// The class of every annotation of the item.
    names: Vec<String>,
    /// Shapes that are not checked: their kind and label.
    unchecked: Vec<(&'static str, String)>,
    issues: Vec<Issue>,
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let (root, jsons) = if path.is_file() {
        (parent_dir(path), vec![path.to_path_buf()])
    } else {
        // Other JSON files, such as a list of classes, may lie in between.
        let jsons: Vec<PathBuf> = walk_files(path)
            .into_iter()
            .filter(|p| extension(p).as_deref() == Some("json"))
            .filter(|p| is_labelme(p) || is_beside_image(p))
            .collect();
        if jsons.is_empty() {
            return Err(Error::Invalid(format!(
                "no LabelMe .json files found in `{}`",
                path.display()
            )));
        }
        (path.to_path_buf(), jsons)
    };

    let mut ds = Dataset::new(Format::LabelMe, root.clone());
    let mut names: Vec<Vec<String>> = Vec::new();
    let mut unchecked = Unchecked::default();
    let loaded: Vec<Loaded> = jsons
        .par_iter()
        .map(|json| load_json(&root, json, opts))
        .collect();
    for file in loaded {
        ds.items.push(file.item);
        names.push(file.names);
        ds.issues.extend(file.issues);
        for (what, label) in file.unchecked {
            unchecked.add(what, &label);
        }
    }
    // One note for the dataset, as there is a file for every image.
    ds.issues.extend(unchecked.issue(&root));

    let class_names = class_names(&root, &names, &unchecked, opts)?;
    let ids: BTreeMap<&str, i64> = class_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i64))
        .collect();
    super::resolve_classes(&mut ds, &names, &ids);
    ds.classes = class_names
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;
    Ok(ds)
}

/// The classes: the given list, or `labels.txt` or `classes.txt` in the
/// dataset, or else the labels in use, sorted. Labels in the dataset's own
/// list that only unchecked shapes use are left out, as they would look unused.
fn class_names(
    root: &Path,
    names: &[Vec<String>],
    unchecked: &Unchecked,
    opts: &LoadOptions,
) -> Result<Vec<String>> {
    let used: BTreeSet<&str> = names.iter().flatten().map(String::as_str).collect();
    let mut list = match &opts.classes_file {
        Some(file) => read_class_names(file)?,
        None => {
            let found = ["classes.txt", "labels.txt"]
                .iter()
                .map(|f| root.join(f))
                .find(|p| p.is_file());
            let Some(file) = found else {
                return Ok(used.iter().map(|n| n.to_string()).collect());
            };
            let mut list = read_class_names(&file)?;
            list.retain(|n| used.contains(n.as_str()) || !unchecked.labels.contains(n));
            list
        }
    };
    list.retain(|n| !NO_CLASS.contains(&n.as_str()));
    Ok(list)
}

fn load_json(root: &Path, json_path: &Path, opts: &LoadOptions) -> Loaded {
    let disp = display_path(json_path);
    let stem = json_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let split = split_of(root, json_path);
    let mut out = Loaded::default();
    out.item.label_path = Some(json_path.to_path_buf());
    out.item.source_id = Some(stem.clone());
    out.item.split = split.to_string();

    let parsed = fs::read_to_string(json_path)
        .map_err(|e| format!("cannot read file: {e}"))
        .and_then(|text| {
            serde_json::from_str::<LabelMeFile>(text.trim_start_matches('\u{feff}'))
                .map_err(|e| format!("invalid JSON: {e}"))
        });
    let parsed = match parsed {
        Ok(v) => v,
        Err(why) => {
            out.issues
                .push(Issue::new(Rule::ParseError, why).file(disp));
            out.item.image_unresolved = true;
            return out;
        }
    };

    // LabelMe on Windows writes `..\images\0001.jpg`.
    let image_path = parsed
        .image_path
        .as_deref()
        .map(|p| p.trim().replace('\\', "/"))
        .filter(|p| !p.is_empty());
    let (image_path, exists) = resolve_image(root, json_path, &stem, image_path.as_deref(), opts);
    out.item.rel_name = name_in_split(root, &image_path, split);
    out.item.image_path = image_path;
    out.item.image_exists = exists;

    if let (Some(w), Some(h)) = (parsed.image_width, parsed.image_height)
        && w.is_finite()
        && h.is_finite()
        && w >= 1.0
        && h >= 1.0
    {
        out.item.declared_size = Some((w.round() as u32, h.round() as u32));
    }

    let mut groups: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (k, shape) in parsed.shapes.unwrap_or_default().iter().enumerate() {
        let Some(label) = shape
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            out.issues.push(
                Issue::new(Rule::ParseError, format!("shape {} has no label", k + 1)).file(&disp),
            );
            continue;
        };
        if label == NO_CLASS[0] {
            out.unchecked.push(("regions to ignore", String::new()));
            continue;
        }
        let kind = shape.shape_type.as_deref().unwrap_or("polygon");
        if let Some(what) = unchecked_shape(kind) {
            out.unchecked.push((what, label.to_string()));
            continue;
        }
        let gkey = (kind == "polygon")
            .then(|| group_key(shape.group_id.as_ref()))
            .flatten();
        let keep_geom = opts.geometry || gkey.is_some();
        let (ann_shape, bbox, geometry, degenerate) =
            match read_shape(kind, &shape.points, keep_geom) {
                Ok(v) => v,
                Err(reason) => {
                    out.issues.push(
                        Issue::new(
                            Rule::ParseError,
                            format!("shape {} (`{label}`) {reason}", k + 1),
                        )
                        .file(&disp),
                    );
                    continue;
                }
            };

        if let Some(gkey) = gkey {
            let key = (label.to_string(), gkey);
            if let Some(&idx) = groups.get(&key) {
                let ann = &mut out.item.annotations[idx];
                ann.bbox.x0 = ann.bbox.x0.min(bbox.x0);
                ann.bbox.y0 = ann.bbox.y0.min(bbox.y0);
                ann.bbox.x1 = ann.bbox.x1.max(bbox.x1);
                ann.bbox.y1 = ann.bbox.y1.max(bbox.y1);
                if let (Some(dst), Some(src)) = (ann.geometry.as_deref_mut(), geometry) {
                    dst.polygons.extend(src.polygons);
                    ann.degenerate_polygon = polygon_is_degenerate(&dst.polygons, ann.bbox);
                }
                continue;
            }
            groups.insert(key, out.item.annotations.len());
        }

        out.names.push(label.to_string());
        out.item.annotations.push(Annotation {
            class_id: -1,
            bbox,
            space: Space::Pixel,
            crowd: false,
            shape: ann_shape,
            geometry: geometry.map(Box::new),
            degenerate_polygon: degenerate,
            line: None,
            source_id: Some(k as i64 + 1),
            track: None,
        });
    }
    if !opts.geometry {
        for ann in &mut out.item.annotations {
            if ann.shape == Shape::Polygon {
                ann.geometry = None;
            }
        }
    }
    out
}

/// The split of a file: the first folder on its way that is named like one,
/// as in `train/0001.json` and `labels/val/0001.json`.
fn split_of(root: &Path, file: &Path) -> &'static str {
    let dir = file.strip_prefix(root).unwrap_or(file).parent();
    dir.into_iter()
        .flat_map(Path::components)
        .filter_map(|c| c.as_os_str().to_str())
        .find_map(|c| SPLIT_NAMES.iter().find(|s| c.eq_ignore_ascii_case(s)))
        .copied()
        .unwrap_or_default()
}

/// The path of an image inside the folders `images` and that of its split,
/// which `convert` makes again. Only the name, for an image elsewhere.
fn name_in_split(root: &Path, image: &Path, split: &str) -> String {
    let name = image.file_name().map(Path::new).unwrap_or(image);
    let mut rel = image.strip_prefix(root).unwrap_or(name);
    while let Some(first) = rel.components().next().and_then(|c| c.as_os_str().to_str())
        && rel != name
        && (first == "images" || first.eq_ignore_ascii_case(split))
    {
        rel = rel.strip_prefix(first).unwrap_or(name);
    }
    display_path(rel)
}

/// Kinds of shapes that are counted but not checked.
fn unchecked_shape(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "rectangle" | "rotation" | "polygon" | "circle" | "mask" => return None,
        "line" => "lines",
        "linestrip" => "line strips",
        "point" | "points" => "points",
        _ => "other shapes",
    })
}

type Drawn = (Shape, BBox, Option<Geometry>, bool);

/// Reads the points of a shape; an error says what is wrong with them.
fn read_shape(
    kind: &str,
    points: &[Vec<f64>],
    keep_geometry: bool,
) -> std::result::Result<Drawn, &'static str> {
    let mut ring = Vec::with_capacity(points.len() * 2);
    for p in points {
        match p.as_slice() {
            [x, y, ..] if x.is_finite() && y.is_finite() => ring.extend([*x, *y]),
            _ => return Err("has points that are not pairs of numbers"),
        }
    }
    let polygon = |ring: Vec<f64>, bbox: BBox| {
        let degenerate = polygon_is_degenerate(std::slice::from_ref(&ring), bbox);
        let geometry = keep_geometry.then(|| Geometry {
            polygons: vec![ring],
            keypoints: Vec::new(),
        });
        (Shape::Polygon, bbox, geometry, degenerate)
    };
    match (kind, ring.as_slice()) {
        // LabelMe keeps two opposite corners, and X-AnyLabeling all four.
        ("rectangle", [_, _, _, _] | [_, _, _, _, _, _, _, _]) => {
            Ok((Shape::Box, ring_bbox(&ring), None, false))
        }
        ("rectangle", _) => Err("is a rectangle without two corner points"),
        // X-AnyLabeling's oriented box.
        ("rotation", [_, _, _, _, _, _, _, _]) => {
            let bbox = ring_bbox(&ring);
            let geometry = Geometry {
                polygons: vec![ring],
                keypoints: Vec::new(),
            };
            Ok((Shape::OrientedBox, bbox, Some(geometry), false))
        }
        ("rotation", _) => Err("is a rotated box without four corner points"),
        ("circle", &[cx, cy, x, y]) => {
            let radius = (x - cx).hypot(y - cy);
            let (bbox, ring) = super::ellipse([cx, cy], [radius, radius], 0.0);
            Ok(polygon(ring, bbox))
        }
        ("circle", _) => Err("is a circle without its centre and a point on it"),
        // The corner pixels of the mask, both inside it.
        ("mask", &[x0, y0, x1, y1]) => {
            let bbox = BBox::from_xywh(x0, y0, x1 - x0 + 1.0, y1 - y0 + 1.0);
            Ok((Shape::Polygon, bbox, None, false))
        }
        ("mask", _) => Err("is a mask without two corner points"),
        (_, [_, _, _, _, _, _, ..]) => {
            let bbox = ring_bbox(&ring);
            Ok(polygon(ring, bbox))
        }
        _ => Err("is a polygon with fewer than three points"),
    }
}

/// Finds the image of a label file: `imagePath` from the folder of the file,
/// from the dataset, from its `images` folder or from the one given with
/// `--images`, or else a file of that name there, since the path is often
/// the one on the annotator's computer.
fn resolve_image(
    root: &Path,
    json_path: &Path,
    stem: &str,
    image_path: Option<&str>,
    opts: &LoadOptions,
) -> (PathBuf, bool) {
    let mut dirs: Vec<PathBuf> = opts.images_dir.iter().cloned().collect();
    dirs.extend([
        parent_dir(json_path),
        root.to_path_buf(),
        root.join("images"),
    ]);
    let mut candidates = Vec::new();
    for dir in &dirs {
        match image_path {
            Some(rel) => {
                candidates.push(dir.join(rel));
                if let Some(name) = Path::new(rel).file_name() {
                    candidates.push(dir.join(name));
                }
            }
            None => {
                candidates.extend(IMAGE_EXTENSIONS.map(|ext| dir.join(format!("{stem}.{ext}"))));
            }
        }
    }
    match candidates.iter().find(|c| c.is_file()) {
        Some(found) => {
            let short = without_parents(found);
            let found = if short.is_file() { &short } else { found };
            (found.clone(), true)
        }
        None => (without_parents(&candidates[0]), false),
    }
}

/// `ann/../images/a.png` as `images/a.png`.
fn without_parents(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        let last = out.components().next_back();
        if part == Component::ParentDir && matches!(last, Some(Component::Normal(_))) {
            out.pop();
        } else {
            out.push(part);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "labelint_labelme_{name}_{}_{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn loads_rectangle_and_polygon_shapes() {
        let dir = TempDir::new("shapes");
        let img = dir.path().join("sample.jpg");
        fs::write(&img, b"not-a-real-jpg").unwrap();
        fs::write(
            dir.path().join("sample.json"),
            r#"{
                "version": "5.0.1",
                "shapes": [
                    {
                        "label": "cat",
                        "points": [[100.0, 80.0], [10.0, 20.0]],
                        "shape_type": "rectangle"
                    },
                    {
                        "label": "dog",
                        "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 60.0]],
                        "shape_type": "polygon"
                    },
                    {
                        "label": "ignore_line",
                        "points": [[0.0, 0.0], [10.0, 10.0]],
                        "shape_type": "line"
                    }
                ],
                "imagePath": "sample.jpg",
                "imageHeight": 200,
                "imageWidth": 300
            }"#,
        )
        .unwrap();

        let ds = load(
            dir.path(),
            &LoadOptions {
                geometry: true,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(ds.format, Format::LabelMe);
        assert_eq!(ds.classes.len(), 2);
        assert_eq!(ds.classes[0].name, "cat");
        assert_eq!(ds.classes[1].name, "dog");
        assert_eq!(ds.items.len(), 1);
        let item = &ds.items[0];
        assert!(item.image_exists);
        assert_eq!(item.declared_size, Some((300, 200)));
        assert_eq!(item.annotations.len(), 2);
        assert_eq!(item.annotations[0].shape, Shape::Box);
        assert_eq!(
            item.annotations[0].bbox,
            BBox {
                x0: 10.0,
                y0: 20.0,
                x1: 100.0,
                y1: 80.0
            }
        );
        assert_eq!(item.annotations[1].shape, Shape::Polygon);
        assert_eq!(
            item.annotations[1].bbox,
            BBox {
                x0: 10.0,
                y0: 10.0,
                x1: 50.0,
                y1: 60.0
            }
        );
        assert!(item.annotations[1].geometry.is_some());
    }

    #[test]
    fn detects_labelme_over_coco() {
        let dir = TempDir::new("detect");
        let json = dir.path().join("0001.json");
        fs::write(
            &json,
            r#"{"shapes": [], "imagePath": "0001.jpg", "imageWidth": 100, "imageHeight": 100}"#,
        )
        .unwrap();
        assert_eq!(
            crate::io::detect_format(dir.path()).unwrap(),
            Format::LabelMe
        );
        assert_eq!(crate::io::detect_format(&json).unwrap(), Format::LabelMe);
    }

    fn write(dir: &TempDir, name: &str, text: &str) {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    /// A LabelMe file with one shape of the given kind.
    fn one_shape(image: &str, label: &str, kind: &str, points: &str) -> String {
        format!(
            r#"{{"version": "5.4.1", "flags": {{}}, "shapes": [{{"label": "{label}", "points": {points}, "group_id": null, "shape_type": "{kind}", "flags": {{}}}}], "imagePath": "{image}", "imageData": null, "imageHeight": 200, "imageWidth": 300}}"#
        )
    }

    fn boxes(ds: &Dataset) -> Vec<(Shape, [f64; 4])> {
        let all = ds.items.iter().flat_map(|i| &i.annotations);
        all.map(|a| (a.shape, [a.bbox.x0, a.bbox.y0, a.bbox.x1, a.bbox.y1]))
            .collect()
    }

    #[test]
    fn other_json_files_are_left_out_but_broken_labels_are_not() {
        let dir = TempDir::new("others");
        let cat = one_shape("a.jpg", "cat", "rectangle", "[[1, 2], [30, 40]]");
        write(&dir, "a.json", &cat);
        write(&dir, "a.jpg", "img");
        write(&dir, "meta.json", r#"{"names": ["cat"]}"#);
        // Cut short, but it belongs to an image.
        write(&dir, "b.json", "");
        write(&dir, "b.jpg", "img");
        assert_eq!(
            crate::io::detect_format(dir.path()).unwrap(),
            Format::LabelMe
        );
        let ds = load(dir.path(), &LoadOptions::default()).unwrap();
        assert_eq!(ds.items.len(), 2);
        let issues: Vec<(Rule, bool)> = ds
            .issues
            .iter()
            .map(|i| (i.rule, i.file.as_ref().unwrap().ends_with("b.json")))
            .collect();
        assert_eq!(issues, [(Rule::ParseError, true)]);
    }

    #[test]
    fn detects_label_files_in_a_folder_of_their_own() {
        let cat = one_shape("a.jpg", "cat", "rectangle", "[[1, 2], [30, 40]]");
        for folder in ["ann", "labels", "labels/train", "annotations"] {
            let dir = TempDir::new("nested");
            write(&dir, &format!("{folder}/a.json"), &cat);
            write(&dir, "images/a.jpg", "img");
            write(&dir, "meta.json", r#"{"names": ["cat"]}"#);
            let format = crate::io::detect_format(dir.path()).unwrap();
            assert_eq!(format, Format::LabelMe, "{folder}");
            let ds = load(dir.path(), &LoadOptions::default()).unwrap();
            assert!(ds.items[0].image_exists, "{folder}");
        }
        // A COCO file in the dataset folder comes first.
        let dir = TempDir::new("nested-coco");
        write(&dir, "ann/a.json", &cat);
        write(&dir, "coco.json", r#"{"images": [], "annotations": []}"#);
        assert_eq!(crate::io::detect_format(dir.path()).unwrap(), Format::Coco);
        // And so does a YOLO dataset that keeps the JSON files it came from.
        let dir = TempDir::new("nested-yolo");
        write(&dir, "labels/train/a.json", &cat);
        write(&dir, "labels/train/a.txt", "0 0.5 0.5 0.1 0.1");
        assert_eq!(crate::io::detect_format(dir.path()).unwrap(), Format::Yolo);
    }

    #[test]
    fn finds_images_by_windows_paths() {
        let dir = TempDir::new("windows");
        let cat = |path| one_shape(path, "cat", "rectangle", "[[1, 2], [30, 40]]");
        write(&dir, "ann/a.json", &cat(r"..\\images\\a.jpg"));
        // The path on the computer of the annotator.
        write(&dir, "ann/b.json", &cat(r"D:\\work\\b.jpg"));
        write(&dir, "images/a.jpg", "img");
        write(&dir, "images/b.jpg", "img");
        let ds = load(dir.path(), &LoadOptions::default()).unwrap();
        let found: Vec<(bool, &str)> = ds
            .items
            .iter()
            .map(|i| (i.image_exists, i.rel_name.as_str()))
            .collect();
        assert_eq!(found, [(true, "a.jpg"), (true, "b.jpg")]);
        assert_eq!(ds.items[0].image_path, dir.path().join("images/a.jpg"));
    }

    #[test]
    fn folders_named_like_splits_are_the_splits() {
        let dir = TempDir::new("splits");
        for (json, image) in [
            ("train/a.json", "train/a.jpg"),
            ("labels/val/b.json", "images/val/sub/b.jpg"),
        ] {
            let up = "../".repeat(json.matches('/').count());
            let path = format!("{up}{image}");
            write(
                &dir,
                json,
                &one_shape(&path, "cat", "rectangle", "[[1, 2], [30, 40]]"),
            );
            write(&dir, image, "img");
        }
        let ds = load(dir.path(), &LoadOptions::default()).unwrap();
        let mut splits: Vec<&str> = ds.items.iter().map(|i| i.split.as_str()).collect();
        splits.sort_unstable();
        assert_eq!(splits, ["train", "val"]);
        assert_eq!(
            name_in_split(Path::new("d"), Path::new("d/images/val/sub/b.jpg"), "val"),
            "sub/b.jpg"
        );
        assert_eq!(
            name_in_split(Path::new("d"), Path::new("d/images/a.jpg"), ""),
            "a.jpg"
        );
        assert_eq!(
            name_in_split(Path::new("d"), Path::new("e/a.jpg"), ""),
            "a.jpg"
        );
    }

    #[test]
    fn reads_circles_masks_and_the_boxes_of_x_anylabeling() {
        let dir = TempDir::new("kinds");
        for (n, kind, points) in [
            (0, "circle", "[[50, 60], [50, 80]]"),
            (1, "mask", "[[10, 20], [19, 29]]"),
            (2, "rectangle", "[[1, 2], [30, 2], [30, 40], [1, 40]]"),
            (3, "rotation", "[[50, 40], [60, 50], [50, 60], [40, 50]]"),
        ] {
            let json = one_shape(&format!("{n}.jpg"), "cat", kind, points);
            write(&dir, &format!("{n}.json"), &json);
        }
        let ds = load(dir.path(), &LoadOptions::default()).unwrap();
        assert_eq!(ds.issues, vec![]);
        let round = |v: f64| (v * 1e6).round() / 1e6;
        let found: Vec<(Shape, [f64; 4])> = boxes(&ds)
            .into_iter()
            .map(|(s, b)| (s, b.map(round)))
            .collect();
        assert_eq!(
            found,
            [
                (Shape::Polygon, [30.0, 40.0, 70.0, 80.0]),
                (Shape::Polygon, [10.0, 20.0, 20.0, 30.0]),
                (Shape::Box, [1.0, 2.0, 30.0, 40.0]),
                (Shape::OrientedBox, [40.0, 40.0, 60.0, 60.0]),
            ]
        );
    }

    #[test]
    fn counts_what_is_not_checked() {
        let dir = TempDir::new("unchecked");
        let kinds = [
            ("cat", "rectangle", "[[1, 2], [30, 40]]"),
            ("edge", "line", "[[1, 2], [30, 40]]"),
            ("edge", "linestrip", "[[1, 2], [30, 40], [50, 60]]"),
            ("eye", "point", "[[1, 2]]"),
            ("__ignore__", "polygon", "[[1, 2], [30, 40], [50, 60]]"),
        ];
        for (n, (label, kind, points)) in kinds.into_iter().enumerate() {
            let json = one_shape(&format!("{n}.jpg"), label, kind, points);
            write(&dir, &format!("{n}.json"), &json);
        }
        // LabelMe's own list: two names that are no classes, one that only a
        // line uses, and one that nothing uses.
        let list = "__ignore__\n_background_\nedge\ncat\ndog\n";
        write(&dir, "labels.txt", list);
        let ds = load(dir.path(), &LoadOptions::default()).unwrap();
        let names: Vec<&str> = ds.classes.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["cat", "dog"]);
        assert_eq!(boxes(&ds).len(), 1);
        let notes: Vec<(Rule, &str)> = ds
            .issues
            .iter()
            .map(|i| (i.rule, i.message.as_str()))
            .collect();
        assert_eq!(
            notes,
            [(
                Rule::NotChecked,
                "not checked: line strips (1), lines (1), points (1), regions to ignore (1)"
            )]
        );
    }

    #[test]
    fn joins_polygons_with_the_same_label_and_group_id() {
        let dir = TempDir::new("group-id");
        write(&dir, "a.jpg", "img");
        write(
            &dir,
            "a.json",
            r#"{
                "version": "5.4.1",
                "shapes": [
                    {"label": "car", "points": [[10, 10], [30, 10], [30, 30]], "group_id": 1, "shape_type": "polygon"},
                    {"label": "car", "points": [[50, 20], [80, 20], [80, 60]], "group_id": 1, "shape_type": "polygon"},
                    {"label": "bus", "points": [[1, 1], [5, 1], [5, 5]], "group_id": 1, "shape_type": "polygon"},
                    {"label": "car", "points": [[90, 10], [95, 10], [95, 20]], "group_id": null, "shape_type": "polygon"},
                    {"label": "car", "points": [[1, 70], [20, 90]], "group_id": 1, "shape_type": "rectangle"},
                    {"label": "car", "points": [[40, 70], [40, 80]], "group_id": 1, "shape_type": "circle"}
                ],
                "imagePath": "a.jpg",
                "imageHeight": 100,
                "imageWidth": 100
            }"#,
        );

        let ds = load(
            dir.path(),
            &LoadOptions {
                geometry: true,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(ds.issues, vec![]);
        let anns = &ds.items[0].annotations;
        assert_eq!(anns.len(), 5);
        // The two car polygons with group_id 1 became one annotation with two rings.
        assert_eq!(
            anns[0].bbox,
            BBox {
                x0: 10.0,
                y0: 10.0,
                x1: 80.0,
                y1: 60.0
            }
        );
        assert_eq!(anns[0].geometry.as_ref().unwrap().polygons.len(), 2);
        // Different label with same group_id, null group_id, rectangle, and circle stay separate.
        assert_eq!(anns[1].shape, Shape::Polygon);
        assert_eq!(anns[2].shape, Shape::Polygon);
        assert_eq!(anns[3].shape, Shape::Box);
        assert_eq!(anns[4].shape, Shape::Polygon);

        // Without geometry, the merged box and count are still the same, and geometry stays None.
        let ds_no_geom = load(dir.path(), &LoadOptions::default()).unwrap();
        assert_eq!(ds_no_geom.items[0].annotations.len(), 5);
        assert_eq!(ds_no_geom.items[0].annotations[0].bbox, anns[0].bbox);
        assert!(ds_no_geom.items[0].annotations[0].geometry.is_none());
    }
}
