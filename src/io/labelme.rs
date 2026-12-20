//! LabelMe datasets: one `.json` file per image.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::{
    LoadOptions, extension, files_with_extension, parent_dir, polygon_is_degenerate,
    read_class_names, ring_bbox,
};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Geometry, IMAGE_EXTENSIONS, Item, Shape, Space,
    display_path,
};
use crate::rules::{Issue, Rule};

/// Whether the JSON file looks like a LabelMe annotation (one object with
/// `shapes` and `imagePath`, not a COCO dataset).
pub(crate) fn is_labelme(path: &Path) -> bool {
    super::file_start(path).is_some_and(|s| {
        s.trim_start().starts_with('{')
            && (s.contains("\"shapes\"") || s.contains("\"imagePath\""))
            && !s.contains("\"annotations\"")
    })
}

/// Whether `dir` directly contains a LabelMe `.json` file.
pub(crate) fn has_labelme_json(dir: &Path) -> bool {
    files_with_extension(dir, "json")
        .take(10)
        .any(|p| is_labelme(&p))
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
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let (root, jsons) = if path.is_file() {
        (parent_dir(path), vec![path.to_path_buf()])
    } else {
        let root = path.to_path_buf();
        let mut jsons: Vec<PathBuf> = walk_files(&root)
            .into_iter()
            .filter(|p| extension(p).as_deref() == Some("json"))
            .collect();
        jsons.sort();
        if jsons.is_empty() {
            return Err(Error::Invalid(format!(
                "no LabelMe .json files found in `{}`",
                root.display()
            )));
        }
        (root, jsons)
    };

    let fixed_classes = match &opts.classes_file {
        Some(f) => Some(read_class_names(f)?),
        None => ["classes.txt", "labels.txt"]
            .iter()
            .map(|f| root.join(f))
            .find(|p| p.is_file())
            .map(|p| read_class_names(&p))
            .transpose()?,
    };

    let mut ds = Dataset::new(Format::LabelMe, root.clone());
    let mut names: Vec<Vec<String>> = Vec::new();
    for json in &jsons {
        let (item, item_names) = load_json(&root, json, opts, &mut ds.issues);
        ds.items.push(item);
        names.push(item_names);
    }

    let class_names: Vec<String> = match fixed_classes {
        Some(list) => list,
        None => names
            .iter()
            .flatten()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
    };
    let ids = class_names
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

fn load_json(
    root: &Path,
    json_path: &Path,
    opts: &LoadOptions,
    issues: &mut Vec<Issue>,
) -> (Item, Vec<String>) {
    let disp = display_path(json_path);
    let stem = json_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut item = Item {
        label_path: Some(json_path.to_path_buf()),
        source_id: Some(stem.clone()),
        ..Item::default()
    };
    let mut names = Vec::new();

    let text = match fs::read_to_string(json_path) {
        Ok(t) => t,
        Err(e) => {
            issues.push(Issue::new(Rule::ParseError, format!("cannot read file: {e}")).file(disp));
            item.image_unresolved = true;
            return (item, names);
        }
    };
    let parsed: LabelMeFile = match serde_json::from_str(text.trim_start_matches('\u{feff}')) {
        Ok(v) => v,
        Err(e) => {
            issues.push(Issue::new(Rule::ParseError, format!("invalid JSON: {e}")).file(disp));
            item.image_unresolved = true;
            return (item, names);
        }
    };

    let image_path_str = parsed
        .image_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (image_path, exists) = resolve_image(root, json_path, &stem, image_path_str, opts);
    item.rel_name = image_path_str
        .map(str::to_string)
        .unwrap_or_else(|| display_path(Path::new(image_path.file_name().unwrap_or_default())));
    item.image_path = image_path;
    item.image_exists = exists;

    if let (Some(w), Some(h)) = (parsed.image_width, parsed.image_height)
        && w.is_finite()
        && h.is_finite()
        && w >= 1.0
        && h >= 1.0
    {
        item.declared_size = Some((w.round() as u32, h.round() as u32));
    }

    let Some(shapes) = parsed.shapes else {
        return (item, names);
    };

    for (k, shape) in shapes.iter().enumerate() {
        let Some(label) = shape
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            issues.push(
                Issue::new(Rule::ParseError, format!("shape {} has no label", k + 1)).file(&disp),
            );
            continue;
        };

        let kind = shape.shape_type.as_deref().unwrap_or("polygon");
        let parsed_shape = match kind {
            "rectangle" => parse_rectangle(&shape.points),
            "polygon" => parse_polygon(&shape.points, opts.geometry),
            _ => continue,
        };
        let (ann_shape, bbox, geometry, degenerate) = match parsed_shape {
            Ok(v) => v,
            Err(reason) => {
                issues.push(
                    Issue::new(Rule::ParseError, format!("shape `{label}` {reason}")).file(&disp),
                );
                continue;
            }
        };

        names.push(label.to_string());
        item.annotations.push(Annotation {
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

    (item, names)
}

fn parse_rectangle(
    points: &[Vec<f64>],
) -> std::result::Result<(Shape, BBox, Option<Geometry>, bool), &'static str> {
    if points.len() != 2 {
        return Err("is a rectangle without two corner points");
    }
    let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
        points[0].first().copied().filter(|v| v.is_finite()),
        points[0].get(1).copied().filter(|v| v.is_finite()),
        points[1].first().copied().filter(|v| v.is_finite()),
        points[1].get(1).copied().filter(|v| v.is_finite()),
    ) else {
        return Err("has rectangle points that are not pairs of numbers");
    };
    let bbox = BBox {
        x0: x0.min(x1),
        y0: y0.min(y1),
        x1: x0.max(x1),
        y1: y0.max(y1),
    };
    Ok((Shape::Box, bbox, None, false))
}

fn parse_polygon(
    points: &[Vec<f64>],
    keep_geometry: bool,
) -> std::result::Result<(Shape, BBox, Option<Geometry>, bool), &'static str> {
    if points.len() < 3 {
        return Err("is a polygon with fewer than three points");
    }
    let mut ring = Vec::with_capacity(points.len() * 2);
    for p in points {
        let (Some(x), Some(y)) = (
            p.first().copied().filter(|v| v.is_finite()),
            p.get(1).copied().filter(|v| v.is_finite()),
        ) else {
            return Err("has points that are not pairs of numbers");
        };
        ring.push(x);
        ring.push(y);
    }
    let bbox = ring_bbox(&ring);
    let degenerate = polygon_is_degenerate(std::slice::from_ref(&ring), bbox);
    let geometry = keep_geometry.then(|| Geometry {
        polygons: vec![ring],
        keypoints: Vec::new(),
    });
    Ok((Shape::Polygon, bbox, geometry, degenerate))
}

fn resolve_image(
    root: &Path,
    json_path: &Path,
    stem: &str,
    image_path: Option<&str>,
    opts: &LoadOptions,
) -> (PathBuf, bool) {
    let json_dir = parent_dir(json_path);
    let mut dirs = Vec::new();
    if let Some(dir) = &opts.images_dir {
        dirs.push(dir.clone());
    }
    dirs.push(json_dir);
    dirs.push(root.to_path_buf());
    dirs.push(root.join("images"));

    let mut candidates = Vec::new();
    if let Some(rel) = image_path {
        let rel_path = Path::new(rel);
        for d in &dirs {
            candidates.push(d.join(rel_path));
            if let Some(name) = rel_path.file_name() {
                let by_name = d.join(name);
                if by_name != d.join(rel_path) {
                    candidates.push(by_name);
                }
            }
        }
        if rel_path.is_absolute() {
            candidates.push(rel_path.to_path_buf());
        }
    } else {
        for d in &dirs {
            for ext in IMAGE_EXTENSIONS {
                candidates.push(d.join(format!("{stem}.{ext}")));
            }
        }
    }

    match candidates.iter().find(|c| c.is_file()) {
        Some(found) => (found.clone(), true),
        None => (candidates.swap_remove(0), false),
    }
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
}
