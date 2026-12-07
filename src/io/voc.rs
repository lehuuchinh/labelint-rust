//! Pascal VOC datasets: one `.xml` file per image.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use roxmltree::{Document, Node};

use super::{LoadOptions, extension, parent_dir, parent_of_dir, read_class_names};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, IMAGE_EXTENSIONS, Item, Shape, Space, display_path,
};
use crate::rules::{Issue, Rule};

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    if path.is_file() {
        return Err(Error::Invalid(String::from(
            "pass the Pascal VOC dataset directory, not a single .xml file",
        )));
    }
    let root = path.to_path_buf();
    let xml_dir = ["Annotations", "annotations"]
        .iter()
        .map(|d| root.join(d))
        .find(|d| d.is_dir())
        .unwrap_or_else(|| root.clone());
    let xmls: Vec<PathBuf> = walk_files(&xml_dir)
        .into_iter()
        .filter(|p| extension(p).as_deref() == Some("xml"))
        .collect();
    if xmls.is_empty() {
        return Err(Error::Invalid(format!(
            "no Pascal VOC .xml files found in `{}`",
            xml_dir.display()
        )));
    }

    let fixed_classes = match &opts.classes_file {
        Some(f) => Some(read_class_names(f)?),
        None => ["classes.txt", "labels.txt"]
            .iter()
            .map(|f| root.join(f))
            .find(|p| p.is_file())
            .map(|p| read_class_names(&p))
            .transpose()?,
    };
    let split_of = read_image_sets(&root);

    let mut ds = Dataset::new(Format::Voc, root.clone());
    // Class names per annotation, resolved to ids once all names are known.
    let mut names: Vec<Vec<String>> = Vec::new();
    for xml in &xmls {
        let (item, item_names) = load_xml(&root, xml, &split_of, &mut ds.issues);
        // An image listed in two of the ImageSets files leaks between splits.
        if let Some(splits) = item.source_id.as_ref().and_then(|id| split_of.get(id))
            && splits.len() > 1
        {
            ds.issues.push(
                Issue::new(
                    Rule::SplitLeakage,
                    format!(
                        "image is listed in splits `{}` (ImageSets/Main)",
                        splits.join("`, `")
                    ),
                )
                .file(item.image_display())
                .on(ds.items.len()),
            );
        }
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
    let ids: HashMap<&str, i64> = class_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i64))
        .collect();
    for (item, item_names) in ds.items.iter_mut().zip(&names) {
        let label = item.label_display();
        let mut kept = Vec::with_capacity(item.annotations.len());
        for (mut ann, name) in item.annotations.drain(..).zip(item_names) {
            match ids.get(name.as_str()) {
                Some(&id) => {
                    ann.class_id = id;
                    kept.push(ann);
                }
                None => ds.issues.push(
                    Issue::new(
                        Rule::ClassOutOfRange,
                        format!("class `{name}` is not in the class list"),
                    )
                    .at(label.clone(), ann.line),
                ),
            }
        }
        item.annotations = kept;
    }
    ds.classes = class_names
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;
    Ok(ds)
}

/// Reads `ImageSets/Main/{train,val,test}.txt` into image id -> the splits
/// that list it, in that order.
fn read_image_sets(root: &Path) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for split in ["train", "val", "test"] {
        let file = root
            .join("ImageSets")
            .join("Main")
            .join(format!("{split}.txt"));
        if let Ok(text) = fs::read_to_string(&file) {
            for id in text.lines().filter_map(|l| l.split_whitespace().next()) {
                let splits = map.entry(id.to_string()).or_default();
                if !splits.iter().any(|s| s == split) {
                    splits.push(split.to_string());
                }
            }
        }
    }
    map
}

fn child<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    node.children().find(|n| n.has_tag_name(name))
}

fn child_text<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    child(node, name)
        .and_then(|n| n.text())
        .map(str::trim)
        .filter(|t| !t.is_empty())
}

fn load_xml(
    root: &Path,
    xml: &Path,
    split_of: &HashMap<String, Vec<String>>,
    issues: &mut Vec<Issue>,
) -> (Item, Vec<String>) {
    let disp = display_path(xml);
    let stem = xml
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut item = Item {
        split: split_of
            .get(&stem)
            .and_then(|s| s.first())
            .cloned()
            .unwrap_or_default(),
        label_path: Some(xml.to_path_buf()),
        source_id: Some(stem.clone()),
        ..Item::default()
    };
    let mut names = Vec::new();

    let text = match fs::read_to_string(xml) {
        Ok(t) => t,
        Err(e) => {
            issues.push(Issue::new(Rule::ParseError, format!("cannot read file: {e}")).file(disp));
            item.image_unresolved = true;
            return (item, names);
        }
    };
    let doc = match Document::parse(&text) {
        Ok(d) => d,
        Err(e) => {
            issues.push(Issue::new(Rule::ParseError, format!("invalid XML: {e}")).file(disp));
            item.image_unresolved = true;
            return (item, names);
        }
    };
    let ann = doc.root_element();
    if !ann.has_tag_name("annotation") {
        issues.push(
            Issue::new(
                Rule::ParseError,
                format!(
                    "root element is <{}>, expected <annotation>",
                    ann.tag_name().name()
                ),
            )
            .file(disp),
        );
        item.image_unresolved = true;
        return (item, names);
    }

    let filename = child_text(ann, "filename");
    let (image_path, exists) = resolve_image(root, xml, &stem, filename, child_text(ann, "path"));
    item.rel_name = filename
        .map(str::to_string)
        .unwrap_or_else(|| display_path(Path::new(image_path.file_name().unwrap_or_default())));
    item.image_path = image_path;
    item.image_exists = exists;

    if let Some(size) = child(ann, "size") {
        let dim = |name| child_text(size, name).and_then(|t| t.parse::<f64>().ok());
        if let (Some(w), Some(h)) = (dim("width"), dim("height"))
            && w >= 1.0
            && h >= 1.0
        {
            item.declared_size = Some((w.round() as u32, h.round() as u32));
        }
    }

    for (k, obj) in ann
        .children()
        .filter(|n| n.has_tag_name("object"))
        .enumerate()
    {
        let line = doc.text_pos_at(obj.range().start).row as usize;
        let Some(name) = child_text(obj, "name") else {
            issues.push(
                Issue::new(Rule::ParseError, format!("object {} has no <name>", k + 1))
                    .at(disp.clone(), Some(line)),
            );
            continue;
        };
        let coords = child(obj, "bndbox").and_then(|b| {
            let v = |n| {
                child_text(b, n)
                    .and_then(|t| t.parse::<f64>().ok())
                    .filter(|f| f.is_finite())
            };
            Some(BBox {
                x0: v("xmin")?,
                y0: v("ymin")?,
                x1: v("xmax")?,
                y1: v("ymax")?,
            })
        });
        let Some(bbox) = coords else {
            issues.push(
                Issue::new(
                    Rule::ParseError,
                    format!("object `{name}` needs a <bndbox> with numeric xmin, ymin, xmax, ymax"),
                )
                .at(disp.clone(), Some(line)),
            );
            continue;
        };
        names.push(name.to_string());
        item.annotations.push(Annotation {
            class_id: -1,
            bbox,
            space: Space::Pixel,
            crowd: false,
            shape: Shape::Box,
            geometry: None,
            line: Some(line),
            source_id: Some(k as i64 + 1),
        });
    }
    (item, names)
}

/// Finds the image of a VOC annotation; returns the expected path when missing.
fn resolve_image(
    root: &Path,
    xml: &Path,
    stem: &str,
    filename: Option<&str>,
    path_elem: Option<&str>,
) -> (PathBuf, bool) {
    let xml_dir = parent_dir(xml);
    let mut dirs = vec![root.join("JPEGImages"), xml_dir.clone()];
    if let Some(up) = parent_of_dir(&xml_dir) {
        dirs.push(up.join("JPEGImages"));
        dirs.push(up.join("images"));
    }
    dirs.push(root.join("images"));

    let mut candidates = Vec::new();
    match filename {
        Some(f) if Path::new(f).extension().is_some() => {
            candidates.extend(dirs.iter().map(|d| d.join(f)));
        }
        other => {
            let base = other.unwrap_or(stem);
            for d in &dirs {
                for ext in IMAGE_EXTENSIONS {
                    candidates.push(d.join(format!("{base}.{ext}")));
                }
            }
        }
    }
    if let Some(p) = path_elem {
        candidates.push(PathBuf::from(p));
    }
    match candidates.iter().find(|c| c.is_file()) {
        Some(found) => (found.clone(), true),
        None => (candidates.swap_remove(0), false),
    }
}
