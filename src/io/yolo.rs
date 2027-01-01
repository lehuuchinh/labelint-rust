//! YOLO (Ultralytics / Darknet) datasets.
//!
//! Path rules follow Ultralytics so that labelint sees exactly the files a
//! trainer would: the label of `.../images/.../x.jpg` is
//! `.../labels/.../x.txt` (last `images` directory replaced), and a split may
//! be a directory, a `.txt` list of images, or a list of either.
//!
//! The semantic segmentation task has masks instead of label files, and
//! otherwise the same layout, so they are read here too.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use rayon::prelude::*;
use yaml_rust2::{Yaml, YamlLoader};

use super::folder::SPLIT_NAMES;
use super::{LoadOptions, extension, parent_dir, read_class_names};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Geometry, IMAGE_EXTENSIONS, Item, Shape, Space,
    display_path, is_image,
};
use crate::rules::{Issue, Rule, Severity};

/// Split keys read from `data.yaml`, in order.
const SPLIT_KEYS: [&str; 3] = ["train", "val", "test"];

/// Default class-list file names for YOLO datasets without `data.yaml`.
const CLASS_FILES: [&str; 3] = ["classes.txt", "labels/classes.txt", "obj.names"];

/// Folders of images and of their masks, in datasets without a `data.yaml`.
const MASK_FOLDERS: [(&str, &str); 6] = [
    ("images", "masks"),
    // ADE20K, and other datasets whose masks are the annotations or labels.
    ("images", "annotations"),
    ("images", "labels"),
    // MMSegmentation's own example.
    ("img_dir", "ann_dir"),
    // FiftyOne.
    ("data", "labels"),
    // Cityscapes.
    ("leftImg8bit", "gtFine"),
];

/// Names of class lists next to masks, besides [`CLASS_FILES`].
const MASK_CLASS_FILES: [&str; 2] = ["labels.txt", "codes.txt"];

/// What datasets add to the name of an image to name its mask: `_L` is
/// CamVid's, `_P` that of its copy for fastai, and `_segmentation` ISIC's.
const MASK_ENDINGS: [&str; 9] = [
    "_mask",
    "-mask",
    "_seg",
    "_segmentation",
    "_label",
    "_labels",
    "_gt",
    "_L",
    "_P",
];

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let mut ds = if path.is_file() {
        load_yaml(path, opts, false)?
    } else if let Some(yaml) = find_data_yaml(path) {
        load_yaml(&yaml, opts, false)?
    } else {
        load_dir(path, opts)?
    };
    find_oriented_boxes(&mut ds, opts.geometry);
    Ok(ds)
}

/// Loads a dataset whose labels are masks: a `data.yaml` for Ultralytics'
/// semantic task, or a folder of images and one of masks.
pub(crate) fn load_masks(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    if path.is_file() {
        return load_yaml(path, opts, true);
    }
    match find_data_yaml(path) {
        Some(yaml) => load_yaml(&yaml, opts, true),
        None => load_mask_dir(path, opts),
    }
}

/// Whether Ultralytics' semantic task reads masks with this `data.yaml`: it
/// names a `masks_dir`, or there is a folder `masks`. That folder alone can
/// also lie next to the label files of another task, which go first here.
pub(crate) fn has_masks(yaml: &Path) -> bool {
    let Ok((doc, root)) = read_yaml(yaml) else {
        return false;
    };
    if let Some(dir) = doc["masks_dir"].as_str() {
        return !dir.is_empty();
    }
    let has_labels = SPLIT_KEYS
        .iter()
        .flat_map(|key| entries(&doc[*key]))
        .any(|e| {
            let source = resolve_split_path(&root, &e);
            let labels = swap_images_dir(&source, true);
            labels != source && labels.is_dir()
        });
    root.join("masks").is_dir() && !root.join("labels").is_dir() && !has_labels
}

/// The splits of a dataset of masks without a `data.yaml`.
struct MaskFolders {
    /// The name of each split and its folder of images.
    splits: Vec<(String, PathBuf)>,
    /// How to get from an image to its mask.
    labels: Labels,
}

/// Finds folders of images whose masks are next to them, as `images/train`
/// and `masks/train` or as `train/images` and `train/masks`.
fn mask_folders(dir: &Path) -> Option<MaskFolders> {
    for (images, masks) in MASK_FOLDERS {
        let mut splits = split_folders(&dir.join(images)).unwrap_or_default();
        if splits.is_empty() {
            let names = SPLIT_NAMES
                .iter()
                .map(|s| (s.to_string(), dir.join(s).join(images)));
            splits = names.filter(|(_, d)| d.is_dir()).collect();
        }
        if images == "leftImg8bit" {
            // The extra training images have coarse masks in gtCoarse.
            splits.retain(|(name, _)| name != "train_extra");
        }
        if splits.is_empty() {
            continue;
        }
        // Looking at some images is enough: other folders have no such file.
        let sample: Vec<PathBuf> = splits
            .iter()
            .flat_map(|(_, d)| walk_files(d).into_iter().filter(|p| is_image(p)).take(20))
            .collect();
        if sample.is_empty() {
            continue;
        }
        let exact = Labels::Masks {
            images: images.to_string(),
            masks: masks.to_string(),
            ending: "",
            allow_gif: true,
        };
        if sample.iter().any(|image| exact.find_mask(image).is_some()) {
            return Some(MaskFolders {
                splits,
                labels: exact,
            });
        }
        let best = MASK_ENDINGS
            .iter()
            .map(|&ending| {
                let candidate = Labels::Masks {
                    images: images.to_string(),
                    masks: masks.to_string(),
                    ending,
                    allow_gif: true,
                };
                let hits = sample
                    .iter()
                    .filter(|image| candidate.find_mask(image).is_some())
                    .count();
                (hits, candidate)
            })
            .max_by_key(|(hits, _)| *hits);
        if let Some((hits, labels)) = best
            && hits > 0
            && hits * 2 >= sample.len()
        {
            return Some(MaskFolders { splits, labels });
        }
    }
    None
}

/// Whether `dir` holds images and masks, without a `data.yaml`.
pub(crate) fn looks_like_masks(dir: &Path) -> bool {
    mask_folders(dir).is_some()
}

fn load_mask_dir(dir: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let Some(MaskFolders { splits, labels }) = mask_folders(dir) else {
        return Err(Error::Invalid(format!(
            "`{}` has no folder of images with masks next to it, such as `images` and `masks` with files of the same names",
            dir.display()
        )));
    };
    let mut ds = Dataset::new(Format::Masks, dir.to_path_buf());
    for (name, images) in splits {
        add_source(&mut ds, &labels, &name, &images, None)?;
    }
    let files = CLASS_FILES.iter().chain(&MASK_CLASS_FILES);
    let class_file = opts
        .classes_file
        .clone()
        .or_else(|| files.map(|f| dir.join(f)).find(|p| p.is_file()));
    if let Some(file) = &class_file {
        set_class_names(&mut ds, read_class_names(file)?);
    }
    crate::masks::find_classes(&mut ds);
    if class_file.is_none() {
        no_class_names(&mut ds);
    }
    Ok(ds)
}

/// Whether a geometry is one ring of four corners.
fn is_quad(g: &Geometry) -> bool {
    matches!(g.polygons.as_slice(), [ring] if ring.len() == 8)
}

/// Tells oriented boxes from polygons. Both are rows of corners, but hardly
/// any segmentation dataset has only polygons with four. The parser keeps the
/// corners of such rows; for a segmentation dataset they are dropped again
/// unless `geometry` asks for them.
fn find_oriented_boxes(ds: &mut Dataset, geometry: bool) {
    let (mut quads, mut polygons) = (0usize, 0usize);
    for ann in ds.items.iter().flat_map(|i| &i.annotations) {
        if ann.shape == Shape::Polygon {
            polygons += 1;
            quads += usize::from(ann.geometry.as_deref().is_some_and(is_quad));
        }
    }
    let oriented = polygons > 0 && quads * 10 >= polygons * 9;
    for ann in ds.items.iter_mut().flat_map(|i| &mut i.annotations) {
        if oriented && ann.geometry.as_deref().is_some_and(is_quad) {
            ann.shape = Shape::OrientedBox;
        } else if !geometry && ann.shape != Shape::Keypoints {
            // The keypoint checks need the points; polygons are left out
            // to save memory.
            ann.geometry = None;
        }
    }
}

/// Finds a dataset YAML in `dir`: `data.yaml`, `dataset.yaml`, or any YAML with `names:`.
pub(crate) fn find_data_yaml(dir: &Path) -> Option<PathBuf> {
    for name in ["data.yaml", "data.yml", "dataset.yaml", "dataset.yml"] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut yamls: Vec<PathBuf> = super::files_with_extension(dir, "yaml")
        .chain(super::files_with_extension(dir, "yml"))
        .collect();
    yamls.sort();
    yamls.into_iter().find(|p| {
        fs::read_to_string(p)
            .map(|t| t.lines().any(|l| l.starts_with("names:")))
            .unwrap_or(false)
    })
}

/// Reads a `data.yaml`; gives it with the folder of the dataset.
fn read_yaml(yaml_path: &Path) -> Result<(Yaml, PathBuf)> {
    let text = fs::read_to_string(yaml_path).map_err(|e| Error::io(yaml_path, e))?;
    let docs = YamlLoader::load_from_str(&text).map_err(|e| Error::Yaml {
        path: yaml_path.to_path_buf(),
        message: e.to_string(),
    })?;
    let doc = docs.into_iter().next().unwrap_or(Yaml::Null);
    let yaml_dir = parent_dir(yaml_path);

    let root = match doc["path"].as_str() {
        Some(p) if !p.is_empty() => {
            let p = Path::new(p);
            if p.is_absolute() {
                p.to_path_buf()
            } else if yaml_dir.join(p).exists() || !p.exists() {
                yaml_dir.join(p)
            } else {
                p.to_path_buf()
            }
        }
        _ => yaml_dir.clone(),
    };
    if !root.is_dir() {
        return Err(Error::Invalid(format!(
            "dataset root `{}` (from `path:` in {}) does not exist",
            root.display(),
            yaml_path.display()
        )));
    }
    Ok((doc, root))
}

/// The value of `train`, `val` or `test`: a path or a list of them.
fn entries(v: &Yaml) -> Vec<String> {
    match v {
        Yaml::String(s) => vec![s.clone()],
        Yaml::Array(a) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Loads a dataset with a `data.yaml`, whose labels are text files or, for
/// the semantic task, `masks`.
fn load_yaml(yaml_path: &Path, opts: &LoadOptions, masks: bool) -> Result<Dataset> {
    let (doc, root) = read_yaml(yaml_path)?;
    let yaml_disp = display_path(yaml_path);
    let format = if masks { Format::Masks } else { Format::Yolo };
    let mut ds = Dataset::new(format, root.clone());
    ds.kpt_shape = parse_kpt_shape(&doc["kpt_shape"]);
    let kpt_names = parse_kpt_names(&doc["kpt_names"]);
    if let [first, rest @ ..] = kpt_names.as_slice()
        && rest.iter().all(|n| n == first)
    {
        ds.kpt_names = first.clone();
    }
    ds.flip_idx = check_flip_idx(
        &doc["flip_idx"],
        ds.kpt_shape,
        &kpt_names,
        yaml_path,
        &yaml_disp,
        &mut ds.issues,
    )
    .unwrap_or_default();
    if let Some(file) = &opts.classes_file {
        set_class_names(&mut ds, read_class_names(file)?);
    } else if let Some(classes) = parse_names(&doc) {
        check_nc_mismatch(&doc, &classes, yaml_path, &yaml_disp, &mut ds.issues);
        check_class_id_gap(&doc, &classes, yaml_path, &yaml_disp, &mut ds.issues);
        ds.classes = classes;
        ds.classes_known = true;
    }

    let labels = if masks {
        ds.mask_values.ultralytics = true;
        ds.mask_values.mapping = parse_label_mapping(
            &doc["label_mapping"],
            &ds.classes,
            &yaml_disp,
            &mut ds.issues,
        );
        Labels::Masks {
            images: String::from("images"),
            masks: doc["masks_dir"].as_str().unwrap_or("masks").to_string(),
            ending: "",
            allow_gif: false,
        }
    } else {
        Labels::Rows(LineFormat {
            kpt_shape: ds.kpt_shape,
            geometry: opts.geometry,
        })
    };

    let mut found_split = false;
    // Each source once: the split that read it first and its image count.
    let mut seen: HashMap<PathBuf, (&str, usize)> = HashMap::new();
    for key in SPLIT_KEYS {
        let first_item = ds.items.len();
        let mut empty = None;
        for entry in entries(&doc[key]) {
            found_split = true;
            let source = resolve_split_path(&root, &entry);
            let id = fs::canonicalize(&source).unwrap_or_else(|_| source.clone());
            if let Some(&(first, n)) = seen.get(&id) {
                // Reading it again would repeat every image and every issue.
                if first != key && n > 0 {
                    ds.issues.push(
                        Issue::new(
                            Rule::SplitLeakage,
                            format!(
                                "split `{key}` is the same as split `{first}` (`{}`): all {n} of its images are in both splits",
                                display_path(&source)
                            ),
                        )
                        .file(yaml_disp.clone()),
                    );
                }
                continue;
            }
            let before = ds.items.len();
            add_source(&mut ds, &labels, key, &source, Some(&yaml_disp))?;
            seen.insert(id, (key, ds.items.len() - before));
            if ds.items.len() == before && source.exists() {
                empty.get_or_insert(source);
            }
        }
        if let Some(source) = empty.filter(|_| ds.items.len() == first_item) {
            let why = format!("`{}`, which holds no images", display_path(&source));
            ds.issues
                .push(split_not_found(key, &why).file(yaml_disp.clone()));
        }
    }
    if !found_split {
        return Err(Error::Invalid(format!(
            "{} has no `train`, `val` or `test` entry",
            yaml_path.display()
        )));
    }
    if masks {
        crate::masks::find_classes(&mut ds);
    }
    if !ds.classes_known {
        no_class_names(&mut ds);
    }
    Ok(ds)
}

/// The folders in a folder of images, which are the splits, or the folder
/// itself when it holds images.
fn split_folders(images_dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut subdirs = Vec::new();
    let mut direct_images = false;
    for entry in fs::read_dir(images_dir).map_err(|e| Error::io(images_dir, e))? {
        let p = entry.map_err(|e| Error::io(images_dir, e))?.path();
        if p.is_dir() {
            subdirs.push(p);
        } else if is_image(&p) {
            direct_images = true;
        }
    }
    if subdirs.is_empty() || direct_images {
        return Ok(vec![(String::new(), images_dir.to_path_buf())]);
    }
    subdirs.sort();
    let named = subdirs.into_iter().map(|sub| {
        let name = sub.file_name().map(|n| n.to_string_lossy().into_owned());
        (name.unwrap_or_default(), sub)
    });
    Ok(named.collect())
}

/// The folders of images in a dataset with a folder for every split, such as
/// `train/images` and `valid/images`.
pub(crate) fn images_of_splits(dir: &Path) -> Vec<(&'static str, PathBuf)> {
    let folders = SPLIT_NAMES
        .iter()
        .map(|split| (*split, dir.join(split).join("images")));
    folders.filter(|(_, images)| images.is_dir()).collect()
}

/// Loads a YOLO directory without `data.yaml`.
fn load_dir(dir: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let mut ds = Dataset::new(Format::Yolo, dir.to_path_buf());
    let labels = Labels::Rows(LineFormat {
        kpt_shape: None,
        geometry: opts.geometry,
    });
    let images_dir = dir.join("images");
    if images_dir.is_dir() {
        for (name, images) in split_folders(&images_dir)? {
            add_source(&mut ds, &labels, &name, &images, None)?;
        }
    } else {
        let splits = images_of_splits(dir);
        for (name, images) in &splits {
            add_source(&mut ds, &labels, name, images, None)?;
        }
        if splits.is_empty() {
            add_source(&mut ds, &labels, "", dir, None)?;
        }
    }

    let class_file = opts.classes_file.clone().or_else(|| {
        CLASS_FILES
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.is_file())
    });
    match class_file {
        Some(file) => set_class_names(&mut ds, read_class_names(&file)?),
        None => no_class_names(&mut ds),
    }
    Ok(ds)
}

fn set_class_names(ds: &mut Dataset, names: Vec<String>) {
    ds.classes = names
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;
}

/// Without names, list the ids actually used so that statistics still work.
fn no_class_names(ds: &mut Dataset) {
    let mut ids: Vec<i64> = ds
        .items
        .iter()
        .flat_map(|i| {
            let objects = i.annotations.iter().map(|a| a.class_id);
            objects.chain(i.labels.iter().copied())
        })
        .filter(|id| *id >= 0)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ds.classes = ids
        .into_iter()
        .map(|id| Class {
            id,
            name: format!("class{id}"),
        })
        .collect();
    ds.classes_known = false;
    ds.issues.push(Issue::new(
        Rule::NoClassNames,
        "no data.yaml or classes.txt found, so class ids are not checked (use --classes FILE)",
    ));
}

fn parse_names(doc: &Yaml) -> Option<Vec<Class>> {
    match &doc["names"] {
        Yaml::Array(a) => Some(
            a.iter()
                .enumerate()
                .map(|(i, v)| Class {
                    id: i as i64,
                    name: yaml_scalar(v),
                })
                .collect(),
        ),
        Yaml::Hash(h) => {
            let mut classes: Vec<Class> = h
                .iter()
                .filter_map(|(k, v)| {
                    let id = match k {
                        Yaml::Integer(i) => *i,
                        Yaml::String(s) => s.trim().parse().ok()?,
                        _ => return None,
                    };
                    Some(Class {
                        id,
                        name: yaml_scalar(v),
                    })
                })
                .collect();
            classes.sort_by_key(|c| c.id);
            Some(classes)
        }
        _ => doc["nc"].as_i64().map(|n| {
            (0..n)
                .map(|id| Class {
                    id,
                    name: format!("class{id}"),
                })
                .collect()
        }),
    }
}

/// Reports an error when `data.yaml` gives both `nc` and `names` and they disagree.
fn check_nc_mismatch(
    doc: &Yaml,
    classes: &[Class],
    yaml_path: &Path,
    yaml_disp: &str,
    issues: &mut Vec<Issue>,
) {
    if !matches!(&doc["names"], Yaml::Array(_) | Yaml::Hash(_)) {
        return;
    }
    let Some(nc) = doc["nc"].as_i64() else {
        return;
    };
    if nc == classes.len() as i64 {
        return;
    }
    let file_name = yaml_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data.yaml");
    let noun = if classes.len() == 1 {
        "class"
    } else {
        "classes"
    };
    issues.push(
        Issue::new(
            Rule::ClassCountMismatch,
            format!(
                "`nc: {nc}` in `{file_name}`, but `names` lists {} {noun}; Ultralytics refuses this file",
                classes.len()
            ),
        )
        .file(yaml_disp.to_string()),
    );
}

/// Reports an error when `names` in `data.yaml` is empty or its class ids do
/// not run from `0` to `n - 1`.
fn check_class_id_gap(
    doc: &Yaml,
    classes: &[Class],
    yaml_path: &Path,
    yaml_disp: &str,
    issues: &mut Vec<Issue>,
) {
    if !matches!(&doc["names"], Yaml::Array(_) | Yaml::Hash(_)) {
        return;
    }
    let file_name = yaml_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data.yaml");
    if classes.is_empty() {
        issues.push(
            Issue::new(
                Rule::ClassIdGap,
                format!("`names` in `{file_name}` is empty; Ultralytics needs at least one class"),
            )
            .file(yaml_disp.to_string()),
        );
        return;
    }
    if classes.iter().enumerate().all(|(i, c)| c.id == i as i64) {
        return;
    }
    let ids = classes
        .iter()
        .map(|c| c.id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let n = classes.len();
    let noun = if n == 1 { "class" } else { "classes" };
    issues.push(
        Issue::new(
            Rule::ClassIdGap,
            format!(
                "`names` in `{file_name}` has ids {ids}; Ultralytics needs 0-{} for {n} {noun} and refuses this file",
                n - 1
            ),
        )
        .file(yaml_disp.to_string()),
    );
}

fn yaml_scalar(v: &Yaml) -> String {
    match v {
        Yaml::String(s) | Yaml::Real(s) => s.clone(),
        Yaml::Integer(i) => i.to_string(),
        Yaml::Boolean(b) => b.to_string(),
        _ => String::from("?"),
    }
}

/// The keypoint names of `kpt_names` in data.yaml, one list per class:
/// Ultralytics writes `kpt_names: {0: [nose, left_eye, ...]}`. A single list
/// is taken for all classes.
fn parse_kpt_names(v: &Yaml) -> Vec<Vec<String>> {
    let list = |v: &Yaml| -> Option<Vec<String>> {
        let a = v.as_vec()?;
        a.iter()
            .all(|n| !matches!(n, Yaml::Array(_) | Yaml::Hash(_)))
            .then(|| a.iter().map(yaml_scalar).collect())
    };
    match v {
        Yaml::Hash(h) => h.values().filter_map(list).collect(),
        Yaml::Array(a) if a.iter().all(|n| matches!(n, Yaml::Array(_))) => {
            a.iter().filter_map(list).collect()
        }
        Yaml::Array(_) => list(v).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Reports a `flip_idx` in data.yaml that Ultralytics refuses, or that flips
/// the keypoints of an object to the wrong points (see [`crate::pose`]), and
/// a pose dataset without one, for which Ultralytics turns flips off.
///
/// Returns the parsed `flip_idx` when it is valid.
fn check_flip_idx(
    v: &Yaml,
    kpt_shape: Option<(usize, usize)>,
    names: &[Vec<String>],
    yaml_path: &Path,
    yaml_disp: &str,
    issues: &mut Vec<Issue>,
) -> Option<Vec<usize>> {
    // Without kpt_shape the dataset is not a pose dataset, and Ultralytics
    // does not use flip_idx.
    let (points, _) = kpt_shape?;
    let file_name = yaml_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data.yaml");
    let mut parsed = None;
    let problem = match v {
        Yaml::BadValue | Yaml::Null => {
            let should = names
                .iter()
                .find(|n| n.len() == points)
                .and_then(|n| crate::pose::flip_idx_from_names(n))
                .map(|f| {
                    let list: Vec<String> = f.iter().map(usize::to_string).collect();
                    format!(
                        "; from the keypoint names, it should be `flip_idx: [{}]`",
                        list.join(", ")
                    )
                })
                .unwrap_or_default();
            issues.push(
                Issue::new(
                    Rule::NoFlipIdx,
                    format!(
                        "`{file_name}` has no `flip_idx`, so Ultralytics turns off left-right flips for this pose dataset{should}"
                    ),
                )
                .file(yaml_disp.to_string()),
            );
            return None;
        }
        Yaml::Array(a) => {
            let mut flip = Vec::with_capacity(a.len());
            let mut bad = None;
            for (i, e) in a.iter().enumerate() {
                match e.as_i64() {
                    Some(n) => flip.push(n),
                    None => {
                        bad = Some(format!(
                            "has `{}` at position {i}, which is not a keypoint number; Ultralytics stops at the first image it flips",
                            yaml_scalar(e)
                        ));
                        break;
                    }
                }
            }
            let prob = bad.or_else(|| crate::pose::flip_idx_problem(&flip, points, names));
            if prob.is_none() {
                parsed = Some(flip.into_iter().map(|n| n as usize).collect());
            }
            prob
        }
        _ => Some(String::from(
            "is not a list of keypoint numbers, such as `[0, 2, 1]`; Ultralytics refuses this file",
        )),
    };
    let Some(problem) = problem else {
        return parsed;
    };
    issues.push(
        Issue::new(
            Rule::WrongFlipIdx,
            format!("`flip_idx` in `{file_name}` {problem}"),
        )
        .file(yaml_disp.to_string()),
    );
    None
}

fn parse_kpt_shape(v: &Yaml) -> Option<(usize, usize)> {
    let a = v.as_vec()?;
    match a.as_slice() {
        [k, d] => Some((
            usize::try_from(k.as_i64()?).ok()?,
            usize::try_from(d.as_i64()?).ok()?,
        )),
        _ => None,
    }
}

/// Resolves a split entry the way Ultralytics does, including its fallback
/// for Roboflow exports that write `../train/images`.
fn resolve_split_path(root: &Path, entry: &str) -> PathBuf {
    let p = Path::new(entry);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let candidate = root.join(p);
    if !candidate.exists()
        && let Some(rest) = entry.strip_prefix("../")
    {
        let alt = root.join(rest);
        if alt.exists() {
            return alt;
        }
    }
    candidate
}

/// Adds an image, and the issues found in its label file, which then name
/// the image.
fn push_item(ds: &mut Dataset, item: Item, issues: Vec<Issue>) {
    let index = ds.items.len();
    ds.items.push(item);
    ds.issues.extend(issues.into_iter().map(|i| i.on(index)));
}

/// Adds all images of one split source (a directory or a `.txt` list).
fn add_source(
    ds: &mut Dataset,
    how: &Labels,
    split: &str,
    source: &Path,
    yaml: Option<&str>,
) -> Result<()> {
    if source.is_dir() {
        let images: Vec<PathBuf> = walk_files(source)
            .into_iter()
            .filter(|p| is_image(p))
            .collect();
        let loaded: Vec<(Item, Vec<Issue>)> = images
            .into_par_iter()
            .map(|image| {
                let rel = image.strip_prefix(source).unwrap_or(&image).to_path_buf();
                load_item(split, &rel, image, true, how)
            })
            .collect();
        let mut labels = HashSet::new();
        for (item, issues) in loaded {
            if let Some(l) = &item.label_path {
                labels.insert(l.clone());
            }
            push_item(ds, item, issues);
        }
        match how {
            Labels::Rows(_) => report_orphan_labels(ds, source, &labels),
            Labels::Masks {
                images,
                masks,
                allow_gif,
                ..
            } => {
                report_orphan_masks(ds, source, (images, masks), *allow_gif, &labels);
            }
        }
    } else if source.is_file() && extension(source).as_deref() == Some("txt") {
        let text = fs::read_to_string(source).map_err(|e| Error::io(source, e))?;
        let list_dir = parent_dir(source);
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let root = &ds.root;
        let loaded: Vec<(Item, Vec<Issue>)> = lines
            .into_par_iter()
            .map(|line| {
                let image = resolve_list_entry(root, &list_dir, line);
                let rel = image
                    .strip_prefix(root)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|_| PathBuf::from(image.file_name().unwrap_or_default()));
                let exists = image.is_file();
                load_item(split, &rel, image, exists, how)
            })
            .collect();
        for (item, issues) in loaded {
            push_item(ds, item, issues);
        }
    } else {
        let why = format!("`{}`, which does not exist", display_path(source));
        let mut issue = split_not_found(split, &why);
        if let Some(y) = yaml {
            issue = issue.file(y);
        }
        ds.issues.push(issue);
    }
    Ok(())
}

/// Ultralytics does not start to train without the images of `train` and `val`.
/// It needs those of `test` only for `split=test`.
fn split_not_found(split: &str, points_to: &str) -> Issue {
    let message = format!("split `{split}` points to {points_to}");
    let mut issue = Issue::new(Rule::ImagesNotFound, message);
    if split == "test" {
        issue.severity = Severity::Warning;
    }
    issue
}

fn resolve_list_entry(root: &Path, list_dir: &Path, line: &str) -> PathBuf {
    if let Some(rest) = line.strip_prefix("./") {
        return list_dir.join(rest);
    }
    let p = Path::new(line);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let from_root = root.join(p);
    if from_root.exists() {
        from_root
    } else {
        list_dir.join(p)
    }
}

/// How to read the lines of a label file.
#[derive(Debug, Clone, Copy, Default)]
struct LineFormat {
    /// `kpt_shape` from data.yaml: pose lines are expected.
    kpt_shape: Option<(usize, usize)>,
    /// Keep polygon and keypoint coordinates.
    geometry: bool,
}

/// What the labels of the images are, and where.
#[derive(Debug, Clone)]
enum Labels {
    /// Text files in the folder `labels`.
    Rows(LineFormat),
    /// Masks, in the folder `masks` that stands for the folder `images`.
    Masks {
        images: String,
        masks: String,
        ending: &'static str,
        allow_gif: bool,
    },
}

impl Labels {
    /// The mask of an image, for a dataset of masks: a PNG, or else another
    /// image, with the name of the image (plus an optional ending). `None` when
    /// there is none, or the image is in no folder that has one of masks.
    fn find_mask(&self, image: &Path) -> Option<PathBuf> {
        let Labels::Masks {
            images,
            masks,
            ending,
            allow_gif,
        } = self
        else {
            return None;
        };
        let mask = swap_dir(image, images, masks, false)?;
        let exts = || {
            std::iter::once("png").chain(
                IMAGE_EXTENSIONS
                    .iter()
                    .copied()
                    .filter(|ext| *ext != "png")
                    .chain(allow_gif.then_some("gif")),
            )
        };
        let stem = mask.file_stem().and_then(|s| s.to_str());
        if images == "leftImg8bit"
            && masks == "gtFine"
            && let Some(base) = stem.and_then(|s| s.strip_suffix("_leftImg8bit"))
        {
            return ["_gtFine_labelTrainIds", "_gtFine_labelIds"]
                .iter()
                .find_map(|ending| {
                    exts()
                        .map(|ext| mask.with_file_name(format!("{base}{ending}.{ext}")))
                        .find(|p| p.is_file())
                });
        }
        if ending.is_empty() {
            return exts()
                .map(|ext| mask.with_extension(ext))
                .find(|p| p.is_file());
        }
        let stem = stem?;
        exts()
            .map(|ext| mask.with_file_name(format!("{stem}{ending}.{ext}")))
            .find(|p| p.is_file())
    }
}

/// Builds the item of one image and reads its label file or mask, if any.
fn load_item(
    split: &str,
    rel: &Path,
    image: PathBuf,
    image_exists: bool,
    how: &Labels,
) -> (Item, Vec<Issue>) {
    let mut item = Item {
        split: split.to_string(),
        rel_name: display_path(rel),
        image_exists,
        image_path: image,
        ..Item::default()
    };
    let mut issues = Vec::new();
    let fmt = match how {
        Labels::Rows(fmt) => *fmt,
        Labels::Masks { .. } => {
            let Some(file) = how.find_mask(&item.image_path) else {
                item.label_missing = true;
                return (item, issues);
            };
            match crate::masks::read(&file) {
                Ok(mask) => {
                    item.declared_size = Some(mask.size);
                    item.mask = Some(mask);
                }
                Err(why) => {
                    issues.push(Issue::new(Rule::ParseError, why).file(display_path(&file)));
                }
            }
            item.label_path = Some(file);
            return (item, issues);
        }
    };
    let label = img2label(&item.image_path);
    match fs::read(&label) {
        Ok(bytes) => {
            parse_label_bytes(&mut item, &label, bytes, fmt, &mut issues);
            item.label_path = Some(label);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => item.label_missing = true,
        Err(e) => {
            issues.push(
                Issue::new(Rule::ParseError, format!("cannot read file: {e}"))
                    .file(display_path(&label)),
            );
            item.label_path = Some(label);
        }
    }
    (item, issues)
}

/// Reports label files that no image points to.
fn report_orphan_labels(ds: &mut Dataset, image_dir: &Path, known: &HashSet<PathBuf>) {
    let label_dir = swap_images_dir(image_dir, true);
    if label_dir == image_dir || !label_dir.is_dir() {
        return;
    }
    let source = display_path(image_dir);
    for p in walk_files(&label_dir) {
        let p = p.as_path();
        let is_label = extension(p).as_deref() == Some("txt")
            && p.file_name().is_some_and(|n| n != "classes.txt");
        if is_label && !known.contains(p) {
            ds.issues.push(
                Issue::new(
                    Rule::MissingImage,
                    format!("label file has no matching image in `{source}`"),
                )
                .file(display_path(p)),
            );
        }
    }
}

/// Reports masks that no image has.
fn report_orphan_masks(
    ds: &mut Dataset,
    image_dir: &Path,
    (images, masks): (&str, &str),
    allow_gif: bool,
    known: &HashSet<PathBuf>,
) {
    let Some(mask_dir) = swap_dir(image_dir, images, masks, true) else {
        return;
    };
    // An image has one mask, whatever its extension.
    let known: HashSet<PathBuf> = known.iter().map(|p| p.with_extension("")).collect();
    let cityscapes = (images, masks) == ("leftImg8bit", "gtFine");
    let known_bases: HashSet<&str> = if cityscapes {
        known
            .iter()
            .filter_map(|p| p.file_stem()?.to_str())
            .filter_map(gt_fine_base)
            .collect()
    } else {
        HashSet::new()
    };
    let source = display_path(image_dir);
    for p in walk_files(&mask_dir) {
        let is_mask = is_image(&p) || (allow_gif && extension(&p).as_deref() == Some("gif"));
        if is_mask && !known.contains(&p.with_extension("")) {
            let stem = p.file_stem().and_then(|s| s.to_str());
            if cityscapes
                && stem.is_some_and(|s| {
                    s.ends_with("_gtFine_color")
                        || s.ends_with("_gtFine_instanceIds")
                        || gt_fine_base(s).is_some_and(|base| known_bases.contains(base))
                })
            {
                continue;
            }
            ds.issues.push(
                Issue::new(
                    Rule::MissingImage,
                    format!("mask has no matching image in `{source}`"),
                )
                .file(display_path(&p)),
            );
        }
    }
}

/// The image name of a Cityscapes class mask, without `_gtFine_labelIds` or
/// `_gtFine_labelTrainIds`.
fn gt_fine_base(stem: &str) -> Option<&str> {
    ["_gtFine_labelTrainIds", "_gtFine_labelIds"]
        .iter()
        .find_map(|ending| stem.strip_suffix(ending))
}

/// Reads the `label_mapping` of data.yaml, which turns the values of masks
/// into class ids or, with `ignore_label`, into 255. Values outside 0 to 255
/// are left out, as no pixel has them (Cityscapes maps -1).
fn parse_label_mapping(
    v: &Yaml,
    classes: &[Class],
    yaml_disp: &str,
    issues: &mut Vec<Issue>,
) -> BTreeMap<u16, u16> {
    let mut mapping = BTreeMap::new();
    let mut bad = |rule: Rule, message: String| {
        issues.push(Issue::new(rule, message).file(yaml_disp));
    };
    let pairs = match v {
        Yaml::BadValue | Yaml::Null => return mapping,
        Yaml::Hash(h) => h,
        _ => {
            bad(
                Rule::ParseError,
                String::from(
                    "`label_mapping` is not a mapping of mask values to class ids; Ultralytics refuses this file",
                ),
            );
            return mapping;
        }
    };
    let number = |v: &Yaml| match v {
        Yaml::Integer(i) => Some(*i),
        Yaml::String(s) => s.trim().parse().ok(),
        _ => None,
    };
    // With one class, 0 is the background and 1 the class.
    let top = (classes.len() as i64 - 1).max(1);
    let mut undefined = Vec::new();
    for (from, to) in pairs {
        let to = match to {
            Yaml::Null => Some(255),
            Yaml::String(s) if s.trim() == "ignore_label" => Some(255),
            to => number(to),
        };
        let (Some(from), Some(to)) = (number(from), to) else {
            bad(
                Rule::ParseError,
                String::from(
                    "`label_mapping` has an entry that is not a number, or `ignore_label` as what it stands for; Ultralytics refuses this file",
                ),
            );
            continue;
        };
        let Ok(from) = u8::try_from(from) else {
            continue;
        };
        if to != 255 && !(0..=top).contains(&to) && !classes.is_empty() {
            undefined.push(format!("{from} to {to}"));
        }
        // No class has the highest value, so it stands for an undefined one.
        let to = u16::try_from(to).unwrap_or(u16::MAX);
        mapping.insert(u16::from(from), to);
    }
    if !undefined.is_empty() {
        bad(
            Rule::ClassOutOfRange,
            format!(
                "`label_mapping` turns {}, and the class ids are 0 to {top}; Ultralytics skips images with such pixels",
                undefined.join(", ")
            ),
        );
    }
    mapping
}

fn parse_label_bytes(
    item: &mut Item,
    label: &Path,
    bytes: Vec<u8>,
    fmt: LineFormat,
    issues: &mut Vec<Issue>,
) {
    let disp = display_path(label);
    let Ok(text) = String::from_utf8(bytes) else {
        issues.push(Issue::new(Rule::ParseError, "file is not valid UTF-8 text").file(disp));
        return;
    };
    let body = if let Some(rest) = text.strip_prefix('\u{feff}') {
        issues.push(
            Issue::new(
                Rule::ParseError,
                "file starts with a UTF-8 byte order mark; Ultralytics cannot read the first value and skips the image",
            )
            .at(disp.clone(), Some(1)),
        );
        rest.trim_start_matches('\u{feff}')
    } else {
        text.as_str()
    };
    let mut objects = 0usize;
    let mut boxes = 0usize;
    let mut first_box_line = None;
    let mut polygons = 0usize;
    let mut first_poly_line = None;
    for (i, line) in body.lines().enumerate() {
        let line_no = i + 1;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        objects += 1;
        match parse_line(t, fmt.kpt_shape) {
            Ok(parsed) => {
                match parsed.shape {
                    Shape::Box => {
                        boxes += 1;
                        first_box_line.get_or_insert(line_no);
                    }
                    Shape::Polygon | Shape::OrientedBox => {
                        polygons += 1;
                        first_poly_line.get_or_insert(line_no);
                    }
                    Shape::Keypoints => {}
                }
                if let Some(msg) = parsed.not_normalized {
                    issues.push(
                        Issue::new(Rule::NotNormalized, msg)
                            .at(disp.clone(), Some(line_no))
                            .annotation(item.annotations.len()),
                    );
                }
                let degenerate_polygon = parsed.shape == Shape::Polygon
                    && parsed
                        .geometry
                        .as_ref()
                        .is_some_and(|g| super::polygon_is_degenerate(&g.polygons, parsed.bbox));
                item.annotations.push(Annotation {
                    class_id: parsed.class_id,
                    bbox: parsed.bbox,
                    space: Space::Normalized,
                    crowd: false,
                    shape: parsed.shape,
                    // Four corners may be an oriented box, and the keypoint
                    // checks need the points; other polygons are kept only
                    // when asked for, to save memory.
                    geometry: parsed
                        .geometry
                        .filter(|g| fmt.geometry || is_quad(g) || parsed.shape == Shape::Keypoints)
                        .map(Box::new),
                    degenerate_polygon,
                    line: Some(line_no),
                    source_id: None,
                    track: None,
                });
            }
            Err(msg) => {
                issues.push(Issue::new(Rule::ParseError, msg).at(disp.clone(), Some(line_no)));
            }
        }
    }
    // Ultralytics drops a label file that mixes polygon and box rows. Point
    // at the first row of the rarer kind, which is most likely the mistake.
    if boxes > 0 && polygons > 0 {
        let (line, kind, mine, other, others) =
            if boxes < polygons || (boxes == polygons && first_box_line > first_poly_line) {
                (first_box_line, "box", boxes, "polygon", polygons)
            } else {
                (first_poly_line, "polygon", polygons, "box", boxes)
            };
        let rows =
            |n: usize, kind: &str| format!("{n} {kind} row{}", if n == 1 { "" } else { "s" });
        let what = if mine == 1 {
            format!("{kind} row")
        } else {
            format!("first of {}", rows(mine, kind))
        };
        issues.push(
            Issue::new(
                Rule::MixedLabelRows,
                format!(
                    "{what} among {}; Ultralytics skips an image whose labels mix boxes and polygons",
                    rows(others, other)
                ),
            )
            .at(disp, line),
        );
    }
    item.label_empty = objects == 0;
}

/// A successfully parsed YOLO label line.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedLine {
    /// The class id.
    pub class_id: i64,
    /// The box (normalized corners); for polygons, their bounding box.
    pub bbox: BBox,
    /// Whether the line is a box, a polygon or a pose line.
    pub shape: Shape,
    /// The polygon or keypoints (normalized), for polygon and pose lines.
    pub geometry: Option<Geometry>,
    /// Set when a coordinate lies outside the range Ultralytics accepts, so
    /// that it skips the whole image (see [`MIN_COORD`]).
    pub not_normalized: Option<String>,
}

/// The lowest normalized value Ultralytics accepts. Its loader allows 1% on
/// either side of `[0, 1]` (`verify_image_label` in `ultralytics/data/utils.py`).
pub const MIN_COORD: f64 = -0.01;
/// The highest normalized value Ultralytics accepts.
pub const MAX_COORD: f64 = 1.01;

/// The first value of a box that Ultralytics rejects, as `(name, value)`:
/// a centre outside `[MIN_COORD, MAX_COORD]` or a size above `MAX_COORD`.
/// A negative size is left to `degenerate-box`.
pub(crate) fn box_out_of_range(cx: f64, cy: f64, w: f64, h: f64) -> Option<(&'static str, f64)> {
    [
        ("x center", cx, true),
        ("y center", cy, true),
        ("width", w, false),
        ("height", h, false),
    ]
    .into_iter()
    .find(|&(_, v, centre)| v > MAX_COORD || (centre && v < MIN_COORD))
    .map(|(name, v, _)| (name, v))
}

/// The first pose value Ultralytics rejects: a keypoint `x` or `y` above
/// `MAX_COORD`, or any value (box, keypoints, visibility) below `MIN_COORD`.
/// Ultralytics does not check the box of a pose line against `MAX_COORD`.
fn pose_out_of_range(values: &[f64], dims: usize) -> Option<String> {
    if let Some((name, v)) = [("x center", values[0]), ("y center", values[1])]
        .into_iter()
        .find(|&(_, v)| v < MIN_COORD)
    {
        return Some(format!("{name} {v}"));
    }
    for (i, point) in values[4..].chunks(dims).enumerate() {
        for (axis, &v) in ["x", "y", "visibility"].iter().zip(point) {
            if v < MIN_COORD || (*axis != "visibility" && v > MAX_COORD) {
                return Some(format!("keypoint {i} {axis} {v}"));
            }
        }
    }
    None
}

/// Whether `line` has the layout of DOTA's `labelTxt` files: eight
/// coordinates, the name of the class and, often, a difficulty.
fn is_dota_line(line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let number = |t: &&str| t.parse::<f64>().is_ok();
    matches!(tokens.len(), 9 | 10)
        && tokens[..8].iter().all(number)
        && !number(&tokens[8])
        && tokens[9..].iter().all(number)
}

/// Parses one non-empty YOLO label line.
///
/// Accepts `class cx cy w h`, segmentation polygons `class x1 y1 x2 y2 ...`
/// and, when `kpt_shape` is given, pose lines `class cx cy w h k1 k2 ...`.
pub fn parse_line(
    line: &str,
    kpt_shape: Option<(usize, usize)>,
) -> std::result::Result<ParsedLine, String> {
    if is_dota_line(line) {
        return Err(String::from(
            "this looks like a line of DOTA (`x1 y1 x2 y2 x3 y3 x4 y4 class difficulty`); YOLO wants the class id first, then the corners as fractions of the image size: `class x1 y1 x2 y2 x3 y3 x4 y4`",
        ));
    }
    let mut tokens = line.split_whitespace();
    let class_tok = tokens.next().ok_or_else(|| String::from("empty line"))?;
    let class: f64 = class_tok
        .parse()
        .map_err(|_| format!("class id `{class_tok}` is not a number"))?;
    if !class.is_finite() || class.fract() != 0.0 {
        return Err(format!("class id `{class_tok}` is not an integer"));
    }
    let class_id = class as i64;

    let mut values = Vec::with_capacity(4);
    for tok in tokens {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("value `{tok}` is not a number"))?;
        if !v.is_finite() {
            return Err(format!("value `{tok}` is not a finite number"));
        }
        values.push(v);
    }

    let n = values.len();
    let mut geometry = None;
    // What lies outside the accepted range, checked the way Ultralytics does.
    let (bbox, shape, outside) = match kpt_shape {
        Some((k, d)) => {
            let expected = 4 + k * d;
            if n != expected {
                return Err(format!(
                    "expected {expected} values after the class id (box + {k}x{d} keypoints), found {n}"
                ));
            }
            let outside = pose_out_of_range(&values, d);
            let keypoints = values[4..]
                .chunks(d)
                .map(|p| {
                    let visibility = match p.get(2) {
                        Some(&v) => v,
                        None if p[0] == 0.0 && p[1] == 0.0 => 0.0,
                        None => 2.0,
                    };
                    [p[0], p[1], visibility]
                })
                .collect();
            geometry = Some(Geometry {
                polygons: Vec::new(),
                keypoints,
            });
            (
                BBox::from_cxcywh(values[0], values[1], values[2], values[3]),
                Shape::Keypoints,
                outside,
            )
        }
        None if n == 4 => (
            BBox::from_cxcywh(values[0], values[1], values[2], values[3]),
            Shape::Box,
            box_out_of_range(values[0], values[1], values[2], values[3])
                .map(|(name, v)| format!("{name} {v}")),
        ),
        None if n >= 6 && n.is_multiple_of(2) => {
            let xs = values.iter().step_by(2);
            let ys = values.iter().skip(1).step_by(2);
            let bbox = BBox {
                x0: xs.clone().copied().fold(f64::INFINITY, f64::min),
                y0: ys.clone().copied().fold(f64::INFINITY, f64::min),
                x1: xs.copied().fold(f64::NEG_INFINITY, f64::max),
                y1: ys.copied().fold(f64::NEG_INFINITY, f64::max),
            };
            // Ultralytics checks a polygon through its bounding box, so a
            // vertex a little outside the image is fine.
            let (cx, cy) = ((bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0);
            let outside = box_out_of_range(cx, cy, bbox.width(), bbox.height())
                .map(|(name, v)| format!("the box around this polygon has {name} {v}, which"));
            geometry = Some(Geometry {
                polygons: vec![std::mem::take(&mut values)],
                keypoints: Vec::new(),
            });
            (bbox, Shape::Polygon, outside)
        }
        None => {
            // A pose line (box + k keypoints of x y visibility) is read as one
            // only when data.yaml gives kpt_shape.
            let hint = if n > 4 && (n - 4) % 3 == 0 {
                format!(
                    "; if these are keypoints, add `kpt_shape: [{}, 3]` to data.yaml",
                    (n - 4) / 3
                )
            } else if n == 5 {
                String::from(
                    "; remove the fifth value if it is a confidence, and if it is the angle of an oriented box, write the four corners instead: `class x1 y1 x2 y2 x3 y3 x4 y4`",
                )
            } else {
                String::new()
            };
            return Err(format!(
                "expected 4 values after the class id (cx cy w h) or a polygon of x y pairs, found {n}{hint}"
            ));
        }
    };

    let not_normalized = outside.map(|what| {
        format!(
            "{what} is outside [{MIN_COORD}, {MAX_COORD}]; YOLO coordinates must be normalized, and Ultralytics skips this whole image"
        )
    });
    Ok(ParsedLine {
        class_id,
        bbox,
        shape,
        geometry,
        not_normalized,
    })
}

/// Returns the label path Ultralytics uses for `image`: the last `images`
/// directory becomes `labels` and the extension becomes `.txt`.
pub fn img2label(image: &Path) -> PathBuf {
    let mut label = swap_images_dir(image, false);
    label.set_extension("txt");
    label
}

/// Replaces the last `images` component with `labels`. The final component is
/// only considered when `include_last` is set (it is a file name otherwise).
fn swap_images_dir(path: &Path, include_last: bool) -> PathBuf {
    swap_dir(path, "images", "labels", include_last).unwrap_or_else(|| path.to_path_buf())
}

/// The path with `to` instead of its last folder named `from`, or `None`
/// when it has none.
fn swap_dir(path: &Path, from: &str, to: &str, include_last: bool) -> Option<PathBuf> {
    let comps: Vec<Component> = path.components().collect();
    let searchable = if include_last {
        comps.len()
    } else {
        comps.len().saturating_sub(1)
    };
    let idx = comps[..searchable]
        .iter()
        .rposition(|c| c.as_os_str() == from)?;
    let mut out = PathBuf::new();
    for (i, c) in comps.iter().enumerate() {
        out.push(if i == idx { to.as_ref() } else { c.as_os_str() });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_path_replaces_last_images_dir() {
        assert_eq!(
            img2label(Path::new("data/images/train/images/a.jpg")),
            PathBuf::from("data/images/train/labels/a.txt")
        );
        assert_eq!(
            img2label(Path::new("flat/a.b.png")),
            PathBuf::from("flat/a.b.txt")
        );
        // A file called `images.jpg` is not a directory.
        assert_eq!(
            img2label(Path::new("x/images.jpg")),
            PathBuf::from("x/images.txt")
        );
    }

    #[test]
    fn label_dir_for_image_dir() {
        assert_eq!(
            swap_images_dir(Path::new("d/images/val"), true),
            PathBuf::from("d/labels/val")
        );
        assert_eq!(
            swap_images_dir(Path::new("d/images"), true),
            PathBuf::from("d/labels")
        );
    }

    #[test]
    fn parses_box_line() {
        let p = parse_line("3 0.5 0.5 0.2 0.4", None).unwrap();
        assert_eq!(p.class_id, 3);
        assert!(p.not_normalized.is_none());
        assert!((p.bbox.x0 - 0.4).abs() < 1e-12);
    }

    #[test]
    fn accepts_float_class_id() {
        assert_eq!(parse_line("2.0 0.5 0.5 0.1 0.1", None).unwrap().class_id, 2);
        assert!(parse_line("2.5 0.5 0.5 0.1 0.1", None).is_err());
    }

    #[test]
    fn parses_polygon_bounds() {
        let p = parse_line("0 0.1 0.2 0.5 0.2 0.3 0.6", None).unwrap();
        assert_eq!(
            p.bbox,
            BBox {
                x0: 0.1,
                y0: 0.2,
                x1: 0.5,
                y1: 0.6
            }
        );
    }

    fn outside(line: &str, kpt_shape: Option<(usize, usize)>) -> Option<String> {
        parse_line(line, kpt_shape).unwrap().not_normalized
    }

    #[test]
    fn flags_unnormalized_values() {
        let msg = outside("0 320 240 50 60", None).unwrap();
        assert!(
            msg.starts_with("x center 320 is outside [-0.01, 1.01]"),
            "{msg}"
        );
        // A negative size is a degenerate box, reported by that rule.
        assert_eq!(outside("0 0.5 0.5 -0.1 0.2", None), None);
    }

    #[test]
    fn allows_the_one_percent_ultralytics_allows() {
        for line in [
            "0 1.005 0.5 0.2 0.2",
            "0 -0.005 0.5 0.2 0.2",
            "0 0.5 0.5 1.01 0.2",
        ] {
            assert_eq!(outside(line, None), None, "{line}");
        }
        assert!(
            outside("0 1.02 0.5 0.2 0.2", None)
                .unwrap()
                .starts_with("x center 1.02")
        );
        assert!(
            outside("0 0.5 -0.02 0.2 0.2", None)
                .unwrap()
                .starts_with("y center -0.02")
        );
        assert!(
            outside("0 0.5 0.5 0.2 1.5", None)
                .unwrap()
                .starts_with("height 1.5")
        );
    }

    #[test]
    fn explains_other_layouts_of_oriented_boxes() {
        let err = |line: &str| parse_line(line, None).unwrap_err();
        let dota = "2753 2408 2861 2385 2888 2468 2805 2502 plane 0";
        assert!(err(dota).contains("looks like a line of DOTA"));
        assert!(err(&dota[..dota.len() - 2]).contains("looks like a line of DOTA"));
        let angle = err("0 0.5 0.5 0.2 0.1 0.78");
        assert!(angle.contains("found 5") && angle.contains("four corners"));
        // Eight numbers and a word are DOTA; a typo in a polygon is not.
        assert!(err("0 0.1 0.1 0.2 x 0.2 0.2 0.1 0.2").contains("`x` is not a number"));
    }

    #[test]
    fn checks_polygons_by_their_bounding_box() {
        // A vertex past the border, as in DOTA crops: the box centre is inside.
        assert_eq!(outside("0 -0.02 0.1 0.2 0.1 0.15 0.2", None), None);
        let msg = outside("0 1.1 0.1 1.3 0.1 1.2 0.2", None).unwrap();
        assert!(
            msg.starts_with("the box around this polygon has x center 1.2"),
            "{msg}"
        );
    }

    #[test]
    fn checks_pose_keypoints() {
        let kpt = Some((2, 3));
        assert_eq!(outside("0 0.5 0.5 0.2 0.2 0.1 0.1 2 0.2 0.2 1", kpt), None);
        let msg = outside("0 0.5 0.5 0.2 0.2 0.1 0.1 2 1.2 0.2 1", kpt).unwrap();
        assert!(msg.starts_with("keypoint 1 x 1.2 is outside"), "{msg}");
        let msg = outside("0 0.5 0.5 0.2 0.2 0.1 -0.5 2 0.2 0.2 1", kpt).unwrap();
        assert!(msg.starts_with("keypoint 0 y -0.5"), "{msg}");
        let msg = outside("0 0.5 0.5 0.2 0.2 0.1 0.1 -1 0.2 0.2 1", kpt).unwrap();
        assert!(msg.starts_with("keypoint 0 visibility -1"), "{msg}");
        // Ultralytics checks only the keypoints against the upper bound.
        assert_eq!(outside("0 1.2 0.5 0.2 0.2 0.1 0.1 2 0.2 0.2 1", kpt), None);
    }

    #[test]
    fn rejects_bad_field_counts() {
        assert!(parse_line("0 0.5 0.5 0.2", None).is_err());
        assert!(parse_line("0 0.5 0.5 0.2 0.2 0.3", None).is_err());
        assert!(parse_line("x 0.5 0.5 0.2 0.2", None).is_err());
        assert!(parse_line("0 0.5 nan 0.2 0.2", None).is_err());
    }

    #[test]
    fn pose_lines_need_keypoints() {
        let ok = "0 0.5 0.5 0.2 0.2 0.1 0.1 2 0.2 0.2 1";
        assert!(parse_line(ok, Some((2, 3))).is_ok());
        assert!(parse_line("0 0.5 0.5 0.2 0.2", Some((2, 3))).is_err());
    }

    #[test]
    fn flags_utf8_bom_and_keeps_parsing() {
        let mut item = Item::default();
        let mut issues = Vec::new();
        let bytes = "\u{feff}0 0.5 0.5 0.2 0.2\n0 2.0 0.5 0.2 0.2\n".into();
        parse_label_bytes(
            &mut item,
            Path::new("a.txt"),
            bytes,
            LineFormat::default(),
            &mut issues,
        );
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0].rule, Rule::ParseError);
        assert_eq!(issues[0].line, Some(1));
        assert!(issues[0].message.contains("UTF-8 byte order mark"));
        assert_eq!(issues[1].rule, Rule::NotNormalized);
        assert_eq!(issues[1].line, Some(2));
        assert_eq!(item.annotations.len(), 2);
    }

    #[test]
    fn flags_mixed_box_and_polygon_rows() {
        let mut item = Item::default();
        let mut issues = Vec::new();
        let bytes = "\
0 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60
0 0.20 0.20 0.30 0.20 0.30 0.30 0.20 0.30
1 0.3 0.6 0.1 0.1
"
        .into();
        parse_label_bytes(
            &mut item,
            Path::new("mix.txt"),
            bytes,
            LineFormat::default(),
            &mut issues,
        );
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].rule, Rule::MixedLabelRows);
        assert!(
            issues[0]
                .message
                .starts_with("box row among 2 polygon rows;"),
            "{}",
            issues[0].message
        );
        assert_eq!(issues[0].line, Some(3));

        // Pose files with kpt_shape are not affected.
        let mut pose_item = Item::default();
        let mut pose_issues = Vec::new();
        let pose_bytes = "0 0.5 0.5 0.2 0.2 0.1 0.1 2 0.2 0.2 1\n".into();
        parse_label_bytes(
            &mut pose_item,
            Path::new("pose.txt"),
            pose_bytes,
            LineFormat {
                kpt_shape: Some((2, 3)),
                geometry: false,
            },
            &mut pose_issues,
        );
        assert!(pose_issues.is_empty());
    }

    #[test]
    fn roboflow_relative_paths() {
        let dir = std::env::temp_dir().join(format!("labelint-rf-{}", std::process::id()));
        fs::create_dir_all(dir.join("train/images")).unwrap();
        let resolved = resolve_split_path(&dir, "../train/images");
        assert_eq!(resolved, dir.join("train/images"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
