//! Writing datasets in another format.
//!
//! Only bounding boxes are converted; polygons and keypoints are dropped.
//! Boxes are clipped to the image, and boxes that become empty are skipped.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::{Dataset, Format, Item, Shape};

/// The format to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// Ultralytics YOLO: `labels/<split>/*.txt` and `data.yaml`.
    Yolo,
    /// COCO: `annotations/instances_<split>.json`.
    Coco,
}

/// Conversion settings.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Output format.
    pub target: Target,
    /// Output directory.
    pub out_dir: PathBuf,
    /// Copy images to `<out>/images/<split>/`.
    pub copy_images: bool,
    /// Write into a non-empty output directory.
    pub force: bool,
}

/// What a conversion did.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ConvertReport {
    /// Images written.
    pub images: usize,
    /// Boxes written.
    pub annotations: usize,
    /// Images skipped because their file or size is unknown.
    pub skipped_images: usize,
    /// Boxes skipped (crowd, undefined class, or empty after clipping).
    pub skipped_annotations: usize,
    /// Boxes that were clipped to the image border.
    pub clipped: usize,
    /// Polygons written as their bounding box (segmentation is not converted).
    pub polygons_reduced: usize,
    /// Objects whose keypoints were dropped (keypoints are not converted).
    pub keypoints_dropped: usize,
    /// Files created.
    pub files_written: usize,
}

impl ConvertReport {
    /// Counts one written box, and what was lost if it was more than a box.
    fn wrote(&mut self, shape: Shape) {
        self.annotations += 1;
        match shape {
            Shape::Box => {}
            Shape::Polygon => self.polygons_reduced += 1,
            Shape::Keypoints => self.keypoints_dropped += 1,
        }
    }
}

/// Converts `ds` as described by `opts`.
pub fn convert(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    if out.exists() {
        let non_empty = fs::read_dir(out)
            .map_err(|e| Error::io(out, e))?
            .next()
            .is_some();
        if non_empty && !opts.force {
            return Err(Error::Invalid(format!(
                "output directory `{}` is not empty; use --force to write into it",
                out.display()
            )));
        }
    }
    fs::create_dir_all(out).map_err(|e| Error::io(out, e))?;
    match opts.target {
        Target::Yolo => to_yolo(ds, opts),
        Target::Coco => to_coco(ds, opts),
    }
}

/// Output directory name of a split.
fn split_dir(split: &str) -> &str {
    if split.is_empty() { "all" } else { split }
}

/// Keeps only the normal components of a relative path (no `..`, no root).
fn safe_relative(rel: &str) -> PathBuf {
    Path::new(rel)
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s),
            _ => None,
        })
        .collect()
}

fn create_parent(path: &Path) -> Result<()> {
    match path.parent() {
        Some(dir) => fs::create_dir_all(dir).map_err(|e| Error::io(dir, e)),
        None => Ok(()),
    }
}

fn copy_image(item: &Item, out: &Path, report: &mut ConvertReport) -> Result<()> {
    let dest = out
        .join("images")
        .join(split_dir(&item.split))
        .join(safe_relative(&item.rel_name));
    create_parent(&dest)?;
    fs::copy(&item.image_path, &dest).map_err(|e| Error::io(&item.image_path, e))?;
    report.files_written += 1;
    Ok(())
}

/// Class id written to the output. YOLO input keeps its ids; other formats
/// are renumbered 0..n in class-id order, as YOLO requires.
fn yolo_class_map(ds: &Dataset) -> HashMap<i64, i64> {
    ds.classes
        .iter()
        .enumerate()
        .map(|(i, c)| {
            (
                c.id,
                if ds.format == Format::Yolo {
                    c.id
                } else {
                    i as i64
                },
            )
        })
        .collect()
}

fn to_yolo(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    let mut report = ConvertReport::default();
    let map = yolo_class_map(ds);

    for item in &ds.items {
        let Some((w, h)) = item.size() else {
            report.skipped_images += 1;
            continue;
        };
        let (fw, fh) = (f64::from(w), f64::from(h));
        let mut lines = String::new();
        for ann in &item.annotations {
            let (Some(&class), Some(pb), false) = (
                map.get(&ann.class_id),
                ann.pixel_bbox(Some((w, h))),
                ann.crowd,
            ) else {
                report.skipped_annotations += 1;
                continue;
            };
            let clipped = pb.clip(fw, fh);
            if clipped != pb {
                report.clipped += 1;
            }
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                report.skipped_annotations += 1;
                continue;
            }
            let n = clipped.scale(1.0 / fw, 1.0 / fh);
            lines.push_str(&format!(
                "{class} {:.6} {:.6} {:.6} {:.6}\n",
                (n.x0 + n.x1) / 2.0,
                (n.y0 + n.y1) / 2.0,
                n.width(),
                n.height()
            ));
            report.wrote(ann.shape);
        }
        let mut label = out
            .join("labels")
            .join(split_dir(&item.split))
            .join(safe_relative(&item.rel_name));
        label.set_extension("txt");
        create_parent(&label)?;
        fs::write(&label, lines).map_err(|e| Error::io(&label, e))?;
        report.files_written += 1;
        if opts.copy_images && item.image_exists {
            copy_image(item, out, &mut report)?;
        }
        report.images += 1;
    }

    let yaml = out.join("data.yaml");
    fs::write(&yaml, data_yaml(ds, &map, out)).map_err(|e| Error::io(&yaml, e))?;
    report.files_written += 1;
    Ok(report)
}

fn data_yaml(ds: &Dataset, map: &HashMap<i64, i64>, out: &Path) -> String {
    let splits: Vec<String> = ds
        .splits()
        .iter()
        .map(|s| split_dir(s).to_string())
        .collect();
    let pick = |words: &[&str]| {
        splits
            .iter()
            .find(|s| words.iter().any(|w| s.to_ascii_lowercase().contains(w)))
            .cloned()
    };
    let train = pick(&["train"])
        .or_else(|| splits.first().cloned())
        .unwrap_or_else(|| "all".into());
    let val = pick(&["val"]).unwrap_or_else(|| train.clone());
    let test = pick(&["test"]);
    let root = std::path::absolute(out).unwrap_or_else(|_| out.to_path_buf());

    let mut y = format!(
        "# Generated by labelint {} from a {} dataset\n",
        env!("CARGO_PKG_VERSION"),
        ds.format
    );
    y.push_str(&format!(
        "path: {}\n",
        yaml_string(&root.to_string_lossy().replace('\\', "/"))
    ));
    y.push_str(&format!("train: images/{train}\nval: images/{val}\n"));
    if let Some(t) = test {
        y.push_str(&format!("test: images/{t}\n"));
    }
    y.push_str("names:\n");
    let names: BTreeMap<i64, &str> = ds
        .classes
        .iter()
        .filter_map(|c| map.get(&c.id).map(|&id| (id, c.name.as_str())))
        .collect();
    for (id, name) in names {
        y.push_str(&format!("  {id}: {}\n", yaml_string(name)));
    }
    y
}

/// Quotes a YAML scalar (JSON strings are valid YAML).
fn yaml_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

#[derive(Serialize)]
struct CocoOut<'a> {
    images: Vec<CocoImageOut<'a>>,
    annotations: Vec<CocoAnnotationOut>,
    categories: Vec<CocoCategoryOut<'a>>,
}

#[derive(Serialize)]
struct CocoImageOut<'a> {
    id: usize,
    file_name: &'a str,
    width: u32,
    height: u32,
}

#[derive(Serialize)]
struct CocoAnnotationOut {
    id: usize,
    image_id: usize,
    category_id: i64,
    bbox: [f64; 4],
    area: f64,
    iscrowd: u8,
    segmentation: [u8; 0],
}

#[derive(Serialize)]
struct CocoCategoryOut<'a> {
    id: i64,
    name: &'a str,
    supercategory: &'a str,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn to_coco(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    let mut report = ConvertReport::default();
    let defined: HashMap<i64, usize> = ds.class_index();
    let categories: Vec<CocoCategoryOut> = ds
        .classes
        .iter()
        .map(|c| CocoCategoryOut {
            id: c.id,
            name: &c.name,
            supercategory: "",
        })
        .collect();

    for split in ds.splits() {
        let mut coco = CocoOut {
            images: Vec::new(),
            annotations: Vec::new(),
            categories: Vec::new(),
        };
        for item in ds.items.iter().filter(|i| i.split == split) {
            let Some((w, h)) = item.size() else {
                report.skipped_images += 1;
                continue;
            };
            let image_id = coco.images.len() + 1;
            coco.images.push(CocoImageOut {
                id: image_id,
                file_name: &item.rel_name,
                width: w,
                height: h,
            });
            for ann in &item.annotations {
                let pb = match ann.pixel_bbox(Some((w, h))) {
                    Some(pb) if defined.contains_key(&ann.class_id) => pb,
                    _ => {
                        report.skipped_annotations += 1;
                        continue;
                    }
                };
                let clipped = pb.clip(f64::from(w), f64::from(h));
                if clipped != pb {
                    report.clipped += 1;
                }
                if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                    report.skipped_annotations += 1;
                    continue;
                }
                let bbox = [
                    round2(clipped.x0),
                    round2(clipped.y0),
                    round2(clipped.width()),
                    round2(clipped.height()),
                ];
                coco.annotations.push(CocoAnnotationOut {
                    id: coco.annotations.len() + 1,
                    image_id,
                    category_id: ann.class_id,
                    bbox,
                    area: round2(bbox[2] * bbox[3]),
                    iscrowd: u8::from(ann.crowd),
                    segmentation: [],
                });
                report.wrote(ann.shape);
            }
            if opts.copy_images && item.image_exists {
                copy_image(item, out, &mut report)?;
            }
            report.images += 1;
        }
        coco.categories = categories
            .iter()
            .map(|c| CocoCategoryOut {
                id: c.id,
                name: c.name,
                supercategory: c.supercategory,
            })
            .collect();
        let path = out
            .join("annotations")
            .join(format!("instances_{}.json", split_dir(&split)));
        create_parent(&path)?;
        let file = fs::File::create(&path).map_err(|e| Error::io(&path, e))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, &coco).map_err(|e| Error::Json {
            path: path.clone(),
            source: e,
        })?;
        writer.flush().map_err(|e| Error::io(&path, e))?;
        report.files_written += 1;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_cannot_escape() {
        assert_eq!(safe_relative("../../etc/x.jpg"), PathBuf::from("etc/x.jpg"));
        assert_eq!(safe_relative("a/./b.jpg"), PathBuf::from("a/b.jpg"));
    }

    #[test]
    fn yaml_strings_are_quoted() {
        assert_eq!(yaml_string("traffic light"), "\"traffic light\"");
        assert_eq!(yaml_string("a\"b"), "\"a\\\"b\"");
    }
}
