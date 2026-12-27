//! Writing datasets in another format.
//!
//! Boxes, segmentation polygons and keypoints are converted. Everything is
//! clipped to the image, and objects that become empty are skipped.
//!
//! YOLO allows one kind of line per dataset, so the YOLO output is a pose
//! dataset when any object has keypoints, a segmentation dataset when any
//! object has a polygon, an OBB dataset when boxes are turned, and a box
//! dataset otherwise. A pose line has no room
//! for a polygon, and a segmentation dataset writes boxes as rectangles; the
//! [`ConvertReport`] counts both.
//!
//! Pascal VOC holds upright boxes only, so polygons and oriented boxes are
//! written as their bounding box and keypoints are left out.
//!
//! MOT holds the videos of a MOT or CVAT for video dataset, again as upright
//! boxes. They are not clipped, since MOT draws the whole of a person who is
//! partly out of the picture.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::model::{Annotation, BBox, Dataset, Format, Geometry, Item, Shape, Space};

/// The format to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// Ultralytics YOLO: `labels/<split>/*.txt` and `data.yaml`.
    Yolo,
    /// COCO: `annotations/instances_<split>.json`.
    Coco,
    /// Pascal VOC: `Annotations/<name>.xml` and `ImageSets/Main/<split>.txt`.
    Voc,
    /// MOT Challenge: `<sequence>/gt/gt.txt`, `seqinfo.ini` and `gt/labels.txt`.
    Mot,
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
    /// Objects written.
    pub annotations: usize,
    /// Images skipped because their file or size is unknown, or, in MOT,
    /// because they are no frame of a video.
    pub skipped_images: usize,
    /// Objects skipped (crowd for YOLO, undefined class, or empty after clipping).
    pub skipped_annotations: usize,
    /// Objects that were clipped to the image border.
    pub clipped: usize,
    /// Polygons written as their bounding box: in a YOLO pose dataset, whose
    /// lines hold a box and keypoints only, and in Pascal VOC and MOT, whose
    /// objects are upright boxes (there, oriented boxes are counted too).
    pub polygons_reduced: usize,
    /// Boxes written as four-point polygons, because every line of a YOLO
    /// segmentation dataset must be a polygon.
    pub boxes_as_polygons: usize,
    /// Polygons with several parts joined into one, because a YOLO line holds
    /// one polygon.
    pub polygons_joined: usize,
    /// Labelled keypoints outside the image, written as not labelled.
    pub keypoints_cleared: usize,
    /// Objects whose keypoints were left out, because Pascal VOC and MOT have
    /// no place for them.
    pub keypoints_dropped: usize,
    /// Images written under another name. Pascal VOC keeps every image in one
    /// folder, under a name without spaces. In a YOLO dataset, a folder named
    /// `images` around an image hides its label, and two images whose names
    /// differ in the extension only share one.
    pub renamed: usize,
    /// Tracks written to COCO under a new id, because the videos of the
    /// dataset count their tracks from the start again.
    pub tracks_renumbered: usize,
    /// Videos written to MOT with 30 frames per second, because the dataset
    /// does not give their frame rate.
    pub frame_rates_unknown: usize,
    /// Files created.
    pub files_written: usize,
}

/// Converts `ds` as described by `opts`.
///
/// Polygons and keypoints are written only if `ds` was loaded with
/// [`LoadOptions::geometry`](crate::LoadOptions::geometry); otherwise every
/// object is written as its box.
pub fn convert(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    if opts.target == Target::Mot && ds.items.iter().all(|i| i.frame.is_none()) {
        return Err(Error::Invalid(String::from(
            "MOT is a format for videos, and this dataset has none: convert to MOT from CVAT for video or MOT",
        )));
    }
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
        Target::Voc => to_voc(ds, opts),
        Target::Mot => to_mot(ds, opts),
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

/// Where each image goes below `images/<split>/` in a YOLO dataset, with its
/// label at the same place below `labels/<split>/`; and whether that is
/// another path than its own.
///
/// Ultralytics looks for the label where the last folder named `images` in the
/// path of the image is called `labels`. A COCO `file_name` can hold such a
/// folder (`images/0001.jpg`), so it is left out here. Images that would then
/// share a label get a number.
fn yolo_names(items: &[Item]) -> Vec<(PathBuf, bool)> {
    let mut names: Vec<(PathBuf, bool)> = items
        .iter()
        .map(|item| {
            let path = safe_relative(&item.rel_name);
            let dir = path.parent().unwrap_or(Path::new(""));
            let kept: PathBuf = dir.iter().filter(|d| *d != "images").collect();
            let short = kept.join(path.file_name().unwrap_or_default());
            let renamed = short != path;
            (short, renamed)
        })
        .collect();
    // Those that keep their names go first.
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| names[i].1);
    let mut taken: HashSet<(&str, String)> = HashSet::new();
    for i in order {
        let (path, renamed) = &mut names[i];
        let stem = path.with_extension("").to_string_lossy().into_owned();
        let extension = path.extension().map(|e| e.to_string_lossy().into_owned());
        let mut free = stem.clone();
        let mut n = 1;
        while !taken.insert((items[i].split.as_str(), free.to_lowercase())) {
            n += 1;
            free = format!("{stem}_{n}");
        }
        if n > 1 {
            *path = PathBuf::from(match extension {
                Some(ext) => format!("{free}.{ext}"),
                None => free,
            });
            *renamed = true;
        }
    }
    names
}

/// Copies an image to `name` below `images/<split>/`.
fn copy_image(item: &Item, name: &Path, out: &Path, report: &mut ConvertReport) -> Result<()> {
    let dest = out.join("images").join(split_dir(&item.split)).join(name);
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

/// The polygon rings and keypoints of an annotation in pixels.
fn pixel_geometry(ann: &Annotation, w: f64, h: f64) -> Option<Geometry> {
    let g = ann.geometry.as_deref()?;
    let (sx, sy) = match ann.space {
        Space::Pixel => (1.0, 1.0),
        Space::Normalized => (w, h),
    };
    Some(Geometry {
        polygons: g
            .polygons
            .iter()
            .map(|r| r.chunks(2).flat_map(|p| [p[0] * sx, p[1] * sy]).collect())
            .collect(),
        keypoints: g
            .keypoints
            .iter()
            .map(|p| [p[0] * sx, p[1] * sy, p[2]])
            .collect(),
    })
}

/// Clips a polygon ring (`x y x y ...`) to `[0, w] x [0, h]`, one image edge
/// at a time (Sutherland-Hodgman).
pub(crate) fn clip_ring(ring: &[f64], w: f64, h: f64) -> Vec<f64> {
    let inside = |p: &[f64]| (0.0..=w).contains(&p[0]) && (0.0..=h).contains(&p[1]);
    if ring.chunks(2).all(inside) {
        // Untouched, including a closing point that repeats the first one.
        return ring.to_vec();
    }
    let mut pts: Vec<(f64, f64)> = ring.chunks(2).map(|p| (p[0], p[1])).collect();
    for edge in 0..4 {
        if pts.is_empty() {
            break;
        }
        let inside = |p: (f64, f64)| match edge {
            0 => p.0 >= 0.0,
            1 => p.0 <= w,
            2 => p.1 >= 0.0,
            _ => p.1 <= h,
        };
        // Where the segment a-b crosses the edge; a and b are on either side.
        let cross = |a: (f64, f64), b: (f64, f64)| {
            if edge < 2 {
                let x = if edge == 0 { 0.0 } else { w };
                (x, a.1 + (x - a.0) / (b.0 - a.0) * (b.1 - a.1))
            } else {
                let y = if edge == 2 { 0.0 } else { h };
                (a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0), y)
            }
        };
        let mut out = Vec::with_capacity(pts.len() + 4);
        for i in 0..pts.len() {
            let cur = pts[i];
            let prev = pts[(i + pts.len() - 1) % pts.len()];
            match (inside(prev), inside(cur)) {
                (true, true) => out.push(cur),
                (true, false) => out.push(cross(prev, cur)),
                (false, true) => {
                    out.push(cross(prev, cur));
                    out.push(cur);
                }
                (false, false) => {}
            }
        }
        pts = out;
    }
    pts.dedup();
    if pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    pts.into_iter().flat_map(|(x, y)| [x, y]).collect()
}

/// Area of a polygon ring (shoelace formula).
pub(crate) fn ring_area(ring: &[f64]) -> f64 {
    let n = ring.len() / 2;
    let mut twice = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        twice += ring[2 * i] * ring[2 * j + 1] - ring[2 * j] * ring[2 * i + 1];
    }
    twice.abs() / 2.0
}

/// Clips every ring to the image and keeps those that still have an area.
/// Returns the rings and whether clipping changed any of them.
fn clip_rings(rings: &[Vec<f64>], w: f64, h: f64) -> (Vec<Vec<f64>>, bool) {
    let mut changed = false;
    let mut kept = Vec::with_capacity(rings.len());
    for ring in rings {
        let clipped = clip_ring(ring, w, h);
        if clipped != *ring {
            changed = true;
        }
        if clipped.len() >= 6 && ring_area(&clipped) > 1e-9 {
            kept.push(clipped);
        }
    }
    (kept, changed)
}

/// Joins the parts of a polygon into one ring, since a YOLO line holds one
/// polygon. The path goes from each part to the next through their closest
/// vertices and comes back the same way, so the joins add no area.
fn join_rings(rings: &[Vec<f64>]) -> Vec<f64> {
    if rings.len() == 1 {
        return rings[0].clone();
    }
    let parts: Vec<Vec<(f64, f64)>> = rings
        .iter()
        .map(|r| r.chunks(2).map(|p| (p[0], p[1])).collect())
        .collect();
    let n = parts.len();
    // entry[i]: vertex of part i where the path arrives; exit[i]: where it
    // leaves for part i + 1.
    let mut entry = vec![0usize; n];
    let mut exit = vec![0usize; n];
    for i in 0..n - 1 {
        let (a, b) = closest_vertices(&parts[i], &parts[i + 1]);
        exit[i] = a;
        entry[i + 1] = b;
    }
    entry[0] = exit[0];
    exit[n - 1] = entry[n - 1];

    let mut path: Vec<(f64, f64)> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let m = part.len();
        path.extend((0..=m).map(|j| part[(entry[i] + j) % m]));
        if exit[i] != entry[i] {
            path.push(part[exit[i]]);
        }
    }
    for i in (0..n - 1).rev() {
        path.push(parts[i][exit[i]]);
        if exit[i] != entry[i] {
            path.push(parts[i][entry[i]]);
        }
    }
    path.dedup();
    if path.len() > 1 && path.first() == path.last() {
        path.pop();
    }
    path.into_iter().flat_map(|(x, y)| [x, y]).collect()
}

/// Indices of the closest pair of vertices of `a` and `b`.
fn closest_vertices(a: &[(f64, f64)], b: &[(f64, f64)]) -> (usize, usize) {
    let mut best = (0, 0, f64::INFINITY);
    for (i, p) in a.iter().enumerate() {
        for (j, q) in b.iter().enumerate() {
            let d = (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2);
            if d < best.2 {
                best = (i, j, d);
            }
        }
    }
    (best.0, best.1)
}

/// Keypoints in pixels, padded to `k` with unlabelled points. A labelled
/// point outside the image becomes unlabelled, and is counted.
fn keypoints_in_image(
    geometry: Option<&Geometry>,
    k: usize,
    w: f64,
    h: f64,
    report: &mut ConvertReport,
) -> Vec<[f64; 3]> {
    let mut points: Vec<[f64; 3]> = geometry.map(|g| g.keypoints.clone()).unwrap_or_default();
    points.resize(k.max(points.len()), [0.0; 3]);
    for p in &mut points {
        if p[2] <= 0.0 {
            *p = [0.0; 3];
        } else if !(0.0..=w).contains(&p[0]) || !(0.0..=h).contains(&p[1]) {
            report.keypoints_cleared += 1;
            *p = [0.0; 3];
        }
    }
    points
}

/// The four corners of a box as `x y x y ...`.
fn box_ring(b: &BBox) -> Vec<f64> {
    vec![b.x0, b.y0, b.x1, b.y0, b.x1, b.y1, b.x0, b.y1]
}

/// The kind of line a YOLO dataset is written with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YoloKind {
    Boxes,
    Segments,
    /// The four corners of every box.
    Oriented,
    /// Keypoints per object and values per keypoint.
    Pose(usize, usize),
}

fn yolo_kind(ds: &Dataset) -> YoloKind {
    let geometries = || {
        ds.items
            .iter()
            .flat_map(|i| &i.annotations)
            .filter_map(|a| a.geometry.as_deref())
    };
    let k = geometries().map(|g| g.keypoints.len()).max().unwrap_or(0);
    if k > 0 {
        let dims = match (ds.format, ds.kpt_shape) {
            (Format::Yolo, Some((_, d))) => d,
            _ => 3,
        };
        return YoloKind::Pose(k, dims);
    }
    let has = |shape| {
        ds.items
            .iter()
            .flat_map(|i| &i.annotations)
            .any(|a| a.shape == shape)
    };
    if has(Shape::OrientedBox) && !has(Shape::Polygon) {
        YoloKind::Oriented
    } else if geometries().any(|g| !g.polygons.is_empty()) {
        YoloKind::Segments
    } else {
        YoloKind::Boxes
    }
}

fn to_yolo(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    let mut report = ConvertReport::default();
    let map = yolo_class_map(ds);
    let kind = yolo_kind(ds);

    for (item, (name, renamed)) in ds.items.iter().zip(yolo_names(&ds.items)) {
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
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                report.skipped_annotations += 1;
                continue;
            }
            let geometry = pixel_geometry(ann, fw, fh);
            let mut was_clipped = round2_box(&clipped) != round2_box(&pb);
            let mut line = class.to_string();
            match kind {
                YoloKind::Oriented => {
                    // An oriented box keeps its corners outside the image, as
                    // in DOTA: clipped, it would not be a rectangle.
                    let ring = match geometry.as_ref().and_then(|g| g.polygons.first()) {
                        Some(ring) => {
                            was_clipped = false;
                            ring.clone()
                        }
                        None => box_ring(&clipped),
                    };
                    for p in ring.chunks(2) {
                        line.push_str(&format!(" {:.6} {:.6}", p[0] / fw, p[1] / fh));
                    }
                }
                YoloKind::Segments => {
                    let rings = geometry.as_ref().map(|g| g.polygons.as_slice());
                    let ring = match rings {
                        Some(rings) if !rings.is_empty() => {
                            let (kept, changed) = clip_rings(rings, fw, fh);
                            was_clipped |= changed;
                            if kept.is_empty() {
                                report.skipped_annotations += 1;
                                continue;
                            }
                            if kept.len() > 1 {
                                report.polygons_joined += 1;
                            }
                            join_rings(&kept)
                        }
                        _ => {
                            report.boxes_as_polygons += 1;
                            box_ring(&clipped)
                        }
                    };
                    for p in ring.chunks(2) {
                        line.push_str(&format!(" {:.6} {:.6}", p[0] / fw, p[1] / fh));
                    }
                }
                YoloKind::Boxes | YoloKind::Pose(..) => {
                    let n = clipped.scale(1.0 / fw, 1.0 / fh);
                    line.push_str(&format!(
                        " {:.6} {:.6} {:.6} {:.6}",
                        (n.x0 + n.x1) / 2.0,
                        (n.y0 + n.y1) / 2.0,
                        n.width(),
                        n.height()
                    ));
                    if geometry.as_ref().is_some_and(|g| !g.polygons.is_empty())
                        || (geometry.is_none() && ann.shape == Shape::Polygon)
                    {
                        report.polygons_reduced += 1;
                    }
                    if let YoloKind::Pose(k, dims) = kind {
                        for p in keypoints_in_image(geometry.as_ref(), k, fw, fh, &mut report)
                            .iter()
                            .take(k)
                        {
                            line.push_str(&format!(" {:.6} {:.6}", p[0] / fw, p[1] / fh));
                            if dims == 3 {
                                line.push_str(&format!(" {}", p[2]));
                            }
                        }
                    }
                }
            }
            if was_clipped {
                report.clipped += 1;
            }
            lines.push_str(&line);
            lines.push('\n');
            report.annotations += 1;
        }
        let mut label = out.join("labels").join(split_dir(&item.split)).join(&name);
        label.set_extension("txt");
        create_parent(&label)?;
        fs::write(&label, lines).map_err(|e| Error::io(&label, e))?;
        report.files_written += 1;
        if opts.copy_images && item.image_exists {
            copy_image(item, &name, out, &mut report)?;
        }
        report.renamed += usize::from(renamed);
        report.images += 1;
    }

    let yaml = out.join("data.yaml");
    fs::write(&yaml, data_yaml(ds, &map, out, kind)).map_err(|e| Error::io(&yaml, e))?;
    report.files_written += 1;
    Ok(report)
}

fn data_yaml(ds: &Dataset, map: &HashMap<i64, i64>, out: &Path, kind: YoloKind) -> String {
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
    if let YoloKind::Pose(k, dims) = kind {
        y.push_str(&format!("kpt_shape: [{k}, {dims}]\n"));
        let flip = (ds.flip_idx.len() == k)
            .then(|| ds.flip_idx.clone())
            .or_else(|| {
                (ds.kpt_names.len() == k)
                    .then(|| crate::pose::flip_idx_from_names(&ds.kpt_names))
                    .flatten()
            });
        if let Some(idx) = flip {
            let list: Vec<String> = idx.iter().map(usize::to_string).collect();
            y.push_str(&format!("flip_idx: [{}]\n", list.join(", ")));
        }
        if ds.kpt_names.len() == k {
            let mut kpt_classes: BTreeSet<i64> = ds
                .items
                .iter()
                .flat_map(|i| &i.annotations)
                .filter(|a| {
                    a.geometry
                        .as_deref()
                        .is_some_and(|g| !g.keypoints.is_empty())
                })
                .filter_map(|a| map.get(&a.class_id).copied())
                .collect();
            if kpt_classes.is_empty() {
                kpt_classes = map.values().copied().collect();
            }
            if !kpt_classes.is_empty() {
                y.push_str("kpt_names:\n");
                for id in kpt_classes {
                    y.push_str(&format!("  {id}:\n"));
                    for name in &ds.kpt_names {
                        y.push_str(&format!("    - {}\n", yaml_string(name)));
                    }
                }
            }
        }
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
struct CocoVideoOut<'a> {
    id: usize,
    name: &'a str,
}

#[derive(Serialize)]
struct CocoOut<'a> {
    // First, because a reader may look for it at the start of the file.
    images: Vec<CocoImageOut<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    videos: Vec<CocoVideoOut<'a>>,
    annotations: Vec<CocoAnnotationOut>,
    categories: Vec<CocoCategoryOut<'a>>,
}

#[derive(Serialize)]
struct CocoImageOut<'a> {
    id: usize,
    file_name: &'a str,
    width: u32,
    height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    video_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frame_id: Option<usize>,
}

#[derive(Serialize)]
struct CocoAnnotationOut {
    id: usize,
    image_id: usize,
    category_id: i64,
    bbox: [f64; 4],
    area: f64,
    iscrowd: u8,
    segmentation: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keypoints: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_keypoints: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    track_id: Option<i64>,
}

#[derive(Serialize)]
struct CocoCategoryOut<'a> {
    id: i64,
    name: &'a str,
    supercategory: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    keypoints: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skeleton: Option<&'a [[i64; 2]]>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round2_box(b: &BBox) -> (f64, f64, f64, f64) {
    (round2(b.x0), round2(b.y0), round2(b.x1), round2(b.y1))
}

/// The video of an image, or an empty name for an image that is no frame.
fn video_of(item: &Item) -> &str {
    item.frame.as_ref().map_or("", |f| f.sequence.as_str())
}

/// The `track_id` to write for each track of each video. MOT and CVAT count
/// the tracks from the start again in every video, but a COCO `track_id`
/// names one track of the whole dataset. So the tracks of several videos are
/// numbered from 1, by video name and then id; those of one video keep their
/// ids.
fn coco_track_ids(ds: &Dataset) -> HashMap<(&str, i64), i64> {
    let tracks: BTreeSet<(&str, i64)> = ds
        .items
        .iter()
        .flat_map(|item| {
            let ids = item.annotations.iter().filter_map(|a| a.track);
            ids.map(move |id| (video_of(item), id))
        })
        .collect();
    let videos: HashSet<&str> = tracks.iter().map(|&(video, _)| video).collect();
    tracks
        .into_iter()
        .zip(1..)
        .map(|((video, id), n)| ((video, id), if videos.len() > 1 { n } else { id }))
        .collect()
}

struct CocoVideos<'a> {
    videos: Vec<CocoVideoOut<'a>>,
    video_ids: HashMap<&'a str, usize>,
    frame_ids: HashMap<(&'a str, u64), usize>,
}

/// Assigns 1-based `video_id`s and 0-based `frame_id`s (ordered by frame number
/// within each video) for all video frames in a split.
fn coco_videos<'a>(items: impl Iterator<Item = &'a Item>) -> CocoVideos<'a> {
    let mut videos = Vec::new();
    let mut video_ids: HashMap<&'a str, usize> = HashMap::new();
    let mut frames_by_video: HashMap<&'a str, BTreeSet<u64>> = HashMap::new();
    for item in items {
        let Some(frame) = item.frame.as_ref().filter(|_| item.size().is_some()) else {
            continue;
        };
        let seq = frame.sequence.as_str();
        if !video_ids.contains_key(seq) {
            let id = videos.len() + 1;
            // `train/MOT17-02` is `MOT17-02` in the file of `train`.
            let name = seq
                .strip_prefix(&item.split)
                .and_then(|s| s.strip_prefix('/'))
                .unwrap_or(seq);
            let name = if name.is_empty() { "seq" } else { name };
            videos.push(CocoVideoOut { id, name });
            video_ids.insert(seq, id);
        }
        frames_by_video.entry(seq).or_default().insert(frame.number);
    }
    let frame_ids = frames_by_video
        .into_iter()
        .flat_map(|(seq, nums)| {
            nums.into_iter()
                .enumerate()
                .map(move |(fid, num)| ((seq, num), fid))
        })
        .collect();
    CocoVideos {
        videos,
        video_ids,
        frame_ids,
    }
}

fn to_coco(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    let mut report = ConvertReport::default();
    let defined: HashMap<i64, usize> = ds.class_index();
    let track_ids = coco_track_ids(ds);
    report.tracks_renumbered = track_ids.iter().filter(|((_, id), n)| id != *n).count();

    // Keypoint names for the categories whose objects have keypoints.
    let k = ds
        .items
        .iter()
        .flat_map(|i| &i.annotations)
        .filter_map(|a| a.geometry.as_deref())
        .map(|g| g.keypoints.len())
        .max()
        .unwrap_or(0);
    let with_keypoints: HashSet<i64> = ds
        .items
        .iter()
        .flat_map(|i| &i.annotations)
        .filter(|a| {
            a.geometry
                .as_deref()
                .is_some_and(|g| !g.keypoints.is_empty())
        })
        .map(|a| a.class_id)
        .collect();
    let kpt_names: Vec<String> = if ds.kpt_names.len() == k {
        ds.kpt_names.clone()
    } else {
        (0..k).map(|i| i.to_string()).collect()
    };

    for split in ds.splits() {
        let vids = coco_videos(ds.items.iter().filter(|i| i.split == split));
        let mut coco = CocoOut {
            videos: vids.videos,
            images: Vec::new(),
            annotations: Vec::new(),
            categories: Vec::new(),
        };
        for item in ds.items.iter().filter(|i| i.split == split) {
            let Some((w, h)) = item.size() else {
                report.skipped_images += 1;
                continue;
            };
            let (fw, fh) = (f64::from(w), f64::from(h));
            let image_id = coco.images.len() + 1;
            let (video_id, frame_id) = match &item.frame {
                Some(f) => (
                    vids.video_ids.get(f.sequence.as_str()).copied(),
                    vids.frame_ids
                        .get(&(f.sequence.as_str(), f.number))
                        .copied(),
                ),
                None => (None, None),
            };
            coco.images.push(CocoImageOut {
                id: image_id,
                file_name: &item.rel_name,
                width: w,
                height: h,
                video_id,
                frame_id,
            });
            for ann in &item.annotations {
                let pb = match ann.pixel_bbox(Some((w, h))) {
                    Some(pb) if defined.contains_key(&ann.class_id) => pb,
                    _ => {
                        report.skipped_annotations += 1;
                        continue;
                    }
                };
                let clipped = pb.clip(fw, fh);
                if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                    report.skipped_annotations += 1;
                    continue;
                }
                let geometry = pixel_geometry(ann, fw, fh);
                // Round the edges, not the size, so that x + width stays
                // inside the image.
                let (x0, y0, x1, y1) = round2_box(&clipped);
                let mut was_clipped = (x0, y0, x1, y1) != round2_box(&pb);
                let bbox = [x0, y0, round2(x1 - x0), round2(y1 - y0)];
                let mut area = round2(bbox[2] * bbox[3]);
                let mut segmentation = Vec::new();
                if let Some(rings) = geometry.as_ref().map(|g| &g.polygons)
                    && !rings.is_empty()
                {
                    let (kept, changed) = clip_rings(rings, fw, fh);
                    was_clipped |= changed;
                    if kept.is_empty() {
                        report.skipped_annotations += 1;
                        continue;
                    }
                    area = round2(kept.iter().map(|r| ring_area(r)).sum());
                    segmentation = kept
                        .into_iter()
                        .map(|r| r.into_iter().map(round2).collect())
                        .collect();
                }
                let (keypoints, num_keypoints) =
                    match geometry.as_ref().filter(|g| !g.keypoints.is_empty()) {
                        Some(g) => {
                            let points = keypoints_in_image(Some(g), k, fw, fh, &mut report);
                            let labelled = points.iter().filter(|p| p[2] > 0.0).count();
                            let flat = points
                                .iter()
                                .flat_map(|p| {
                                    let visibility = match p[2] {
                                        0.0 | 1.0 | 2.0 => Value::from(p[2] as u8),
                                        v => Value::from(v),
                                    };
                                    [
                                        Value::from(round2(p[0])),
                                        Value::from(round2(p[1])),
                                        visibility,
                                    ]
                                })
                                .collect();
                            (Some(flat), Some(labelled))
                        }
                        None => (None, None),
                    };
                if was_clipped {
                    report.clipped += 1;
                }
                coco.annotations.push(CocoAnnotationOut {
                    id: coco.annotations.len() + 1,
                    image_id,
                    category_id: ann.class_id,
                    bbox,
                    area,
                    iscrowd: u8::from(ann.crowd),
                    segmentation,
                    keypoints,
                    num_keypoints,
                    track_id: ann.track.map(|id| track_ids[&(video_of(item), id)]),
                });
                report.annotations += 1;
            }
            if opts.copy_images && item.image_exists {
                copy_image(item, &safe_relative(&item.rel_name), out, &mut report)?;
            }
            report.images += 1;
        }
        coco.categories = ds
            .classes
            .iter()
            .map(|c| {
                let pose = with_keypoints.contains(&c.id);
                CocoCategoryOut {
                    id: c.id,
                    name: &c.name,
                    supercategory: "",
                    keypoints: pose.then_some(kpt_names.as_slice()),
                    skeleton: pose.then_some(ds.kpt_skeleton.as_slice()),
                }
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

/// The name of every item in Pascal VOC: the stem of its XML file, its line in
/// `ImageSets/Main`, and the stem of its image in `JPEGImages`. VOC keeps all
/// images in one folder, so an image whose name is taken (`a.jpg` in both
/// train and val) gets its split in front (`val_a`), or else a number
/// (`a_2`). Names are compared without case, as file systems on macOS and
/// Windows do, and whitespace becomes `_`, since it ends a line's id in
/// `ImageSets`. Returns each name and whether it differs from the image's.
fn voc_names(items: &[Item]) -> Vec<(String, bool)> {
    let mut taken = HashSet::new();
    let mut next_n: HashMap<String, usize> = HashMap::new();
    items
        .iter()
        .map(|item| {
            let stem = Path::new(&item.rel_name)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let base = match voc_name(&stem) {
                b if b.is_empty() => String::from("image"),
                b => b,
            };
            let base_lower = base.to_lowercase();
            let split = voc_name(&item.split);
            let name = if taken.insert(base_lower.clone()) {
                base
            } else {
                let split_base = (!split.is_empty()).then(|| format!("{split}_{base}"));
                if let Some(sb) = split_base.filter(|sb| taken.insert(sb.to_lowercase())) {
                    sb
                } else {
                    let mut n = *next_n.get(&base_lower).unwrap_or(&2);
                    loop {
                        let candidate = format!("{base}_{n}");
                        n += 1;
                        if taken.insert(candidate.to_lowercase()) {
                            next_n.insert(base_lower, n);
                            break candidate;
                        }
                    }
                }
            };
            let renamed = name != stem;
            (name, renamed)
        })
        .collect()
}

/// `s` with whitespace and path separators replaced by `_`.
fn voc_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_whitespace() || c == '/' || c == '\\' {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// Maps a split name to the standard VOC `ImageSets/Main` name when it
/// contains `train`, `val` or `test`, or sanitizes it otherwise.
fn voc_split(split: &str) -> String {
    let lower = split.to_ascii_lowercase();
    for std in ["train", "val", "test"] {
        if lower.contains(std) {
            return std.to_string();
        }
    }
    voc_name(split)
}

/// Escapes text for an XML element.
fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Writes one `Annotations/<name>.xml` per image, the names of each split in
/// `ImageSets/Main/<split>.txt` and the class names in id order in
/// `classes.txt`, so that reading the result back keeps the class ids.
///
/// A box cut by the image border is `truncated`, as in VOC. A crowd region
/// is `difficult`: VOC evaluation ignores those, as COCO's ignores crowds.
fn to_voc(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let out = &opts.out_dir;
    let mut report = ConvertReport::default();
    let class_names: HashMap<i64, &str> =
        ds.classes.iter().map(|c| (c.id, c.name.as_str())).collect();
    let names = voc_names(&ds.items);
    let annotations = out.join("Annotations");
    fs::create_dir_all(&annotations).map_err(|e| Error::io(&annotations, e))?;
    // Split name and its list of image names, in the order of the dataset.
    let mut image_sets: Vec<(String, String)> = Vec::new();

    for (item, (name, renamed)) in ds.items.iter().zip(&names) {
        let Some((w, h)) = item.size() else {
            report.skipped_images += 1;
            continue;
        };
        let (fw, fh) = (f64::from(w), f64::from(h));
        let file_name = match Path::new(&item.rel_name)
            .extension()
            .or_else(|| item.image_path.extension())
        {
            Some(ext) => format!("{name}.{}", ext.to_string_lossy()),
            None => name.clone(),
        };
        let mut xml = format!(
            "<annotation>\n  <filename>{}</filename>\n  <size>\n    <width>{w}</width>\n    <height>{h}</height>\n    <depth>3</depth>\n  </size>\n",
            xml_escape(&file_name)
        );
        for ann in &item.annotations {
            let (Some(class), Some(pb)) =
                (class_names.get(&ann.class_id), ann.pixel_bbox(Some((w, h))))
            else {
                report.skipped_annotations += 1;
                continue;
            };
            let clipped = pb.clip(fw, fh);
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                report.skipped_annotations += 1;
                continue;
            }
            let (x0, y0, x1, y1) = round2_box(&clipped);
            let truncated = (x0, y0, x1, y1) != round2_box(&pb);
            if truncated {
                report.clipped += 1;
            }
            let geometry = ann.geometry.as_deref();
            if geometry.is_some_and(|g| !g.polygons.is_empty())
                || matches!(ann.shape, Shape::Polygon | Shape::OrientedBox)
            {
                report.polygons_reduced += 1;
            }
            if geometry.is_some_and(|g| !g.keypoints.is_empty()) {
                report.keypoints_dropped += 1;
            }
            xml.push_str(&format!(
                "  <object>\n    <name>{}</name>\n    <truncated>{}</truncated>\n    <difficult>{}</difficult>\n    <bndbox>\n      <xmin>{}</xmin>\n      <ymin>{}</ymin>\n      <xmax>{}</xmax>\n      <ymax>{}</ymax>\n    </bndbox>\n  </object>\n",
                xml_escape(class),
                u8::from(truncated),
                u8::from(ann.crowd),
                x0,
                y0,
                x1,
                y1,
            ));
            report.annotations += 1;
        }
        xml.push_str("</annotation>\n");
        let path = annotations.join(format!("{name}.xml"));
        fs::write(&path, xml).map_err(|e| Error::io(&path, e))?;
        report.files_written += 1;

        if !item.split.is_empty() {
            let split_name = voc_split(&item.split);
            let at = match image_sets.iter().position(|(s, _)| *s == split_name) {
                Some(at) => at,
                None => {
                    image_sets.push((split_name, String::new()));
                    image_sets.len() - 1
                }
            };
            image_sets[at].1.push_str(name);
            image_sets[at].1.push('\n');
        }
        if opts.copy_images && item.image_exists {
            let dest = out.join("JPEGImages").join(&file_name);
            create_parent(&dest)?;
            fs::copy(&item.image_path, &dest).map_err(|e| Error::io(&item.image_path, e))?;
            report.files_written += 1;
        }
        if *renamed {
            report.renamed += 1;
        }
        report.images += 1;
    }

    for (split, list) in image_sets {
        let path = out
            .join("ImageSets")
            .join("Main")
            .join(format!("{split}.txt"));
        create_parent(&path)?;
        fs::write(&path, list).map_err(|e| Error::io(&path, e))?;
        report.files_written += 1;
    }
    let mut classes: Vec<_> = ds.classes.iter().collect();
    classes.sort_by_key(|c| c.id);
    let list: String = classes.iter().map(|c| format!("{}\n", c.name)).collect();
    let path = out.join("classes.txt");
    fs::write(&path, list).map_err(|e| Error::io(&path, e))?;
    report.files_written += 1;
    Ok(report)
}

/// Relative output directory for the sequence of `item`: `<split>/<seq>`
/// when `item.split` is non-empty, else `<seq>`.
fn mot_sequence_dir(item: &Item) -> PathBuf {
    let raw_seq = video_of(item);
    let seq_rel = if item.split.is_empty() {
        safe_relative(raw_seq)
    } else {
        let trimmed = raw_seq
            .strip_prefix(&item.split)
            .and_then(|s| s.strip_prefix('/'))
            .unwrap_or(raw_seq);
        safe_relative(trimmed)
    };
    let seq_part = if seq_rel.as_os_str().is_empty() {
        PathBuf::from("seq")
    } else {
        seq_rel
    };
    if item.split.is_empty() {
        seq_part
    } else {
        let split_part = safe_relative(split_dir(&item.split));
        if split_part.as_os_str().is_empty() {
            seq_part
        } else {
            split_part.join(seq_part)
        }
    }
}

/// Writes a folder for each video with `gt/gt.txt`, `gt/labels.txt` and
/// `seqinfo.ini`, keeping the track ids. The visibility of an object is
/// written as 1, since labelint does not read it.
fn to_mot(ds: &Dataset, opts: &ConvertOptions) -> Result<ConvertReport> {
    let mut report = ConvertReport::default();
    let from_mot = ds.format == Format::Mot;

    // A MOT dataset without `gt/labels.txt` has the class ids of MOT, where 7
    // is a static person, so ids from MOT stay. Lines of `gt/labels.txt` count
    // from 1, so the file is written only where that gives the same ids.
    let class_ids: HashMap<i64, i64> = ds
        .classes
        .iter()
        .zip(1..)
        .map(|(c, n)| (c.id, if from_mot { c.id } else { n }))
        .collect();
    let labels: String = if ds
        .classes
        .iter()
        .zip(1..)
        .all(|(c, n)| class_ids[&c.id] == n)
    {
        ds.classes.iter().map(|c| format!("{}\n", c.name)).collect()
    } else {
        String::new()
    };

    let mut videos: BTreeMap<PathBuf, Vec<(u64, &Item)>> = BTreeMap::new();
    for item in &ds.items {
        let Some(frame) = &item.frame else {
            report.skipped_images += 1;
            continue;
        };
        // MOT counts the frames from 1, and CVAT from 0.
        let number = frame.number + u64::from(!from_mot);
        let video = videos.entry(mot_sequence_dir(item)).or_default();
        video.push((number, item));
    }

    for (video, frames) in videos {
        let dir = opts.out_dir.join(&video);
        let ext = frames
            .iter()
            .find_map(|(_, item)| item.image_path.extension())
            .map_or(String::from("jpg"), |e| e.to_string_lossy().into_owned());
        let mut rows: Vec<(u64, i64, String)> = Vec::new();
        for &(number, item) in &frames {
            for ann in &item.annotations {
                let (Some(class), Some(bbox)) =
                    (class_ids.get(&ann.class_id), ann.pixel_bbox(item.size()))
                else {
                    report.skipped_annotations += 1;
                    continue;
                };
                let (x0, y0, x1, y1) = round2_box(&bbox);
                let (w, h) = (round2(x1 - x0), round2(y1 - y0));
                if w <= 0.0 || h <= 0.0 {
                    report.skipped_annotations += 1;
                    continue;
                }
                if matches!(ann.shape, Shape::Polygon | Shape::OrientedBox) {
                    report.polygons_reduced += 1;
                }
                let geometry = ann.geometry.as_deref();
                if geometry.is_some_and(|g| !g.keypoints.is_empty()) {
                    report.keypoints_dropped += 1;
                }
                let track = ann.track.unwrap_or(-1);
                // The flag is 0 for a box that evaluation ignores.
                let flag = u8::from(!ann.crowd);
                let row = format!("{number},{track},{x0},{y0},{w},{h},{flag},{class},1\n");
                rows.push((number, track, row));
                report.annotations += 1;
            }
            if opts.copy_images && item.image_exists {
                let dest = dir.join("img1").join(format!("{number:06}.{ext}"));
                create_parent(&dest)?;
                fs::copy(&item.image_path, &dest).map_err(|e| Error::io(&item.image_path, e))?;
                report.files_written += 1;
            }
            report.images += 1;
        }
        rows.sort_by_key(|&(number, track, _)| (number, track));
        let gt: String = rows.into_iter().map(|(_, _, row)| row).collect();

        let source = frames.iter().find_map(|(_, i)| i.label_path.as_deref());
        let rate = source.filter(|_| from_mot).and_then(crate::io::frame_rate);
        report.frame_rates_unknown += usize::from(rate.is_none());
        let last_frame = frames.iter().map(|(number, _)| *number).max().unwrap_or(0);
        let seq = frames.first().map_or("", |(_, item)| video_of(item));
        let seq_length = ds
            .video_lengths
            .get(seq)
            .copied()
            .unwrap_or(0)
            .max(last_frame);
        let mut info = format!(
            "[Sequence]\nname={}\nimDir=img1\nframeRate={}\nseqLength={}\n",
            video.file_name().unwrap_or_default().to_string_lossy(),
            rate.as_deref().unwrap_or("30"),
            seq_length,
        );
        if let Some((w, h)) = frames.iter().find_map(|(_, item)| item.size()) {
            info.push_str(&format!("imWidth={w}\nimHeight={h}\n"));
        }
        info.push_str(&format!("imExt=.{ext}\n"));

        let files = [
            ("gt/gt.txt", gt),
            ("gt/labels.txt", labels.clone()),
            ("seqinfo.ini", info),
        ];
        for (name, text) in files {
            if name == "gt/labels.txt" && text.is_empty() {
                continue;
            }
            let path = dir.join(name);
            create_parent(&path)?;
            fs::write(&path, text).map_err(|e| Error::io(&path, e))?;
            report.files_written += 1;
        }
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

    #[test]
    fn rings_are_clipped_to_the_image() {
        // A square inside the image is unchanged, even when its last point
        // repeats the first, as in Roboflow exports.
        let inside = vec![1.0, 1.0, 5.0, 1.0, 5.0, 5.0, 1.0, 5.0, 1.0, 1.0];
        assert_eq!(clip_ring(&inside, 10.0, 10.0), inside);
        assert!(!clip_rings(std::slice::from_ref(&inside), 10.0, 10.0).1);
        // A square across the right edge loses the part outside.
        let across = vec![6.0, 2.0, 14.0, 2.0, 14.0, 6.0, 6.0, 6.0];
        let clipped = clip_ring(&across, 10.0, 10.0);
        assert_eq!(clipped, vec![6.0, 2.0, 10.0, 2.0, 10.0, 6.0, 6.0, 6.0]);
        assert_eq!(ring_area(&clipped), 16.0);
        // A triangle whose long side passes through the image corner (10, 10)
        // keeps the 2 x 2 square inside the image.
        let corner = vec![8.0, 8.0, 12.0, 8.0, 8.0, 12.0];
        let c = clip_ring(&corner, 10.0, 10.0);
        assert!((ring_area(&c) - 4.0).abs() < 1e-9, "{c:?}");
        assert!(c.chunks(2).any(|p| p == [10.0, 10.0]), "{c:?}");
        // A ring outside the image disappears.
        let (kept, changed) = clip_rings(&[vec![20.0, 20.0, 30.0, 20.0, 25.0, 30.0]], 10.0, 10.0);
        assert!(kept.is_empty() && changed);
    }

    #[test]
    fn parts_are_joined_without_adding_area() {
        let a = vec![0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0];
        let b = vec![5.0, 0.0, 7.0, 0.0, 7.0, 2.0, 5.0, 2.0];
        let c = vec![10.0, 0.0, 12.0, 0.0, 12.0, 2.0, 10.0, 2.0];
        let joined = join_rings(&[a.clone(), b.clone(), c.clone()]);
        assert!((ring_area(&joined) - 12.0).abs() < 1e-9, "{joined:?}");
        // Every vertex of every part is on the path.
        for part in [&a, &b, &c] {
            for p in part.chunks(2) {
                assert!(joined.chunks(2).any(|q| q == p), "{p:?} missing");
            }
        }
        assert_eq!(join_rings(std::slice::from_ref(&a)), a);
    }

    #[test]
    fn yolo_names_hold_no_images_folder_and_are_unique() {
        let item = |split: &str, name: &str| Item {
            split: split.to_string(),
            rel_name: name.to_string(),
            ..Item::default()
        };
        let items = [
            item("train", "images/a.jpg"),
            item("train", "a.jpg"),
            item("val", "images/a.jpg"),
            item("train", "sub/images/b.c.png"),
            item("train", "x/b.png"),
            item("train", "x/B.jpg"),
            item("train", "images.png"),
        ];
        let names: Vec<(String, bool)> = yolo_names(&items)
            .into_iter()
            .map(|(p, renamed)| (p.to_string_lossy().replace('\\', "/"), renamed))
            .collect();
        let expected = [
            // `a.jpg` keeps its name, although it comes later.
            ("a_2.jpg", true),
            ("a.jpg", false),
            ("a.jpg", true),
            ("sub/b.c.png", true),
            ("x/b.png", false),
            ("x/B_2.jpg", true),
            ("images.png", false),
        ];
        assert_eq!(names, expected.map(|(n, r)| (n.to_string(), r)));
    }

    #[test]
    fn voc_names_are_unique_in_one_folder() {
        let item = |split: &str, rel: &str| Item {
            split: split.into(),
            rel_name: rel.into(),
            ..Item::default()
        };
        let items = [
            item("train", "a.jpg"),
            item("val", "a.png"),
            item("val", "sub/A.jpg"),
            item("", "a.jpg"),
            item("train", "my photo.jpg"),
            item("train", "b.jpg"),
        ];
        let names: Vec<(String, bool)> = voc_names(&items);
        let expect = [
            ("a", false),
            ("val_a", true),
            ("A_2", true),
            ("a_3", true),
            ("my_photo", true),
            ("b", false),
        ];
        assert_eq!(
            names,
            expect.map(|(n, r)| (n.to_string(), r)).to_vec(),
            "{names:?}"
        );

        // Pre-existing numbered names are skipped, and many duplicates stay fast.
        let pre = [
            item("train", "a_2.jpg"),
            item("train", "a.jpg"),
            item("train", "a.jpg"),
            item("train", "a.jpg"),
        ];
        let pre_names: Vec<String> = voc_names(&pre).into_iter().map(|(n, _)| n).collect();
        assert_eq!(pre_names, ["a_2", "a", "train_a", "a_3"]);

        let many: Vec<Item> = (0..8_000)
            .map(|i| item("train", &format!("s{i}/000001.png")))
            .collect();
        let many_names = voc_names(&many);
        assert_eq!(many_names.len(), 8_000);
        assert_eq!(many_names[0].0, "000001");
        assert_eq!(many_names[1].0, "train_000001");
        assert_eq!(many_names[2].0, "000001_2");
        assert_eq!(many_names[7_999].0, "000001_7999");
    }

    #[test]
    fn voc_split_maps_standard_names() {
        assert_eq!(voc_split("train2017"), "train");
        assert_eq!(voc_split("val2017"), "val");
        assert_eq!(voc_split("Test_Set"), "test");
        assert_eq!(voc_split("custom split"), "custom_split");
    }

    #[test]
    fn xml_text_is_escaped() {
        assert_eq!(
            xml_escape("a&b <c> \"d\" 'e'"),
            "a&amp;b &lt;c&gt; &quot;d&quot; &apos;e&apos;"
        );
        assert_eq!(xml_escape("traffic light"), "traffic light");
    }

    #[test]
    fn mot_sequence_dir_avoids_duplicate_split() {
        let with_frame = |split: &str, seq: &str| Item {
            split: split.into(),
            frame: Some(crate::model::Frame {
                sequence: seq.into(),
                number: 1,
            }),
            ..Item::default()
        };
        assert_eq!(
            mot_sequence_dir(&with_frame("", "MOT17-02")),
            PathBuf::from("MOT17-02")
        );
        assert_eq!(
            mot_sequence_dir(&with_frame("train", "train/MOT17-02")),
            PathBuf::from("train/MOT17-02")
        );
        assert_eq!(mot_sequence_dir(&with_frame("", "")), PathBuf::from("seq"));
        assert_eq!(
            mot_sequence_dir(&with_frame("val", "../../etc")),
            PathBuf::from("val/etc")
        );
    }

    #[test]
    fn mot_needs_videos() {
        let mut ds = Dataset::new(Format::Yolo, PathBuf::new());
        ds.items.push(Item::default());
        let opts = ConvertOptions {
            target: Target::Mot,
            out_dir: std::env::temp_dir().join("labelint_mot_needs_videos"),
            copy_images: false,
            force: false,
        };
        let why = convert(&ds, &opts).unwrap_err().to_string();
        assert!(why.contains("this dataset has none"), "{why}");
        assert!(!opts.out_dir.exists());
    }
}
