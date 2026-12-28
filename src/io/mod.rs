//! Loading datasets from disk.

mod coco;
mod csv;
mod csv_boxes;
mod cvat;
mod folder;
mod labelme;
mod labelstudio;
mod mot;
mod voc;
mod yolo;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::model::{BBox, Dataset, Format, display_path};
use crate::rules::{Issue, Rule, Severity};
use folder::SPLIT_NAMES;

pub(crate) use mot::frame_rate;
pub(crate) use yolo::box_out_of_range;
pub use yolo::{MAX_COORD, MIN_COORD, ParsedLine, img2label, parse_line as parse_yolo_line};

/// Options that tell the loaders where to look.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Force a format instead of detecting it.
    pub format: Option<Format>,
    /// Image directory for COCO, CVAT and Label Studio files.
    pub images_dir: Option<PathBuf>,
    /// File with one class name per line.
    pub classes_file: Option<PathBuf>,
    /// Keep polygon and keypoint coordinates in [`Annotation::geometry`]
    /// (`convert` needs them; the checks do not).
    ///
    /// [`Annotation::geometry`]: crate::model::Annotation::geometry
    pub geometry: bool,
}

/// Loads the dataset at `path` (a directory, a YOLO `data.yaml`, a COCO or
/// Label Studio `.json`, or a CVAT `.xml`).
/// A directory of class folders is a classification dataset.
pub fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    if !path.exists() {
        return Err(Error::Invalid(format!(
            "`{}` does not exist",
            path.display()
        )));
    }
    let format = match opts.format {
        Some(f) => f,
        None => detect_format(path)?,
    };
    let ds = match format {
        Format::Yolo => yolo::load(path, opts),
        Format::Masks => yolo::load_masks(path, opts),
        Format::Coco => coco::load(path, opts),
        Format::Voc => voc::load(path, opts),
        Format::ImageFolder => folder::load(path, opts),
        Format::Csv => csv::load(path, opts),
        Format::CsvBoxes => csv_boxes::load(path, opts),
        Format::Cvat => cvat::load(path, opts),
        Format::LabelStudio => labelstudio::load(path, opts),
        Format::LabelMe => labelme::load(path, opts),
        Format::Mot => mot::load(path, opts),
    }?;
    // A download that failed leaves such a folder. It must not pass as clean.
    if ds.items.is_empty() && ds.issues.iter().all(|i| i.severity != Severity::Error) {
        return Err(Error::Invalid(format!(
            "there are no images in `{}`",
            path.display()
        )));
    }
    Ok(ds)
}

/// Guesses the format of the dataset at `path`.
pub fn detect_format(path: &Path) -> Result<Format> {
    detect_format_inner(path, true)
}

/// Guesses the format, and when that fails and `probe_subfolders` is set,
/// looks one folder down: dataset zips unpack into an extra folder, so the
/// dataset often sits one level below the path given.
fn detect_format_inner(path: &Path, probe_subfolders: bool) -> Result<Format> {
    if path.is_file() {
        return match extension(path).as_deref() {
            Some("yaml" | "yml") if yolo::has_masks(path) => Ok(Format::Masks),
            Some("yaml" | "yml") => Ok(Format::Yolo),
            Some("json") if labelstudio::is_label_studio(path) => Ok(Format::LabelStudio),
            Some("json") if labelme::is_labelme(path) => Ok(Format::LabelMe),
            Some("json") => Ok(Format::Coco),
            Some("xml") if cvat::is_cvat(path) => Ok(Format::Cvat),
            Some("txt") if mot::is_gt_file(path) => Ok(Format::Mot),
            Some("csv") if csv_boxes::is_table(path) => Ok(Format::CsvBoxes),
            Some("csv") => Ok(Format::Csv),
            _ => Err(Error::Invalid(format!(
                "cannot tell the format of `{}`; pass a dataset directory, a data.yaml, a COCO, Label Studio or LabelMe .json, a CVAT .xml, a .csv with the class of each image or a MOT gt/gt.txt",
                path.display()
            ))),
        };
    }
    let labels = path.join("labels");
    let labelme_labels = || {
        files_one_down(&labels, "txt").next().is_none()
            && files_one_down(&labels, "json")
                .take(10)
                .any(|p| labelme::is_labelme(&p))
    };
    if let Some(yaml) = yolo::find_data_yaml(path) {
        return Ok(if yolo::has_masks(&yaml) {
            Format::Masks
        } else {
            Format::Yolo
        });
    }
    if labels.is_dir() {
        // Masks can be in `labels` too, and so can the files of VOC and COCO.
        let has = |ext| files_one_down(&labels, ext).next().is_some();
        return Ok(if labelme_labels() {
            Format::LabelMe
        } else if has("txt") {
            Format::Yolo
        } else if yolo::looks_like_masks(path) {
            Format::Masks
        } else if has("xml") {
            Format::Voc
        } else if files_one_down(&labels, "json").any(|p| coco::is_coco(&p)) {
            Format::Coco
        } else {
            Format::Yolo
        });
    }
    // Decide by content: on case-insensitive file systems `annotations` (COCO)
    // and `Annotations` (VOC) are the same directory.
    for name in ["annotations", "Annotations"] {
        let dir = path.join(name);
        if has_extension(&dir, "json") {
            return Ok(if labelme::has_labelme_json(&dir) {
                Format::LabelMe
            } else {
                Format::Coco
            });
        }
        if has_extension(&dir, "xml") {
            return Ok(Format::Voc);
        }
    }
    // Roboflow writes VOC's XML files next to the images of every split.
    if SPLIT_NAMES
        .iter()
        .any(|s| has_extension(&path.join(s), "xml"))
    {
        return Ok(Format::Voc);
    }
    // CVAT has one XML file for all images, and Pascal VOC one per image.
    let any =
        |ext, test: fn(&Path) -> bool| files_with_extension(path, ext).take(10).any(|p| test(&p));
    if has_extension(path, "xml") {
        return Ok(if any("xml", cvat::is_cvat) {
            Format::Cvat
        } else {
            Format::Voc
        });
    }
    if any("json", labelstudio::is_label_studio) {
        return Ok(Format::LabelStudio);
    }
    // LabelMe's files may lie in a folder of their own, next to some other JSON
    // file, such as a list of classes, that is no COCO dataset.
    let nested: Vec<PathBuf> = files_one_down(path, "json").take(10).collect();
    if any("json", labelme::is_labelme)
        || (nested.iter().any(|p| labelme::is_labelme(p)) && !any("json", coco::is_coco))
    {
        return Ok(Format::LabelMe);
    }
    // Kvasir-SEG has a JSON file of boxes next to its masks.
    if !any("json", coco::is_coco) && yolo::looks_like_masks(path) {
        return Ok(Format::Masks);
    }
    if !nested.is_empty() {
        return Ok(Format::Coco);
    }
    if mot::looks_like(path) {
        return Ok(Format::Mot);
    }
    // Tiny ImageNet: class folders in `train/`, but `val/images/` and
    // `test/images/` look like YOLO.
    if folder::is_tiny_imagenet(path) {
        return Ok(Format::ImageFolder);
    }
    // Before the loose YOLO signs below: a `classes.txt` next to the class
    // folders does not make them a YOLO dataset.
    if folder::looks_like(path) {
        return Ok(Format::ImageFolder);
    }
    if csv_boxes::looks_like(path) {
        return Ok(Format::CsvBoxes);
    }
    if csv::looks_like(path) {
        return Ok(Format::Csv);
    }
    // Stanford Dogs and CUB-200 keep their class folders in `images/`. Read as
    // YOLO, every image would lack a label.
    let images = path.join("images");
    if folder::looks_like(&images) {
        return Err(Error::Invalid(format!(
            "`{}` holds folders of images and there are no labels: for a classification dataset, give `{}`; for a YOLO dataset without labels, add --format yolo",
            display_path(&images),
            display_path(&images)
        )));
    }
    if has_extension(path, "txt") || images.is_dir() || !yolo::images_of_splits(path).is_empty() {
        return Ok(Format::Yolo);
    }
    let mut message = format!(
        "cannot detect the dataset format of `{}`; use --format yolo|coco|voc|masks|imagefolder|csv|csvboxes|cvat|labelstudio|labelme|mot",
        path.display()
    );
    if probe_subfolders {
        let found = subdataset_names(path);
        if found.len() == 1 {
            message.push_str(&format!(
                "; it looks like the dataset is in `{}`",
                display_path(&path.join(&found[0]))
            ));
        } else if !found.is_empty() {
            let named: Vec<String> = found
                .iter()
                .take(3)
                .map(|name| format!("`{}`", display_path(&path.join(name))))
                .collect();
            message.push_str(&format!(
                "; it looks like the dataset is in one of {}",
                named.join(", ")
            ));
        }
    }
    Err(Error::Invalid(message))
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

/// Subfolders of `path` that hold a dataset labelint can read, sorted.
/// One level only: a subfolder is never probed for datasets of its own.
fn subdataset_names(path: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(path)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().into_owned();
            detect_format_inner(&p, false).ok().map(|_| name)
        })
        .collect();
    names.sort();
    names
}

/// Reads a class list: one name per line, blank lines ignored.
pub(crate) fn read_class_names(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    Ok(text
        .lines()
        .map(|l| l.trim().trim_start_matches('\u{feff}'))
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect())
}

/// Lowercase extension of `path`.
pub(crate) fn extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

/// Whether `dir` directly contains a file with extension `ext`.
pub(crate) fn has_extension(dir: &Path, ext: &str) -> bool {
    files_with_extension(dir, ext).next().is_some()
}

/// Files with extension `ext` in `dir`, then those in the folders in it.
fn files_one_down<'a>(dir: &Path, ext: &'a str) -> impl Iterator<Item = PathBuf> + use<'a> {
    let folders = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir());
    files_with_extension(dir, ext).chain(folders.flat_map(move |d| files_with_extension(&d, ext)))
}

/// Files directly inside `dir` with extension `ext`, in no particular order.
pub(crate) fn files_with_extension<'a>(
    dir: &Path,
    ext: &'a str,
) -> impl Iterator<Item = PathBuf> + use<'a> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(move |p| extension(p).as_deref() == Some(ext) && p.is_file())
}

/// The directory containing `path`, or `.` when it has none.
pub(crate) fn parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// The parent of a directory, keeping relative paths relative when possible.
pub(crate) fn parent_of_dir(dir: &Path) -> Option<PathBuf> {
    if dir.file_name().is_some() {
        return Some(parent_dir(dir));
    }
    // `.`, `..` and roots: go through the absolute path.
    let abs = std::path::absolute(dir).ok()?;
    abs.parent().map(Path::to_path_buf)
}

/// The first 4 KB of a file, which tell its format.
fn file_start(path: &Path) -> Option<String> {
    let mut start = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(4096)
        .read_to_end(&mut start)
        .ok()?;
    let start = String::from_utf8_lossy(&start);
    Some(start.trim_start_matches('\u{feff}').to_string())
}

/// The file of a format that keeps the whole dataset in one. Several are
/// usually exports of the same images, so one has to be chosen.
fn only_file(dir: &Path, files: Vec<PathBuf>, what: &str) -> Result<PathBuf> {
    match files.as_slice() {
        [file] => Ok(file.clone()),
        [] => Err(Error::Invalid(format!(
            "no {what} file found in `{}`",
            dir.display()
        ))),
        [first, ..] => Err(Error::Invalid(format!(
            "`{}` holds {} {what} files; give one of them, for example `{}`",
            dir.display(),
            files.len(),
            first.display()
        ))),
    }
}

/// The image directory of a dataset described by one file: the given one, or
/// else the one near the file where `hits` finds the most images.
fn find_image_dir(
    file: &Path,
    explicit: Option<&Path>,
    hits: impl Fn(&Path) -> usize,
) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir.to_path_buf());
    }
    let dir = parent_dir(file);
    // `data` is FiftyOne's.
    let mut dirs = vec![dir.join("images"), dir.clone(), dir.join("data")];
    if let Some(up) = parent_of_dir(&dir) {
        dirs.extend([up.join("images"), up]);
    }
    let mut best = None;
    for dir in dirs.into_iter().filter(|d| d.is_dir()) {
        let n = hits(&dir);
        if n > best.as_ref().map_or(0, |(most, _)| *most) {
            best = Some((n, dir));
        }
    }
    best.map(|(_, dir)| dir)
}

/// Gives the annotations of a format that names classes their ids, and drops
/// the ones whose class is not in the list. `names` holds the class of every
/// annotation of every item.
fn resolve_classes(ds: &mut Dataset, names: &[Vec<String>], ids: &BTreeMap<&str, i64>) {
    let format = ds.format;
    for (item, names) in ds.items.iter_mut().zip(names) {
        let annotations = std::mem::take(&mut item.annotations);
        for (mut ann, name) in annotations.into_iter().zip(names) {
            match ids.get(name.as_str()) {
                Some(&id) => {
                    ann.class_id = id;
                    item.annotations.push(ann);
                }
                None => {
                    let at = crate::lint::locate(format, item, &ann);
                    ds.issues.push(
                        Issue::new(
                            Rule::ClassOutOfRange,
                            format!("{}class `{name}` is not in the class list", at.prefix),
                        )
                        .at(at.file, at.line),
                    );
                }
            }
        }
    }
}

/// What a file holds that labelint does not check.
#[derive(Default)]
struct Unchecked {
    counts: BTreeMap<&'static str, usize>,
    labels: BTreeSet<String>,
}

impl Unchecked {
    /// Counts one; `what` is the plural of its kind.
    fn add(&mut self, what: &'static str, label: &str) {
        *self.counts.entry(what).or_default() += 1;
        if !label.is_empty() {
            self.labels.insert(label.to_string());
        }
    }

    fn issue(&self, file: &Path) -> Option<Issue> {
        if self.counts.is_empty() {
            return None;
        }
        let counts: Vec<String> = self
            .counts
            .iter()
            .map(|(what, n)| format!("{what} ({n})"))
            .collect();
        Some(
            Issue::new(
                Rule::NotChecked,
                format!("not checked: {}", counts.join(", ")),
            )
            .file(display_path(file)),
        )
    }
}

/// A box turned by `degrees` around `pivot`, clockwise on the screen: the
/// upright box around it, and its corners from the former top left one.
fn turned_box(b: &BBox, pivot: [f64; 2], degrees: f64) -> (BBox, Vec<f64>) {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let ring: Vec<f64> = [(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)]
        .iter()
        .flat_map(|(x, y)| {
            let (x, y) = (x - pivot[0], y - pivot[1]);
            [pivot[0] + x * cos - y * sin, pivot[1] + x * sin + y * cos]
        })
        .collect();
    (ring_bbox(&ring), ring)
}

/// An ellipse turned by `degrees` around its centre: the upright box around
/// it, and a polygon with 36 corners.
fn ellipse([cx, cy]: [f64; 2], [rx, ry]: [f64; 2], degrees: f64) -> (BBox, Vec<f64>) {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let ring = (0..36)
        .flat_map(|i| {
            let (s, c) = f64::from(i * 10).to_radians().sin_cos();
            let (x, y) = (rx * c, ry * s);
            [cx + x * cos - y * sin, cy + x * sin + y * cos]
        })
        .collect();
    let (w, h) = ((rx * cos).hypot(ry * sin), (rx * sin).hypot(ry * cos));
    (BBox::from_cxcywh(cx, cy, 2.0 * w, 2.0 * h), ring)
}

/// The box around the points of a ring (`x y x y ...`).
fn ring_bbox(ring: &[f64]) -> BBox {
    let mut b = BBox {
        x0: f64::INFINITY,
        y0: f64::INFINITY,
        x1: f64::NEG_INFINITY,
        y1: f64::NEG_INFINITY,
    };
    for p in ring.as_chunks::<2>().0 {
        b.x0 = b.x0.min(p[0]);
        b.y0 = b.y0.min(p[1]);
        b.x1 = b.x1.max(p[0]);
        b.y1 = b.y1.max(p[1]);
    }
    b
}

/// Whether a polygon's area is (almost) zero compared to its bounding box.
pub(crate) fn polygon_is_degenerate(polygons: &[Vec<f64>], bbox: BBox) -> bool {
    if polygons.is_empty() {
        return false;
    }
    let box_area = bbox.width() * bbox.height();
    let poly_area: f64 = polygons.iter().map(|r| crate::convert::ring_area(r)).sum();
    poly_area <= 0.0 || (box_area > 0.0 && poly_area < box_area * 1e-3)
}
