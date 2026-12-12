//! Loading datasets from disk.

mod coco;
mod folder;
mod voc;
mod yolo;

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::model::{Dataset, Format, display_path};

pub(crate) use yolo::box_out_of_range;
pub use yolo::{MAX_COORD, MIN_COORD, ParsedLine, img2label, parse_line as parse_yolo_line};

/// Options that tell the loaders where to look.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Force a format instead of detecting it.
    pub format: Option<Format>,
    /// Image directory for COCO files.
    pub images_dir: Option<PathBuf>,
    /// File with one class name per line.
    pub classes_file: Option<PathBuf>,
    /// Keep polygon and keypoint coordinates in [`Annotation::geometry`]
    /// (`convert` needs them; the checks do not).
    ///
    /// [`Annotation::geometry`]: crate::model::Annotation::geometry
    pub geometry: bool,
}

/// Loads the dataset at `path` (a directory, a YOLO `data.yaml` or a COCO `.json`).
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
    match format {
        Format::Yolo => yolo::load(path, opts),
        Format::Coco => coco::load(path, opts),
        Format::Voc => voc::load(path, opts),
        Format::ImageFolder => folder::load(path, opts),
    }
}

/// Guesses the format of the dataset at `path`.
pub fn detect_format(path: &Path) -> Result<Format> {
    if path.is_file() {
        return match extension(path).as_deref() {
            Some("yaml" | "yml") => Ok(Format::Yolo),
            Some("json") => Ok(Format::Coco),
            _ => Err(Error::Invalid(format!(
                "cannot tell the format of `{}`; pass a dataset directory, a data.yaml or a COCO .json",
                path.display()
            ))),
        };
    }
    if yolo::find_data_yaml(path).is_some() || path.join("labels").is_dir() {
        return Ok(Format::Yolo);
    }
    // Decide by content: on case-insensitive file systems `annotations` (COCO)
    // and `Annotations` (VOC) are the same directory.
    for name in ["annotations", "Annotations"] {
        let dir = path.join(name);
        if has_extension(&dir, "json") {
            return Ok(Format::Coco);
        }
        if has_extension(&dir, "xml") {
            return Ok(Format::Voc);
        }
    }
    if has_extension(path, "xml") {
        return Ok(Format::Voc);
    }
    if has_extension(path, "json") || coco::find_nested_json(path).is_some() {
        return Ok(Format::Coco);
    }
    // Before the loose YOLO signs below: a `classes.txt` next to the class
    // folders does not make them a YOLO dataset.
    if folder::looks_like(path) {
        return Ok(Format::ImageFolder);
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
    if has_extension(path, "txt") || images.is_dir() {
        return Ok(Format::Yolo);
    }
    Err(Error::Invalid(format!(
        "cannot detect the dataset format of `{}`; use --format yolo|coco|voc|imagefolder",
        path.display()
    )))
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

/// Files directly inside `dir` with extension `ext`, in no particular order.
pub(crate) fn files_with_extension<'a>(
    dir: &Path,
    ext: &'a str,
) -> impl Iterator<Item = PathBuf> + 'a {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(move |p| p.is_file() && extension(p).as_deref() == Some(ext))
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
