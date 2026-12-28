//! Classification datasets with the classes in a CSV file, the layout of many
//! Kaggle competitions: `train.csv` has a column of images and one of
//! classes, and the images are in `train/`.
//!
//! `train.csv`, `val.csv` and `test.csv` side by side are the splits of one
//! dataset, and so are the values of a `split` column.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::folder::SPLIT_NAMES;
use super::{LoadOptions, files_with_extension, parent_dir, read_class_names};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{Class, Dataset, Format, Item, display_path, is_image};
use crate::rules::{Issue, Rule};

// Column names in lower case without spaces, `_` and `-`, the best ones first.
/// Columns of images.
pub(super) const IMAGE_COLUMNS: [&str; 14] = [
    "image",
    "imagepath",
    "imagefile",
    "imagename",
    "imageid",
    "img",
    "filename",
    "filepath",
    "file",
    "path",
    "fname",
    "idcode",
    "imageindex",
    "id",
];
/// Columns with the one class of the image, taken whole.
pub(super) const CLASS_COLUMNS: [&str; 6] = [
    "label",
    "class",
    "category",
    "target",
    "classname",
    "labelname",
];
/// Columns with the classes of the image, separated by spaces.
const CLASSES_COLUMNS: [&str; 5] = ["labels", "classes", "categories", "targets", "tags"];
/// Columns of files that label objects, not images.
const OBJECT_COLUMNS: [&str; 7] = [
    "xmin",
    "x1",
    "bbox",
    "boundingbox",
    "encodedpixels",
    "rle",
    "segmentation",
];

/// How a CSV file stores the classes of each row.
#[derive(Debug, Clone, PartialEq)]
enum ClassColumns {
    Single(usize),
    Several(usize),
    OneHot(Vec<usize>),
}

/// Where a CSV file keeps what.
#[derive(Debug, Clone, PartialEq)]
struct Columns {
    image: usize,
    class: ClassColumns,
    split: Option<usize>,
}

/// The names of the columns in lower case, without spaces, `_` and `-`.
pub(super) fn header_names(headers: &csv::StringRecord) -> Vec<String> {
    headers
        .iter()
        .map(|h| {
            let plain = h.chars().filter(|c| !matches!(c, ' ' | '_' | '-'));
            plain.flat_map(char::to_lowercase).collect()
        })
        .collect()
}

/// The column with the first of the wanted names that there is.
pub(super) fn find_header(names: &[String], wanted: &[&str]) -> Option<usize> {
    wanted
        .iter()
        .find_map(|w| names.iter().position(|n| n == w))
}

impl Columns {
    fn image_and_split(
        headers: &csv::StringRecord,
    ) -> std::result::Result<(usize, Option<usize>), String> {
        let names = header_names(headers);
        if let Some(i) = find_header(&names, &OBJECT_COLUMNS) {
            return Err(format!(
                "has objects (column `{}`); labelint reads a CSV file with the class of each image, so convert this one to COCO, YOLO or Pascal VOC first",
                &headers[i]
            ));
        }
        let image = find_header(&names, &IMAGE_COLUMNS).ok_or(
            "has no column of images; name it `image`, `filename`, `file`, `path` or `id`",
        )?;
        let split = find_header(&names, &["split", "subset"]);
        Ok((image, split))
    }

    /// Finds the columns by their names. When only the image has a known
    /// name and there is one other column, that is the class (`id,breed`),
    /// unless `strict`.
    fn find(headers: &csv::StringRecord, strict: bool) -> std::result::Result<Columns, String> {
        let (image, split) = Self::image_and_split(headers)?;
        let names = header_names(headers);
        let other = (!strict && names.len() == 2).then(|| 1 - image);
        let class = find_header(&names, &CLASS_COLUMNS)
            .map(ClassColumns::Single)
            .or_else(|| find_header(&names, &CLASSES_COLUMNS).map(ClassColumns::Several))
            .or(other.map(ClassColumns::Single))
            .ok_or("has no column of classes; name it `label`, `class`, `category` or `target` (or `labels` for several, separated by spaces)")?;
        Ok(Columns {
            image,
            class,
            split,
        })
    }
}

/// Whether a cell says yes (`1`, `1.0`) or no (`0`, `0.0`).
fn binary_cell(cell: &str) -> Option<bool> {
    match cell.parse() {
        Ok(0.0) => Some(false),
        Ok(1.0) => Some(true),
        _ => None,
    }
}

/// The columns of a file with one for every class, `1` where it applies and
/// `0` elsewhere: Roboflow's `_classes.csv` and the ISIC challenges.
///
/// It takes two such columns: a single one is a yes/no question
/// (`id,has_cactus`), whose classes are `0` and `1`. Rows that cannot be read
/// are left to [`read_table`], which names their lines.
fn one_hot_columns(
    headers: &csv::StringRecord,
    reader: &mut csv::Reader<&[u8]>,
) -> Option<Columns> {
    let (image, split) = Columns::image_and_split(headers).ok()?;
    let class_cols: Vec<usize> = (0..headers.len())
        .filter(|&i| i != image && Some(i) != split)
        .collect();
    if class_cols.len() < 2 || class_cols.iter().any(|&i| headers[i].is_empty()) {
        return None;
    }
    let mut rows = 0;
    for record in reader.records().flatten() {
        rows += 1;
        for &i in &class_cols {
            binary_cell(&record[i])?;
        }
    }
    (rows > 0).then_some(Columns {
        image,
        class: ClassColumns::OneHot(class_cols),
        split,
    })
}

/// One line of a CSV file.
struct Row {
    line: usize,
    image: String,
    classes: Vec<String>,
    split: String,
}

/// A CSV file, read.
struct Table {
    path: PathBuf,
    rows: Vec<Row>,
    /// Class names from one-hot column headers, in column order.
    header_classes: Vec<String>,
}

/// The text of a CSV file, without a byte order mark.
pub(super) fn text_of(path: &Path) -> Result<String> {
    let bytes = fs::read(path).map_err(|e| Error::io(path, e))?;
    let text = String::from_utf8_lossy(&bytes);
    Ok(text.trim_start_matches('\u{feff}').to_string())
}

/// Reads the text with the separator that its first line has.
pub(super) fn reader(text: &str) -> csv::Reader<&[u8]> {
    // Excel writes `;` where the comma is the decimal mark.
    let head = text.lines().next().unwrap_or_default();
    let separator = b",;\t"
        .iter()
        .copied()
        .find(|b| head.as_bytes().contains(b))
        .unwrap_or(b',');
    csv::ReaderBuilder::new()
        .delimiter(separator)
        .trim(csv::Trim::All)
        .from_reader(text.as_bytes())
}

/// The columns of the text of a CSV file, by their names or by what is in them.
fn columns_of_text(text: &str, strict: bool) -> std::result::Result<Columns, String> {
    let mut reader = reader(text);
    let headers = reader.headers().map_err(|e| e.to_string())?.clone();
    Columns::find(&headers, strict).or_else(|why| one_hot_columns(&headers, &mut reader).ok_or(why))
}

/// The columns of a CSV file, when it is one with the class of each image.
fn columns_of(path: &Path, strict: bool) -> std::result::Result<Columns, String> {
    let text = text_of(path).map_err(|e| e.to_string())?;
    columns_of_text(&text, strict)
}

/// Whether a CSV file has a column of images and one of classes.
fn has_classes(path: &Path) -> bool {
    columns_of(path, true).is_ok()
}

/// Whether `dir` directly contains a CSV file with a column of images and one
/// of classes, or else has one in its split folders.
pub(crate) fn looks_like(dir: &Path) -> bool {
    files_with_extension(dir, "csv")
        .take(10)
        .any(|p| has_classes(&p))
        || split_folder_tables(dir, has_classes).map_or(true, |t| !t.is_empty())
}

/// The name of a file or folder as one of the splits, or an empty one.
pub(super) fn split_name(name: &str) -> &'static str {
    let known = SPLIT_NAMES.iter().find(|s| name.eq_ignore_ascii_case(s));
    known.copied().unwrap_or_default()
}

/// The split that the name of a file tells: `train`, `train_labels` or
/// `labels_train`, but not `train_test_split`.
pub(super) fn split_in_name(stem: &str) -> &'static str {
    let words = stem.split(['_', '-', '.', ' ']).map(split_name);
    let mut splits = words.filter(|s| !s.is_empty());
    match (splits.next(), splits.next()) {
        (Some(split), None) => split,
        _ => "",
    }
}

/// Split folders directly under `dir` (`train/`, `valid/`, ...), in the order
/// of `SPLIT_NAMES`.
fn split_folders(dir: &Path) -> Vec<(&'static str, PathBuf)> {
    let mut folders: Vec<(usize, &'static str, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy();
            let rank = SPLIT_NAMES
                .iter()
                .position(|s| name.eq_ignore_ascii_case(s))?;
            Some((rank, SPLIT_NAMES[rank], p))
        })
        .collect();
    folders.sort_by_key(|(rank, _, path)| (*rank, path.clone()));
    folders
        .into_iter()
        .map(|(_, split, path)| (split, path))
        .collect()
}

/// The CSV file that `is_table` takes in each split folder of `dir` (`train/`,
/// `valid/`, ...), in the order of the splits. Roboflow exports a
/// `_classes.csv` or an `_annotations.csv` in the folder of every split. A
/// folder with more than one such file is an error that names them, as in a
/// single folder.
pub(super) fn split_folder_tables(
    dir: &Path,
    is_table: impl Fn(&Path) -> bool,
) -> Result<Vec<PathBuf>> {
    let mut tables = Vec::new();
    for (_, folder) in split_folders(dir) {
        let mut files: Vec<PathBuf> = files_with_extension(&folder, "csv")
            .take(10)
            .filter(|f| is_table(f))
            .collect();
        files.sort();
        if !files.is_empty() {
            tables.push(super::only_file(&folder, files, "CSV")?);
        }
    }
    Ok(tables)
}

pub(super) fn stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default();
    stem.to_string_lossy().into_owned()
}

/// The files to read in a folder: those named like splits, or else the only
/// one with classes. `test.csv` often lists images without a class.
fn tables_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = files_with_extension(dir, "csv").collect();
    files.sort();
    let mut splits: Vec<PathBuf> = SPLIT_NAMES
        .iter()
        .flat_map(|s| files.iter().filter(|f| split_name(&stem(f)) == *s))
        .filter(|f| has_classes(f))
        .cloned()
        .collect();
    if splits.is_empty() {
        let train = files.iter().filter(|f| split_name(&stem(f)) == "train");
        splits.extend(train.cloned());
    }
    if !splits.is_empty() {
        return Ok(splits);
    }
    let labelled: Vec<PathBuf> = files.iter().filter(|f| has_classes(f)).cloned().collect();
    if labelled.is_empty() {
        // No file with classes here: one in each split folder, then.
        let in_splits = split_folder_tables(dir, has_classes)?;
        if !in_splits.is_empty() {
            return Ok(in_splits);
        }
    }
    let files = if labelled.is_empty() { files } else { labelled };
    super::only_file(dir, files, "CSV").map(|f| vec![f])
}

fn read_table(path: &Path, issues: &mut Vec<Issue>) -> Result<Table> {
    let text = text_of(path)?;
    let bad = |why: String| Error::Invalid(format!("`{}` {why}", path.display()));
    let columns = columns_of_text(&text, false).map_err(bad)?;
    let mut reader = reader(&text);
    let headers = reader
        .headers()
        .map_err(|e| bad(format!("is not a valid CSV file: {e}")))?
        .clone();
    let header_classes = match &columns.class {
        ClassColumns::OneHot(cols) => cols
            .iter()
            .map(|&i| headers[i].trim().to_string())
            .collect(),
        _ => Vec::new(),
    };
    let own_split = split_name(&stem(path));
    let mut rows = Vec::new();
    each_row(&text, path, issues, |line, record| {
        let cell = |i: usize| record.get(i).unwrap_or_default();
        let image = cell(columns.image).replace('\\', "/");
        if image.is_empty() {
            return Err(String::from("row names no image"));
        }
        let mut classes: Vec<String> = match &columns.class {
            ClassColumns::Single(col) => {
                let class = cell(*col);
                Some(class.to_string())
                    .filter(|c| !c.is_empty())
                    .into_iter()
                    .collect()
            }
            ClassColumns::Several(col) => {
                cell(*col).split_whitespace().map(str::to_string).collect()
            }
            ClassColumns::OneHot(cols) => cols
                .iter()
                .filter(|&&i| binary_cell(cell(i)) == Some(true))
                .map(|&i| headers[i].trim().to_string())
                .collect(),
        };
        let mut seen = HashSet::new();
        classes.retain(|c| seen.insert(c.clone()));
        rows.push(Row {
            line,
            image,
            classes,
            split: match columns.split.map(cell) {
                Some(split) if !split.is_empty() => split.to_string(),
                _ => own_split.to_string(),
            },
        });
        Ok(())
    });
    Ok(Table {
        path: path.to_path_buf(),
        rows,
        header_classes,
    })
}

/// Hands every row below the header to `read`, with its line. A row that
/// cannot be read, or that `read` refuses, is a `parse-error`.
pub(super) fn each_row(
    text: &str,
    path: &Path,
    issues: &mut Vec<Issue>,
    mut read: impl FnMut(usize, &csv::StringRecord) -> std::result::Result<(), String>,
) {
    let disp = display_path(path);
    // A record starts where the last one ended, before any blank lines.
    let line_of = |p: &csv::Position| {
        let rest = text.as_bytes().get(p.byte() as usize..).unwrap_or_default();
        let blank = rest.iter().take_while(|b| matches!(b, b'\r' | b'\n'));
        p.line() as usize + blank.filter(|b| **b == b'\n').count()
    };
    let mut reader = reader(text);
    let mut record = csv::StringRecord::new();
    loop {
        let (line, why) = match reader.read_record(&mut record) {
            Ok(false) => break,
            Ok(true) => {
                let line = record.position().map_or(0, line_of);
                match read(line, &record) {
                    Ok(()) => continue,
                    Err(why) => (Some(line), why),
                }
            }
            Err(e) => {
                let why = match e.kind() {
                    csv::ErrorKind::UnequalLengths {
                        expected_len, len, ..
                    } => {
                        format!("row has {len} cells, and the header {expected_len}")
                    }
                    _ => format!("row cannot be read: {e}"),
                };
                (e.position().map(line_of), why)
            }
        };
        issues.push(Issue::new(Rule::ParseError, why).at(&disp, line));
    }
}

/// The images below a folder, by the names that a row may give them.
pub(super) struct Images {
    pub(super) dir: PathBuf,
    files: Vec<PathBuf>,
    /// By path in the folder and by file name.
    names: HashMap<String, usize>,
    /// The same without the extension.
    stems: HashMap<String, usize>,
}

impl Images {
    fn new(dir: PathBuf) -> Self {
        let files: Vec<PathBuf> = walk_files(&dir)
            .into_iter()
            .filter(|f| is_image(f))
            .collect();
        let (mut names, mut stems) = (HashMap::new(), HashMap::new());
        // The path in the folder goes before a file of that name deeper down.
        for whole in [true, false] {
            for (i, file) in files.iter().enumerate() {
                let path = file.strip_prefix(&dir).unwrap_or(file);
                let path = if whole {
                    path
                } else {
                    Path::new(path.file_name().unwrap_or_default())
                };
                names.entry(display_path(path)).or_insert(i);
                let stem = display_path(&path.with_extension(""));
                stems.entry(stem).or_insert(i);
            }
        }
        Images {
            dir,
            files,
            names,
            stems,
        }
    }

    /// The image a row means: `0001.png`, `train/0001.png` or `0001`.
    fn find(&self, name: &str) -> Option<&Path> {
        let name = name.trim_start_matches("./");
        let last = name.rsplit('/').next().unwrap_or(name);
        // An id can hold a dot, so what looks like an extension may be none.
        let i = self
            .names
            .get(name)
            .or_else(|| self.stems.get(name))
            .or_else(|| self.names.get(last))
            .or_else(|| self.stems.get(last))?;
        Some(&self.files[*i])
    }

    /// Where the image a row means is or should be, and whether it is there.
    /// `base` is the folder of the CSV file.
    pub(super) fn locate(&self, base: &Path, name: &str) -> (PathBuf, bool) {
        if let Some(path) = self.find(name) {
            return (path.to_path_buf(), true);
        }
        // Outside the folder, or in other letter case where that works.
        let dirs = [self.dir.as_path(), base];
        let found = dirs.iter().map(|d| d.join(name)).find(|p| p.is_file());
        let exists = found.is_some();
        (found.unwrap_or_else(|| self.dir.join(name)), exists)
    }
}

/// Reports the images that do not exist, each on its line, or once when there
/// is not a single one: then the folder is wrong and not every row.
pub(super) fn report_missing(
    ds: &mut Dataset,
    file: &Path,
    missing: Vec<Issue>,
    images: usize,
    example: &str,
) {
    if missing.is_empty() || missing.len() < images {
        ds.issues.extend(missing);
        return;
    }
    let message = format!(
        "none of the {images} images can be found, for example `{example}`; pass their folder with --images"
    );
    ds.issues
        .push(Issue::new(Rule::ImagesNotFound, message).file(display_path(file)));
}

/// The images that a CSV file names some of: those of the given folder, or else
/// of the first folder of the usual layouts with one of them: named like the
/// file or its split, or `images`, or the one of the file itself.
pub(super) fn find_images(csv: &Path, some: &[&str], opts: &LoadOptions) -> Images {
    if let Some(dir) = &opts.images_dir {
        return Images::new(dir.clone());
    }
    let base = parent_dir(csv);
    let stem = stem(csv);
    let mut dirs = Vec::new();
    for name in [stem.as_str(), split_in_name(&stem)] {
        if !name.is_empty() {
            dirs.push(base.join(name));
            dirs.push(base.join(format!("{name}_images")));
            dirs.push(base.join("images").join(name));
        }
    }
    dirs.extend([base.join("images"), base.clone()]);
    let mut dirs = dirs.into_iter().filter(|d| d.is_dir()).map(Images::new);
    dirs.find(|images| some.iter().any(|name| images.find(name).is_some()))
        .unwrap_or_else(|| Images {
            dir: base.join(&stem),
            files: Vec::new(),
            names: HashMap::new(),
            stems: HashMap::new(),
        })
}

/// The images that the other CSV files next to `tables` (or in `extra_dirs`)
/// name, such as those of `test.csv`, which has no classes.
fn named_elsewhere(tables: &[Table], extra_dirs: &[PathBuf]) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut dirs: BTreeSet<PathBuf> = tables.iter().map(|t| parent_dir(&t.path)).collect();
    dirs.extend(extra_dirs.iter().cloned());
    for file in dirs.iter().flat_map(|d| files_with_extension(d, "csv")) {
        if tables.iter().any(|t| t.path == file) {
            continue;
        }
        let Ok(text) = text_of(&file) else {
            continue;
        };
        let mut reader = reader(&text);
        let column = reader.headers().ok().and_then(|headers| {
            // Only the column of images is needed.
            let mut names = headers.clone();
            names.push_field("label");
            Columns::find(&names, true).ok().map(|c| c.image)
        });
        let Some(column) = column else {
            continue;
        };
        for record in reader.records().flatten() {
            let name = record.get(column).unwrap_or_default().replace('\\', "/");
            let last = name.rsplit('/').next().unwrap_or_default();
            out.insert(last.to_string());
        }
    }
    out
}

/// The names of classes in the order of their ids: sorted, as numbers when all
/// are.
pub(super) fn sorted_names<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    let names: BTreeSet<&str> = names.collect();
    let mut names: Vec<&str> = names.into_iter().collect();
    if names.iter().all(|n| n.parse::<i64>().is_ok()) {
        names.sort_by_key(|n| n.parse::<i64>().unwrap_or_default());
    }
    names.into_iter().map(str::to_string).collect()
}

/// The classes in the order of their ids: those with a column of their own in
/// the order of the columns, then the others, sorted.
fn table_classes(tables: &[Table]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let columns = tables.iter().flat_map(|t| t.header_classes.iter().cloned());
    let rows = tables.iter().flat_map(|t| &t.rows);
    let used = rows.flat_map(|r| r.classes.iter().map(String::as_str));
    for name in columns.chain(sorted_names(used)) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let files = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        tables_in(path)?
    };
    // Files in split folders (`train/_classes.csv`) belong to the folder that
    // holds the splits, and a row without a split gets the name of its folder.
    let in_splits = path.is_dir() && files.iter().any(|f| parent_dir(f) != path);
    let root = if in_splits {
        path.to_path_buf()
    } else {
        parent_dir(&files[0])
    };
    let mut ds = Dataset::new(Format::Csv, root.clone());
    let mut tables = Vec::new();
    for file in &files {
        let mut table = read_table(file, &mut ds.issues)?;
        if in_splits {
            let folder = parent_dir(file);
            let name = folder.file_name().unwrap_or_default().to_string_lossy();
            let split = split_name(&name);
            for row in table.rows.iter_mut().filter(|r| r.split.is_empty()) {
                row.split = split.to_string();
            }
        }
        tables.push(table);
    }

    let names = match &opts.classes_file {
        Some(file) => read_class_names(file)?,
        None => table_classes(&tables),
    };
    let ids: HashMap<&str, i64> = names.iter().map(String::as_str).zip(0..).collect();

    // Tables can share a folder of images.
    let mut folders: Vec<Images> = Vec::new();
    let mut listed: HashSet<PathBuf> = HashSet::new();
    for table in &tables {
        let rows = table.rows.iter().take(50);
        let some: Vec<&str> = rows.map(|r| r.image.as_str()).collect();
        let images = find_images(&table.path, &some, opts);
        add_rows(&mut ds, table, &images, &ids, &mut listed);
        if !folders.iter().any(|f| f.dir == images.dir) {
            folders.push(images);
        }
    }
    add_unlisted(&mut ds, &tables, &folders, &listed);
    if in_splits {
        add_unlabelled_splits(&mut ds, &tables, &listed);
    }

    ds.classes = names
        .iter()
        .zip(0..)
        .map(|(name, id)| Class {
            id,
            name: name.clone(),
        })
        .collect();
    ds.classes_known = true;
    Ok(ds)
}

/// Adds the images of a table, and reports what is wrong with its rows.
fn add_rows(
    ds: &mut Dataset,
    table: &Table,
    images: &Images,
    ids: &HashMap<&str, i64>,
    listed: &mut HashSet<PathBuf>,
) {
    let disp = display_path(&table.path);
    let base = parent_dir(&table.path);
    let first_item = ds.items.len();
    let mut missing = Vec::new();
    let mut seen: HashMap<(&str, PathBuf), &Row> = HashMap::new();
    for row in &table.rows {
        let (path, exists) = images.locate(&base, &row.image);
        let at = |rule: Rule, message: String| Issue::new(rule, message).at(&disp, Some(row.line));

        if let Some(first) = seen.get(&(row.split.as_str(), path.clone())) {
            let list = |r: &Row| match r.classes.as_slice() {
                [] => String::from("without a class"),
                all => format!("as `{}`", all.join("`, `")),
            };
            ds.issues.push(if first.classes == row.classes {
                at(
                    Rule::DuplicateImage,
                    format!(
                        "image `{}` is listed again, after line {}",
                        row.image, first.line
                    ),
                )
            } else {
                at(
                    Rule::ConflictingLabels,
                    format!(
                        "image `{}` is listed {} here and {} on line {}",
                        row.image,
                        list(row),
                        list(first),
                        first.line
                    ),
                )
            });
            continue;
        }
        seen.insert((row.split.as_str(), path.clone()), row);

        let item = ds.items.len();
        if exists {
            listed.insert(path.clone());
        } else {
            let message = format!("image `{}` does not exist", display_path(&path));
            missing.push(at(Rule::MissingImage, message).on(item));
        }
        if row.classes.is_empty() {
            let message = format!("image `{}` has no class", row.image);
            ds.issues.push(at(Rule::MissingLabel, message).on(item));
        }
        let mut labels = Vec::new();
        for class in &row.classes {
            match ids.get(class.as_str()) {
                Some(id) => labels.push(*id),
                None => {
                    let message = format!("class `{class}` is not in the class list");
                    ds.issues.push(at(Rule::ClassOutOfRange, message).on(item));
                }
            }
        }
        let rel = path.strip_prefix(&images.dir).map(display_path);
        ds.items.push(Item {
            split: row.split.clone(),
            rel_name: rel.unwrap_or_else(|_| row.image.clone()),
            image_path: path,
            image_exists: exists,
            // Reported here, with the line.
            image_unresolved: !exists,
            label_path: Some(table.path.clone()),
            labels,
            ..Item::default()
        });
    }
    if let Some(row) = table.rows.first() {
        let images = ds.items.len() - first_item;
        report_missing(ds, &table.path, missing, images, &row.image);
    }
}

/// Adds the images that no row names. Only folders with an image of the
/// dataset count, since others can hold anything, and not the images that
/// another CSV file names, such as those of the test set.
fn add_unlisted(ds: &mut Dataset, tables: &[Table], folders: &[Images], listed: &HashSet<PathBuf>) {
    let used: HashSet<&Path> = listed.iter().filter_map(|p| p.parent()).collect();
    let free: Vec<(&Images, &PathBuf)> = folders
        .iter()
        .flat_map(|images| images.files.iter().map(move |f| (images, f)))
        .filter(|(_, f)| !listed.contains(*f) && f.parent().is_some_and(|d| used.contains(d)))
        .collect();
    if free.is_empty() {
        return;
    }
    let elsewhere = named_elsewhere(tables, &[]);
    // The split of the images around it.
    let mut splits: HashMap<PathBuf, String> = HashMap::new();
    for item in ds.items.iter().filter(|i| i.image_exists) {
        let folder = splits.entry(parent_dir(&item.image_path));
        folder.or_insert_with(|| item.split.clone());
    }
    let mut added = HashSet::new();
    for (images, file) in free {
        let name = display_path(Path::new(file.file_name().unwrap_or_default()));
        let known = elsewhere.contains(&name) || elsewhere.contains(&stem(file));
        if known || !added.insert(file) {
            continue;
        }
        ds.items.push(Item {
            split: splits.get(&parent_dir(file)).cloned().unwrap_or_default(),
            rel_name: display_path(file.strip_prefix(&images.dir).unwrap_or(file)),
            image_path: file.clone(),
            image_exists: true,
            label_path: Some(tables[0].path.clone()),
            label_missing: true,
            ..Item::default()
        });
    }
}

/// When a dataset has a CSV file with classes in at least one split folder,
/// images in other split folders without one (except `test`, which is often
/// unlabelled) are added as `missing-label` unless another CSV file names them.
fn add_unlabelled_splits(ds: &mut Dataset, tables: &[Table], listed: &HashSet<PathBuf>) {
    let covered: HashSet<PathBuf> = tables.iter().map(|t| parent_dir(&t.path)).collect();
    let folders: Vec<(&'static str, PathBuf)> = split_folders(&ds.root)
        .into_iter()
        .filter(|(split, folder)| *split != "test" && !covered.contains(folder))
        .collect();
    if folders.is_empty() {
        return;
    }
    let mut extra_dirs: Vec<PathBuf> = folders.iter().map(|(_, f)| f.clone()).collect();
    extra_dirs.push(ds.root.clone());
    let elsewhere = named_elsewhere(tables, &extra_dirs);
    for (split, folder) in folders {
        let images = Images::new(folder);
        for file in &images.files {
            if listed.contains(file) {
                continue;
            }
            let name = display_path(Path::new(file.file_name().unwrap_or_default()));
            if elsewhere.contains(&name) || elsewhere.contains(&stem(file)) {
                continue;
            }
            ds.items.push(Item {
                split: split.to_string(),
                rel_name: display_path(file.strip_prefix(&images.dir).unwrap_or(file)),
                image_path: file.clone(),
                image_exists: true,
                label_missing: true,
                ..Item::default()
            });
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(crate) struct TempDir(pub(crate) PathBuf);

    impl TempDir {
        /// A folder with these files; pictures get the text `img`.
        pub(crate) fn new(name: &str, files: &[(&str, &str)]) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("labelint_csv_{name}_{}_{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            for (file, text) in files {
                let file = path.join(file);
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                let text = if text.is_empty() { "img" } else { text };
                fs::write(file, text).unwrap();
            }
            TempDir(path)
        }

        fn load(&self, file: &str, opts: LoadOptions) -> Dataset {
            load(&self.0.join(file), &opts).unwrap()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn issues(ds: &Dataset) -> Vec<(Rule, Option<usize>, &str)> {
        let all = ds.issues.iter();
        all.map(|i| (i.rule, i.line, i.message.as_str())).collect()
    }

    pub(crate) fn classes(ds: &Dataset) -> Vec<&str> {
        ds.classes.iter().map(|c| c.name.as_str()).collect()
    }

    fn header(names: &[&str], strict: bool) -> std::result::Result<Columns, String> {
        Columns::find(&csv::StringRecord::from(names.to_vec()), strict)
    }

    #[test]
    fn finds_the_columns() {
        let at = |image, class, several, split| {
            Ok(Columns {
                image,
                class: if several {
                    ClassColumns::Several(class)
                } else {
                    ClassColumns::Single(class)
                },
                split,
            })
        };
        assert_eq!(header(&["image", "label"], true), at(0, 1, false, None));
        let three = ["Class Name", "split", "File_Name"];
        assert_eq!(header(&three, true), at(2, 0, false, Some(1)));
        assert_eq!(header(&["image", "labels"], true), at(0, 1, true, None));
        // `Id` is the class here, and `image` the better name for the image.
        assert_eq!(header(&["Image", "Id"], false), at(0, 1, false, None));
        assert_eq!(header(&["id", "breed"], false), at(0, 1, false, None));
        assert!(header(&["id", "breed"], true).is_err());
        assert!(header(&["id", "age", "breed"], false).is_err());
        assert!(header(&["age", "label"], false).is_err());
        let boxes = ["filename", "width", "height", "class", "xmin", "ymin"];
        let why = header(&boxes, false).unwrap_err();
        assert!(why.contains("has objects (column `xmin`)"), "{why}");
    }

    #[test]
    fn reports_rows_on_their_lines() {
        // Blank lines and a cell with a line break come before some rows.
        let csv = "image,label\n1.png,golden retriever\n\n\n\"9\n9.png\",cat\nzz.png,cat\n2.png,\n1.png,cat\n2.png,\n3.png,cat,dog\n";
        let dir = TempDir::new(
            "lines",
            &[
                ("train.csv", csv),
                ("train/1.png", ""),
                ("train/2.png", ""),
                ("train/3.png", ""),
            ],
        );
        let ds = dir.load("train.csv", LoadOptions::default());
        assert_eq!(classes(&ds), ["cat", "golden retriever"]);
        let mut found = issues(&ds);
        found.sort_by_key(|i| i.1);
        let short: Vec<(Rule, Option<usize>)> = found.iter().map(|i| (i.0, i.1)).collect();
        assert_eq!(
            short,
            [
                (Rule::MissingImage, Some(5)),
                (Rule::MissingImage, Some(7)),
                (Rule::MissingLabel, Some(8)),
                (Rule::ConflictingLabels, Some(9)),
                (Rule::DuplicateImage, Some(10)),
                (Rule::ParseError, Some(11)),
            ]
        );
        assert_eq!(
            found[3].2,
            "image `1.png` is listed as `cat` here and as `golden retriever` on line 2"
        );
        assert_eq!(found[5].2, "row has 3 cells, and the header 2");
        // One item for each image, and `3.png`, which no good row names.
        let names: Vec<(&str, bool)> = ds
            .items
            .iter()
            .map(|i| (i.rel_name.as_str(), i.label_missing))
            .collect();
        assert_eq!(
            names,
            [
                ("1.png", false),
                ("9\n9.png", false),
                ("zz.png", false),
                ("2.png", false),
                ("3.png", true)
            ]
        );
    }

    #[test]
    fn a_plural_column_holds_several_classes() {
        let dir = TempDir::new(
            "several",
            &[
                ("train.csv", "image;labels\n1;scab rust scab\n2;healthy\n"),
                ("train_images/1.jpg", ""),
                ("train_images/2.jpg", ""),
            ],
        );
        let ds = dir.load("train.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        assert_eq!(classes(&ds), ["healthy", "rust", "scab"]);
        assert_eq!(ds.items[0].labels, [2, 1]);
        assert_eq!(ds.items[1].labels, [0]);
        assert_eq!(ds.items[0].split, "train");
    }

    #[test]
    fn numbers_are_sorted_as_numbers_and_ids_may_hold_dots() {
        let dir = TempDir::new(
            "ids",
            &[
                (
                    "data.csv",
                    "id_code,diagnosis\nimg.v1,10\nimg.v2,2\nsub/c.png,0\n",
                ),
                ("images/img.v1.png", ""),
                ("images/img.v2.png", ""),
                ("images/sub/c.png", ""),
            ],
        );
        let ds = dir.load("data.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        assert_eq!(classes(&ds), ["0", "2", "10"]);
        assert!(ds.items.iter().all(|i| i.image_exists && !i.label_missing));
        assert_eq!(ds.items.len(), 3);
    }

    #[test]
    fn a_class_that_is_not_in_the_list_is_reported() {
        let dir = TempDir::new(
            "unknown",
            &[
                ("labels.csv", "image,label\n1.png,cat\n2.png,dgo\n"),
                ("photos/1.png", ""),
                ("photos/2.png", ""),
                ("names.txt", "cat\ndog\n"),
            ],
        );
        let ds = dir.load(
            "labels.csv",
            LoadOptions {
                images_dir: Some(dir.0.join("photos")),
                classes_file: Some(dir.0.join("names.txt")),
                ..LoadOptions::default()
            },
        );
        assert_eq!(classes(&ds), ["cat", "dog"]);
        assert_eq!(
            issues(&ds),
            [(
                Rule::ClassOutOfRange,
                Some(3),
                "class `dgo` is not in the class list"
            )]
        );
        // Any folder next to the CSV file is searched when none has its name.
        let ds = dir.load("labels.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
    }

    #[test]
    fn a_wrong_image_folder_is_one_problem() {
        let csv = "image,label\n1.png,cat\n2.png,dog\n";
        let dir = TempDir::new("nowhere", &[("train.csv", csv)]);
        let ds = dir.load("train.csv", LoadOptions::default());
        assert_eq!(issues(&ds).len(), 1);
        assert_eq!(ds.issues[0].rule, Rule::ImagesNotFound);
        assert_eq!(ds.items.len(), 2);
    }

    #[test]
    fn files_named_like_splits_are_one_dataset() {
        // A Kaggle folder: the test set has no classes, and its images share
        // a folder with the others.
        let dir = TempDir::new(
            "splits",
            &[
                ("train.csv", "image,label\na.png,cat\nb.png,dog\n"),
                ("valid.csv", "image,label\nc.png,cat\na.png,cat\n"),
                ("test.csv", "image\nt.png\n"),
                ("sample_submission.csv", "image,label\nt.png,cat\n"),
                ("images/a.png", ""),
                ("images/b.png", ""),
                ("images/c.png", ""),
                ("images/t.png", ""),
                ("images/forgotten.png", ""),
                ("other/x.png", ""),
            ],
        );
        let format = crate::io::detect_format(&dir.0).unwrap();
        assert_eq!(format, Format::Csv);
        let ds = dir.load("", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        let items: Vec<(&str, &str, bool)> = ds
            .items
            .iter()
            .map(|i| (i.split.as_str(), i.rel_name.as_str(), i.label_missing))
            .collect();
        assert_eq!(
            items,
            [
                ("train", "a.png", false),
                ("train", "b.png", false),
                ("valid", "c.png", false),
                ("valid", "a.png", false),
                ("train", "forgotten.png", true),
            ]
        );
    }

    #[test]
    fn a_split_column_gives_the_splits() {
        let dir = TempDir::new(
            "column",
            &[
                (
                    "all.csv",
                    "file,class,split\nx/a.png,cat,train\nx/b.png,dog,val\n",
                ),
                ("x/a.png", ""),
                ("x/b.png", ""),
            ],
        );
        let ds = dir.load("all.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        let splits: Vec<&str> = ds.items.iter().map(|i| i.split.as_str()).collect();
        assert_eq!(splits, ["train", "val"]);
    }

    #[test]
    fn a_single_column_of_0_and_1_has_two_classes() {
        let dir = TempDir::new(
            "yes-no",
            &[
                ("train.csv", "id,has_cactus\n0001.jpg,1\n0002.jpg,0\n"),
                ("train/0001.jpg", ""),
                ("train/0002.jpg", ""),
            ],
        );
        let ds = dir.load("train.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        assert_eq!(classes(&ds), ["0", "1"]);
        assert_eq!(ds.items[0].labels, [1]);
        assert_eq!(ds.items[1].labels, [0]);
    }

    #[test]
    fn a_short_row_does_not_hide_the_one_hot_columns() {
        let dir = TempDir::new(
            "onehot-short",
            &[
                (
                    "_classes.csv",
                    "filename,cat,dog\n0001.jpg,1,0\n0002.jpg,0\n0003.jpg,0,1\n",
                ),
                ("0001.jpg", ""),
                ("0003.jpg", ""),
            ],
        );
        assert_eq!(crate::io::detect_format(&dir.0).unwrap(), Format::Csv);
        let ds = dir.load("_classes.csv", LoadOptions::default());
        assert_eq!(classes(&ds), ["cat", "dog"]);
        assert_eq!(ds.items.len(), 2);
        assert_eq!(
            issues(&ds),
            [(
                Rule::ParseError,
                Some(3),
                "row has 2 cells, and the header 3"
            )]
        );
    }

    #[test]
    fn one_hot_columns_with_several_classes_keep_header_order() {
        let dir = TempDir::new(
            "onehot-many",
            &[
                (
                    "_classes.csv",
                    "filename, dog, cat, fox\n0001.jpg, 0, 1, 0\n0002.jpg, 1, 0, 1\n0003.jpg, 0, 0, 0\n",
                ),
                ("0001.jpg", ""),
                ("0002.jpg", ""),
                ("0003.jpg", ""),
            ],
        );
        let ds = dir.load("_classes.csv", LoadOptions::default());
        assert_eq!(classes(&ds), ["dog", "cat", "fox"]);
        assert_eq!(ds.items[0].labels, [1]);
        assert_eq!(ds.items[1].labels, [0, 2]);
        assert!(ds.items[2].labels.is_empty());
        assert_eq!(
            issues(&ds),
            [(Rule::MissingLabel, Some(4), "image `0003.jpg` has no class")]
        );
    }

    #[test]
    fn one_hot_columns_accept_float_zero_and_one() {
        let dir = TempDir::new(
            "onehot-float",
            &[
                (
                    "labels.csv",
                    "image,MEL,NV,BCC\nISIC_001.jpg,1.0,0.0,0.0\nISIC_002.jpg,0.0,1.0,1.0\n",
                ),
                ("ISIC_001.jpg", ""),
                ("ISIC_002.jpg", ""),
            ],
        );
        let ds = dir.load("labels.csv", LoadOptions::default());
        assert_eq!(issues(&ds), []);
        assert_eq!(classes(&ds), ["MEL", "NV", "BCC"]);
        assert_eq!(ds.items[0].labels, [0]);
        assert_eq!(ds.items[1].labels, [1, 2]);
    }

    #[test]
    fn one_hot_columns_refuse_other_numbers() {
        let dir = TempDir::new(
            "onehot-bad",
            &[
                (
                    "_classes.csv",
                    "filename, cat, dog\n0001.jpg, 0, 2\n0002.jpg, 1, 0\n",
                ),
                ("0001.jpg", ""),
                ("0002.jpg", ""),
            ],
        );
        assert!(load(&dir.0.join("_classes.csv"), &LoadOptions::default()).is_err());
    }
}
