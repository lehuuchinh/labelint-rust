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
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Item, Shape, Space, display_path, is_image,
};
use crate::rules::{Issue, Rule};

// Column names in lower case without spaces, `_` and `-`, the best ones first.
/// Columns of images.
const IMAGE_COLUMNS: [&str; 14] = [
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
const CLASS_COLUMNS: [&str; 6] = [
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

impl Columns {
    fn normalized_headers(headers: &csv::StringRecord) -> Vec<String> {
        headers
            .iter()
            .map(|h| {
                let plain = h.chars().filter(|c| !matches!(c, ' ' | '_' | '-'));
                plain.flat_map(char::to_lowercase).collect()
            })
            .collect()
    }

    fn find_header(names: &[String], wanted: &[&str]) -> Option<usize> {
        wanted
            .iter()
            .find_map(|w| names.iter().position(|n| n == w))
    }

    fn image_and_split(
        headers: &csv::StringRecord,
    ) -> std::result::Result<(usize, Option<usize>), String> {
        let names = Self::normalized_headers(headers);
        if let Some(i) = Self::find_header(&names, &OBJECT_COLUMNS) {
            return Err(format!(
                "has objects (column `{}`); labelint reads a CSV file with the class of each image, so convert this one to COCO, YOLO or Pascal VOC first",
                &headers[i]
            ));
        }
        let image = Self::find_header(&names, &IMAGE_COLUMNS).ok_or(
            "has no column of images; name it `image`, `filename`, `file`, `path` or `id`",
        )?;
        let split = Self::find_header(&names, &["split", "subset"]);
        Ok((image, split))
    }

    /// Finds the columns by their names. When only the image has a known
    /// name and there is one other column, that is the class (`id,breed`),
    /// unless `strict`.
    fn find(headers: &csv::StringRecord, strict: bool) -> std::result::Result<Columns, String> {
        let (image, split) = Self::image_and_split(headers)?;
        let names = Self::normalized_headers(headers);
        let other = (!strict && names.len() == 2).then(|| 1 - image);
        let class = Self::find_header(&names, &CLASS_COLUMNS)
            .map(ClassColumns::Single)
            .or_else(|| Self::find_header(&names, &CLASSES_COLUMNS).map(ClassColumns::Several))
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
fn text_of(path: &Path) -> Result<String> {
    let bytes = fs::read(path).map_err(|e| Error::io(path, e))?;
    let text = String::from_utf8_lossy(&bytes);
    Ok(text.trim_start_matches('\u{feff}').to_string())
}

/// Reads the text with the separator that its first line has.
fn reader(text: &str) -> csv::Reader<&[u8]> {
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

/// Whether `dir` directly contains a CSV file with a column of images and one
/// of classes, or else has one in its split folders.
pub(crate) fn looks_like(dir: &Path) -> bool {
    files_with_extension(dir, "csv")
        .take(10)
        .any(|p| columns_of(&p, true).is_ok())
        || split_folder_tables(dir).map_or(true, |t| !t.is_empty())
}

/// The name of a file or folder as one of the splits, or an empty one.
fn split_name(name: &str) -> &'static str {
    let known = SPLIT_NAMES.iter().find(|s| name.eq_ignore_ascii_case(s));
    known.copied().unwrap_or_default()
}

/// The CSV file with classes in each split folder of `dir` (`train/`,
/// `valid/`, ...), in the order of the splits. Roboflow exports a
/// `_classes.csv` in the folder of every split. A folder with more than one
/// such file is an error that names them, as in a single folder.
fn split_folder_tables(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut folders: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().into_owned();
            let rank = SPLIT_NAMES
                .iter()
                .position(|s| name.eq_ignore_ascii_case(s))?;
            Some((rank, p))
        })
        .collect();
    folders.sort();
    let mut tables = Vec::new();
    for (_, folder) in folders {
        let mut files: Vec<PathBuf> = files_with_extension(&folder, "csv")
            .take(10)
            .filter(|f| columns_of(f, true).is_ok())
            .collect();
        files.sort();
        if !files.is_empty() {
            tables.push(super::only_file(&folder, files, "CSV")?);
        }
    }
    Ok(tables)
}

fn stem(path: &Path) -> String {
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
        .filter(|f| columns_of(f, true).is_ok())
        .cloned()
        .collect();
    if splits.is_empty() {
        let train = files.iter().filter(|f| split_name(&stem(f)) == "train");
        splits.extend(train.cloned());
    }
    if !splits.is_empty() {
        return Ok(splits);
    }
    let labelled: Vec<PathBuf> = files
        .iter()
        .filter(|f| columns_of(f, true).is_ok())
        .cloned()
        .collect();
    if labelled.is_empty() {
        // No file with classes here: one in each split folder, then.
        let in_splits = split_folder_tables(dir)?;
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
    let disp = display_path(path);

    // A record starts where the last one ended, before any blank lines.
    let line_of = |p: &csv::Position| {
        let rest = text.as_bytes().get(p.byte() as usize..).unwrap_or_default();
        let blank = rest.iter().take_while(|b| matches!(b, b'\r' | b'\n'));
        p.line() as usize + blank.filter(|b| **b == b'\n').count()
    };
    let mut rows = Vec::new();
    let mut record = csv::StringRecord::new();
    loop {
        match reader.read_record(&mut record) {
            Ok(false) => break,
            Ok(true) => {}
            Err(e) => {
                let line = e.position().map(line_of);
                let why = match e.kind() {
                    csv::ErrorKind::UnequalLengths {
                        expected_len, len, ..
                    } => {
                        format!("row has {len} cells, and the header {expected_len}")
                    }
                    _ => format!("row cannot be read: {e}"),
                };
                issues.push(Issue::new(Rule::ParseError, why).at(&disp, line));
                continue;
            }
        }
        let line = record.position().map_or(0, line_of);
        let cell = |i: usize| record.get(i).unwrap_or_default();
        let image = cell(columns.image).replace('\\', "/");
        if image.is_empty() {
            issues.push(Issue::new(Rule::ParseError, "row names no image").at(&disp, Some(line)));
            continue;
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
    }
    Ok(Table {
        path: path.to_path_buf(),
        rows,
        header_classes,
    })
}

/// The images below a folder, by the names that a row may give them.
struct Images {
    dir: PathBuf,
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
}

/// The folder of a table's images: the given one, or else the first folder of
/// the usual layouts with one of its images: named like the CSV file, or
/// `images`, or the one of the CSV file itself.
fn find_images(table: &Table, opts: &LoadOptions) -> Images {
    find_images_in(
        &table.path,
        table.rows.iter().map(|r| r.image.as_str()),
        opts,
    )
}

fn find_images_in<'a>(
    csv_path: &Path,
    mut names: impl Iterator<Item = &'a str>,
    opts: &LoadOptions,
) -> Images {
    if let Some(dir) = &opts.images_dir {
        return Images::new(dir.clone());
    }
    let base = parent_dir(csv_path);
    let stem = stem(csv_path);
    let dirs = [
        base.join(&stem),
        base.join(format!("{stem}_images")),
        base.join("images").join(&stem),
        base.join("images"),
        base.clone(),
    ];
    let sample: Vec<&str> = (&mut names).take(50).collect();
    let mut dirs = dirs.into_iter().filter(|d| d.is_dir()).map(Images::new);
    dirs.find(|images| sample.iter().any(|name| images.find(name).is_some()))
        .unwrap_or_else(|| Images {
            dir: base.join(&stem),
            files: Vec::new(),
            names: HashMap::new(),
            stems: HashMap::new(),
        })
}

/// The images that the other CSV files next to `tables` name, such as those
/// of `test.csv`, which has no classes.
fn named_elsewhere(tables: &[Table]) -> HashSet<String> {
    let mut out = HashSet::new();
    let dirs: BTreeSet<PathBuf> = tables.iter().map(|t| parent_dir(&t.path)).collect();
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

/// The classes in the order of their ids: sorted, as numbers when all are.
fn sorted_classes(tables: &[Table]) -> Vec<String> {
    let rows = tables.iter().flat_map(|t| &t.rows);
    let names: BTreeSet<&str> = rows
        .flat_map(|r| r.classes.iter().map(String::as_str))
        .collect();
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
    for name in columns.chain(sorted_classes(tables)) {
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
    let mut ds = Dataset::new(Format::Csv, root);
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
        let images = find_images(table, opts);
        add_rows(&mut ds, table, &images, &ids, &mut listed);
        if !folders.iter().any(|f| f.dir == images.dir) {
            folders.push(images);
        }
    }
    add_unlisted(&mut ds, &tables, &folders, &listed);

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
    // Without a single image, the folder is wrong and not every row.
    let mut found_any = false;
    let first_item = ds.items.len();
    let mut missing = Vec::new();
    let mut seen: HashMap<(&str, PathBuf), &Row> = HashMap::new();
    for row in &table.rows {
        let found = images.find(&row.image).map(Path::to_path_buf).or_else(|| {
            // Outside the folder, or in other letter case where that works.
            let dirs = [&images.dir, &base];
            dirs.iter()
                .map(|d| d.join(&row.image))
                .find(|p| p.is_file())
        });
        let exists = found.is_some();
        let path = found.unwrap_or_else(|| images.dir.join(&row.image));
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
            found_any = true;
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
    if found_any || missing.is_empty() {
        ds.issues.extend(missing);
    } else {
        ds.issues.push(
            Issue::new(
                Rule::ImagesNotFound,
                format!(
                    "none of the {} images can be found, for example `{}`; pass their folder with --images",
                    ds.items.len() - first_item,
                    table.rows[0].image
                ),
            )
            .file(disp),
        );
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
    let elsewhere = named_elsewhere(tables);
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

struct BoxColumns {
    image: usize,
    class: usize,
    xmin: usize,
    ymin: usize,
    xmax: usize,
    ymax: usize,
    width: Option<usize>,
    height: Option<usize>,
    split: Option<usize>,
}

impl BoxColumns {
    fn find(headers: &csv::StringRecord) -> std::result::Result<Self, String> {
        let names = Columns::normalized_headers(headers);
        let image = Columns::find_header(&names, &IMAGE_COLUMNS).ok_or(
            "has no column of images; name it `image`, `filename`, `file`, `path` or `id`",
        )?;
        let class = Columns::find_header(&names, &CLASS_COLUMNS)
            .ok_or("has no column of classes; name it `label`, `class`, `category` or `target`")?;
        let col = |name: &str| {
            Columns::find_header(&names, &[name]).ok_or_else(|| format!("has no `{name}` column"))
        };
        Ok(BoxColumns {
            image,
            class,
            xmin: col("xmin")?,
            ymin: col("ymin")?,
            xmax: col("xmax")?,
            ymax: col("ymax")?,
            width: Columns::find_header(&names, &["width", "imagewidth", "imgwidth"]),
            height: Columns::find_header(&names, &["height", "imageheight", "imgheight"]),
            split: Columns::find_header(&names, &["split", "subset"]),
        })
    }
}

/// Whether `path` is a CSV file with image, class, `xmin`, `ymin`, `xmax` and
/// `ymax` columns (TensorFlow / Roboflow `_annotations.csv`).
pub(crate) fn is_boxes_file(path: &Path) -> bool {
    let Ok(text) = text_of(path) else {
        return false;
    };
    let mut r = reader(&text);
    r.headers().is_ok_and(|h| BoxColumns::find(h).is_ok())
}

fn split_folder_box_tables(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut folders: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().into_owned();
            let rank = SPLIT_NAMES
                .iter()
                .position(|s| name.eq_ignore_ascii_case(s))?;
            Some((rank, p))
        })
        .collect();
    folders.sort();
    let mut tables = Vec::new();
    for (_, folder) in folders {
        let mut files: Vec<PathBuf> = files_with_extension(&folder, "csv")
            .take(10)
            .filter(|f| is_boxes_file(f))
            .collect();
        files.sort();
        if !files.is_empty() {
            tables.push(super::only_file(&folder, files, "CSV")?);
        }
    }
    Ok(tables)
}

/// Whether `dir` directly contains a CSV file of boxes, or else has one in its
/// split folders.
pub(crate) fn looks_like_boxes(dir: &Path) -> bool {
    files_with_extension(dir, "csv")
        .take(10)
        .any(|p| is_boxes_file(&p))
        || split_folder_box_tables(dir).map_or(true, |t| !t.is_empty())
}

fn box_tables_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = files_with_extension(dir, "csv").collect();
    files.sort();
    let splits: Vec<PathBuf> = SPLIT_NAMES
        .iter()
        .flat_map(|s| files.iter().filter(|f| split_name(&stem(f)) == *s))
        .filter(|f| is_boxes_file(f))
        .cloned()
        .collect();
    if !splits.is_empty() {
        return Ok(splits);
    }
    let boxes: Vec<PathBuf> = files.iter().filter(|f| is_boxes_file(f)).cloned().collect();
    if !boxes.is_empty() {
        return Ok(boxes);
    }
    let in_splits = split_folder_box_tables(dir)?;
    if !in_splits.is_empty() {
        return Ok(in_splits);
    }
    super::only_file(dir, files, "CSV").map(|f| vec![f])
}

struct BoxRow {
    line: usize,
    image: String,
    split: String,
    class: String,
    xmin: f64,
    ymin: f64,
    xmax: f64,
    ymax: f64,
    size: Option<(u32, u32)>,
}

struct BoxTable {
    path: PathBuf,
    rows: Vec<BoxRow>,
}

fn read_box_table(path: &Path, issues: &mut Vec<Issue>) -> Result<BoxTable> {
    let text = text_of(path)?;
    let bad = |why: String| Error::Invalid(format!("`{}` {why}", path.display()));
    let mut r = reader(&text);
    let headers = r
        .headers()
        .map_err(|e| bad(format!("is not a valid CSV file: {e}")))?
        .clone();
    let cols = BoxColumns::find(&headers).map_err(bad)?;
    let own_split = split_name(&stem(path));
    let disp = display_path(path);
    let line_of = |p: &csv::Position| {
        let rest = text.as_bytes().get(p.byte() as usize..).unwrap_or_default();
        let blank = rest.iter().take_while(|b| matches!(b, b'\r' | b'\n'));
        p.line() as usize + blank.filter(|b| **b == b'\n').count()
    };
    let mut rows = Vec::new();
    let mut record = csv::StringRecord::new();
    loop {
        let line = line_of(r.position());
        match r.read_record(&mut record) {
            Ok(false) => break,
            Ok(true) => {}
            Err(e) => {
                let at = e.position().map(line_of).unwrap_or(line);
                issues.push(Issue::new(Rule::ParseError, e.to_string()).at(&disp, Some(at)));
                continue;
            }
        }
        if record.len() != headers.len() {
            issues.push(
                Issue::new(
                    Rule::ParseError,
                    format!(
                        "row has {} cells, and the header {}",
                        record.len(),
                        headers.len()
                    ),
                )
                .at(&disp, Some(line)),
            );
            continue;
        }
        let image = record[cols.image].trim().replace('\\', "/");
        if image.is_empty() {
            issues.push(Issue::new(Rule::ParseError, "row has no image").at(&disp, Some(line)));
            continue;
        }
        let class = record[cols.class].trim().to_string();
        if class.is_empty() {
            issues.push(Issue::new(Rule::ParseError, "row has no class").at(&disp, Some(line)));
            continue;
        }
        let coord = |idx: usize, name: &str| -> std::result::Result<f64, String> {
            let v: f64 = record[idx]
                .trim()
                .parse()
                .map_err(|_| format!("invalid `{name}` `{}`", record[idx].trim()))?;
            if !v.is_finite() {
                return Err(format!("non-finite `{name}` `{}`", record[idx].trim()));
            }
            Ok(v)
        };
        let (xmin, ymin, xmax, ymax) = match (
            coord(cols.xmin, "xmin"),
            coord(cols.ymin, "ymin"),
            coord(cols.xmax, "xmax"),
            coord(cols.ymax, "ymax"),
        ) {
            (Ok(x0), Ok(y0), Ok(x1), Ok(y1)) => (x0, y0, x1, y1),
            (Err(why), _, _, _)
            | (_, Err(why), _, _)
            | (_, _, Err(why), _)
            | (_, _, _, Err(why)) => {
                issues.push(Issue::new(Rule::ParseError, why).at(&disp, Some(line)));
                continue;
            }
        };
        let size = match (cols.width, cols.height) {
            (Some(wi), Some(hi)) => {
                let w = record[wi].trim().parse::<u32>().ok().filter(|&n| n > 0);
                let h = record[hi].trim().parse::<u32>().ok().filter(|&n| n > 0);
                w.zip(h)
            }
            _ => None,
        };
        let split = match cols.split {
            Some(i) => {
                let s = record[i].trim();
                if s.is_empty() { own_split } else { s }
            }
            None => own_split,
        };
        rows.push(BoxRow {
            line,
            image,
            split: split.to_string(),
            class,
            xmin,
            ymin,
            xmax,
            ymax,
            size,
        });
    }
    Ok(BoxTable {
        path: path.to_path_buf(),
        rows,
    })
}

/// Loads a detection dataset from one or more CSV files with `xmin`, `ymin`,
/// `xmax` and `ymax` columns (TensorFlow / Roboflow `_annotations.csv`).
pub(crate) fn load_boxes(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let files = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        box_tables_in(path)?
    };
    let in_splits = path.is_dir() && files.iter().any(|f| parent_dir(f) != path);
    let root = if in_splits {
        path.to_path_buf()
    } else {
        parent_dir(&files[0])
    };
    let mut ds = Dataset::new(Format::CsvBoxes, root);
    let mut tables = Vec::new();
    for file in &files {
        let mut table = read_box_table(file, &mut ds.issues)?;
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
        None => {
            let set: BTreeSet<&str> = tables
                .iter()
                .flat_map(|t| t.rows.iter().map(|r| r.class.as_str()))
                .collect();
            set.into_iter().map(str::to_string).collect()
        }
    };
    let ids: HashMap<&str, i64> = names.iter().map(String::as_str).zip(0..).collect();
    ds.classes = names
        .iter()
        .zip(0..)
        .map(|(name, id)| Class {
            id,
            name: name.clone(),
        })
        .collect();
    ds.classes_known = !ds.classes.is_empty() || opts.classes_file.is_some();

    for table in &tables {
        let images = find_images_in(
            &table.path,
            table.rows.iter().map(|r| r.image.as_str()),
            opts,
        );
        let disp = display_path(&table.path);
        let base = parent_dir(&table.path);
        let mut found_any = false;
        let first_item = ds.items.len();
        let mut missing = Vec::new();
        let mut by_image: HashMap<(String, PathBuf), usize> = HashMap::new();

        for row in &table.rows {
            let found = images.find(&row.image).map(Path::to_path_buf).or_else(|| {
                [&images.dir, &base]
                    .iter()
                    .map(|d| d.join(&row.image))
                    .find(|p| p.is_file())
            });
            let exists = found.is_some();
            let img_path = found.unwrap_or_else(|| images.dir.join(&row.image));
            let key = (row.split.clone(), img_path.clone());
            let item_idx = *by_image.entry(key).or_insert_with(|| {
                let idx = ds.items.len();
                if exists {
                    found_any = true;
                } else {
                    let message = format!("image `{}` does not exist", display_path(&img_path));
                    missing.push(
                        Issue::new(Rule::MissingImage, message)
                            .at(&disp, Some(row.line))
                            .on(idx),
                    );
                }
                let rel = img_path.strip_prefix(&images.dir).map(display_path);
                ds.items.push(Item {
                    split: row.split.clone(),
                    rel_name: rel.unwrap_or_else(|_| row.image.clone()),
                    image_path: img_path,
                    image_exists: exists,
                    image_unresolved: !exists,
                    label_path: Some(table.path.clone()),
                    declared_size: row.size,
                    ..Item::default()
                });
                idx
            });
            let item = &mut ds.items[item_idx];
            if item.declared_size.is_none() && row.size.is_some() {
                item.declared_size = row.size;
            }
            let class_id = match ids.get(row.class.as_str()) {
                Some(&id) => id,
                None => {
                    ds.issues.push(
                        Issue::new(
                            Rule::ClassOutOfRange,
                            format!("class `{}` is not in the class list", row.class),
                        )
                        .at(&disp, Some(row.line))
                        .on(item_idx),
                    );
                    -1
                }
            };
            item.annotations.push(Annotation {
                class_id,
                bbox: BBox {
                    x0: row.xmin,
                    y0: row.ymin,
                    x1: row.xmax,
                    y1: row.ymax,
                },
                space: Space::Pixel,
                crowd: false,
                shape: Shape::Box,
                geometry: None,
                degenerate_polygon: false,
                line: Some(row.line),
                source_id: None,
                track: None,
            });
        }
        if found_any || missing.is_empty() {
            ds.issues.extend(missing);
        } else {
            ds.issues.push(
                Issue::new(
                    Rule::ImagesNotFound,
                    format!(
                        "none of the {} images can be found, for example `{}`; pass their folder with --images",
                        ds.items.len() - first_item,
                        table.rows[0].image
                    ),
                )
                .file(disp),
            );
        }
    }
    Ok(ds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        /// A folder with these files; pictures get the text `img`.
        fn new(name: &str, files: &[(&str, &str)]) -> Self {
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

    fn issues(ds: &Dataset) -> Vec<(Rule, Option<usize>, &str)> {
        let all = ds.issues.iter();
        all.map(|i| (i.rule, i.line, i.message.as_str())).collect()
    }

    fn classes(ds: &Dataset) -> Vec<&str> {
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

    #[test]
    fn reads_boxes_from_annotations_csv() {
        let csv = "filename,width,height,class,xmin,ymin,xmax,ymax\n\
                   0001.jpg,640,480,cat,12,30,200,310\n\
                   0001.jpg,640,480,dog,220,40,400,300\n\
                   bad.jpg,640,480,cat,notanumber,0,10,10\n";
        let dir = TempDir::new("csv-boxes", &[("_annotations.csv", csv), ("0001.jpg", "")]);
        let file = dir.0.join("_annotations.csv");
        assert_eq!(crate::io::detect_format(&file).unwrap(), Format::CsvBoxes);
        assert_eq!(crate::io::detect_format(&dir.0).unwrap(), Format::CsvBoxes);

        let ds = crate::io::load(&file, &LoadOptions::default()).unwrap();
        assert_eq!(ds.format, Format::CsvBoxes);
        assert_eq!(classes(&ds), ["cat", "dog"]);
        assert_eq!(ds.items.len(), 1);
        let item = &ds.items[0];
        assert_eq!(item.rel_name, "0001.jpg");
        assert_eq!(item.declared_size, Some((640, 480)));
        assert_eq!(item.annotations.len(), 2);
        assert_eq!(item.annotations[0].line, Some(2));
        assert_eq!(item.annotations[1].line, Some(3));
        assert_eq!(
            item.annotations[0].bbox,
            BBox {
                x0: 12.0,
                y0: 30.0,
                x1: 200.0,
                y1: 310.0,
            }
        );
        assert_eq!(
            issues(&ds),
            [(Rule::ParseError, Some(4), "invalid `xmin` `notanumber`")]
        );
    }

    #[test]
    fn reads_box_csv_in_split_folders_and_folder_of_csv_name() {
        let dir = TempDir::new(
            "csv-boxes-splits",
            &[
                (
                    "train/_annotations.csv",
                    "filename,width,height,class,xmin,ymin,xmax,ymax\n0001.jpg,100,80,cat,10,10,50,50\n",
                ),
                ("train/0001.jpg", ""),
                (
                    "valid/_annotations.csv",
                    "filename,width,height,class,xmin,ymin,xmax,ymax\n0002.jpg,100,80,dog,20,20,60,60\n",
                ),
                ("valid/0002.jpg", ""),
            ],
        );
        let ds = crate::io::load(&dir.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.format, Format::CsvBoxes);
        assert_eq!(issues(&ds), []);
        let splits: Vec<(&str, &str)> = ds
            .items
            .iter()
            .map(|i| (i.split.as_str(), i.rel_name.as_str()))
            .collect();
        assert_eq!(splits, [("train", "0001.jpg"), ("valid", "0002.jpg")]);
    }
}
