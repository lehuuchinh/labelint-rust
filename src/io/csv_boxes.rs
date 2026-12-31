//! Detection datasets with a row for every box in a CSV file, as TensorFlow's
//! tutorials write them and Roboflow exports them (`_annotations.csv`):
//! `filename,width,height,class,xmin,ymin,xmax,ymax`.
//!
//! `train_labels.csv` and `test_labels.csv` side by side are the splits of one
//! dataset, and so are a file in each of the folders `train/`, `valid/` and
//! `test/` and the values of a `split` column.
//!
//! Open Images has the same columns, with the edges from 0 to 1.
//!
//! Kaggle's Global Wheat Detection has one column `bbox` with
//! `[xmin, ymin, width, height]` instead, and no column of classes.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use super::csv::{
    CLASS_COLUMNS, IMAGE_COLUMNS, each_row, find_header, find_images, header_names, reader,
    report_missing, sorted_names, split_folder_tables, split_in_name, split_name, stem, text_of,
};
use super::folder::SPLIT_NAMES;
use super::{LoadOptions, files_with_extension, only_file, parent_dir, read_class_names};
use crate::error::{Error, Result};
use crate::model::{Annotation, BBox, Class, Dataset, Format, Item, Shape, Space, display_path};
use crate::rules::{Issue, Rule};

/// The columns of the left, upper, right and lower edge of a box.
const EDGES: [&str; 4] = ["xmin", "ymin", "xmax", "ymax"];

/// The class of every box in a file with a column `bbox` and none of classes.
const ONLY_CLASS: &str = "object";

/// Where a CSV file keeps the four numbers of a box.
enum BoxColumns {
    /// A column for each of the [`EDGES`].
    Edges([usize; 4]),
    /// One column with `[xmin, ymin, width, height]`.
    Bbox(usize),
}

/// Where a CSV file keeps what.
struct Columns {
    image: usize,
    /// `None` when all boxes are of [`ONLY_CLASS`].
    class: Option<usize>,
    boxes: BoxColumns,
    /// The width and height of the image.
    size: Option<(usize, usize)>,
    split: Option<usize>,
    /// Open Images' `IsGroupOf`: the box is around a group, not one object.
    group: Option<usize>,
}

impl Columns {
    fn find(headers: &csv::StringRecord) -> std::result::Result<Columns, String> {
        let names = header_names(headers);
        let find = |wanted: &[&str]| find_header(&names, wanted);
        let edges = EDGES.map(|name| find(&[name]));
        let boxes = match (edges, find(&["bbox"])) {
            ([Some(x0), Some(y0), Some(x1), Some(y1)], _) => BoxColumns::Edges([x0, y0, x1, y1]),
            (_, Some(bbox)) => BoxColumns::Bbox(bbox),
            _ => {
                let missing = EDGES.iter().zip(edges).find(|(_, e)| e.is_none());
                let name = missing.map_or("", |(name, _)| name);
                return Err(format!("has no column `{name}`, and no `bbox`"));
            }
        };
        let class = find(&CLASS_COLUMNS);
        if class.is_none() && matches!(boxes, BoxColumns::Edges(_)) {
            return Err(String::from(
                "has no column of classes; name it `label`, `class`, `category` or `target`",
            ));
        }
        Ok(Columns {
            image: find(&IMAGE_COLUMNS).ok_or(
                "has no column of images; name it `image`, `filename`, `file`, `path` or `id`",
            )?,
            class,
            boxes,
            size: find(&["width", "imagewidth", "imgwidth"]).zip(find(&[
                "height",
                "imageheight",
                "imgheight",
            ])),
            split: find(&["split", "subset"]),
            group: find(&["isgroupof"]),
        })
    }
}

/// Whether `file` is a CSV file with a row for every box.
pub(crate) fn is_table(file: &Path) -> bool {
    let start = super::file_start(file).unwrap_or_default();
    let mut reader = reader(&start);
    reader.headers().is_ok_and(|h| Columns::find(h).is_ok())
}

/// Whether `dir` has such a file, itself or in its split folders.
pub(crate) fn looks_like(dir: &Path) -> bool {
    files_with_extension(dir, "csv")
        .take(10)
        .any(|f| is_table(&f))
        || split_folder_tables(dir, is_table).map_or(true, |t| !t.is_empty())
}

/// The split of the images in a file, from its name (`train_labels.csv`) or
/// its folder (`train/_annotations.csv`).
fn split_of(file: &Path) -> &'static str {
    let folder = parent_dir(file);
    let folder = folder.file_name().unwrap_or_default().to_string_lossy();
    match split_in_name(&stem(file)) {
        "" => split_name(&folder),
        split => split,
    }
}

/// The files to read in a folder: one for each split, or else the only one.
fn tables_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut all: Vec<PathBuf> = files_with_extension(dir, "csv").collect();
    all.sort();
    let files: Vec<PathBuf> = all.iter().filter(|f| is_table(f)).cloned().collect();
    if files.is_empty() {
        let in_splits = split_folder_tables(dir, is_table)?;
        if !in_splits.is_empty() {
            return Ok(in_splits);
        }
        // Reading one says what it lacks.
        return only_file(dir, all, "CSV").map(|f| vec![f]);
    }
    let mut tables = Vec::new();
    for split in SPLIT_NAMES {
        let of_split = files.iter().filter(|f| split_of(f) == split);
        let of_split: Vec<PathBuf> = of_split.cloned().collect();
        if !of_split.is_empty() {
            tables.push(only_file(dir, of_split, "CSV")?);
        }
    }
    if tables.is_empty() {
        tables.push(only_file(dir, files, "CSV")?);
    }
    Ok(tables)
}

/// An image and one of its boxes, or an image without objects.
struct Row {
    line: usize,
    image: String,
    split: String,
    size: Option<(u32, u32)>,
    object: Option<(String, BBox, bool)>,
}

fn number(text: &str) -> Option<f64> {
    text.parse().ok().filter(|n: &f64| n.is_finite())
}

fn from_edges(cells: [&str; 4]) -> std::result::Result<BBox, String> {
    let mut numbers = [0.0; 4];
    for ((n, text), name) in numbers.iter_mut().zip(cells).zip(EDGES) {
        *n = number(text).ok_or_else(|| format!("`{name}` is `{text}`, which is not a number"))?;
    }
    let [x0, y0, x1, y1] = numbers;
    Ok(BBox { x0, y0, x1, y1 })
}

fn from_bbox(cell: &str) -> std::result::Result<BBox, String> {
    let list = cell.strip_prefix('[').and_then(|c| c.strip_suffix(']'));
    let numbers = list.unwrap_or(cell).split(',').map(|n| number(n.trim()));
    match numbers.collect::<Option<Vec<f64>>>().as_deref() {
        Some(&[x0, y0, width, height]) => Ok(BBox {
            x0,
            y0,
            x1: x0 + width,
            y1: y0 + height,
        }),
        _ => Err(format!(
            "`bbox` is `{cell}`, which is not `[xmin, ymin, width, height]`"
        )),
    }
}

fn read_row(
    columns: &Columns,
    split: &str,
    line: usize,
    cells: &csv::StringRecord,
) -> std::result::Result<Row, String> {
    let cell = |i: usize| cells.get(i).unwrap_or_default();
    let image = cell(columns.image).replace('\\', "/");
    if image.is_empty() {
        return Err(String::from("row names no image"));
    }
    let class = columns.class.map_or(ONLY_CLASS, cell);
    let no_box = match &columns.boxes {
        BoxColumns::Edges(edges) => edges.iter().all(|&e| cell(e).is_empty()),
        BoxColumns::Bbox(bbox) => cell(*bbox).is_empty(),
    };
    let object = if no_box && (class.is_empty() || columns.class.is_none()) {
        None
    } else if class.is_empty() {
        return Err(String::from("row has no class"));
    } else {
        let bbox = match &columns.boxes {
            BoxColumns::Edges(edges) => from_edges(edges.map(cell))?,
            BoxColumns::Bbox(bbox) => from_bbox(cell(*bbox))?,
        };
        let crowd = columns.group.map(cell).is_some_and(|v| v.trim() == "1");
        Some((class.to_string(), bbox, crowd))
    };
    let pixels = |i| cell(i).parse().ok().filter(|n: &u32| *n > 0);
    Ok(Row {
        line,
        image,
        split: match columns.split.map(cell) {
            Some(split) if !split.is_empty() => split.to_string(),
            _ => split.to_string(),
        },
        size: columns.size.and_then(|(w, h)| pixels(w).zip(pixels(h))),
        object,
    })
}

/// Whether the edges go from 0 to 1, as in Open Images, and are not pixels. Goes
/// by what most of the boxes say, since a few can lie past the border.
fn is_normalized(rows: &[Row]) -> bool {
    let (mut parts, mut pixels) = (0, 0);
    for (_, b, _) in rows.iter().filter_map(|r| r.object.as_ref()) {
        let edges = [b.x0, b.y0, b.x1, b.y1];
        if edges.iter().any(|e| *e > 2.0) {
            pixels += 1;
        } else if edges.iter().any(|e| e.fract() != 0.0) {
            parts += 1;
        }
    }
    parts > pixels
}

/// Adds the images of a file and their boxes, and to `names` the class of each
/// box.
fn read_table(
    file: &Path,
    opts: &LoadOptions,
    ds: &mut Dataset,
    names: &mut Vec<Vec<String>>,
) -> Result<()> {
    let text = text_of(file)?;
    let bad = |why: String| Error::Invalid(format!("`{}` {why}", file.display()));
    let mut reader = reader(&text);
    let headers = reader
        .headers()
        .map_err(|e| bad(format!("is not a valid CSV file: {e}")))?;
    let columns = Columns::find(headers).map_err(bad)?;
    let split = split_of(file);
    let mut rows = Vec::new();
    each_row(&text, file, &mut ds.issues, |line, cells| {
        rows.push(read_row(&columns, split, line, cells)?);
        Ok(())
    });

    let space = if is_normalized(&rows) {
        Space::Normalized
    } else {
        Space::Pixel
    };
    let some: Vec<&str> = rows.iter().take(50).map(|r| r.image.as_str()).collect();
    let images = find_images(file, &some, opts);
    let base = parent_dir(file);
    let first_item = ds.items.len();
    let mut missing = Vec::new();
    // The rows of an image can lie anywhere in the file.
    let mut items: HashMap<(&str, &str), usize> = HashMap::new();
    for row in &rows {
        let item = *items.entry((&row.split, &row.image)).or_insert_with(|| {
            let item = ds.items.len();
            let (path, exists) = images.locate(&base, &row.image);
            if !exists {
                let message = format!("image `{}` does not exist", display_path(&path));
                missing.push(
                    Issue::new(Rule::MissingImage, message)
                        .at(display_path(file), Some(row.line))
                        .on(item),
                );
            }
            let rel = path.strip_prefix(&images.dir).map(display_path);
            ds.items.push(Item {
                split: row.split.clone(),
                rel_name: rel.unwrap_or_else(|_| row.image.clone()),
                image_path: path,
                image_exists: exists,
                // Reported here, with the line.
                image_unresolved: !exists,
                label_path: Some(file.to_path_buf()),
                declared_size: row.size,
                ..Item::default()
            });
            names.push(Vec::new());
            item
        });
        if let Some((class, bbox, crowd)) = &row.object {
            names[item].push(class.clone());
            ds.items[item].annotations.push(Annotation {
                class_id: -1,
                bbox: *bbox,
                space,
                crowd: *crowd,
                shape: Shape::Box,
                geometry: None,
                degenerate_polygon: false,
                line: Some(row.line),
                source_id: None,
                track: None,
            });
        }
    }
    if let Some(row) = rows.first() {
        let images = ds.items.len() - first_item;
        report_missing(ds, file, missing, images, &row.image);
    }
    Ok(())
}

/// The names of Open Images' class codes, from a CSV file with
/// `class-descriptions` in its name next to one of the box files, as in
/// `oidv7-class-descriptions-boxable.csv`: a code and a name on every line.
fn class_descriptions(files: &[PathBuf]) -> BTreeMap<String, String> {
    let mut names = BTreeMap::new();
    let mut dirs: Vec<PathBuf> = files.iter().map(|f| parent_dir(f)).collect();
    dirs.sort();
    dirs.dedup();
    for dir in dirs {
        let mut lists: Vec<PathBuf> = files_with_extension(&dir, "csv")
            .filter(|f| stem(f).to_lowercase().contains("class-descriptions"))
            .collect();
        lists.sort();
        for file in lists {
            let Ok(text) = text_of(&file) else { continue };
            let mut reader = reader(&text);
            // The list of V5 has no header, so its first line is a class too.
            let first = reader.headers().cloned().unwrap_or_default();
            for record in std::iter::once(first).chain(reader.records().flatten()) {
                let code = record.get(0).unwrap_or_default().trim();
                let name = record
                    .iter()
                    .skip(1)
                    .collect::<Vec<_>>()
                    .join(",")
                    .trim()
                    .to_string();
                // A header, if the file has one, names no class.
                if code.is_empty()
                    || name.is_empty()
                    || code.eq_ignore_ascii_case("labelname")
                    || code.eq_ignore_ascii_case("code")
                {
                    continue;
                }
                names.entry(code.to_string()).or_insert(name);
            }
        }
    }
    names
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let (root, files) = if path.is_file() {
        (parent_dir(path), vec![path.to_path_buf()])
    } else {
        (path.to_path_buf(), tables_in(path)?)
    };
    let mut ds = Dataset::new(Format::CsvBoxes, root);
    let mut names = Vec::new();
    for file in &files {
        read_table(file, opts, &mut ds, &mut names)?;
    }
    // An explicit `--classes` list goes first; without one, a
    // class-descriptions file next to the boxes names the codes. A code that
    // is not in it stays as it is.
    if opts.classes_file.is_none() {
        let descriptions = class_descriptions(&files);
        if !descriptions.is_empty() {
            for name in names.iter_mut().flatten() {
                if let Some(named) = descriptions.get(name.as_str()) {
                    *name = named.clone();
                }
            }
        }
    }
    let classes = match &opts.classes_file {
        Some(file) => read_class_names(file)?,
        None => sorted_names(names.iter().flatten().map(String::as_str)),
    };
    let ids: BTreeMap<&str, i64> = classes.iter().map(String::as_str).zip(0..).collect();
    super::resolve_classes(&mut ds, &names, &ids);
    let classes = classes.into_iter().zip(0..);
    ds.classes = classes.map(|(name, id)| Class { id, name }).collect();
    ds.classes_known = true;
    Ok(ds)
}

#[cfg(test)]
mod tests {
    use super::super::csv::tests::{TempDir, classes, issues};
    use super::*;

    const HEADER: &str = "filename,width,height,class,xmin,ymin,xmax,ymax\n";

    fn load_dir(dir: &TempDir) -> Dataset {
        assert_eq!(crate::io::detect_format(&dir.0).unwrap(), Format::CsvBoxes);
        crate::io::load(&dir.0, &LoadOptions::default()).unwrap()
    }

    /// The split and name of every image, and the lines of its boxes.
    fn images(ds: &Dataset) -> Vec<(&str, &str, Vec<usize>)> {
        let lines = |i: &Item| i.annotations.iter().filter_map(|a| a.line).collect();
        let all = ds.items.iter();
        all.map(|i| (i.split.as_str(), i.rel_name.as_str(), lines(i)))
            .collect()
    }

    #[test]
    fn reads_boxes_from_annotations_csv() {
        let csv = format!(
            "{HEADER}0001.jpg,640,480,dog,12,30,200,310\n\
             0002.jpg,640,480,,,,,\n\
             0001.jpg,640,480,cat,220,40.5,400,300\n\
             bad.jpg,640,480,cat,notanumber,0,10,10\n\
             0001.jpg,640,480,cat,1,2\n\
             0002.jpg,640,480,,1,2,3,4\n\
             ,640,480,cat,1,2,3,4\n"
        );
        let dir = TempDir::new(
            "boxes",
            &[
                ("_annotations.csv", csv.as_str()),
                ("0001.jpg", ""),
                ("0002.jpg", ""),
            ],
        );
        let ds = load_dir(&dir);
        assert_eq!(classes(&ds), ["cat", "dog"]);
        // The second image has a row and no object.
        assert_eq!(
            images(&ds),
            [("", "0001.jpg", vec![2, 4]), ("", "0002.jpg", vec![])]
        );
        let item = &ds.items[0];
        assert_eq!(item.declared_size, Some((640, 480)));
        let boxes = item.annotations.iter().map(|a| (a.class_id, a.bbox));
        let bbox = |x0, y0, x1, y1| BBox { x0, y0, x1, y1 };
        assert_eq!(
            boxes.collect::<Vec<_>>(),
            [
                (1, bbox(12.0, 30.0, 200.0, 310.0)),
                (0, bbox(220.0, 40.5, 400.0, 300.0))
            ]
        );
        let parse = |line, why| (Rule::ParseError, Some(line), why);
        assert_eq!(
            issues(&ds),
            [
                parse(5, "`xmin` is `notanumber`, which is not a number"),
                parse(6, "row has 6 cells, and the header 8"),
                parse(7, "row has no class"),
                parse(8, "row names no image"),
            ]
        );
    }

    #[test]
    fn reads_boxes_from_a_bbox_column() {
        // Kaggle's Global Wheat Detection, without a column of classes.
        let csv = "image_id,width,height,bbox,source\n\
             a1,1024,1024,\"[834.0, 222.0, 56.0, 36.0]\",usask_1\n\
             b2,1024,1024,,usask_1\n\
             a1,1024,1024,\"[226, 548, 130.5, 58]\",usask_1\n\
             a1,1024,1024,\"[1, 2, 3]\",usask_1\n\
             a1,1024,1024,\"[1, 2, 3, 4, 5]\",usask_1\n\
             a1,1024,1024,\"[1, 2, x, 4]\",usask_1\n\
             a1,1024,1024,\"[1, 2, nan, 4]\",usask_1\n\
             a1,1024,1024,[],usask_1\n";
        let files = [
            ("train.csv", csv),
            ("train/a1.jpg", ""),
            ("train/b2.jpg", ""),
        ];
        let ds = load_dir(&TempDir::new("bbox-column", &files));
        assert_eq!(classes(&ds), ["object"]);
        assert_eq!(
            images(&ds),
            [("train", "a1.jpg", vec![2, 4]), ("train", "b2.jpg", vec![])]
        );
        let item = &ds.items[0];
        assert!(item.image_exists);
        assert_eq!(item.declared_size, Some((1024, 1024)));
        let boxes = item.annotations.iter();
        let boxes = boxes.map(|a| (a.class_id, a.space, a.bbox));
        let bbox = |x0, y0, x1, y1| (0, Space::Pixel, BBox { x0, y0, x1, y1 });
        assert_eq!(
            boxes.collect::<Vec<_>>(),
            [
                bbox(834.0, 222.0, 890.0, 258.0),
                bbox(226.0, 548.0, 356.5, 606.0)
            ]
        );
        let whys = [
            "[1, 2, 3]",
            "[1, 2, 3, 4, 5]",
            "[1, 2, x, 4]",
            "[1, 2, nan, 4]",
            "[]",
        ]
        .map(|cell| format!("`bbox` is `{cell}`, which is not `[xmin, ymin, width, height]`"));
        let parse = whys.iter().zip(5..);
        let parse = parse.map(|(why, line)| (Rule::ParseError, Some(line), why.as_str()));
        assert_eq!(issues(&ds), parse.collect::<Vec<_>>());
    }

    #[test]
    fn a_bbox_column_keeps_the_classes_and_gives_way_to_edges() {
        let load = |csv: &str| {
            let dir = TempDir::new("bbox-classes", &[("labels.csv", csv), ("a.jpg", "")]);
            load_dir(&dir)
        };
        let ds = load(
            "image,label,bbox\na.jpg,dog,\"[1, 2, 10, 20]\"\na.jpg,cat,\"[3, 4, 10, 20]\"\n\
             a.jpg,,\"[5, 6, 10, 20]\"\n",
        );
        assert_eq!(classes(&ds), ["cat", "dog"]);
        assert_eq!(images(&ds), [("", "a.jpg", vec![2, 3])]);
        assert_eq!(
            issues(&ds),
            [(Rule::ParseError, Some(4), "row has no class")]
        );

        let ds = load("image,label,bbox,xmin,ymin,xmax,ymax\na.jpg,dog,ignored,1,2,30,40\n");
        assert_eq!(issues(&ds), []);
        let edges = ds.items[0].annotations[0].bbox;
        assert_eq!(
            [edges.x0, edges.y0, edges.x1, edges.y1],
            [1.0, 2.0, 30.0, 40.0]
        );

        // Without that column, a file needs its classes.
        let headers = |h: &[&str]| Columns::find(&csv::StringRecord::from(h.to_vec())).err();
        let why = headers(&["image", "xmin", "ymin", "xmax", "ymax"]).unwrap();
        assert!(why.contains("has no column of classes"), "{why}");
        let why = headers(&["image", "label"]).unwrap();
        assert!(why.contains("`xmin`") && why.contains("`bbox`"), "{why}");
    }

    #[test]
    fn splits_are_folders_files_or_a_column() {
        let one = |image: &str| format!("{HEADER}{image},9,9,cat,1,1,5,5\n");
        let (a, b, c) = (one("a.jpg"), one("b.jpg"), one("c.jpg"));
        // Roboflow.
        let dir = TempDir::new(
            "boxes-folders",
            &[
                ("valid/_annotations.csv", b.as_str()),
                ("train/_annotations.csv", a.as_str()),
                ("train/a.jpg", ""),
                ("valid/b.jpg", ""),
            ],
        );
        let ds = load_dir(&dir);
        assert_eq!(
            images(&ds),
            [("train", "a.jpg", vec![2]), ("valid", "b.jpg", vec![2])]
        );
        assert_eq!(issues(&ds), []);
        assert_eq!(ds.root, dir.0);

        // TensorFlow's tutorials. The file of all images is left out.
        let dir = TempDir::new(
            "boxes-files",
            &[
                ("train_labels.csv", a.as_str()),
                ("test_labels.csv", c.as_str()),
                ("labels.csv", a.as_str()),
                ("images/train/a.jpg", ""),
                ("images/test/c.jpg", ""),
            ],
        );
        let ds = load_dir(&dir);
        assert_eq!(
            images(&ds),
            [("train", "a.jpg", vec![2]), ("test", "c.jpg", vec![2])]
        );

        let dir = TempDir::new(
            "boxes-column",
            &[
                (
                    "labels.csv",
                    "image;split;label;xmin;ymin;xmax;ymax\na.jpg;train;1;1;1;5;5\nb.jpg;val;10;1;1;5;5\nb.jpg;val;2;1;1;5;5\n",
                ),
                ("a.jpg", ""),
                ("b.jpg", ""),
            ],
        );
        let ds = load_dir(&dir);
        assert_eq!(
            images(&ds),
            [("train", "a.jpg", vec![2]), ("val", "b.jpg", vec![3, 4])]
        );
        assert_eq!(classes(&ds), ["1", "2", "10"]);
    }

    #[test]
    fn edges_from_0_to_1_are_parts_of_the_image() {
        let space = |rows: &str| {
            let csv = format!("ImageID,LabelName,XMin,XMax,YMin,YMax\n{rows}");
            let dir = TempDir::new("boxes-parts", &[("boxes.csv", &csv), ("a.jpg", "")]);
            let ds = load_dir(&dir);
            let first = &ds.items[0].annotations[0];
            (
                first.space,
                [first.bbox.x0, first.bbox.y0, first.bbox.x1, first.bbox.y1],
            )
        };
        // Open Images. One box goes a little past the border, one is the whole
        // image.
        let parts = "a,/m/01,0.0125,0.5,0.25,0.75\na,/m/01,0.5,1.02,0,1\na,/m/01,0,1,0,1\n";
        assert_eq!(space(parts), (Space::Normalized, [0.0125, 0.25, 0.5, 0.75]));
        // Pixels, with a box without area and one in the corner.
        let pixels = "a,cat,0,0,0,0\na,cat,0.5,1,0.5,1\na,cat,1.5,30,2,40\na,cat,3,9,3,9\n";
        assert_eq!(space(pixels), (Space::Pixel, [0.0; 4]));
    }

    #[test]
    fn open_images_class_names_and_group_boxes() {
        let boxes = "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n\
                     a,xclick,/m/0cmf2,1,0.0226,0.9642,0.0710,0.8005,0,0,0,0,0\n\
                     a,xclick,/m/0cmf2,1,0.1,0.9,0.1,0.9,0,0,1,0,0\n\
                     a,xclick,/m/unknown,1,0.2,0.8,0.2,0.8,0,0,0,0,0\n";
        let dir = TempDir::new(
            "boxes-open-images",
            &[
                ("validation-annotations-bbox.csv", boxes),
                (
                    "oidv7-class-descriptions-boxable.csv",
                    "/m/0cmf2,Airplane\n/m/other,Other\n",
                ),
                ("a.jpg", ""),
            ],
        );
        let ds = load_dir(&dir);
        // The code with a name is named; the one without stays as it is.
        assert_eq!(classes(&ds), ["/m/unknown", "Airplane"]);
        let crowd: Vec<bool> = ds.items[0].annotations.iter().map(|a| a.crowd).collect();
        assert_eq!(crowd, [false, true, false]);

        // An explicit `--classes` list goes first, so the codes stay codes.
        let dir = TempDir::new(
            "boxes-open-images-classes",
            &[
                ("validation-annotations-bbox.csv", boxes),
                (
                    "oidv7-class-descriptions-boxable.csv",
                    "/m/0cmf2,Airplane\n",
                ),
                ("names.txt", "/m/0cmf2\n/m/unknown\n"),
                ("a.jpg", ""),
            ],
        );
        let opts = LoadOptions {
            classes_file: Some(dir.0.join("names.txt")),
            ..LoadOptions::default()
        };
        let ds = load(&dir.0, &opts).unwrap();
        assert_eq!(classes(&ds), ["/m/0cmf2", "/m/unknown"]);
        assert_eq!(issues(&ds), []);
    }

    #[test]
    fn unclear_files_and_unknown_classes_are_errors() {
        let one = format!("{HEADER}a.jpg,9,9,cat,1,1,5,5\na.jpg,9,9,bird,1,1,5,5\n");
        let dir = TempDir::new(
            "boxes-unclear",
            &[
                ("one.csv", one.as_str()),
                ("two.csv", one.as_str()),
                ("names.txt", "cat\n"),
                ("a.jpg", ""),
            ],
        );
        let opts = LoadOptions::default();
        let why = load(&dir.0, &opts).unwrap_err().to_string();
        assert!(why.contains("holds 2 CSV files"), "{why}");

        let opts = LoadOptions {
            classes_file: Some(dir.0.join("names.txt")),
            ..opts
        };
        let ds = load(&dir.0.join("one.csv"), &opts).unwrap();
        // One issue for the box, and the box is left out.
        assert_eq!(
            issues(&ds),
            [(
                Rule::ClassOutOfRange,
                Some(3),
                "class `bird` is not in the class list"
            )]
        );
        assert_eq!(images(&ds), [("", "a.jpg", vec![2])]);
    }
}
