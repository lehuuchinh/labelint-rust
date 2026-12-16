//! Checks the classes of whole images against a classifier's predictions
//! (`lint --predictions` on a classification dataset).
//!
//! A classifier gives every image a probability for each class. Where it is
//! sure of another class than the label, the label is often wrong. How sure it
//! must be depends on the class, as in confident learning (Northcutt et al.,
//! 2021): at least as sure as it is, on average, about the images labelled
//! with that class. So a class that the model knows well needs a high
//! probability, and one it is never sure about does not hide its mistakes. It
//! must also find the other class much more likely than the label.
//!
//! The predictions should come from a model that did not train on the images it
//! checks, such as the folds of a cross-validation: a model repeats the wrong
//! labels it has learned.
//!
//! Two formats are read:
//!
//! - a CSV file with a header and an image column, and either one column of
//!   probabilities per class, or a class and a confidence column with one or
//!   more rows per image;
//! - a directory of `.txt` files with `confidence class-name` lines, as written
//!   by Ultralytics `yolo classify predict save_txt=True`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{Dataset, Item, display_path};
use crate::report::group_digits;
use crate::rules::{Issue, Region, Rule};

/// Header names of the image column, in order of preference.
const IMAGE_COLUMNS: [&str; 9] = [
    "image",
    "path",
    "file",
    "filename",
    "file_name",
    "image_path",
    "image_name",
    "image_id",
    "id",
];
/// Header names of the class column of a file with one class per row.
const CLASS_COLUMNS: [&str; 7] = [
    "class",
    "label",
    "prediction",
    "predicted",
    "predicted_class",
    "category",
    "target",
];
/// Header names of its confidence column.
const CONFIDENCE_COLUMNS: [&str; 5] = ["confidence", "score", "probability", "prob", "conf"];

/// The class the model sees must be this many times as likely as the label. On
/// planted mistakes, this halves the list and loses few of them: what it
/// drops are images that could be either class.
const MIN_RATIO: f64 = 10.0;

/// With this many images or more, a model that agrees with fewer than half of
/// the labels gets a note that the classes may be mixed up.
const MIN_IMAGES_FOR_AGREEMENT: usize = 20;

/// A classifier's scores, matched to the images of a dataset.
#[derive(Debug, Default)]
pub struct Scores {
    /// The probability of each predicted class, by index into
    /// [`Dataset::items`]. A class that is missing has a probability of 0.
    pub by_item: BTreeMap<usize, HashMap<i64, f64>>,
    /// The classes the model can predict. Images labelled with another class
    /// are not checked.
    pub classes: HashSet<i64>,
    /// Problems found while reading the predictions.
    pub issues: Vec<Issue>,
}

/// Reads a classifier's predictions from a CSV file or a directory of
/// Ultralytics `.txt` files, and matches them to the images of `ds`.
///
/// Fails when the file cannot be read, when a value is not a probability, or
/// when no prediction matches an image.
pub fn load(path: &Path, ds: &Dataset) -> Result<Scores> {
    let mut reader = Reader::new(ds);
    if path.is_dir() {
        reader.read_dir(path)?;
    } else {
        reader.read_csv(path)?;
    }
    if reader.out.by_item.is_empty() {
        return Err(Error::Invalid(format!(
            "no prediction in `{}` matches an image and a class of the dataset{}",
            display_path(path),
            reader.example()
        )));
    }
    reader.report(path);
    Ok(reader.out)
}

/// Reads predictions and counts what cannot be used.
struct Reader<'a> {
    ds: &'a Dataset,
    by_name: HashMap<String, Vec<usize>>,
    by_stem: HashMap<String, Vec<usize>>,
    class_ids: HashMap<&'a str, i64>,
    out: Scores,
    unmatched: Skipped,
    ambiguous: Skipped,
    unknown_classes: Skipped,
    unknown_columns: Skipped,
}

/// Distinct names that were skipped, with the first ones as examples.
#[derive(Default)]
struct Skipped {
    seen: HashSet<String>,
    examples: Vec<String>,
}

impl Skipped {
    fn add(&mut self, name: &str) {
        if self.seen.insert(name.to_string()) && self.examples.len() < 3 {
            self.examples.push(format!("`{name}`"));
        }
    }

    fn len(&self) -> usize {
        self.seen.len()
    }

    /// `3 images (`a`, `b`, `c`)`.
    fn describe(&self, one: &str, many: &str) -> String {
        let more = if self.len() > self.examples.len() {
            ", ..."
        } else {
            ""
        };
        format!(
            "{} {} ({}{more})",
            group_digits(self.len()),
            if self.len() == 1 { one } else { many },
            self.examples.join(", ")
        )
    }
}

impl<'a> Reader<'a> {
    fn new(ds: &'a Dataset) -> Self {
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_stem: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, item) in ds.items.iter().enumerate() {
            let path = &item.image_path;
            if let Some(name) = path.file_name() {
                let name = name.to_string_lossy().into_owned();
                by_name.entry(name).or_default().push(i);
            }
            if let Some(stem) = path.file_stem() {
                let stem = stem.to_string_lossy().into_owned();
                by_stem.entry(stem).or_default().push(i);
            }
        }
        Reader {
            ds,
            by_name,
            by_stem,
            class_ids: ds.classes.iter().map(|c| (c.name.as_str(), c.id)).collect(),
            out: Scores::default(),
            unmatched: Skipped::default(),
            ambiguous: Skipped::default(),
            unknown_classes: Skipped::default(),
            unknown_columns: Skipped::default(),
        }
    }

    /// The image that `key` names: a file name, with or without extension, or
    /// a path. The folders of a path must match from the end, so that
    /// `cat/1.jpg` never stands for `dog/1.jpg`, and a prediction made on
    /// another computer is still found.
    fn find(&mut self, key: &str) -> Option<usize> {
        let path = key.replace('\\', "/");
        let mut parts = path.split('/').rev().filter(|p| !p.is_empty() && *p != ".");
        let name = parts.next().unwrap_or_default();
        let folders: Vec<&str> = parts.collect();
        let same_name = self.by_name.get(name).or_else(|| self.by_stem.get(name));
        let shared = |&i: &usize| {
            let own = display_path(&self.ds.items[i].image_path);
            let own = own.split('/').rev().skip(1);
            own.zip(&folders).take_while(|(a, b)| a == *b).count()
        };
        let mut best = (0, Vec::new());
        for i in same_name.into_iter().flatten() {
            let n = shared(i);
            if n > best.0 {
                best = (n, vec![*i]);
            } else if n == best.0 {
                best.1.push(*i);
            }
        }
        match best {
            (0, _) if !folders.is_empty() => {
                self.unmatched.add(key);
                None
            }
            (_, hits) => match hits[..] {
                [] => {
                    self.unmatched.add(key);
                    None
                }
                [i] => Some(i),
                _ => {
                    self.ambiguous.add(key);
                    None
                }
            },
        }
    }

    /// The id of the class called `name`, or numbered `name` when no class
    /// has a number for a name.
    fn class_id(&self, name: &str) -> Option<i64> {
        let name = name.trim();
        if let Some(&id) = self.class_ids.get(name) {
            return Some(id);
        }
        let id = name.parse().ok()?;
        let numbered = self.class_ids.keys().any(|n| n.parse::<i64>().is_ok());
        (!numbered && self.ds.classes.iter().any(|c| c.id == id)).then_some(id)
    }

    fn add(&mut self, item: usize, class: i64, confidence: f64) {
        let scores = self.out.by_item.entry(item).or_default();
        let score = scores.entry(class).or_insert(0.0);
        *score = score.max(confidence);
    }

    fn read_csv(&mut self, path: &Path) -> Result<()> {
        let invalid = |message: String| Error::Invalid(message);
        let file = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(std::io::BufReader::new(file));
        let bad_csv = |e: csv::Error| Error::Invalid(format!("not a valid CSV file: {e}"));
        let header: Vec<String> = csv
            .headers()
            .map_err(bad_csv)?
            .iter()
            .map(|h| h.trim_start_matches('\u{feff}').to_string())
            .collect();
        let column = |names: &[&str]| {
            names
                .iter()
                .find_map(|n| header.iter().position(|h| h.eq_ignore_ascii_case(n)))
        };
        // Columns named after classes hold probabilities, even if a class is
        // called `file` or `label`.
        let scores: Vec<(usize, i64)> = header
            .iter()
            .enumerate()
            .filter_map(|(k, h)| Some((k, self.class_id(h)?)))
            .collect();
        let Some(image) = column(&IMAGE_COLUMNS) else {
            return Err(invalid(format!(
                "the first line must name the columns, one of them `image` (the file name or path); found `{}`",
                header.join(",")
            )));
        };
        let class = column(&CLASS_COLUMNS);
        let confidence = column(&CONFIDENCE_COLUMNS);
        let wide = scores.len() >= 2 || class.is_none();
        if wide {
            if scores.is_empty() {
                return Err(invalid(format!(
                    "no column is named after a class of the dataset, and there is no `class` column; found `{}`",
                    header.join(",")
                )));
            }
            self.out.classes.extend(scores.iter().map(|s| s.1));
            for (k, h) in header.iter().enumerate() {
                if k != image && !scores.iter().any(|s| s.0 == k) {
                    self.unknown_columns.add(h);
                }
            }
        }
        let mut record = csv::StringRecord::new();
        while csv.read_record(&mut record).map_err(bad_csv)? {
            let line = record.position().map_or(0, csv::Position::line);
            let cell = |k: usize| record.get(k).unwrap_or_default();
            let probability = |text: &str| match text.parse::<f64>() {
                Ok(p) if (0.0..=1.0 + 1e-6).contains(&p) => Ok(p),
                _ => Err(invalid(format!(
                    "line {line}: `{text}` is not a probability between 0 and 1 (apply softmax to the model's outputs first)"
                ))),
            };
            let Some(item) = self.find(cell(image)) else {
                continue;
            };
            if wide {
                for &(k, id) in &scores {
                    self.add(item, id, probability(cell(k))?);
                }
            } else if let Some(class) = class {
                let p = confidence.map_or(Ok(1.0), |k| probability(cell(k)))?;
                self.add_named(item, cell(class), p);
            }
        }
        Ok(())
    }

    fn read_dir(&mut self, dir: &Path) -> Result<()> {
        for file in walk_files(dir) {
            if !file
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
            {
                continue;
            }
            let text = std::fs::read_to_string(&file).map_err(|e| Error::io(&file, e))?;
            let stem = file.file_stem().unwrap_or_default().to_string_lossy();
            let Some(item) = self.find(&stem) else {
                continue;
            };
            for (k, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let parsed = line
                    .split_once(char::is_whitespace)
                    .and_then(|(p, name)| Some((p.parse::<f64>().ok()?, name)))
                    .filter(|(p, name)| (0.0..=1.0).contains(p) && !is_box(name));
                let Some((p, name)) = parsed else {
                    return Err(Error::Invalid(format!(
                        "`{}` line {}: expected `confidence class-name`, such as `0.98 cat`, as Ultralytics `yolo classify predict save_txt=True` writes it; found `{line}`",
                        display_path(&file),
                        k + 1
                    )));
                };
                self.add_named(item, name, p);
            }
        }
        Ok(())
    }

    fn add_named(&mut self, item: usize, name: &str, confidence: f64) {
        match self.class_id(name) {
            Some(id) => {
                self.out.classes.insert(id);
                self.add(item, id, confidence);
            }
            None => self.unknown_classes.add(name),
        }
    }

    /// What did not match, for the error when nothing matched.
    fn example(&self) -> String {
        if self.unmatched.len() > 0 {
            let names = self.unmatched.describe("image", "images");
            format!("; not found: {names}")
        } else if self.ambiguous.len() > 0 {
            let names = self.ambiguous.describe("name", "names");
            format!(
                "; several images have the same name: {names}. Give paths, such as `cat/0001.jpg`, in a CSV file"
            )
        } else if self.unknown_classes.len() > 0 {
            let names = self.unknown_classes.describe("class", "classes");
            format!("; the dataset does not have {names}")
        } else {
            String::new()
        }
    }

    fn report(&mut self, path: &Path) {
        let mut notes = Vec::new();
        if self.unmatched.len() > 0 {
            notes.push(format!(
                "{} in the predictions not found in the dataset; their predictions are ignored",
                self.unmatched.describe("image", "images")
            ));
        }
        if self.ambiguous.len() > 0 {
            notes.push(format!(
                "{} in the predictions fit several images of the dataset; their predictions are ignored (give paths, such as `cat/0001.jpg`, in a CSV file)",
                self.ambiguous.describe("name", "names")
            ));
        }
        if self.unknown_classes.len() > 0 {
            notes.push(format!(
                "ignoring predictions of {} that the dataset does not have",
                self.unknown_classes.describe("class", "classes")
            ));
        }
        if self.unknown_columns.len() > 0 {
            notes.push(format!(
                "ignoring {} not named after a class of the dataset",
                self.unknown_columns.describe("column", "columns")
            ));
        }
        for note in notes {
            let issue = Issue::new(Rule::UnusablePrediction, note).file(display_path(path));
            self.out.issues.push(issue);
        }
    }
}

/// Whether the rest of a line holds the numbers of a detection, whose class id
/// 0 or 1 would pass for a confidence.
fn is_box(rest: &str) -> bool {
    rest.split_whitespace().count() >= 4
        && rest.split_whitespace().all(|t| t.parse::<f64>().is_ok())
}

/// Puts first the labels that the model finds least likely compared with the
/// class it sees. On planted mistakes this order finds more of them early than
/// the confidence, or than its distance to the label's.
fn rank(seen: f64, labelled: f64) -> u32 {
    let ratio = (seen + 1e-6) / (labelled + 1e-6);
    (ratio.ln().max(0.0) * 1e6).round() as u32
}

/// The class of an image with exactly one.
fn label(item: &Item) -> Option<i64> {
    match item.labels[..] {
        [id] => Some(id),
        _ => None,
    }
}

/// Reports the images whose label the model doubts: it is at least
/// `min_confidence` sure of another class, at least as sure as it is on average
/// about the images labelled with that class, and finds that class at least ten
/// times as likely as the label.
pub fn check(ds: &Dataset, scores: &Scores, min_confidence: f64) -> Vec<Issue> {
    let (labelled, unknown): (Vec<_>, Vec<_>) = scores
        .by_item
        .iter()
        .filter_map(|(&i, s)| Some((i, label(&ds.items[i])?, s)))
        .partition(|(_, id, _)| scores.classes.contains(id));
    let score = |s: &HashMap<i64, f64>, id: i64| s.get(&id).copied().unwrap_or(0.0);

    // How sure the model is, on average, about the images of each class.
    let mut sums: HashMap<i64, (f64, usize)> = HashMap::new();
    for &(_, id, s) in &labelled {
        let sum = sums.entry(id).or_default();
        sum.0 += score(s, id);
        sum.1 += 1;
    }
    let usual = |id: i64| sums.get(&id).map_or(1.0, |&(sum, n)| sum / n as f64);

    let index = ds.class_index();
    let name = |id: i64| match index.get(&id) {
        Some(&k) => format!("`{}`", ds.classes[k].name),
        None => id.to_string(),
    };
    let mut out = Vec::new();
    let mut agree = 0;
    for &(i, id, s) in &labelled {
        let own = score(s, id);
        // Ties go to the lower id, so that the result is always the same.
        let best = |keep: &dyn Fn(i64, f64) -> bool| {
            s.iter()
                .filter(|&(&c, &p)| c != id && keep(c, p))
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
        };
        agree += usize::from(best(&|_, p| p > own).is_none());
        let sure = |c: i64, p: f64| {
            p > own && p >= own * MIN_RATIO && p >= min_confidence && p >= usual(c)
        };
        let Some((&other, &p)) = best(&sure) else {
            continue;
        };
        let issue = Issue::new(
            Rule::WrongClass,
            format!(
                "labelled {}, but the model sees {} (confidence {p:.2}, and {own:.2} for {})",
                name(id),
                name(other),
                name(id)
            ),
        )
        .file(ds.items[i].image_display())
        .rank(rank(p, own))
        .region(Region {
            class_id: other,
            x0: 0.0,
            y0: 0.0,
            x1: 1.0,
            y1: 1.0,
            confidence: p,
        });
        out.push(issue.on(i));
    }
    let mut never: Vec<i64> = unknown.iter().map(|(_, id, _)| *id).collect();
    never.sort_unstable();
    never.dedup();
    if let Some(&first) = never.first() {
        let more = match never.len() {
            1 => String::new(),
            k => format!(" and {} more", k - 1),
        };
        out.push(Issue::new(
            Rule::UnusablePrediction,
            format!(
                "the model never predicts {}{more}, so it did not check {} with that label",
                name(first),
                match unknown.len() {
                    1 => String::from("1 image"),
                    k => format!("{} images", group_digits(k)),
                }
            ),
        ));
    }
    let n = labelled.len();
    if n >= MIN_IMAGES_FOR_AGREEMENT && agree * 2 < n {
        out.push(Issue::new(
            Rule::UnusablePrediction,
            format!(
                "the model agrees with the labels of only {} of {} images; if it is better than that, its classes are in another order than the class folders",
                group_digits(agree),
                group_digits(n)
            ),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Class, Format};

    /// A dataset of class folders with these images.
    fn dataset(images: &[&str]) -> Dataset {
        let mut ds = Dataset::new(Format::ImageFolder, "ds");
        ds.classes = ["cat", "dog", "fox"]
            .iter()
            .enumerate()
            .map(|(i, name)| Class {
                id: i as i64,
                name: (*name).to_string(),
            })
            .collect();
        ds.classes_known = true;
        ds.items = images
            .iter()
            .map(|path| {
                let class = path.rsplit('/').nth(1).unwrap_or_default();
                let id = ds.classes.iter().position(|c| c.name == class);
                Item {
                    image_path: format!("ds/{path}").into(),
                    labels: id.map(|i| i as i64).into_iter().collect(),
                    ..Item::default()
                }
            })
            .collect();
        ds
    }

    /// Reads `text` as a CSV file.
    fn csv(ds: &Dataset, name: &str, text: &str) -> Result<Scores> {
        let file = format!("labelint-classify-{}-{name}.csv", std::process::id());
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, text).unwrap();
        let scores = load(&path, ds);
        std::fs::remove_file(&path).unwrap();
        scores
    }

    fn messages(issues: &[Issue]) -> Vec<&str> {
        issues.iter().map(|i| i.message.as_str()).collect()
    }

    #[test]
    fn a_confident_other_class_is_reported() {
        let ds = dataset(&["cat/1.jpg", "cat/2.jpg", "dog/3.jpg", "dog/4.jpg"]);
        // 2.jpg is a dog. The model is unsure about 4.jpg.
        let text = "image,cat,dog,fox\ncat/1.jpg,0.9,0.1,0\ncat/2.jpg,0.02,0.97,0.01\n\
                    dog/3.jpg,0.05,0.95,0\ndog/4.jpg,0.45,0.4,0.15\n";
        let scores = csv(&ds, "wide", text).unwrap();
        assert!(scores.issues.is_empty(), "{:?}", scores.issues);
        let issues = check(&ds, &scores, 0.0);
        assert_eq!(
            messages(&issues),
            ["labelled `cat`, but the model sees `dog` (confidence 0.97, and 0.02 for `cat`)"]
        );
        assert_eq!(
            (issues[0].rule, issues[0].item),
            (Rule::WrongClass, Some(1))
        );
        assert!(check(&ds, &scores, 0.98).is_empty(), "--pred-conf");
    }

    #[test]
    fn the_least_likely_label_comes_first() {
        assert!(rank(0.9, 0.001) > rank(0.99, 0.01));
        assert!(rank(0.99, 0.0) > rank(0.9, 0.0));
        assert_eq!(rank(0.5, 0.5), 0);
    }

    #[test]
    fn how_sure_the_model_must_be_depends_on_the_class() {
        // The model is 0.95 sure about dogs on average, and 0.55 about foxes.
        let ds = dataset(&[
            "dog/1.jpg",
            "dog/2.jpg",
            "fox/3.jpg",
            "fox/4.jpg",
            "cat/5.jpg",
            "cat/6.jpg",
        ]);
        let text = "image,cat,dog,fox\n1.jpg,0,0.95,0.05\n2.jpg,0.05,0.95,0\n\
                    3.jpg,0.4,0.05,0.55\n4.jpg,0.45,0,0.55\n\
                    5.jpg,0.02,0.7,0.28\n6.jpg,0.04,0.36,0.6\n";
        let issues = check(&ds, &csv(&ds, "class-sure", text).unwrap(), 0.5);
        // 0.7 is little for a dog, and 0.6 is much for a fox.
        assert_eq!(issues.len(), 1, "{issues:?}");
        assert_eq!(issues[0].item, Some(5));
    }

    #[test]
    fn an_image_that_could_be_either_is_not_reported() {
        let ds = dataset(&["cat/1.jpg", "dog/2.jpg"]);
        let found = |name, row: &str| {
            let text = format!("image,cat,dog\n{row}\n2.jpg,0.4,0.6\n");
            check(&ds, &csv(&ds, name, &text).unwrap(), 0.5).len()
        };
        assert_eq!(found("either", "1.jpg,0.3,0.7"), 0);
        assert_eq!(found("ten-times", "1.jpg,0.09,0.91"), 1);
    }

    #[test]
    fn rows_with_one_class_each_are_read() {
        let ds = dataset(&["cat/1.jpg", "dog/2.jpg", "dog/3.jpg"]);
        // In any column order, with quotes, and the class by name or number.
        let text = "confidence,label,file\n0.9,cat,\"cat/1.jpg\"\n0.1,1,cat/1.jpg\n\
                    0.95,cat,2\n0.9,dog,3.jpg\n0.5,wolf,3.jpg\n0.9,cat,9.jpg\n";
        let scores = csv(&ds, "long", text).unwrap();
        assert_eq!(scores.by_item[&0], HashMap::from([(0, 0.9), (1, 0.1)]));
        assert_eq!(
            messages(&scores.issues),
            [
                "1 image (`9.jpg`) in the predictions not found in the dataset; their predictions are ignored",
                "ignoring predictions of 1 class (`wolf`) that the dataset does not have",
            ]
        );
        assert_eq!(check(&ds, &scores, 0.5).len(), 1);
    }

    #[test]
    fn images_are_found_by_the_end_of_their_path() {
        let ds = dataset(&[
            "train/cat/1.jpg",
            "val/cat/1.jpg",
            "val/dog/1.jpg",
            "val/dog/2.jpg",
        ]);
        let mut r = Reader::new(&ds);
        assert_eq!(r.find("val/cat/1.jpg"), Some(1));
        assert_eq!(r.find("/content/pets/val/dog/1.jpg"), Some(2));
        assert_eq!(r.find(r"C:\pets\val\dog\2.jpg"), Some(3));
        assert_eq!(r.find("2.jpg"), Some(3));
        assert_eq!(r.find("2"), Some(3));
        // Two images, or an image of another folder.
        assert_eq!(r.find("cat/1.jpg"), None);
        assert_eq!(r.find("fox/2.jpg"), None);
        assert_eq!((r.ambiguous.len(), r.unmatched.len()), (1, 1));
    }

    #[test]
    fn unusable_files_are_explained() {
        let ds = dataset(&["cat/1.jpg", "dog/2.jpg"]);
        let error = |name, text| csv(&ds, name, text).unwrap_err().to_string();
        let found = error("logits", "image,cat,dog\n1.jpg,5.2,-3\n");
        assert!(
            found.contains("line 2: `5.2` is not a probability"),
            "{found}"
        );
        let found = error("no-header", "1.jpg,0.9,0.1\n");
        assert!(
            found.contains("the first line must name the columns"),
            "{found}"
        );
        let found = error("no-class", "image,a,b\n1.jpg,0.9,0.1\n");
        assert!(
            found.contains("no column is named after a class"),
            "{found}"
        );
        let found = error("other", "image,cat,dog\nx.jpg,0.9,0.1\n");
        assert!(found.contains("not found: 1 image (`x.jpg`)"), "{found}");
    }

    #[test]
    fn a_class_the_model_does_not_know_is_not_checked() {
        let ds = dataset(&["cat/1.jpg", "dog/2.jpg", "fox/3.jpg"]);
        let text = "image,cat,dog,fold\n1.jpg,1,0,0\n2.jpg,0,1,0\n3.jpg,1,0,1\n";
        let scores = csv(&ds, "unknown", text).unwrap();
        assert_eq!(
            messages(&scores.issues),
            ["ignoring 1 column (`fold`) not named after a class of the dataset"]
        );
        assert_eq!(
            messages(&check(&ds, &scores, 0.5)),
            ["the model never predicts `fox`, so it did not check 1 image with that label"]
        );
    }

    #[test]
    fn classes_in_another_order_are_noticed() {
        let images: Vec<String> = (0..20)
            .map(|i| format!("{}/{i}.jpg", ["cat", "dog"][i % 2]))
            .collect();
        let ds = dataset(&images.iter().map(String::as_str).collect::<Vec<_>>());
        let mut text = String::from("image,dog,cat\n");
        for (i, _) in images.iter().enumerate() {
            text += &format!("{i}.jpg,{},{}\n", 1 - i % 2, i % 2);
        }
        let issues = check(&ds, &csv(&ds, "order", &text).unwrap(), 0.5);
        let last = issues.last().unwrap();
        assert_eq!(last.rule, Rule::UnusablePrediction);
        assert!(
            last.message
                .contains("agrees with the labels of only 0 of 20 images"),
            "{}",
            last.message
        );
    }
}
