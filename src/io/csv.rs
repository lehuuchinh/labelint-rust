//! Classification datasets with labels in a CSV file (Kaggle layout).
//!
//! Expected layout: a `.csv` file with an image column (`image`, `filename`,
//! `file`, `path`, or `id`) and a class column (`label`, `class`, `category`,
//! or `target`), next to an image folder (by default named like the CSV file,
//! e.g. `train.csv` -> `train/`, or overridden with `--images`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::{LoadOptions, extension, files_with_extension, parent_dir};
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{Class, Dataset, Format, IMAGE_EXTENSIONS, Item, display_path, is_image};
use crate::rules::{Issue, Rule};

const IMAGE_COLS: &[&str] = &["image", "filename", "file", "path", "id"];
const LABEL_COLS: &[&str] = &["label", "class", "category", "target"];

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let csv_path = if path.is_file() {
        path.to_path_buf()
    } else {
        let mut files: Vec<PathBuf> = files_with_extension(path, "csv").collect();
        files.sort();
        super::only_file(path, files, "CSV label file")?
    };

    let base_dir = parent_dir(&csv_path);
    let stem = csv_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let images_dir = match &opts.images_dir {
        Some(dir) => dir.clone(),
        None => {
            let named = base_dir.join(&stem);
            if named.is_dir() {
                named
            } else if base_dir.join("images").is_dir() {
                base_dir.join("images")
            } else {
                named
            }
        }
    };

    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(&csv_path)
        .map_err(|e| Error::Invalid(format!("cannot read `{}`: {e}", csv_path.display())))?;

    let headers = reader
        .headers()
        .map_err(|e| {
            Error::Invalid(format!(
                "cannot read CSV headers in `{}`: {e}",
                csv_path.display()
            ))
        })?
        .clone();

    let img_col = find_column(&headers, IMAGE_COLS).ok_or_else(|| {
        Error::Invalid(format!(
            "`{}` has no image column (expected one of: {})",
            csv_path.display(),
            IMAGE_COLS.join(", ")
        ))
    })?;
    let label_col = find_column(&headers, LABEL_COLS).ok_or_else(|| {
        Error::Invalid(format!(
            "`{}` has no class column (expected one of: {})",
            csv_path.display(),
            LABEL_COLS.join(", ")
        ))
    })?;

    let disp = display_path(&csv_path);
    let mut ds = Dataset::new(Format::Csv, base_dir.clone());
    let mut row_labels: Vec<Option<Vec<String>>> = Vec::new();
    let mut all_labels = BTreeSet::new();
    let mut seen_paths: HashMap<PathBuf, usize> = HashMap::new();
    let mut listed_images: HashSet<PathBuf> = HashSet::new();

    for (idx, result) in reader.records().enumerate() {
        let line = idx + 2;
        let record = match result {
            Ok(r) => r,
            Err(e) => {
                ds.issues.push(
                    Issue::new(Rule::ParseError, format!("invalid CSV row: {e}"))
                        .at(&disp, Some(line)),
                );
                continue;
            }
        };
        let img_val = record.get(img_col).unwrap_or("").trim();
        if img_val.is_empty() {
            ds.issues.push(
                Issue::new(Rule::ParseError, "row has an empty image cell").at(&disp, Some(line)),
            );
            continue;
        }
        let label_val = record.get(label_col).unwrap_or("").trim();
        let labels: Vec<String> = label_val.split_whitespace().map(str::to_string).collect();
        for l in &labels {
            all_labels.insert(l.clone());
        }

        let (image_path, exists) = resolve_image(&images_dir, &base_dir, img_val);
        let key = if exists {
            image_path
                .canonicalize()
                .unwrap_or_else(|_| image_path.clone())
        } else {
            image_path.clone()
        };
        if let Some(&first_line) = seen_paths.get(&key) {
            ds.issues.push(
                Issue::new(
                    Rule::DuplicateImage,
                    format!("image `{img_val}` is listed twice (first on line {first_line})"),
                )
                .at(&disp, Some(line)),
            );
        } else {
            seen_paths.insert(key.clone(), line);
        }
        if exists {
            listed_images.insert(key);
        }

        let item_idx = ds.items.len();
        if !exists {
            ds.issues.push(
                Issue::new(
                    Rule::MissingImage,
                    format!("image `{}` does not exist", display_path(&image_path)),
                )
                .at(&disp, Some(line))
                .on(item_idx),
            );
        }

        ds.items.push(Item {
            rel_name: img_val.to_string(),
            image_path,
            label_path: Some(csv_path.clone()),
            image_exists: exists,
            image_unresolved: !exists,
            ..Item::default()
        });
        row_labels.push(Some(labels));
    }

    let fixed_classes = match &opts.classes_file {
        Some(f) => Some(super::read_class_names(f)?),
        None => None,
    };
    let class_names: Vec<String> = match fixed_classes {
        Some(list) => list,
        None => all_labels.into_iter().collect(),
    };
    let class_ids: HashMap<&str, i64> = class_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i64))
        .collect();

    for (item, maybe_labels) in ds.items.iter_mut().zip(row_labels) {
        if let Some(labels) = maybe_labels {
            for name in labels {
                if let Some(&id) = class_ids.get(name.as_str()) {
                    item.labels.push(id);
                }
            }
        }
    }

    ds.classes = class_names
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;

    if images_dir.is_dir() {
        for file in walk_files(&images_dir) {
            if !is_image(&file) {
                continue;
            }
            let key = file.canonicalize().unwrap_or_else(|_| file.clone());
            if listed_images.contains(&key) {
                continue;
            }
            let rel_name = file
                .strip_prefix(&images_dir)
                .map(display_path)
                .unwrap_or_else(|_| display_path(&file));
            ds.items.push(Item {
                rel_name,
                image_path: file,
                label_path: Some(csv_path.clone()),
                image_exists: true,
                label_missing: true,
                ..Item::default()
            });
        }
    }

    let _ = extension(&csv_path);
    Ok(ds)
}

fn find_column(headers: &csv::StringRecord, candidates: &[&str]) -> Option<usize> {
    for &cand in candidates {
        if let Some(pos) = headers
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(cand))
        {
            return Some(pos);
        }
    }
    None
}

fn resolve_image(images_dir: &Path, base_dir: &Path, img_val: &str) -> (PathBuf, bool) {
    let rel = Path::new(img_val);
    let mut candidates = Vec::new();
    if rel.extension().is_some() {
        candidates.push(images_dir.join(rel));
        candidates.push(base_dir.join(rel));
        if let Some(name) = rel.file_name() {
            candidates.push(images_dir.join(name));
        }
    } else {
        for ext in IMAGE_EXTENSIONS {
            candidates.push(images_dir.join(format!("{img_val}.{ext}")));
        }
        candidates.push(images_dir.join(rel));
    }
    match candidates.iter().find(|c| c.is_file()) {
        Some(found) => (found.clone(), true),
        None => (candidates.swap_remove(0), false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("labelint_csv_{name}_{}_{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn loads_csv_with_multi_label_and_reports_missing_and_duplicates() {
        let dir = TempDir::new("basic");
        let train_dir = dir.path().join("train");
        fs::create_dir_all(&train_dir).unwrap();
        fs::write(train_dir.join("0001.jpg"), b"img1").unwrap();
        fs::write(train_dir.join("0002.jpg"), b"img2").unwrap();
        fs::write(train_dir.join("unlisted.jpg"), b"img3").unwrap();

        let csv_path = dir.path().join("train.csv");
        fs::write(
            &csv_path,
            "filename,target\n0001.jpg,cat dog\n0002.jpg,dog\n0001.jpg,cat\nmissing.jpg,cat\n",
        )
        .unwrap();

        let ds = load(&csv_path, &LoadOptions::default()).unwrap();
        assert_eq!(ds.format, Format::Csv);
        assert!(ds.format.is_classification());
        assert_eq!(
            ds.classes
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            vec!["cat", "dog"]
        );
        // 4 CSV rows + 1 unlisted image
        assert_eq!(ds.items.len(), 5);
        assert_eq!(ds.items[0].labels, vec![0, 1]);
        assert_eq!(ds.items[1].labels, vec![1]);
        assert!(ds.items[4].label_missing);

        let rules: Vec<Rule> = ds.issues.iter().map(|i| i.rule).collect();
        assert!(rules.contains(&Rule::DuplicateImage), "{rules:?}");
        assert!(rules.contains(&Rule::MissingImage), "{rules:?}");
        let missing_img = ds
            .issues
            .iter()
            .find(|i| i.rule == Rule::MissingImage)
            .unwrap();
        assert_eq!(missing_img.line, Some(5));
    }

    #[test]
    fn resolves_id_without_extension_and_custom_images_dir() {
        let dir = TempDir::new("id_col");
        let imgs = dir.path().join("custom_imgs");
        fs::create_dir_all(&imgs).unwrap();
        fs::write(imgs.join("abc.png"), b"img").unwrap();

        let csv_path = dir.path().join("labels.csv");
        fs::write(&csv_path, "id,label\nabc,bird\n").unwrap();

        let ds = load(
            &csv_path,
            &LoadOptions {
                images_dir: Some(imgs),
                ..LoadOptions::default()
            },
        )
        .unwrap();
        assert_eq!(ds.items.len(), 1);
        assert!(ds.items[0].image_exists);
        assert_eq!(ds.items[0].labels, vec![0]);
    }
}
