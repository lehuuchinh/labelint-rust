//! Image classification datasets stored as one folder per class.
//!
//! This is the layout of torchvision's `ImageFolder` and of Ultralytics'
//! classify task: `<root>/<split>/<class>/.../image.jpg`, or
//! `<root>/<class>/.../image.jpg` without splits. Each class folder is read
//! with all its subfolders, as `ImageFolder` does, and class ids are the
//! positions of the folder names in sorted order.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::LoadOptions;
use crate::error::{Error, Result};
use crate::fsutil::walk_files;
use crate::model::{Class, Dataset, Format, Item, display_path, is_image};
use crate::rules::{Issue, Rule};

/// Folder names read as splits, in the order splits are listed.
pub(crate) const SPLIT_NAMES: [&str; 5] = ["train", "val", "valid", "validation", "test"];

/// Folders that mark a detection dataset (`images/` next to `labels/`).
const DETECTION_DIRS: [&str; 2] = ["images", "labels"];

/// Files that mark a detection dataset.
const DATASET_FILES: [&str; 2] = ["data.yaml", "data.yml"];

/// Inside a class folder: folders (lowercase) of a detection dataset, such as
/// one unpacked into a wrapper folder (`coco8/labels/`, `BCCD/Annotations/`).
/// Not `images/`: Tiny ImageNet keeps `<class>/images/`.
const MARKER_DIRS: [&str; 3] = ["labels", "annotations", "jpegimages"];

/// Entries read per folder when looking for markers, to stay fast on large
/// class folders.
const MARKER_SCAN: usize = 500;

/// Extensions torchvision's `ImageFolder` loads (case-insensitive).
const TORCHVISION_EXTENSIONS: [&str; 9] = [
    "jpg", "jpeg", "png", "ppm", "bmp", "pgm", "tif", "tiff", "webp",
];

/// Picture extensions that torchvision skips and `is_image` does not list.
const EXTRA_PICTURE_EXTENSIONS: [&str; 4] = ["gif", "avif", "heif", "jfif"];

/// Whether torchvision's `ImageFolder` loads `path`.
fn torchvision_loads(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| TORCHVISION_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Returns the lowercase extension if `path` is a picture file that
/// torchvision's `ImageFolder` skips.
fn ignored_picture_ext(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if TORCHVISION_EXTENSIONS.contains(&ext.as_str()) {
        return None;
    }
    if is_image(path) || EXTRA_PICTURE_EXTENSIONS.contains(&ext.as_str()) {
        Some(ext)
    } else {
        None
    }
}

/// Whether `root` is Tiny ImageNet: class folders in `train/` and a
/// `val/val_annotations.txt` that names the class of each image of `val/`.
pub(crate) fn is_tiny_imagenet(root: &Path) -> bool {
    let train = root.join("train");
    if !train.is_dir() || !root.join("val").join("val_annotations.txt").is_file() {
        return false;
    }
    let classes = subdirs(&train)
        .into_iter()
        .filter(|dir| has_image(dir, 3))
        .count();
    classes >= 2
}

/// Adds the images of `val/` of a Tiny ImageNet dataset: the class of each one
/// is the second column of `val/val_annotations.txt`, and the classes are the
/// folders of `train/`. A row whose image does not exist or whose class is not
/// one of them is reported on its line, and an image of `val/images/` that no
/// row names is an image without a class.
fn add_tiny_imagenet_val(root: &Path, ds: &mut Dataset, names: &BTreeSet<String>) -> Result<()> {
    let val = root.join("val");
    let images_dir = val.join("images");
    let annotations = val.join("val_annotations.txt");
    let text = fs::read_to_string(&annotations).map_err(|e| Error::io(&annotations, e))?;
    let disp = display_path(&annotations);
    let mut listed = BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        let mut cols = line.split('\t');
        let (Some(image), Some(class)) = (cols.next(), cols.next()) else {
            continue;
        };
        let (image, class) = (image.trim(), class.trim());
        if image.is_empty() {
            continue;
        }
        let line = Some(i + 1);
        let in_images = images_dir.join(image);
        let path = if in_images.is_file() {
            in_images
        } else {
            val.join(image)
        };
        let exists = path.is_file();
        if exists {
            listed.insert(path.clone());
        } else {
            ds.issues.push(
                Issue::new(
                    Rule::MissingImage,
                    format!("image `{}` does not exist", display_path(&path)),
                )
                .at(&disp, line),
            );
        }
        let id = names.iter().position(|n| n == class).map(|i| i as i64);
        if class.is_empty() {
            ds.issues.push(
                Issue::new(Rule::MissingLabel, format!("image `{image}` has no class"))
                    .at(&disp, line),
            );
        } else if id.is_none() {
            ds.issues.push(
                Issue::new(
                    Rule::ClassOutOfRange,
                    format!("class `{class}` is not a class folder of `train/`"),
                )
                .at(&disp, line),
            );
        }
        // split --out copies an image of a class-folder dataset to its
        // rel_name, so name the class folder it belongs in.
        let file = path.file_name().map(PathBuf::from).unwrap_or_default();
        let rel_name = if class.is_empty() {
            display_path(&file)
        } else {
            format!("{class}/{}", display_path(&file))
        };
        ds.items.push(Item {
            split: String::from("val"),
            rel_name,
            image_path: path,
            image_exists: exists,
            // Reported above, with the line.
            image_unresolved: !exists,
            label_path: Some(annotations.clone()),
            label_missing: class.is_empty(),
            labels: id.into_iter().collect(),
            ..Item::default()
        });
    }
    for path in walk_files(&images_dir) {
        if is_image(&path) && !listed.contains(&path) {
            let rel = path.strip_prefix(&val).unwrap_or(&path);
            ds.items.push(Item {
                split: String::from("val"),
                rel_name: display_path(rel),
                image_path: path,
                image_exists: true,
                label_path: Some(annotations.clone()),
                label_missing: true,
                ..Item::default()
            });
        }
    }
    Ok(())
}

pub(crate) fn load(root: &Path, opts: &LoadOptions) -> Result<Dataset> {
    if opts.classes_file.is_some() {
        return Err(Error::Invalid(String::from(
            "--classes is not used with class folders: the class names are the folder names",
        )));
    }
    if !root.is_dir() {
        return Err(Error::Invalid(format!(
            "`{}` is not a directory; a classification dataset is a folder of class folders",
            root.display()
        )));
    }
    let tiny = is_tiny_imagenet(root);
    // Tiny ImageNet: `train/` holds the class folders; the classes of `val/`
    // are in `val/val_annotations.txt`, and `test/` has no known classes.
    let splits = if tiny {
        vec![(String::from("train"), root.join("train"))]
    } else {
        split_dirs(root)
    };
    let mut names = BTreeSet::new();
    let mut per_split: Vec<(String, PathBuf, BTreeSet<String>)> = Vec::new();
    for (split, dir) in &splits {
        let mut set = BTreeSet::new();
        for class_dir in subdirs(dir) {
            let name = dir_name(&class_dir);
            names.insert(name.clone());
            set.insert(name);
        }
        per_split.push((split.clone(), dir.clone(), set));
    }
    let mut ds = Dataset::new(Format::ImageFolder, root.to_path_buf());
    ds.classes = names
        .iter()
        .enumerate()
        .map(|(i, name)| Class {
            id: i as i64,
            name: name.clone(),
        })
        .collect();
    ds.classes_known = true;
    let id_of = |name: &str| names.iter().position(|n| n == name).map(|i| i as i64);

    // torchvision numbers the classes of each split on its own, from the
    // sorted folder names, so a split whose class folders differ from the
    // training split gets shifted ids. Without a train split, the first
    // split is the reference.
    if let Some((reference, _, reference_names)) = per_split
        .iter()
        .find(|(split, _, _)| split.eq_ignore_ascii_case("train"))
        .or(per_split.first())
    {
        let reference = reference.clone();
        let reference_names = reference_names.clone();
        for (split, dir, set) in &per_split {
            if split.eq_ignore_ascii_case(&reference) {
                continue;
            }
            // Names the first class after a missing or extra folder that both
            // splits have and that gets another id. A missing folder lowers
            // the ids after it and an extra one raises them; another folder
            // before the class can make up for it, and then nothing shifts.
            let position = |names: &BTreeSet<String>, name: &str| {
                names.iter().position(|n| n == name).unwrap_or(0)
            };
            let shift_after = |folder: &str| {
                reference_names
                    .iter()
                    .skip_while(|name| name.as_str() <= folder)
                    .filter(|name| set.contains(*name))
                    .map(|name| (name, position(set, name), position(&reference_names, name)))
                    .find(|(_, here, there)| here != there)
                    .map(|(next, here, there)| {
                        format!(", so torchvision numbers `{next}` {here} there and {there} in `{reference}`")
                    })
                    .unwrap_or_default()
            };
            for missing in reference_names.difference(set) {
                let message = format!(
                    "split `{split}` has no folder for class `{missing}`{}",
                    shift_after(missing)
                );
                ds.issues
                    .push(Issue::new(Rule::ClassFoldersDiffer, message).file(display_path(dir)));
            }
            for extra in set.difference(&reference_names) {
                let mut message = format!(
                    "split `{split}` has a class `{extra}` that `{reference}` does not have{}",
                    shift_after(extra)
                );
                if let Some(similar) = reference_names
                    .iter()
                    .find(|name| name.trim().eq_ignore_ascii_case(extra.trim()))
                {
                    let how = if similar.eq_ignore_ascii_case(extra) {
                        "only by case"
                    } else if similar.trim() == extra.trim() {
                        "only by surrounding spaces"
                    } else {
                        "only by case and surrounding spaces"
                    };
                    message.push_str(&format!(
                        "; `{extra}` differs from `{similar}` {how}, but torchvision treats them as two classes"
                    ));
                }
                ds.issues.push(
                    Issue::new(Rule::ClassFoldersDiffer, message)
                        .file(display_path(&dir.join(extra))),
                );
            }
        }
    }
    // Hidden folders are classes for torchvision's ImageFolder, even though
    // labelint skips them: warn about each one.
    for (_, dir) in &splits {
        for hidden in hidden_subdirs(dir) {
            ds.issues.push(
                Issue::new(
                    Rule::HiddenClassFolder,
                    format!(
                        "hidden folder `{}` is a class for torchvision's ImageFolder; delete it or move it out",
                        dir_name(&hidden)
                    ),
                )
                .file(display_path(&hidden)),
            );
        }
    }

    for (split, dir) in &splits {
        for path in direct_files(dir).filter(|p| is_image(p)) {
            // `ImageFolder` reads only files inside a class folder.
            ds.items.push(Item {
                split: split.clone(),
                rel_name: dir_name(&path),
                image_path: path,
                image_exists: true,
                label_missing: true,
                ..Item::default()
            });
        }
        for class_dir in subdirs(dir) {
            let id = id_of(&dir_name(&class_dir));
            let files = walk_files(&class_dir);
            for path in &files {
                if let Some(ext) = ignored_picture_ext(path) {
                    ds.issues.push(
                        Issue::new(
                            Rule::IgnoredImageFile,
                            format!(
                                "torchvision's ImageFolder skips `.{ext}` files; convert it to JPEG or PNG"
                            ),
                        )
                        .file(display_path(path)),
                    );
                }
            }
            // torchvision refuses a split with a class folder it finds no
            // file to load in, even when the folder holds pictures it skips.
            let loadable = files.iter().any(|p| torchvision_loads(p));
            let images: Vec<PathBuf> = files.into_iter().filter(|p| is_image(p)).collect();
            if !loadable {
                let rel = class_dir.strip_prefix(root).unwrap_or(&class_dir);
                let what = if images.is_empty() {
                    "has no images"
                } else {
                    "has only images that torchvision's ImageFolder skips"
                };
                ds.issues.push(
                    Issue::new(
                        Rule::EmptyClassFolder,
                        format!(
                            "class folder `{}` {what}; torchvision's ImageFolder refuses to load this split",
                            display_path(rel)
                        ),
                    )
                    .file(display_path(&class_dir)),
                );
            }
            for path in images {
                let rel = path.strip_prefix(dir).unwrap_or(&path);
                ds.items.push(Item {
                    split: split.clone(),
                    rel_name: display_path(rel),
                    image_path: path.clone(),
                    image_exists: true,
                    labels: id.into_iter().collect(),
                    ..Item::default()
                });
            }
        }
    }
    if tiny {
        add_tiny_imagenet_val(root, &mut ds, &names)?;
    }
    if ds.items.iter().all(|i| i.labels.is_empty()) {
        return Err(Error::Invalid(format!(
            "no images in class folders under `{}`; expected `<class>/<image>` or `<split>/<class>/<image>`",
            root.display()
        )));
    }
    Ok(ds)
}

/// Whether `root` is laid out as class folders: some folder inside it (or
/// inside a split folder) holds images, and nothing marks it as a detection
/// dataset. A folder that holds a dataset of its own (`coco8/images/...`) is
/// not a class.
pub(crate) fn looks_like(root: &Path) -> bool {
    let splits = split_dirs(root);
    let marked = |dir: &Path| {
        DETECTION_DIRS.iter().any(|d| dir.join(d).is_dir())
            || DATASET_FILES.iter().any(|f| dir.join(f).is_file())
    };
    if marked(root) || splits.iter().any(|(_, dir)| marked(dir)) {
        return false;
    }
    let class_dirs: Vec<PathBuf> = splits
        .iter()
        .flat_map(|(_, dir)| subdirs(dir))
        .filter(|dir| has_image(dir, 3))
        .collect();
    // Classification needs two classes; one folder of images is more likely
    // a wrapper around some other dataset.
    let names: BTreeSet<String> = class_dirs.iter().map(|d| dir_name(d)).collect();
    names.len() >= 2 && !class_dirs.iter().any(|dir| has_marker(dir, 2))
}

/// Whether `dir`, or a folder at most `depth` levels below it, holds files of
/// a detection dataset: a [`MARKER_DIRS`] folder, a `data.yaml`, or `.xml` or
/// `.json` annotations.
fn has_marker(dir: &Path, depth: usize) -> bool {
    let Ok(read) = fs::read_dir(dir) else {
        return false;
    };
    let mut later = Vec::new();
    for entry in read.flatten().take(MARKER_SCAN) {
        let name = entry.file_name().to_string_lossy().to_lowercase();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if MARKER_DIRS.contains(&name.as_str()) {
                return true;
            }
            if depth > 0 && !name.starts_with('.') {
                later.push(entry.path());
            }
        } else if DATASET_FILES.contains(&name.as_str())
            || name.ends_with(".xml")
            || name.ends_with(".json")
        {
            return true;
        }
    }
    later.iter().any(|d| has_marker(d, depth - 1))
}

/// The folders that hold class folders, with their split names: the split
/// folders when there are any, else the root with an empty split name.
fn split_dirs(root: &Path) -> Vec<(String, PathBuf)> {
    let mut found: Vec<(usize, String, PathBuf)> = subdirs(root)
        .into_iter()
        .filter_map(|dir| {
            let name = dir_name(&dir);
            let rank = SPLIT_NAMES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(&name))?;
            Some((rank, name, dir))
        })
        .collect();
    if found.is_empty() {
        return vec![(String::new(), root.to_path_buf())];
    }
    found.sort();
    found
        .into_iter()
        .map(|(_, name, dir)| (name, dir))
        .collect()
}

/// Subfolders of `dir`, sorted, without hidden ones (`.git`, `.ipynb_checkpoints`).
fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = entries(dir)
        .filter(|p| p.is_dir() && !dir_name(p).starts_with('.'))
        .collect();
    out.sort();
    out
}

/// Hidden subfolders of `dir`, sorted: `.ipynb_checkpoints` and friends.
/// They are not class folders for labelint, but torchvision's `ImageFolder`
/// reads them as classes.
fn hidden_subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = entries(dir)
        .filter(|p| p.is_dir() && dir_name(p).starts_with('.'))
        .collect();
    out.sort();
    out
}

/// Files directly in `dir`, sorted.
fn direct_files(dir: &Path) -> impl Iterator<Item = PathBuf> {
    let mut out: Vec<PathBuf> = entries(dir).filter(|p| p.is_file()).collect();
    out.sort();
    out.into_iter()
}

fn entries(dir: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
}

/// Whether `dir` has an image at most `depth` folders down. Stops at the first.
fn has_image(dir: &Path, depth: usize) -> bool {
    let mut later = Vec::new();
    for path in entries(dir) {
        if path.is_file() && is_image(&path) {
            return true;
        }
        if depth > 0 && path.is_dir() {
            later.push(path);
        }
    }
    later.iter().any(|d| has_image(d, depth - 1))
}

fn dir_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tmp(PathBuf);

    impl Tmp {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("labelint-folder-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Tmp(dir)
        }

        fn touch(&self, rel: &str) {
            let p = self.0.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"x").unwrap();
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn reads_splits_and_class_folders() {
        let t = Tmp::new("splits");
        for f in [
            "train/dog/a.jpg",
            "train/cat/b.png",
            "train/cat/more/c.jpg",
            "train/cat/notes.txt",
            "val/cat/d.jpg",
            "val/e.jpg",
            "train/.ipynb_checkpoints/x.jpg",
        ] {
            t.touch(f);
        }
        assert!(looks_like(&t.0));
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.format, Format::ImageFolder);
        let names: Vec<&str> = ds.classes.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["cat", "dog"]);
        assert_eq!(ds.splits(), ["train", "val"]);
        let got: Vec<(String, String, Vec<i64>, bool)> = ds
            .items
            .iter()
            .map(|i| {
                (
                    i.split.clone(),
                    i.rel_name.clone(),
                    i.labels.clone(),
                    i.label_missing,
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("train".into(), "cat/b.png".into(), vec![0], false),
                ("train".into(), "cat/more/c.jpg".into(), vec![0], false),
                ("train".into(), "dog/a.jpg".into(), vec![1], false),
                ("val".into(), "e.jpg".into(), vec![], true),
                ("val".into(), "cat/d.jpg".into(), vec![0], false),
            ]
        );
    }

    #[test]
    fn reads_class_folders_without_splits() {
        let t = Tmp::new("flat");
        t.touch("bird/1.jpg");
        t.touch("fish/2.JPEG");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.splits(), [""]);
        assert_eq!(ds.items.len(), 2);
        assert_eq!(ds.items[1].labels, [1]);
    }

    #[test]
    fn detection_layouts_are_not_class_folders() {
        let t = Tmp::new("yolo");
        t.touch("images/train/a.jpg");
        t.touch("labels/train/a.txt");
        assert!(!looks_like(&t.0));

        let t = Tmp::new("roboflow");
        t.touch("train/images/a.jpg");
        t.touch("train/labels/a.txt");
        assert!(!looks_like(&t.0));

        let t = Tmp::new("flat-images");
        t.touch("a.jpg");
        t.touch("a.txt");
        assert!(!looks_like(&t.0));

        // A YOLO dataset inside a wrapper folder, as Ultralytics' zips unpack.
        let t = Tmp::new("wrapped");
        t.touch("coco8/data.yaml");
        t.touch("coco8/images/train/a.jpg");
        assert!(!looks_like(&t.0));
        let t = Tmp::new("wrapped-no-yaml");
        t.touch("dota8/images/train/a.jpg");
        t.touch("dota8/labels/train/a.txt");
        assert!(!looks_like(&t.0));

        // A folder of datasets, one of them Pascal VOC.
        let t = Tmp::new("datasets");
        t.touch("bccd/BCCD/Annotations/a.xml");
        t.touch("bccd/BCCD/JPEGImages/a.jpg");
        t.touch("bccd/example.jpg");
        t.touch("other/x.jpg");
        assert!(!looks_like(&t.0));

        // One class folder is not enough to guess classification.
        let t = Tmp::new("one-class");
        t.touch("photos/a.jpg");
        assert!(!looks_like(&t.0));
    }

    #[test]
    fn class_folders_may_hold_image_subfolders() {
        // Tiny ImageNet: `<class>/images/*.JPEG` next to a box list.
        let t = Tmp::new("tiny");
        t.touch("train/n01/images/a.JPEG");
        t.touch("train/n01/n01_boxes.txt");
        t.touch("train/n02/images/b.JPEG");
        assert!(looks_like(&t.0));
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.items[0].rel_name, "n01/images/a.JPEG");
    }

    #[test]
    fn reads_tiny_imagenet_layout() {
        let t = Tmp::new("tiny-imagenet");
        t.touch("train/n01/images/n01_0.JPEG");
        t.touch("train/n01/n01_boxes.txt");
        t.touch("train/n02/images/n02_0.JPEG");
        t.touch("train/n02/n02_boxes.txt");
        t.touch("val/images/val_0.JPEG");
        t.touch("val/images/val_1.JPEG");
        fs::write(
            t.0.join("val/val_annotations.txt"),
            "val_0.JPEG\tn02\t0\t1\t2\t3\nval_1.JPEG\tn01\t4\t5\t6\t7\n",
        )
        .unwrap();
        t.touch("test/images/test_0.JPEG");
        t.touch("wnids.txt");

        assert_eq!(crate::io::detect_format(&t.0).unwrap(), Format::ImageFolder);
        let ds = crate::io::load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.format, Format::ImageFolder);
        let names: Vec<&str> = ds.classes.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["n01", "n02"]);
        assert_eq!(ds.splits(), ["train", "val"]);
        let mut got: Vec<(String, String, Vec<i64>)> = ds
            .items
            .iter()
            .map(|i| (i.split.clone(), i.rel_name.clone(), i.labels.clone()))
            .collect();
        got.sort();
        assert_eq!(
            got,
            [
                ("train".into(), "n01/images/n01_0.JPEG".into(), vec![0]),
                ("train".into(), "n02/images/n02_0.JPEG".into(), vec![1]),
                ("val".into(), "n01/val_1.JPEG".into(), vec![0]),
                ("val".into(), "n02/val_0.JPEG".into(), vec![1]),
            ]
        );
    }

    #[test]
    fn tiny_imagenet_val_mistakes_are_reported_on_their_lines() {
        let t = Tmp::new("tiny-imagenet-mistakes");
        t.touch("train/n01/images/n01_0.JPEG");
        t.touch("train/n02/images/n02_0.JPEG");
        t.touch("train/.ipynb_checkpoints/x.JPEG");
        fs::create_dir_all(t.0.join("train/n03")).unwrap();
        t.touch("val/images/val_0.JPEG");
        t.touch("val/images/val_1.JPEG");
        t.touch("val/images/val_2.JPEG");
        fs::write(
            t.0.join("val/val_annotations.txt"),
            "val_0.JPEG\tn02\t0\t1\t2\t3\nval_1.JPEG\tn09\t4\t5\t6\t7\nval_9.JPEG\tn01\t0\t0\t1\t1\n",
        )
        .unwrap();

        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let names: Vec<&str> = ds.classes.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["n01", "n02", "n03"]);
        let mut found: Vec<(Rule, Option<usize>, Option<String>)> = ds
            .issues
            .iter()
            .map(|i| (i.rule, i.line, i.file.clone()))
            .collect();
        found.sort_by_key(|f| format!("{f:?}"));
        let rules: Vec<Rule> = found.iter().map(|f| f.0).collect();
        assert!(rules.contains(&Rule::HiddenClassFolder), "{found:?}");
        assert!(rules.contains(&Rule::EmptyClassFolder), "{found:?}");
        let lines: Vec<(Rule, Option<usize>)> = ds
            .issues
            .iter()
            .filter(|i| matches!(i.rule, Rule::ClassOutOfRange | Rule::MissingImage))
            .map(|i| (i.rule, i.line))
            .collect();
        assert_eq!(
            lines,
            [
                (Rule::ClassOutOfRange, Some(2)),
                (Rule::MissingImage, Some(3))
            ]
        );
        // The missing image is left to the loader, which names its line.
        let missing = ds
            .items
            .iter()
            .find(|i| i.rel_name == "n01/val_9.JPEG")
            .unwrap();
        assert!(!missing.image_exists && missing.image_unresolved);
        // val_2.JPEG is in val/images/ but no row names it.
        let unlisted: Vec<(&str, bool)> = ds
            .items
            .iter()
            .filter(|i| i.label_missing)
            .map(|i| (i.rel_name.as_str(), i.labels.is_empty()))
            .collect();
        assert_eq!(unlisted, [("images/val_2.JPEG", true)]);
        let unknown = ds
            .items
            .iter()
            .find(|i| i.rel_name == "n09/val_1.JPEG")
            .unwrap();
        assert!(unknown.labels.is_empty());
    }
    #[test]
    fn no_images_in_class_folders_is_an_error() {
        let t = Tmp::new("empty");
        t.touch("train/cat/readme.md");
        t.touch("train/a.jpg");
        assert!(load(&t.0, &LoadOptions::default()).is_err());
    }

    #[test]
    fn class_folders_differ_between_splits() {
        // val lacks dog, so fox shifts from 2 in train to 1 in val.
        let t = Tmp::new("differ-missing");
        t.touch("train/cat/a.jpg");
        t.touch("train/dog/b.jpg");
        t.touch("train/fox/c.jpg");
        t.touch("val/cat/d.jpg");
        t.touch("val/fox/e.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::ClassFoldersDiffer)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].contains("split `val` has no folder for class `dog`"),
            "{found:?}"
        );
        assert!(
            found[0].contains("numbers `fox` 1 there and 2 in `train`"),
            "{found:?}"
        );

        // val has an extra folder, which sorts before the others, so cat
        // shifts from 0 in train to 1 in val and dog from 1 to 2.
        let t = Tmp::new("differ-extra-shift");
        t.touch("train/cat/a.jpg");
        t.touch("train/dog/b.jpg");
        t.touch("val/Fox/c.jpg");
        t.touch("val/cat/d.jpg");
        t.touch("val/dog/e.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::ClassFoldersDiffer)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(
            found,
            [
                "split `val` has a class `Fox` that `train` does not have, so torchvision numbers `cat` 1 there and 0 in `train`"
            ]
        );

        // A class renamed in one split, only by case: `fox` is missing from
        // val and `Fox` is extra. Both folders in one split would be one
        // folder on a case-insensitive file system.
        let t = Tmp::new("differ-extra");
        t.touch("train/cat/a.jpg");
        t.touch("train/fox/b.jpg");
        t.touch("val/cat/c.jpg");
        t.touch("val/Fox/d.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::ClassFoldersDiffer)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found
                .iter()
                .any(|m| m.contains("split `val` has no folder for class `fox`")),
            "{found:?}"
        );
        assert!(
            found.iter().any(|m| m
                .contains("split `val` has a class `Fox` that `train` does not have")
                && m.contains("differs from `fox` only by case")),
            "{found:?}"
        );

        // val lacks dog but has cow in its place, so fox keeps id 2 and
        // the message claims no shift.
        let t = Tmp::new("differ-swap");
        t.touch("train/cat/a.jpg");
        t.touch("train/dog/b.jpg");
        t.touch("train/fox/c.jpg");
        t.touch("val/cat/d.jpg");
        t.touch("val/cow/e.jpg");
        t.touch("val/fox/f.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::ClassFoldersDiffer)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found.contains(&"split `val` has no folder for class `dog`"),
            "{found:?}"
        );
        assert!(found.iter().all(|m| !m.contains("numbers")), "{found:?}");

        // Without splits there is nothing to compare.
        let t = Tmp::new("differ-flat");
        t.touch("cat/a.jpg");
        t.touch("dog/b.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert!(ds.issues.iter().all(|i| i.rule != Rule::ClassFoldersDiffer));
    }

    #[test]
    fn hidden_folders_are_reported() {
        let t = Tmp::new("hidden");
        t.touch("train/cat/a.jpg");
        t.touch("train/dog/b.jpg");
        t.touch("train/.ipynb_checkpoints/x.jpg");
        t.touch("train/.git/HEAD");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::HiddenClassFolder)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("`.git`"), "{found:?}");
        assert!(found[1].contains("`.ipynb_checkpoints`"), "{found:?}");
        assert!(
            found[1].contains("is a class for torchvision's ImageFolder"),
            "{found:?}"
        );

        // Without splits, a hidden folder in the root is reported too.
        let t = Tmp::new("hidden-flat");
        t.touch("cat/a.jpg");
        t.touch("dog/b.jpg");
        t.touch(".ipynb_checkpoints/x.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.issues.len(), 1);
        assert!(ds.issues[0].message.contains("`.ipynb_checkpoints`"));
    }

    #[test]
    fn empty_class_folders_are_reported() {
        let t = Tmp::new("empty-class");
        t.touch("train/cat/a.jpg");
        // A folder whose files are all non-images counts as empty, even
        // though the class is full in the other split.
        t.touch("train/dog/notes.txt");
        t.touch("val/cat/b.jpg");
        t.touch("val/dog/c.jpg");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::EmptyClassFolder)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].contains("class folder `train/dog` has no images"),
            "{found:?}"
        );
        assert!(found[0].contains("refuses to load this split"), "{found:?}");

        // Without splits, the folder name stands on its own.
        let t = Tmp::new("empty-class-flat");
        t.touch("cat/a.jpg");
        t.touch("dog/readme.md");
        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        assert_eq!(ds.issues.len(), 1);
        assert!(
            ds.issues[0]
                .message
                .contains("class folder `dog` has no images")
        );
    }

    #[test]
    fn a_class_folder_of_skipped_pictures_is_empty() {
        let t = Tmp::new("skipped-only");
        t.touch("train/cat/a.jpg");
        t.touch("train/dog/IMG_0001.HEIC");
        t.touch("train/dog/anim.gif");
        t.touch("train/bird/b.JPEG");
        t.touch("train/bird/c.heic");
        t.touch("val/cat/v.jpg");

        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let empty: Vec<&str> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::EmptyClassFolder)
            .map(|i| i.message.as_str())
            .collect();
        assert_eq!(
            empty,
            [
                "class folder `train/dog` has only images that torchvision's ImageFolder skips; torchvision's ImageFolder refuses to load this split"
            ]
        );
        // The skipped pictures are still read, and each is warned about.
        assert!(ds.items.iter().any(|i| i.rel_name == "dog/IMG_0001.HEIC"));
        let ignored = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::IgnoredImageFile)
            .count();
        assert_eq!(ignored, 3);
    }

    #[test]
    fn ignored_image_files_are_warned() {
        let t = Tmp::new("ignored-img");
        t.touch("train/cat/a.jpg");
        t.touch("train/cat/b.PNG");
        t.touch("train/cat/c.ppm");
        t.touch("train/cat/d.pgm");
        t.touch("train/cat/notes.txt");
        t.touch("train/cat/photo.HEIC");
        t.touch("train/cat/anim.gif");
        t.touch("train/cat/modern.avif");
        t.touch("train/cat/apple.heif");
        t.touch("train/cat/web.jfif");
        t.touch("val/cat/v.jpg");

        let ds = load(&t.0, &LoadOptions::default()).unwrap();
        let found: Vec<(&str, &str)> = ds
            .issues
            .iter()
            .filter(|i| i.rule == Rule::IgnoredImageFile)
            .map(|i| (i.file.as_deref().unwrap(), i.message.as_str()))
            .collect();
        assert_eq!(found.len(), 5, "{found:?}");
        assert!(found.iter().any(|(f, m)| f.ends_with("photo.HEIC")
            && m.contains("skips `.heic` files; convert it to JPEG or PNG")));
        assert!(
            found
                .iter()
                .any(|(f, m)| f.ends_with("anim.gif") && m.contains("`.gif`"))
        );
        assert!(
            found
                .iter()
                .any(|(f, m)| f.ends_with("modern.avif") && m.contains("`.avif`"))
        );
        assert!(
            found
                .iter()
                .any(|(f, m)| f.ends_with("apple.heif") && m.contains("`.heif`"))
        );
        assert!(
            found
                .iter()
                .any(|(f, m)| f.ends_with("web.jfif") && m.contains("`.jfif`"))
        );
    }
}
