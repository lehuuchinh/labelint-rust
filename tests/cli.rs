//! End-to-end tests: build small datasets on disk and run the `labelint` binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

/// A temporary directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("labelint-{name}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, rel: &str, content: &str) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }

    /// Writes a PNG whose pattern depends on `seed`, so different seeds give
    /// different perceptual hashes.
    fn png(&self, rel: &str, w: u32, h: u32, seed: u32) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            let cell = (x * 8 / w) + (y * 8 / h) * 8;
            let v = if (cell.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) >> 7)
                .is_multiple_of(2)
            {
                30
            } else {
                220
            };
            image::Rgb([v, v, v])
        });
        img.save(p).unwrap();
    }

    /// Writes a PNG of grey noise, a different picture for every seed.
    fn noise(&self, rel: &str, w: u32, h: u32, seed: u32) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            let mut v = (x + 1).wrapping_mul(73_856_093) ^ (y + 1).wrapping_mul(19_349_663);
            v ^= seed.wrapping_mul(83_492_791);
            v = v.wrapping_mul(2_654_435_761);
            let v = (v >> 24) as u8;
            image::Rgb([v, v, v])
        });
        img.save(p).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn labelint(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_labelint"))
        .args(args)
        .env("NO_COLOR", "1")
        .output()
        .expect("run labelint");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn json_lint(args: &[&str]) -> (i32, Value) {
    let mut all = vec!["lint", "--output", "json"];
    all.extend_from_slice(args);
    let (code, stdout, stderr) = labelint(&all);
    let v: Value =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\n{stdout}\n{stderr}"));
    (code, v)
}

fn rules_of(report: &Value) -> Vec<String> {
    report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["rule"].as_str().unwrap().to_string())
        .collect()
}

fn find<'a>(report: &'a Value, rule: &str) -> &'a Value {
    report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["rule"] == rule)
        .unwrap_or_else(|| panic!("no `{rule}` issue in {report:#}"))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

const DATA_YAML: &str =
    "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cat\n  1: dog\n";

fn clean_yolo(dir: &TempDir) {
    dir.write("data.yaml", DATA_YAML);
    for (i, split) in ["train", "train", "train", "val"].iter().enumerate() {
        dir.png(&format!("images/{split}/img{i}.png"), 64, 48, i as u32 + 1);
        dir.write(
            &format!("labels/{split}/img{i}.txt"),
            "0 0.25 0.25 0.2 0.2\n1 0.70 0.60 0.3 0.4\n",
        );
    }
}

#[test]
fn clean_yolo_dataset_passes() {
    let dir = TempDir::new("clean");
    clean_yolo(&dir);
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--deep"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(
        stdout.contains("No problems found in 4 images and 8 boxes (yolo)"),
        "{stdout}"
    );
}

#[test]
fn yolo_problems_are_found() {
    let dir = TempDir::new("yolo");
    dir.write("data.yaml", DATA_YAML);
    dir.png("images/train/a.png", 64, 48, 1);
    dir.png("images/train/b.png", 64, 48, 2);
    dir.png("images/train/c.png", 64, 48, 3);
    dir.png("images/val/e.png", 64, 48, 5);
    // The same picture in train and val.
    fs::copy(
        dir.path().join("images/train/a.png"),
        dir.path().join("images/val/d.png"),
    )
    .unwrap();
    dir.write(
        "labels/train/a.txt",
        "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n",
    );
    dir.write("labels/train/b.txt", "1 32 24 10 10\n");
    dir.write("labels/train/orphan.txt", "0 0.5 0.5 0.1 0.1\n");
    dir.write("labels/val/d.txt", "5 0.5 0.5 0.2 0.2\n");
    dir.write("labels/val/e.txt", "0 0.5 0.5 0.3\n");

    let (code, report) = json_lint(&[s(dir.path()), "--deep"]);
    assert_eq!(code, 1);
    let rules = rules_of(&report);
    for rule in [
        "duplicate-box",
        "not-normalized",
        "missing-label",
        "missing-image",
        "class-out-of-range",
        "parse-error",
        "split-leakage",
    ] {
        assert!(
            rules.contains(&rule.to_string()),
            "missing {rule}: {rules:?}"
        );
    }
    // Issues found while reading a label file name the image and object.
    let pixels = find(&report, "not-normalized");
    assert!(
        pixels["image"]
            .as_str()
            .unwrap()
            .ends_with("images/train/b.png")
    );
    assert_eq!(pixels["annotation"], 0);
    let dup = find(&report, "duplicate-box");
    assert!(
        dup["file"]
            .as_str()
            .unwrap()
            .ends_with("labels/train/a.txt")
    );
    assert_eq!(dup["line"], 2);
    let leak = find(&report, "split-leakage");
    assert!(leak["file"].as_str().unwrap().ends_with("images/val/d.png"));
    assert!(
        leak["message"].as_str().unwrap().contains("is a copy of"),
        "{leak}"
    );
    assert!(
        find(&report, "missing-label")["file"]
            .as_str()
            .unwrap()
            .ends_with("c.png")
    );
    // Errors come first.
    assert_eq!(report["issues"][0]["severity"], "error");
}

#[test]
fn allow_and_deny_warnings_control_the_exit_code() {
    let dir = TempDir::new("allow");
    clean_yolo(&dir);
    fs::remove_file(dir.path().join("labels/train/img0.txt")).unwrap();
    let path = s(dir.path());
    assert_eq!(labelint(&["lint", path]).0, 0);
    assert_eq!(labelint(&["lint", path, "-D"]).0, 1);
    assert_eq!(
        labelint(&["lint", path, "-D", "--allow", "missing-label"]).0,
        0
    );
    let (code, _, stderr) = labelint(&["lint", path, "--allow", "no-such-rule"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("invalid value 'no-such-rule'"), "{stderr}");
}

#[test]
fn yolo_directory_without_yaml() {
    let dir = TempDir::new("noyaml");
    dir.png("images/a.png", 32, 32, 1);
    dir.write("labels/a.txt", "3 0.5 0.5 0.5 0.5\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0);
    assert!(rules_of(&report).contains(&"no-class-names".to_string()));

    dir.write("classes.txt", "cat\ndog\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    assert!(rules_of(&report).contains(&"class-out-of-range".to_string()));
}

const COCO_JSON: &str = r#"{
  "images": [
    {"id": 1, "file_name": "a.png", "width": 64, "height": 48},
    {"id": 2, "file_name": "b.png", "width": 100, "height": 100},
    {"id": 3, "file_name": "missing.png", "width": 64, "height": 48}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [50, 10, 30, 20], "area": 600, "iscrowd": 0},
    {"id": 2, "image_id": 2, "category_id": 2, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
    {"id": 4, "image_id": 99, "category_id": 1, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0},
    {"id": 5, "image_id": 2, "category_id": 1, "bbox": [1, 1, 5], "area": 25, "iscrowd": 0}
  ],
  "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
}"#;

#[test]
fn coco_problems_are_found() {
    let dir = TempDir::new("coco");
    dir.write("annotations/instances_val.json", COCO_JSON);
    dir.png("images/val/a.png", 64, 48, 1);
    dir.png("images/val/b.png", 64, 48, 2);

    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    let rules = rules_of(&report);
    for rule in [
        "box-out-of-bounds",
        "invalid-reference",
        "size-mismatch",
        "missing-image",
        "parse-error",
    ] {
        assert!(
            rules.contains(&rule.to_string()),
            "missing {rule}: {rules:?}"
        );
    }
    let oob = find(&report, "box-out-of-bounds");
    assert!(
        oob["message"]
            .as_str()
            .unwrap()
            .starts_with("annotation 2 on `a.png`"),
        "{oob}"
    );
    let mismatch = find(&report, "size-mismatch");
    assert!(mismatch["message"].as_str().unwrap().contains("100x100"));
}

/// A COCO file with one image, and one 16 x 16 box per category id in `boxes`.
fn coco_split(dir: &TempDir, split: &str, categories: &[(i64, &str)], boxes: &[i64], seed: u32) {
    let categories: Vec<Value> = categories
        .iter()
        .map(|(id, name)| serde_json::json!({"id": id, "name": name}))
        .collect();
    let annotations: Vec<Value> = boxes
        .iter()
        .enumerate()
        .map(|(i, id)| {
            serde_json::json!({
                "id": i + 1, "image_id": 1, "category_id": id,
                "bbox": [i * 16, 8, 16, 16], "area": 256, "iscrowd": 0,
            })
        })
        .collect();
    let file = serde_json::json!({
        "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 64}],
        "categories": categories,
        "annotations": annotations,
    });
    dir.write(
        &format!("{split}/_annotations.coco.json"),
        &file.to_string(),
    );
    dir.png(&format!("{split}/a.png"), 64, 64, seed);
}

/// The class name of every box of a split, in the order of the label file,
/// after `labelint convert --to yolo`.
fn names_after_convert(dir: &TempDir, extra: &[&str], split: &str) -> Vec<String> {
    let out = TempDir::new("coco-ids-yolo");
    let mut args = vec![
        "convert",
        s(dir.path()),
        "--to",
        "yolo",
        "--out",
        s(out.path()),
        "--force",
    ];
    args.extend_from_slice(extra);
    let (code, stdout, stderr) = labelint(&args);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let yaml = fs::read_to_string(out.path().join("data.yaml")).unwrap();
    let names: Vec<&str> = yaml
        .lines()
        .skip_while(|l| *l != "names:")
        .skip(1)
        .map(|l| l.split('"').nth(1).unwrap())
        .collect();
    fs::read_to_string(out.path().join(format!("labels/{split}/a.txt")))
        .unwrap()
        .lines()
        .map(|l| {
            let class: usize = l.split(' ').next().unwrap().parse().unwrap();
            names[class].to_string()
        })
        .collect()
}

#[test]
fn coco_category_id_with_another_name_in_another_split() {
    // Issue #158: both boxes were counted, and converted, as `cat`.
    let dir = TempDir::new("coco-ids");
    coco_split(&dir, "train", &[(1, "cat")], &[1], 1);
    coco_split(&dir, "val", &[(1, "dog")], &[1], 2);

    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    let issue = find(&report, "invalid-reference");
    assert_eq!(issue["severity"], "error");
    let file = issue["file"].as_str().unwrap();
    assert!(file.ends_with("val/_annotations.coco.json"), "{issue}");
    let message = issue["message"].as_str().unwrap();
    assert!(
        message.starts_with("category id 1 is `dog` here, but `cat` in `")
            && message.ends_with("train/_annotations.coco.json`"),
        "{message}"
    );

    let (_, stdout, _) = labelint(&["stats", s(dir.path())]);
    for name in ["cat", "dog"] {
        let row = stdout
            .lines()
            .find(|l| l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("no `{name}` in {stdout}"));
        assert!(row.contains("50.0%"), "{row}");
    }
    assert_eq!(names_after_convert(&dir, &[], "train"), ["cat"]);
    assert_eq!(names_after_convert(&dir, &[], "val"), ["dog"]);

    // A class list says what every id is, whatever the files call it.
    dir.write("classes.txt", "background\nanimal\n");
    let classes = dir.path().join("classes.txt");
    let extra = ["--classes", s(&classes)];
    assert_eq!(names_after_convert(&dir, &extra, "val"), ["animal"]);
}

#[test]
fn coco_categories_are_matched_by_name_across_files() {
    // `test` is read first, then `train`, then `val`.
    let dir = TempDir::new("coco-ids-order");
    coco_split(&dir, "test", &[(1, "cat"), (2, "dog")], &[1, 2], 1);
    coco_split(
        &dir,
        "train",
        &[(1, "bird"), (2, "cat"), (3, "dog"), (4, "fish"), (5, "cow")],
        &[1, 2, 3, 4],
        2,
    );
    // `bird` gets an id of its own, and it must not be one that a later file
    // uses: 6 here.
    coco_split(&dir, "val", &[(1, " Cat "), (6, "owl")], &[1, 6], 3);
    let (_, report) = json_lint(&[s(dir.path())]);
    let messages: Vec<&str> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "invalid-reference")
        .map(|i| i["message"].as_str().unwrap())
        .collect();
    assert_eq!(messages.len(), 1, "{messages:?}");
    assert!(
        messages[0].starts_with("2 category ids are other classes here than in `")
            && messages[0].ends_with(": 1 is `bird`, not `cat`; 2 is `cat`, not `dog`"),
        "{messages:?}"
    );
    assert_eq!(names_after_convert(&dir, &[], "test"), ["cat", "dog"]);
    assert_eq!(
        names_after_convert(&dir, &[], "train"),
        ["bird", "cat", "dog", "fish"]
    );
    assert_eq!(names_after_convert(&dir, &[], "val"), ["cat", "owl"]);
}

#[test]
fn coco_files_with_the_same_categories_are_fine() {
    let dir = TempDir::new("coco-ids-same");
    for (i, split) in ["train", "val"].into_iter().enumerate() {
        coco_split(
            &dir,
            split,
            &[(1, "cat"), (2, "dog")],
            &[1, 2],
            i as u32 + 1,
        );
    }
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(rules_of(&report), Vec::<String>::new());

    // One file that gives an id to two classes is wrong by itself.
    coco_split(&dir, "train", &[(1, "cat"), (1, "dog")], &[1], 1);
    let (_, report) = json_lint(&[s(&dir.path().join("train/_annotations.coco.json"))]);
    assert_eq!(
        find(&report, "invalid-reference")["message"],
        "category id 1 is both `cat` and `dog`"
    );
}

#[test]
fn coco_area_far_from_the_box_is_reported() {
    // Every box is 30 x 40 = 1200 px. COCO evaluation sorts objects into
    // small, medium and large by `area`, so an `area` far from the box puts
    // the object in the wrong one.
    let dir = TempDir::new("coco-area");
    dir.write(
        "annotations/instances_val.json",
        r#"{
  "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 64}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 0, "iscrowd": 0},
    {"id": 3, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1800, "iscrowd": 0},
    {"id": 4, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 0.29, "iscrowd": 0},
    {"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0,
     "segmentation": [[10, 20, 25, 20, 10, 40]]},
    {"id": 6, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 50, "iscrowd": 1,
     "segmentation": {"counts": [1, 2], "size": [64, 64]}},
    {"id": 7, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "iscrowd": 0},
    {"id": 8, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 0, "iscrowd": 0,
     "segmentation": [[10, 20, 40, 20, 40, 60, 10, 60]]},
    {"id": 9, "image_id": 1, "category_id": 1, "bbox": [10, 20, 2.07, 2.31], "area": 2.12, "iscrowd": 0,
     "segmentation": [[10, 22.31, 10.69, 20, 11.61, 21.39, 12.07, 21.85]]}
  ],
  "categories": [{"id": 1, "name": "cat"}]
}"#,
    );
    dir.png("images/val/a.png", 64, 64, 1);

    let (_, report) = json_lint(&[s(dir.path())]);
    let flagged: Vec<&Value> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "area-mismatch")
        .collect();
    let mut annotations: Vec<u64> = flagged
        .iter()
        .map(|i| i["annotation"].as_u64().unwrap())
        .collect();
    annotations.sort_unstable();
    // Annotations 2, 4 and 8: `area` 0, `area` as a fraction of the image,
    // and `area` 0 on a box whose segmentation is only its corners. Not 3,
    // which is off by exactly half; not the polygon, which this rule leaves
    // alone even when its `area` is the box's; not the crowd region, whose
    // `area` is its mask's; not 7,
    // which has no `area`; and not 9, from COCO val2017 (annotation
    // 1466150): a box 2 px wide whose four-point polygon lies within a pixel
    // of its edges, and whose `area` is that polygon's, not 2.07 x 2.31.
    assert_eq!(annotations, [1, 3, 7], "{flagged:#?}");
    let first = flagged.iter().find(|i| i["annotation"] == 1).unwrap();
    assert_eq!(first["severity"], "warning");
    assert!(
        first["image"].as_str().unwrap().ends_with("a.png"),
        "{first}"
    );
    let msg = first["message"].as_str().unwrap();
    assert!(msg.contains("`area` is 0") && msg.contains("1200"), "{msg}");
}

#[test]
fn coco_without_images_asks_for_images_dir() {
    let dir = TempDir::new("coco-noimg");
    dir.write("instances_val.json", COCO_JSON);
    let (_, report) = json_lint(&[s(&dir.path().join("instances_val.json"))]);
    let rules = rules_of(&report);
    assert!(rules.contains(&"images-not-found".to_string()));
    assert!(!rules.contains(&"missing-image".to_string()));
}

#[test]
fn voc_problems_are_found_with_line_numbers() {
    let dir = TempDir::new("voc");
    dir.png("JPEGImages/x.png", 64, 48, 1);
    dir.write(
        "Annotations/x.xml",
        "<annotation>\n  <filename>x.png</filename>\n  <size><width>64</width><height>48</height></size>\n  <object>\n    <name>car</name>\n    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>90</xmax><ymax>30</ymax></bndbox>\n  </object>\n  <object>\n    <name>car</name>\n    <bndbox><xmin>10</xmin><ymin>10</ymin></bndbox>\n  </object>\n</annotation>\n",
    );
    dir.write("Annotations/broken.xml", "<annotation><filename>");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    let oob = find(&report, "box-out-of-bounds");
    assert_eq!(oob["line"], 4);
    let parse_errors: Vec<&Value> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "parse-error")
        .collect();
    assert_eq!(parse_errors.len(), 2);
    assert!(parse_errors.iter().any(|i| i["line"] == 8));
}

#[test]
fn convert_yolo_to_coco_and_back() {
    let src = TempDir::new("conv-src");
    clean_yolo(&src);
    let coco = TempDir::new("conv-coco");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "coco",
        "--out",
        s(coco.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("Wrote 4 images and 8 objects"), "{stdout}");
    let train: Value = serde_json::from_str(
        &fs::read_to_string(coco.path().join("annotations/instances_train.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(train["images"].as_array().unwrap().len(), 3);
    assert_eq!(
        train["annotations"][0]["bbox"],
        serde_json::json!([9.6, 7.2, 12.8, 9.6])
    );
    assert!(coco.path().join("images/val/img3.png").is_file());

    let back = TempDir::new("conv-back");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(coco.path()),
        "--to",
        "yolo",
        "--out",
        s(back.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let label = fs::read_to_string(back.path().join("labels/train/img0.txt")).unwrap();
    assert_eq!(
        label,
        "0 0.250000 0.250000 0.200000 0.200000\n1 0.700000 0.600000 0.300000 0.400000\n"
    );
    let yaml = fs::read_to_string(back.path().join("data.yaml")).unwrap();
    assert!(
        yaml.contains("train: images/train\nval: images/val\n"),
        "{yaml}"
    );
    assert!(yaml.contains("  0: \"cat\"\n  1: \"dog\"\n"), "{yaml}");
}

#[test]
fn convert_yolo_to_voc_and_back() {
    let src = TempDir::new("conv-voc-src");
    clean_yolo(&src);
    let voc = TempDir::new("conv-voc");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "voc",
        "--out",
        s(voc.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("Wrote 4 images and 8 objects"), "{stdout}");
    let xml = fs::read_to_string(voc.path().join("Annotations/img0.xml")).unwrap();
    for part in [
        "<filename>img0.png</filename>",
        "<width>64</width>",
        "<height>48</height>",
        "<name>cat</name>",
        "<truncated>0</truncated>",
        "<difficult>0</difficult>",
        "<xmin>9.6</xmin>",
        "<ymin>7.2</ymin>",
        "<xmax>22.4</xmax>",
        "<ymax>16.8</ymax>",
    ] {
        assert!(xml.contains(part), "{part} missing in\n{xml}");
    }
    let sets = voc.path().join("ImageSets/Main");
    assert_eq!(
        fs::read_to_string(sets.join("train.txt")).unwrap(),
        "img0\nimg1\nimg2\n"
    );
    assert_eq!(fs::read_to_string(sets.join("val.txt")).unwrap(), "img3\n");
    assert!(voc.path().join("JPEGImages/img3.png").is_file());

    // The VOC reader finds the images and the splits, and nothing is wrong.
    let (code, report) = json_lint(&[s(voc.path()), "--deep"]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "voc");
    assert_eq!(report["summary"]["images"], 4);
    assert_eq!(report["summary"]["annotations"], 8);
    assert!(rules_of(&report).is_empty(), "{report:#}");

    // Back to YOLO, with the same boxes, splits and class ids.
    let back = TempDir::new("conv-voc-back");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(voc.path()),
        "--to",
        "yolo",
        "--out",
        s(back.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let label = fs::read_to_string(back.path().join("labels/train/img0.txt")).unwrap();
    assert_eq!(
        label,
        "0 0.250000 0.250000 0.200000 0.200000\n1 0.700000 0.600000 0.300000 0.400000\n"
    );
    let yaml = fs::read_to_string(back.path().join("data.yaml")).unwrap();
    assert!(
        yaml.contains("train: images/train\nval: images/val\n"),
        "{yaml}"
    );
    assert!(yaml.contains("  0: \"cat\"\n  1: \"dog\"\n"), "{yaml}");
}

#[test]
fn convert_to_voc_renames_images_that_share_a_name() {
    let src = TempDir::new("conv-voc-names");
    src.write("data.yaml", DATA_YAML);
    // The same file name in both splits, and polygons, one across the right
    // edge of the 64 x 48 image.
    src.png("images/train/a.png", 64, 48, 1);
    src.write("labels/train/a.txt", "0 0.7 0.4 1.1 0.5 0.7 0.6\n");
    src.png("images/val/a.png", 64, 48, 2);
    src.write("labels/val/a.txt", "1 0.1 0.1 0.5 0.1 0.25 0.5\n");
    let voc = TempDir::new("conv-voc-names-out");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "voc",
        "--out",
        s(voc.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("2 polygons and oriented boxes were written as their bounding boxes"),
        "{stdout}"
    );
    assert!(
        stdout.contains("1 images were given a new name"),
        "{stdout}"
    );
    let train = fs::read_to_string(voc.path().join("Annotations/a.xml")).unwrap();
    assert!(train.contains("<filename>a.png</filename>"), "{train}");
    assert!(train.contains("<truncated>1</truncated>"), "{train}");
    assert!(train.contains("<xmax>64</xmax>"), "{train}");
    let val = fs::read_to_string(voc.path().join("Annotations/val_a.xml")).unwrap();
    assert!(val.contains("<filename>val_a.png</filename>"), "{val}");
    assert!(val.contains("<name>dog</name>"), "{val}");
    assert!(voc.path().join("JPEGImages/a.png").is_file());
    assert!(voc.path().join("JPEGImages/val_a.png").is_file());
    assert_eq!(
        fs::read_to_string(voc.path().join("ImageSets/Main/val.txt")).unwrap(),
        "val_a\n"
    );

    // Both images are found, in their splits.
    let (code, report) = json_lint(&[s(voc.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["images"], 2);
    assert_eq!(report["summary"]["errors"], 0, "{report:#}");
    assert_eq!(
        find(&report, "class-missing-in-split")["message"],
        "split `val` has no boxes of class 0 (`cat`)"
    );
}

#[test]
fn convert_rounding_overhang_is_not_clipped() {
    let src = TempDir::new("conv-round-overhang");
    src.write("data.yaml", DATA_YAML);
    // 640 x 480: width 1.000001 puts x1 at 640.00032, which rounds to 640.00.
    src.png("images/train/img0.png", 640, 480, 1);
    src.write(
        "labels/train/img0.txt",
        "0 0.500000 0.500000 1.000001 0.500000\n",
    );

    for (target, dir) in [
        ("voc", "out-voc"),
        ("coco", "out-coco"),
        ("yolo", "out-yolo"),
    ] {
        let out = TempDir::new(dir);
        let (code, stdout, stderr) = labelint(&[
            "convert",
            s(src.path()),
            "--to",
            target,
            "--out",
            s(out.path()),
            "--force",
        ]);
        assert_eq!(code, 0, "{target}: {stdout}{stderr}");
        assert!(
            !stdout.contains("clipped to the image border"),
            "{target} unexpectedly counted rounding overhang as clipped:\n{stdout}"
        );
        if target == "voc" {
            let xml = fs::read_to_string(out.path().join("Annotations/img0.xml")).unwrap();
            assert!(xml.contains("<truncated>0</truncated>"), "{xml}");
            assert!(xml.contains("<xmax>640</xmax>"), "{xml}");
        }
    }
}

#[test]
fn convert_coco_named_splits_to_voc() {
    let src = TempDir::new("conv-coco-splits");
    src.png("train2017/a.png", 64, 48, 1);
    src.png("val2017/b.png", 64, 48, 2);
    src.write(
        "annotations/instances_train2017.json",
        r#"{
            "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "cat"}]
        }"#,
    );
    src.write(
        "annotations/instances_val2017.json",
        r#"{
            "images": [{"id": 2, "file_name": "b.png", "width": 64, "height": 48}],
            "annotations": [{"id": 2, "image_id": 2, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "cat"}]
        }"#,
    );

    let voc = TempDir::new("conv-coco-splits-voc");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "voc",
        "--out",
        s(voc.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let sets = voc.path().join("ImageSets/Main");
    assert_eq!(fs::read_to_string(sets.join("train.txt")).unwrap(), "a\n");
    assert_eq!(fs::read_to_string(sets.join("val.txt")).unwrap(), "b\n");
    assert!(!sets.join("train2017.txt").exists());
    assert!(!sets.join("val2017.txt").exists());

    let (code, stdout, stderr) = labelint(&["stats", s(voc.path())]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("train"), "{stdout}");
    assert!(stdout.contains("val"), "{stdout}");
    assert!(!stdout.contains("(none)"), "{stdout}");
}

#[test]
fn convert_keeps_polygons_both_ways() {
    let src = TempDir::new("conv-seg");
    clean_yolo(&src);
    // A triangle, and one that crosses the right edge of the 64 x 48 image.
    src.write("labels/train/img0.txt", "0 0.1 0.1 0.5 0.1 0.25 0.5\n");
    src.write("labels/train/img1.txt", "1 0.75 0.5 1.25 0.5 0.75 0.75\n");
    let coco = TempDir::new("conv-seg-coco");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "coco",
        "--out",
        s(coco.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("Wrote 4 images and 6 objects"), "{stdout}");
    assert!(
        stdout.contains("clipped to the image border: 1 objects"),
        "{stdout}"
    );
    assert!(!stdout.contains("warning"), "{stdout}");
    let train: Value = serde_json::from_str(
        &fs::read_to_string(coco.path().join("annotations/instances_train.json")).unwrap(),
    )
    .unwrap();
    let anns = train["annotations"].as_array().unwrap();
    assert_eq!(
        anns[0]["segmentation"],
        serde_json::json!([[6.4, 4.8, 32.0, 4.8, 16.0, 24.0]])
    );
    assert_eq!(anns[0]["area"], serde_json::json!(245.76));
    // Clipped at x = 64, where the long side is at y = 30.
    assert_eq!(
        anns[1]["segmentation"],
        serde_json::json!([[48.0, 24.0, 64.0, 24.0, 64.0, 30.0, 48.0, 36.0]])
    );
    assert_eq!(anns[1]["area"], serde_json::json!(144.0));
    assert_eq!(anns[2]["segmentation"], serde_json::json!([]));

    let back = TempDir::new("conv-seg-back");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(coco.path()),
        "--to",
        "yolo",
        "--out",
        s(back.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("4 boxes were written as rectangles"),
        "{stdout}"
    );
    let label = |name: &str| fs::read_to_string(back.path().join(name)).unwrap();
    assert_eq!(
        label("labels/train/img0.txt"),
        "0 0.100000 0.100000 0.500000 0.100000 0.250000 0.500000\n"
    );
    assert_eq!(
        label("labels/train/img1.txt"),
        "1 0.750000 0.500000 1.000000 0.500000 1.000000 0.625000 0.750000 0.750000\n"
    );
    assert!(
        label("labels/train/img2.txt").starts_with(
            "0 0.150000 0.150000 0.350000 0.150000 0.350000 0.350000 0.150000 0.350000\n"
        ),
        "{}",
        label("labels/train/img2.txt")
    );
    // Every line is a polygon, so Ultralytics reads every image.
    let (code, stdout, _) = labelint(&["lint", s(back.path())]);
    assert_eq!(code, 0, "{stdout}");
    assert!(!stdout.contains("mixed-label-rows"), "{stdout}");
}

#[test]
fn convert_keeps_keypoints_both_ways() {
    let src = TempDir::new("conv-pose");
    src.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nkpt_shape: [2, 3]\nnames:\n  0: person\n",
    );
    for split in ["train", "val"] {
        src.png(&format!("images/{split}/a.png"), 64, 48, 1);
        src.write(
            &format!("labels/{split}/a.txt"),
            "0 0.5 0.5 0.4 0.4 0.4 0.4 2 0.6 0.6 1\n",
        );
    }
    let coco = TempDir::new("conv-pose-coco");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "coco",
        "--out",
        s(coco.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(!stdout.contains("warning"), "{stdout}");
    let train: Value = serde_json::from_str(
        &fs::read_to_string(coco.path().join("annotations/instances_train.json")).unwrap(),
    )
    .unwrap();
    let ann = &train["annotations"][0];
    assert_eq!(
        ann["keypoints"],
        serde_json::json!([25.6, 19.2, 2, 38.4, 28.8, 1])
    );
    assert_eq!(ann["num_keypoints"], 2);
    assert_eq!(
        train["categories"][0]["keypoints"],
        serde_json::json!(["0", "1"])
    );

    let back = TempDir::new("conv-pose-back");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(coco.path()),
        "--to",
        "yolo",
        "--out",
        s(back.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let yaml = fs::read_to_string(back.path().join("data.yaml")).unwrap();
    assert!(yaml.contains("kpt_shape: [2, 3]\n"), "{yaml}");
    assert_eq!(
        fs::read_to_string(back.path().join("labels/train/a.txt")).unwrap(),
        "0 0.500000 0.500000 0.400000 0.400000 0.400000 0.400000 2 0.600000 0.600000 1\n"
    );

    // Named keypoints survive COCO -> YOLO -> COCO.
    let named_coco = TempDir::new("conv-pose-named-coco");
    named_coco.png("images/a.png", 64, 48, 1);
    named_coco.write(
        "annotations/instances_train.json",
        &COCO_PARTS
            .replace(
                "KEYPOINT_NAMES",
                r#", "keypoints": ["nose", "left_eye", "right_eye"]"#,
            )
            .replace(
                "KEYPOINTS",
                r#", "keypoints": [20, 15, 2, 30, 15, 2, 40, 15, 2]"#,
            ),
    );
    let named_yolo = TempDir::new("conv-pose-named-yolo");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(named_coco.path()),
        "--to",
        "yolo",
        "--out",
        s(named_yolo.path()),
        "--force",
        "--copy-images",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let named_yaml = fs::read_to_string(named_yolo.path().join("data.yaml")).unwrap();
    assert!(
        named_yaml.contains(
            "kpt_names:\n  0:\n    - \"nose\"\n    - \"left_eye\"\n    - \"right_eye\"\n"
        ),
        "{named_yaml}"
    );
    let named_back = TempDir::new("conv-pose-named-back");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(named_yolo.path()),
        "--to",
        "coco",
        "--out",
        s(named_back.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let back_json: Value = serde_json::from_str(
        &fs::read_to_string(named_back.path().join("annotations/instances_train.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        back_json["categories"][0]["keypoints"],
        serde_json::json!(["nose", "left_eye", "right_eye"])
    );
}

const COCO_PARTS: &str = r#"{
  "images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 50}],
  "categories": [{"id": 1, "name": "person"KEYPOINT_NAMES}],
  "annotations": [{
    "id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 60, 20],
    "segmentation": [[10, 10, 20, 10, 20, 20], [60, 10, 70, 10, 70, 30]]KEYPOINTS
  }]
}"#;

/// Some COCO files, such as the exports of Label Studio, name their images
/// `images/0001.jpg`.
#[test]
fn coco_names_with_an_images_folder_keep_their_labels_in_yolo() {
    let src = TempDir::new("conv-images-dir");
    src.png("images/a.png", 100, 100, 1);
    src.png("images/sub/b.png", 100, 100, 9);
    src.write(
        "coco.json",
        r#"{"images": [{"id": 1, "file_name": "images/a.png", "width": 100, "height": 100},
                       {"id": 2, "file_name": "images/sub/b.png", "width": 100, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 40], "area": 2000, "iscrowd": 0},
                            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [10, 10, 50, 40], "area": 2000, "iscrowd": 0}],
            "categories": [{"id": 1, "name": "cat"}]}"#,
    );
    let out = TempDir::new("conv-images-dir-out");
    let json = src.path().join("coco.json");
    let args = ["convert", s(&json), "--to", "yolo", "--copy-images"];
    let (code, stdout, stderr) = labelint(&[&args[..], &["--out", s(out.path())]].concat());
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stdout.contains("2 images were given a new name"),
        "{stdout}"
    );
    let (_, report) = json_lint(&[s(out.path())]);
    assert_eq!(report["summary"]["annotations"], 2, "{report:#}");
    assert!(
        !rules_of(&report).iter().any(|r| r == "missing-label"),
        "{report:#}"
    );
}

#[test]
fn coco_polygon_parts_join_into_one_yolo_line() {
    let src = TempDir::new("conv-parts");
    src.write(
        "annotations/instances_train.json",
        &COCO_PARTS
            .replace("KEYPOINT_NAMES", "")
            .replace("KEYPOINTS", ""),
    );
    let out = TempDir::new("conv-parts-out");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "yolo",
        "--out",
        s(out.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("1 polygons with several parts were joined into one"),
        "{stdout}"
    );
    // Both triangles, joined at their closest corners (20, 10) and (60, 10).
    assert_eq!(
        fs::read_to_string(out.path().join("labels/train/a.txt")).unwrap(),
        "0 0.200000 0.200000 0.200000 0.400000 0.100000 0.200000 0.200000 0.200000 \
         0.600000 0.200000 0.700000 0.200000 0.700000 0.600000 0.600000 0.200000\n"
    );
}

#[test]
fn coco_keypoints_convert_to_yolo_pose_with_flip_idx() {
    let src = TempDir::new("conv-kpt-names");
    src.write(
        "annotations/instances_train.json",
        &COCO_PARTS
            .replace(
                "KEYPOINT_NAMES",
                r#", "keypoints": ["nose", "left_eye", "right_eye"], "skeleton": [[2, 3]]"#,
            )
            .replace(
                "KEYPOINTS",
                r#", "keypoints": [15, 15, 2, 0, 0, 0, 65, 12, 1], "num_keypoints": 2"#,
            ),
    );
    let out = TempDir::new("conv-kpt-names-out");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "yolo",
        "--out",
        s(out.path()),
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("warning: 1 polygons were written as boxes"),
        "{stdout}"
    );
    let yaml = fs::read_to_string(out.path().join("data.yaml")).unwrap();
    assert!(
        yaml.contains("kpt_shape: [3, 3]\nflip_idx: [0, 2, 1]\n"),
        "{yaml}"
    );
    assert_eq!(
        fs::read_to_string(out.path().join("labels/train/a.txt")).unwrap(),
        "0 0.400000 0.400000 0.600000 0.400000 0.150000 0.300000 2 0.000000 0.000000 0 \
         0.650000 0.240000 1\n"
    );
}

#[test]
fn yolo_convert_keeps_source_flip_idx() {
    let src = TempDir::new("conv-keep-flip");
    src.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\n\
         kpt_shape: [3, 3]\nflip_idx: [0, 2, 1]\n\
         kpt_names:\n  0: [nose, \"left eye\", right_eye]\n\
         names:\n  0: person\n",
    );
    src.png("images/train/a.png", 100, 100, 1);
    src.png("images/val/b.png", 100, 100, 2);
    src.write(
        "labels/train/a.txt",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.38 2 0.55 0.38 2\n",
    );
    src.write(
        "labels/val/b.txt",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.38 2 0.55 0.38 2\n",
    );

    let out = TempDir::new("conv-keep-flip-out");
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "yolo",
        "--out",
        s(out.path()),
        "--copy-images",
        "--force",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let yaml = fs::read_to_string(out.path().join("data.yaml")).unwrap();
    assert!(
        yaml.contains("kpt_shape: [3, 3]\nflip_idx: [0, 2, 1]\n"),
        "{yaml}"
    );
    let (code, report) = json_lint(&[s(out.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
}

/// A dataset with one warning of each of three kinds: a duplicate box in
/// img0, an image without a label file, and a tiny box in img3.
fn dataset_with_warnings(dir: &TempDir) {
    clean_yolo(dir);
    dir.write(
        "labels/train/img0.txt",
        "0 0.25 0.25 0.2 0.2\n0 0.25 0.25 0.2 0.2\n",
    );
    fs::remove_file(dir.path().join("labels/train/img1.txt")).unwrap();
    dir.write(
        "labels/val/img3.txt",
        "0 0.5 0.5 0.01 0.01\n1 0.70 0.60 0.3 0.4\n",
    );
}

#[test]
fn sarif_report_for_code_scanning() {
    let dir = TempDir::new("sarif");
    dataset_with_warnings(&dir);
    let out = Command::new(env!("CARGO_BIN_EXE_labelint"))
        .args(["lint", ".", "--output", "sarif"])
        .current_dir(dir.path())
        .env("NO_COLOR", "1")
        .output()
        .expect("run labelint");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{stdout}");
    let log: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(log["version"], "2.1.0");
    assert!(log["$schema"].as_str().unwrap().contains("sarif-2.1.0"));
    let run = &log["runs"][0];
    let driver = &run["tool"]["driver"];
    assert_eq!(driver["name"], "labelint");
    assert_eq!(driver["version"], env!("CARGO_PKG_VERSION"));
    let rules = driver["rules"].as_array().unwrap();
    let (_, all, _) = labelint(&["rules", "--output", "json"]);
    let all: Value = serde_json::from_str(&all).unwrap();
    assert_eq!(rules.len(), all.as_array().unwrap().len());
    let base = run["originalUriBaseIds"]["%SRCROOT%"]["uri"]
        .as_str()
        .unwrap();
    assert!(
        base.starts_with("file:///") && base.ends_with('/'),
        "{base}"
    );

    let results = run["results"].as_array().unwrap();
    for r in results {
        let index = r["ruleIndex"].as_u64().unwrap() as usize;
        assert_eq!(rules[index]["id"], r["ruleId"], "{r:#}");
        assert!(!r["message"]["text"].as_str().unwrap().is_empty());
        assert_eq!(r["locations"].as_array().unwrap().len(), 1, "{r:#}");
    }
    let dup = results
        .iter()
        .find(|r| r["ruleId"] == "duplicate-box")
        .expect("duplicate-box");
    assert_eq!(dup["level"], "warning");
    let loc = &dup["locations"][0]["physicalLocation"];
    assert_eq!(loc["artifactLocation"]["uri"], "labels/train/img0.txt");
    assert_eq!(loc["artifactLocation"]["uriBaseId"], "%SRCROOT%");
    assert_eq!(loc["region"]["startLine"], 2);
    assert_eq!(
        dup["relatedLocations"][0]["physicalLocation"]["artifactLocation"]["uri"],
        "images/train/img0.png"
    );
    assert_eq!(dup["properties"]["split"], "train");
}

#[test]
fn vanishing_boxes_follow_imgsz() {
    let dir = TempDir::new("imgsz");
    clean_yolo(&dir);
    // A wide photo: Ultralytics trains it at 640 x 32, so the first box, 4 px
    // wide, is 1.28 px wide there; the second, 40 px, is 12.8 px.
    dir.png("images/val/img3.png", 2000, 100, 4);
    dir.write(
        "labels/val/img3.txt",
        "0 0.5 0.5 0.002 0.5\n1 0.5 0.5 0.02 0.5\n",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(rules_of(&report), ["vanishing-box"]);
    let issue = find(&report, "vanishing-box");
    assert_eq!(issue["line"], 1);
    assert!(
        issue["file"].as_str().unwrap().ends_with("img3.txt"),
        "{issue}"
    );
    let msg = issue["message"].as_str().unwrap();
    assert!(
        msg.contains("box is 4 x 50 px, which is 1.28 x 16 px at imgsz 640")
            && msg.ends_with("never trains on it"),
        "{msg}"
    );

    // Trained at 1280, the box is 2.56 px wide and kept; 0 turns the check off.
    for imgsz in ["1280", "0"] {
        let (_, report) = json_lint(&[s(dir.path()), "--imgsz", imgsz]);
        assert!(rules_of(&report).is_empty(), "{imgsz}: {report:#}");
    }
    dir.write("labelint.toml", "[lint]\nimgsz = 1280\n");
    let (_, report) = json_lint(&[s(dir.path())]);
    assert!(rules_of(&report).is_empty(), "{report:#}");

    let (code, stdout, _) = labelint(&["stats", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains(
            "At imgsz 640: 1 box of 2 px or less, which Ultralytics drops (vanishing-box)"
        ),
        "{stdout}"
    );
    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0);
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["box_sizes"]["vanishing"], 1);

    for imgsz in ["1280", "0"] {
        let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--imgsz", imgsz]);
        assert_eq!(code, 0);
        assert!(!stdout.contains("vanishing-box"), "{imgsz}: {stdout}");
        let (code, stdout, _) =
            labelint(&["stats", s(dir.path()), "--imgsz", imgsz, "--output", "json"]);
        assert_eq!(code, 0);
        let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(report["box_sizes"]["vanishing"], 0);
    }
}

#[test]
fn settings_file_sets_defaults_severity_and_ignores() {
    let dir = TempDir::new("config");
    dataset_with_warnings(&dir);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0);
    let mut rules = rules_of(&report);
    rules.sort();
    assert_eq!(rules, ["duplicate-box", "missing-label", "tiny-box"]);

    dir.write(
        "labelint.toml",
        r#"[lint]
deny-warnings = true

[severity]
missing-label = "off"
tiny-box = "error"

[[ignore]]
rules = ["duplicate-box"]
paths = ["labels/train/img0.txt"]
"#,
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(rules_of(&report), ["tiny-box"]);
    assert_eq!(find(&report, "tiny-box")["severity"], "error");

    // Flags still win, --no-config skips the file, and the text report names it.
    let (_, stdout, _) = labelint(&["lint", s(dir.path()), "--allow", "tiny-box"]);
    assert!(stdout.contains("No problems found"), "{stdout}");
    assert!(stdout.contains("labelint.toml"), "{stdout}");
    let (code, report) = json_lint(&[s(dir.path()), "--no-config"]);
    assert_eq!((code, rules_of(&report).len()), (0, 3));

    // A mistake in the file stops the run with a clear message.
    dir.write("labelint.toml", "[severity]\ntiny-bx = \"off\"\n");
    let (code, _, stderr) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 2);
    assert!(stderr.contains("unknown rule `tiny-bx`"), "{stderr}");
}

#[test]
fn settings_can_live_in_pyproject() {
    let dir = TempDir::new("pyproject");
    dataset_with_warnings(&dir);
    dir.write(
        "pyproject.toml",
        "[project]\nname = \"x\"\n\n[tool.labelint.lint]\nallow = [\"missing-label\", \"tiny-box\"]\n",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), ["duplicate-box"]);
}

#[test]
fn baseline_hides_known_issues_and_fails_on_new_ones() {
    let dir = TempDir::new("baseline");
    dataset_with_warnings(&dir);
    let base = dir.path().join("labelint-baseline.json");
    let (code, stdout, stderr) = labelint(&["lint", s(dir.path()), "--write-baseline", s(&base)]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("Wrote a baseline of 3 issues"), "{stdout}");
    let written: Value = serde_json::from_str(&fs::read_to_string(&base).unwrap()).unwrap();
    // Files are stored relative to the baseline, so it works from any directory.
    let files: Vec<&str> = written["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["file"].as_str().unwrap())
        .collect();
    assert_eq!(
        files,
        [
            "images/train/img1.png",
            "labels/train/img0.txt",
            "labels/val/img3.txt"
        ]
    );

    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "-D", "--baseline", s(&base)]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("3 known issues hidden"), "{stdout}");

    // A new duplicate in another file is reported; fixing the tiny box shows
    // that the baseline could shrink.
    dir.write(
        "labels/train/img2.txt",
        "1 0.7 0.6 0.3 0.4\n1 0.7 0.6 0.3 0.4\n",
    );
    dir.write(
        "labels/val/img3.txt",
        "0 0.5 0.5 0.2 0.2\n1 0.70 0.60 0.3 0.4\n",
    );
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "-D", "--baseline", s(&base)]);
    assert_eq!(code, 1, "{stdout}");
    assert!(stdout.contains("img2.txt"), "{stdout}");
    assert!(!stdout.contains("img0.txt"), "{stdout}");
    assert!(stdout.contains("1 are gone"), "{stdout}");

    // The settings file can name the baseline, relative to itself.
    dir.write(
        "labelint.toml",
        "[lint]\nbaseline = \"labelint-baseline.json\"\n",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), ["duplicate-box"]);
    // The JSON summary says which settings and baseline were used.
    assert_eq!(report["schema"], 1);
    let summary = &report["summary"];
    assert!(
        summary["settings"]
            .as_str()
            .unwrap()
            .ends_with("labelint.toml"),
        "{summary:#}"
    );
    assert_eq!(summary["baseline"]["hidden"], 2);
    assert_eq!(summary["baseline"]["gone"], 1);
    // And each issue names its image.
    assert!(
        report["issues"][0]["image"]
            .as_str()
            .unwrap()
            .ends_with("images/train/img2.png"),
        "{report:#}"
    );
}

#[test]
fn convert_refuses_non_empty_output() {
    let src = TempDir::new("conv-refuse");
    clean_yolo(&src);
    let (code, _, stderr) = labelint(&[
        "convert",
        s(src.path()),
        "--to",
        "coco",
        "--out",
        s(src.path()),
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("not empty"), "{stderr}");
}

#[test]
fn split_writes_ultralytics_lists() {
    let dir = TempDir::new("split");
    for i in 0..20 {
        dir.png(&format!("images/img{i}.png"), 16, 16, i);
        let class = if i % 5 == 0 { 1 } else { 0 };
        dir.write(
            &format!("labels/img{i}.txt"),
            &format!("{class} 0.5 0.5 0.5 0.5\n"),
        );
    }
    dir.write("classes.txt", "a\nb\n");
    let (code, stdout, stderr) =
        labelint(&["split", s(dir.path()), "--ratios", "0.5,0.5", "--seed", "3"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let train = fs::read_to_string(dir.path().join("train.txt")).unwrap();
    let val = fs::read_to_string(dir.path().join("val.txt")).unwrap();
    assert_eq!(train.lines().count(), 10);
    assert_eq!(val.lines().count(), 10);
    assert!(train.lines().all(|l| l.starts_with("./images/img")));
    // The rare class (4 images) is split evenly.
    let rare = |text: &str| {
        text.lines()
            .filter(|l| {
                let n: u32 = l
                    .trim_start_matches("./images/img")
                    .trim_end_matches(".png")
                    .parse()
                    .unwrap();
                n.is_multiple_of(5)
            })
            .count()
    };
    assert_eq!((rare(&train), rare(&val)), (2, 2));
    // Refuses to overwrite.
    assert_eq!(labelint(&["split", s(dir.path())]).0, 2);
}

#[test]
fn split_prints_clean_list_paths() {
    // `path: .` in data.yaml used to show up as `dir/./train.txt`, with
    // backslashes on Windows.
    let dir = TempDir::new("split-paths");
    for i in 0..4 {
        dir.png(&format!("images/train/img{i}.png"), 16, 16, i);
        dir.write(&format!("labels/train/img{i}.txt"), "0 0.5 0.5 0.5 0.5\n");
    }
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/train\nnames:\n  0: a\n",
    );
    let yaml = dir.path().join("data.yaml");
    let (code, stdout, stderr) = labelint(&["split", s(&yaml), "--group", "none"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let shown: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.split_once("-> ").map(|(_, p)| p))
        .collect();
    assert_eq!(shown.len(), 2, "{stdout}");
    for path in shown {
        assert!(!path.contains('\\') && !path.contains("/./"), "{stdout}");
        assert!(
            path.ends_with("/train.txt") || path.ends_with("/val.txt"),
            "{stdout}"
        );
    }
}

#[test]
fn split_keeps_related_images_together() {
    // Six scenes, each saved twice under different names.
    let dir = TempDir::new("split-dups");
    for i in 0..12u32 {
        let name = format!("scene{}_{}", i / 2, i % 2);
        dir.png(&format!("images/{name}.png"), 64, 48, i / 2 + 1);
        dir.write(&format!("labels/{name}.txt"), "0 0.5 0.5 0.5 0.5\n");
    }
    dir.write("classes.txt", "a\n");
    let (code, stdout, stderr) =
        labelint(&["split", s(dir.path()), "--ratios", "0.5,0.5", "--seed", "3"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("Kept 12 images together in 6 groups (largest: 2 images)"),
        "{stdout}"
    );
    let val = fs::read_to_string(dir.path().join("val.txt")).unwrap();
    assert_eq!(val.lines().count(), 6, "{val}");
    for scene in 0..6 {
        let copies = val
            .lines()
            .filter(|l| l.contains(&format!("scene{scene}_")))
            .count();
        assert!(copies == 0 || copies == 2, "scene {scene} was split: {val}");
    }

    // Four clips of three different-looking frames, grouped by name.
    let dir = TempDir::new("split-names");
    for i in 0..12u32 {
        let name = format!("clip{}_{}", i / 3, i % 3);
        dir.png(&format!("images/{name}.png"), 64, 48, i + 1);
        dir.write(&format!("labels/{name}.txt"), "0 0.5 0.5 0.5 0.5\n");
    }
    dir.png("images/extra.png", 64, 48, 50);
    dir.write("labels/extra.txt", "0 0.5 0.5 0.5 0.5\n");
    dir.write("classes.txt", "a\n");
    let (code, stdout, stderr) = labelint(&[
        "split",
        s(dir.path()),
        "--group",
        "none",
        "--group-by",
        r"^(clip\d+)_",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("Kept 12 images together in 4 groups (largest: 3 images)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("--group-by did not match 1 image;"),
        "{stdout}"
    );
    let val = fs::read_to_string(dir.path().join("val.txt")).unwrap();
    for clip in 0..4 {
        let frames = val
            .lines()
            .filter(|l| l.contains(&format!("clip{clip}_")))
            .count();
        assert!(frames == 0 || frames == 3, "clip {clip} was split: {val}");
    }
    let (code, _, stderr) = labelint(&["split", s(dir.path()), "--group-by", "(", "--force"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("invalid regex"), "{stderr}");
}

/// A MOT sequence at `at` with `frames` frames of 64x48 px and `gt` as its
/// `gt/gt.txt`.
fn mot_sequence(dir: &TempDir, at: &str, frames: u32, gt: &str) {
    let name = at.rsplit('/').next().unwrap();
    dir.write(
        &format!("{at}/seqinfo.ini"),
        &format!(
            "[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={frames}\nimWidth=64\nimHeight=48\nimExt=.png\n"
        ),
    );
    for f in 1..=frames {
        dir.noise(&format!("{at}/img1/{f:06}.png"), 64, 48, f);
    }
    dir.write(&format!("{at}/gt/gt.txt"), gt);
}

#[test]
fn mot_stats_counts_videos_tracks_and_lengths() {
    let dir = TempDir::new("mot-stats");
    // train/SEQ-01: track 1 (2 frames), track 2 (4 frames)
    let mut gt1 = String::new();
    for f in 1..=4 {
        gt1 += &format!("{f},2,10,10,8,8,1,1,1\n");
        if f <= 2 {
            gt1 += &format!("{f},1,30,10,8,8,1,1,1\n");
        }
    }
    mot_sequence(&dir, "MOT/train/SEQ-01", 4, &gt1);

    // train/SEQ-02: track 1 (6 frames)
    let mut gt2 = String::new();
    for f in 1..=6 {
        gt2 += &format!("{f},1,20,20,8,8,1,1,1\n");
    }
    mot_sequence(&dir, "MOT/train/SEQ-02", 6, &gt2);

    // val/SEQ-03: track 1 (3 frames)
    let mut gt3 = String::new();
    for f in 1..=3 {
        gt3 += &format!("{f},1,25,25,8,8,1,1,1\n");
    }
    mot_sequence(&dir, "MOT/val/SEQ-03", 3, &gt3);

    let (code, stdout, _) = labelint(&["stats", s(&dir.path().join("MOT"))]);
    assert_eq!(code, 0);
    assert!(stdout.contains("Videos: 3 videos, 4 tracks"), "{stdout}");
    assert!(
        stdout.contains("Track length (frames): shortest 2, median 3.5, longest 6"),
        "{stdout}"
    );

    let (code, stdout, _) = labelint(&["stats", s(&dir.path().join("MOT")), "--output", "json"]);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["schema"], 1);
    assert_eq!(v["videos"]["videos"], 3);
    assert_eq!(v["videos"]["tracks"], 4);
    assert_eq!(v["videos"]["splits"][0]["name"], "train");
    assert_eq!(v["videos"]["splits"][0]["videos"], 2);
    assert_eq!(v["videos"]["splits"][0]["tracks"], 3);
    assert_eq!(v["videos"]["splits"][1]["name"], "val");
    assert_eq!(v["videos"]["splits"][1]["videos"], 1);
    assert_eq!(v["videos"]["splits"][1]["tracks"], 1);
    assert_eq!(v["videos"]["track_length"]["min"], 2);
    assert_eq!(v["videos"]["track_length"]["median"], 3.5);
    assert_eq!(v["videos"]["track_length"]["max"], 6);
}

#[test]
fn mot_tracks_are_checked() {
    let dir = TempDir::new("mot");
    let mut gt = String::new();
    for f in 1..=12 {
        // Track 1 walks right by a pixel a frame, then someone else 30 px
        // on takes its id in frame 9.
        let x = 2 + f + if f >= 9 { 30 } else { 0 };
        gt += &format!("{f},1,{x},10,6,12,1,1,1\n");
        // Track 2 stands still; frame 6 gives it a second box.
        gt += &format!("{f},2,40,20,8,16,1,1,0.8\n");
        if f == 6 {
            gt += "6,2,10,30,8,8,1,1,1\n";
        }
        // Track 3 is a pedestrian, then a car from frame 8, and a box that
        // evaluation ignores (flag 0).
        gt += &format!("{f},3,50,30,6,6,1,{},1\n", if f >= 8 { 3 } else { 1 });
    }
    gt += "7,4,x,1,1,1,1,1,1\n";
    mot_sequence(&dir, "MOT/train/SEQ-01", 12, &gt);

    let (code, stdout, _) = labelint(&["stats", s(&dir.path().join("MOT"))]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains("mot dataset: 12 images, 37 boxes"),
        "{stdout}"
    );
    assert!(stdout.contains("Videos: 1 video, 3 tracks"), "{stdout}");
    assert!(
        stdout.contains("Track length (frames): shortest 12, median 12, longest 12"),
        "{stdout}"
    );

    let (code, report) = json_lint(&[s(&dir.path().join("MOT"))]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["format"], "mot");
    let mut rules = rules_of(&report);
    rules.sort();
    assert_eq!(
        rules,
        [
            "parse-error",
            "repeated-track-id",
            "track-class-change",
            "track-jump"
        ],
        "{report:#}"
    );
    let gt_file = |i: &Value| i["file"].as_str().unwrap().replace('\\', "/");
    let repeated = find(&report, "repeated-track-id");
    assert!(gt_file(repeated).ends_with("MOT/train/SEQ-01/gt/gt.txt"));
    assert_eq!(repeated["line"], 18);
    assert_eq!(
        repeated["message"],
        "track 2 has another box in frame 6 (line 17); one id is one object"
    );
    assert_eq!(repeated["severity"], "error");
    let change = find(&report, "track-class-change");
    assert_eq!(change["line"], 25);
    assert_eq!(
        change["message"],
        "track 3 is `pedestrian` up to frame 7 and `car` in frame 8 (`pedestrian` in 7, `car` in 5 frames)"
    );
    let jump = find(&report, "track-jump");
    assert_eq!(jump["line"], 26);
    assert!(
        jump["message"]
            .as_str()
            .unwrap()
            .starts_with("track 1 moves 31 px between frames 8 and 9, 3.7 times its size"),
        "{jump:#}"
    );
    assert!(jump["image"].as_str().unwrap().ends_with("000009.png"));
    assert!(
        jump["other_image"]
            .as_str()
            .unwrap()
            .ends_with("000008.png")
    );
    assert_eq!(jump["split"], "train");
    let parse = find(&report, "parse-error");
    assert_eq!(parse["line"], 38);
    assert_eq!(parse["message"], "MOT line: left `x` is not a number");

    // The gt.txt itself, and the sequence folder, are read the same way.
    for path in [
        dir.path().join("MOT/train/SEQ-01/gt/gt.txt"),
        dir.path().join("MOT/train/SEQ-01"),
    ] {
        let (_, report) = json_lint(&[s(&path)]);
        assert_eq!(report["summary"]["images"], 12, "{path:?}");
        assert_eq!(find(&report, "track-jump")["line"], 26);
    }
}

#[test]
fn mot_without_frames_or_labels_txt() {
    // A CVAT "MOT 1.1" export: no seqinfo.ini, classes in gt/labels.txt.
    let dir = TempDir::new("mot-cvat");
    dir.write("gt/labels.txt", "person\ncar\nbike\n");
    dir.write(
        "gt/gt.txt",
        "1,1,5,5,10,10,1,1,1\n2,1,6,5,10,10,1,1,1\n2,2,30,20,8,8,1,2,1\n",
    );
    for f in 1..=3 {
        dir.noise(&format!("img1/{f:06}.jpg"), 64, 48, f);
    }
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["images"], 3);
    assert_eq!(report["summary"]["classes"], 3);
    assert_eq!(rules_of(&report), ["unused-class"], "{report:#}");

    // Labels without the frames: one issue, not one per frame.
    let dir = TempDir::new("mot-labels-only");
    dir.write(
        "MOT17/train/MOT17-02/seqinfo.ini",
        "[Sequence]\nimDir=img1\nseqLength=600\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n",
    );
    dir.write("MOT17/train/MOT17-02/gt/gt.txt", "1,1,5,5,10,10,1,1,1\n");
    let (code, report) = json_lint(&[s(&dir.path().join("MOT17"))]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["images"], 600);
    assert_eq!(rules_of(&report), ["images-not-found"], "{report:#}");
}

#[test]
fn mot_boxes_at_the_border_and_ignored_boxes() {
    // A person partly out of the picture, as MOT17 draws them, a box wholly
    // out of it, and a thin pole that evaluation ignores (flag 0).
    let dir = TempDir::new("mot-border");
    // A person walking out on the left is a sliver, not a thin box.
    let gt =
        "1,1,-20,5,30,30,1,1,1\n1,2,70,5,10,10,1,1,1\n1,3,5,5,1,40,0,9,1\n1,4,0,5,1,30,1,1,1\n";
    mot_sequence(&dir, "V", 1, gt);
    let (_, report) = json_lint(&[s(&dir.path().join("V"))]);
    assert_eq!(rules_of(&report), ["box-out-of-bounds"], "{report:#}");
    assert_eq!(find(&report, "box-out-of-bounds")["line"], 2);
}

#[test]
fn split_keeps_each_video_in_one_split() {
    let dir = TempDir::new("mot-split");
    for v in 1..=4 {
        let gt: String = (1..=5)
            .map(|f| format!("{f},1,{},5,10,10,1,1,1\n", 5 + f))
            .collect();
        mot_sequence(&dir, &format!("videos/V{v}"), 5, &gt);
    }
    let (code, stdout, stderr) = labelint(&[
        "split",
        s(&dir.path().join("videos")),
        "--ratios",
        "0.5,0.5",
        "--group",
        "none",
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let val = fs::read_to_string(dir.path().join("videos/val.txt")).unwrap();
    assert_eq!(val.lines().count(), 10, "{val}");
    for v in 1..=4 {
        let frames = val
            .lines()
            .filter(|l| l.contains(&format!("V{v}/")))
            .count();
        assert!(frames == 0 || frames == 5, "video {v} was split: {val}");
    }
}

/// The four corners of a `w` x `h` px box turned by `deg` degrees around
/// `(cx, cy)`, as a line of a 100x100 image.
fn turned(class: i64, cx: f64, cy: f64, w: f64, h: f64, deg: f64) -> String {
    let (s, c) = deg.to_radians().sin_cos();
    let corners = [(-w, -h), (w, -h), (w, h), (-w, h)].map(|(x, y)| {
        let (x, y) = (x / 2.0, y / 2.0);
        let (px, py) = (cx + x * c - y * s, cy + x * s + y * c);
        format!(" {:.6} {:.6}", px / 100.0, py / 100.0)
    });
    format!("{class}{}\n", corners.concat())
}

#[test]
fn oriented_boxes_are_checked_as_turned_boxes() {
    let dir = TempDir::new("obb");
    dir.write("classes.txt", "ship\nplane\n");
    dir.png("images/a.png", 100, 100, 1);
    let ship = turned(0, 40.0, 40.0, 40.0, 10.0, 30.0);
    let v: Vec<&str> = ship.split_whitespace().collect();
    // The same box, starting at another corner and going the other way round.
    let again = [0, 5, 6, 3, 4, 1, 2, 7, 8].map(|i| v[i]).join(" ");
    let rows = [
        ship.clone(),
        again + "\n",
        ship.replacen('0', "1", 1),
        // An X of two bars: the upright boxes around them are the same.
        turned(1, 70.0, 70.0, 40.0, 4.0, 45.0),
        turned(1, 70.0, 70.0, 40.0, 4.0, -45.0),
        // Cut off at the border, which is normal for an oriented box.
        turned(1, 97.0, 20.0, 20.0, 10.0, 20.0),
        // Corners on one line, then 1 px wide along the diagonal.
        String::from("1 0.1 0.6 0.2 0.7 0.3 0.8 0.15 0.65\n"),
        turned(1, 20.0, 85.0, 15.0, 1.0, 45.0),
    ];
    dir.write("labels/a.txt", &rows.concat());
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    let mut found: Vec<(u64, &str)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["line"].as_u64().unwrap(), i["rule"].as_str().unwrap()))
        .collect();
    found.sort_unstable();
    assert_eq!(
        found,
        [
            (2, "duplicate-box"),
            (3, "conflicting-labels"),
            (7, "degenerate-box"),
            (8, "tiny-box"),
        ],
        "{report:#}"
    );

    // With other polygons than quads it is a segmentation dataset, whose
    // polygons are checked through the box around them.
    let star = "1 0.1 0.6 0.2 0.7 0.3 0.8 0.15 0.65 0.12 0.9\n";
    dir.write("labels/a.txt", &[&ship, star].concat());
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), Vec::<String>::new());
}

#[test]
fn names_the_box_files_of_a_polygon_split() {
    let dir = TempDir::new("mixed-files");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames: [ship]\n",
    );
    for (i, split) in ["train", "train", "train", "val"].iter().enumerate() {
        dir.png(&format!("images/{split}/{i}.png"), 100, 100, i as u32);
        dir.write(
            &format!("labels/{split}/{i}.txt"),
            &turned(0, 50.0, 50.0, 40.0, 10.0, 30.0),
        );
    }
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!((code, rules_of(&report)), (0, vec![]));

    dir.write("labels/train/1.txt", "\n0 0.5 0.5 0.2 0.2\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!((code, rules_of(&report).len()), (1, 1));
    let issue = find(&report, "mixed-label-files");
    assert!(
        issue["file"]
            .as_str()
            .unwrap()
            .ends_with("labels/train/1.txt")
    );
    assert_eq!(issue["line"], 2);
    assert_eq!(issue["severity"], "error");
    let message = issue["message"].as_str().unwrap();
    assert!(
        message.contains("2 of the 3 labelled images in split `train` have oriented boxes"),
        "{message}"
    );

    // Now most files have boxes, so the one with a polygon is the odd one. A
    // detection model can still train.
    dir.write("labels/train/2.txt", "0 0.5 0.5 0.2 0.2\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!((code, rules_of(&report).len()), (0, 1));
    let issue = find(&report, "mixed-label-files");
    assert!(
        issue["file"]
            .as_str()
            .unwrap()
            .ends_with("labels/train/0.txt")
    );
    assert_eq!(issue["severity"], "warning");
}

/// The rule and message of every issue, in report order.
fn messages(report: &Value) -> Vec<String> {
    report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            format!(
                "{}: {}",
                i["rule"].as_str().unwrap(),
                i["message"].as_str().unwrap()
            )
        })
        .collect()
}

#[test]
fn checks_and_converts_a_cvat_file() {
    let dir = TempDir::new("cvat");
    dir.png("images/Train/a b.png", 100, 100, 1);
    dir.png("images/Validation/c.png", 100, 100, 2);
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><project><labels>
    <label><name>ship</name><type>any</type></label>
    <label><name>car</name><type>any</type></label>
    <label><name>lane</name><type>any</type></label>
    <label><name>bus</name><type>rectangle</type></label>
    <label><name>body</name><type>skeleton</type></label>
    <label><name>1</name><type>points</type><parent>body</parent></label>
  </labels></project></meta>
  <image id="0" name="a b.png" subset="Train" task_id="4" width="100" height="100">
    <box label="ship" xtl="20.00" ytl="45.00" xbr="60.00" ybr="55.00" rotation="30.00" z_order="0"/>
    <box label="ship" xtl="35.00" ytl="30.00" xbr="45.00" ybr="70.00" rotation="300.00" z_order="0"/>
    <box label="ship" xtl="20.00" ytl="45.00" xbr="60.00" ybr="55.00" rotation="330.00" z_order="0"/>
    <box label="car" xtl="70.00" ytl="70.00" xbr="80.00" ybr="70.00" z_order="0">
      <attribute name="colour">red</attribute>
    </box>
    <box xtl="70.00" ytl="10.00" xbr="80.00" ybr="20.00"/>
    <polyline label="lane" points="1.00,2.00;3.00,4.00"/>
  </image>
  <image id="1" name="c.png" subset="Validation" task_id="5" width="100" height="90">
    <box label="car" xtl="70.00" ytl="70.00" xbr="80.00" ybr="80.00" occluded="0"/>
    <box label="ship" xtl="10.00" ytl="10.00" xbr="30.00" ybr="30.00" rotation="45.00"/>
  </image>
</annotations>
"#;
    dir.write("annotations.xml", xml);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    assert_eq!(report["summary"]["format"], "cvat");
    let mut found: Vec<(u64, &str)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["line"].as_u64().unwrap_or(0), i["rule"].as_str().unwrap()))
        .collect();
    found.sort_unstable();
    assert_eq!(
        found,
        [
            (0, "not-checked"),
            (0, "size-mismatch"),
            (0, "unused-class"),
            // The second box is the first one, drawn upright and turned.
            (14, "duplicate-box"),
            (16, "degenerate-box"),
            (19, "parse-error"),
        ],
        "{report:#}"
    );
    let all = messages(&report).join("\n");
    assert!(all.contains("parse-error: <box> has no label"), "{all}");
    assert!(all.contains("not checked: polylines (1)"), "{all}");
    // `lane` is used by a line, and the skeleton `body` is a class; its
    // keypoint `1` is not.
    assert!(
        all.contains("2 of 4 classes have no annotations: bus (2), body (3)"),
        "{all}"
    );

    let (_, stdout, _) = labelint(&["fix", s(&dir.path().join("annotations.xml"))]);
    assert!(stdout.contains("export again"), "{stdout}");

    // Boxes and turned boxes make an OBB dataset, with the classes in the
    // order of the file.
    let out = dir.path().join("yolo");
    let (code, _, stderr) = labelint(&["convert", s(dir.path()), "--to", "yolo", "--out", s(&out)]);
    assert_eq!(code, 0, "{stderr}");
    // Subsets keep their case, which Linux needs to find `images/Train`.
    let mut splits: Vec<_> = fs::read_dir(out.join("labels"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    splits.sort();
    assert_eq!(splits, ["Train", "Validation"]);
    let rows = fs::read_to_string(out.join("labels/Validation/c.txt")).unwrap();
    let rows: Vec<&str> = rows.lines().collect();
    assert_eq!(
        rows[0],
        "1 0.700000 0.700000 0.800000 0.700000 0.800000 0.800000 0.700000 0.800000"
    );
    assert!(
        rows[1].starts_with("0 0.200000 0.058579 0.341421 0.200000 "),
        "{}",
        rows[1]
    );
}

#[test]
fn reads_cvat_skeletons_as_keypoints() {
    let dir = TempDir::new("cvat-skeleton");
    dir.png("images/a.png", 100, 80, 1);
    dir.png("images/b.png", 100, 80, 2);
    // CVAT writes a skeleton's drawing as escaped markup in <svg>.
    let svg = r#"&lt;line data-type="edge" data-node-from="1" data-node-to="2"&gt;&lt;/line&gt;&lt;line data-type="edge" data-node-from="1" data-node-to="3"&gt;&lt;/line&gt;&lt;circle r="1.5" data-type="element node" data-element-id="1" data-node-id="1" data-label-name="nose"&gt;&lt;/circle&gt;&lt;circle data-node-id="2" data-label-name="left_eye"&gt;&lt;/circle&gt;&lt;circle data-node-id="3" data-label-name="right_eye"&gt;&lt;/circle&gt;"#;
    let xml = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><labels>
    <label><name>person</name><type>skeleton</type><attributes/><svg>{svg}</svg></label>
    <label><name>nose</name><type>points</type><attributes/><parent>person</parent></label>
    <label><name>left_eye</name><type>points</type><attributes/><parent>person</parent></label>
    <label><name>right_eye</name><type>points</type><attributes/><parent>person</parent></label>
  </labels></task></meta>
  <image id="0" name="a.png" width="100" height="80">
    <skeleton label="person" source="manual" z_order="0">
      <points label="right_eye" source="manual" outside="1" occluded="0" points="60.00,20.00"/>
      <points label="nose" source="manual" outside="0" occluded="0" points="50.00,30.00"/>
      <points label="left_eye" source="manual" outside="0" occluded="1" points="40.00,20.00"/>
    </skeleton>
  </image>
  <image id="1" name="b.png" width="100" height="80">
    <skeleton label="person" source="manual" z_order="0">
      <points label="nose" source="manual" outside="0" occluded="0" points="10.00,10.00"/>
      <points label="left_eye" source="manual" outside="1" occluded="0" points="5.00,5.00"/>
      <points label="right_eye" source="manual" outside="1" occluded="0" points="15.00,5.00"/>
    </skeleton>
    <skeleton label="person" source="manual" z_order="0">
      <points label="nose" source="manual" outside="1" occluded="0" points="70.00,70.00"/>
      <points label="left_eye" source="manual" outside="1" occluded="0" points="65.00,65.00"/>
      <points label="right_eye" source="manual" outside="1" occluded="0" points="75.00,65.00"/>
    </skeleton>
  </image>
</annotations>
"#
    );
    dir.write("annotations.xml", &xml);
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(report["summary"]["annotations"], 2, "{report:#}");
    // The skeleton with every point outside is left out; the one with a
    // single point has no box.
    let issues: Vec<(&str, &str)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["rule"].as_str().unwrap(), i["message"].as_str().unwrap()))
        .collect();
    assert_eq!(
        issues,
        [
            (
                "degenerate-box",
                "the labelled points of this skeleton span no area (0 x 0), so the box around them, which YOLO and COCO need, is empty"
            ),
            (
                "keypoint-never-labelled",
                "keypoint `right_eye` (2) is labelled in none of the 2 objects, so a model never learns it"
            )
        ],
        "{report:#}"
    );

    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(
        v["keypoints"][0]["points"],
        serde_json::json!([
            {"name": "nose", "labelled": 2},
            {"name": "left_eye", "labelled": 1},
            {"name": "right_eye", "labelled": 0},
        ])
    );

    // To YOLO pose for Ultralytics: three values per keypoint, the names,
    // and the flip_idx they give.
    let yolo = dir.path().join("yolo");
    let (code, _, stderr) =
        labelint(&["convert", s(dir.path()), "--to", "yolo", "--out", s(&yolo)]);
    assert_eq!(code, 0, "{stderr}");
    let yaml = fs::read_to_string(yolo.join("data.yaml")).unwrap();
    assert!(
        yaml.contains("kpt_shape: [3, 3]\nflip_idx: [0, 2, 1]\n"),
        "{yaml}"
    );
    assert!(yaml.contains("    - \"left_eye\"\n"), "{yaml}");
    // Without subsets, the split is `all`.
    let line = fs::read_to_string(yolo.join("labels/all/a.txt")).unwrap();
    assert_eq!(
        line.trim(),
        "0 0.450000 0.312500 0.100000 0.125000 0.500000 0.375000 2 0.400000 0.250000 1 0.000000 0.000000 0"
    );

    // To COCO keypoints, with the skeleton's edges.
    let coco = dir.path().join("coco");
    let (code, _, stderr) =
        labelint(&["convert", s(dir.path()), "--to", "coco", "--out", s(&coco)]);
    assert_eq!(code, 0, "{stderr}");
    let file = coco.join("annotations/instances_all.json");
    let v: Value = serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(
        v["categories"][0]["keypoints"],
        serde_json::json!(["nose", "left_eye", "right_eye"])
    );
    assert_eq!(
        v["categories"][0]["skeleton"],
        serde_json::json!([[1, 2], [1, 3]])
    );
    assert_eq!(
        v["annotations"][0]["keypoints"],
        serde_json::json!([50.0, 30.0, 2, 40.0, 20.0, 1, 0.0, 0.0, 0])
    );
    assert_eq!(v["annotations"][0]["num_keypoints"], 2);
}

#[test]
fn reads_cvat_skeleton_tracks() {
    let dir = TempDir::new("cvat-skeleton-video");
    // In a video, the label is on the <track>, and a skeleton whose points
    // are all outside has left the picture.
    let frame = |f: u32, outside: u32| {
        format!(
            r#"<skeleton frame="{f}" keyframe="1" z_order="0"><points label="head" keyframe="1" outside="{outside}" occluded="0" points="10.00,10.00"/><points label="tail" keyframe="1" outside="{outside}" occluded="0" points="30.00,20.00"/></skeleton>"#
        )
    };
    let xml = format!(
        r#"<annotations><meta><task><id>5</id><original_size><width>64</width><height>48</height></original_size></task></meta><track id="0" label="fish" source="manual">{}{}</track></annotations>"#,
        frame(0, 0),
        frame(1, 1)
    );
    dir.write("annotations.xml", &xml);
    let (code, stdout, _) = labelint(&[
        "stats",
        s(&dir.path().join("annotations.xml")),
        "--output",
        "json",
    ]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["annotations"], 1, "{v:#}");
    assert_eq!(
        v["keypoints"][0]["points"],
        serde_json::json!([{"name": "head", "labelled": 1}, {"name": "tail", "labelled": 1}])
    );
}

#[test]
fn reads_the_frames_of_a_cvat_video() {
    let dir = TempDir::new("cvat-video");
    dir.png("images/frame_000004.png", 64, 48, 1);
    let track = |id: u32, label: &str, shapes: &str| {
        format!(r#"<track id="{id}" label="{label}">{shapes}</track>"#)
    };
    let at = |frame: u32, outside: u32, x: u32| {
        format!(
            r#"<box frame="{frame}" keyframe="1" outside="{outside}" occluded="0" xtl="{x}" ytl="5" xbr="{}" ybr="15"/>"#,
            x + 10
        )
    };
    let xml = format!(
        "<annotations><meta><task><id>5</id><original_size><width>64</width><height>48</height></original_size></task></meta>{}{}</annotations>",
        track(0, "car", &(at(4, 0, 5) + &at(5, 0, 60) + &at(6, 1, 5))),
        track(1, "car", &at(4, 0, 5)),
    );
    dir.write("annotations.xml", &xml);
    let (_, report) = json_lint(&[s(&dir.path().join("annotations.xml"))]);
    // Frame 6 is where the car left, and frame 5 was not exported.
    assert_eq!(report["summary"]["images"], 2, "{report:#}");
    assert_eq!(report["summary"]["annotations"], 3);
    let mut rules = rules_of(&report);
    rules.sort_unstable();
    assert_eq!(
        rules,
        ["box-out-of-bounds", "duplicate-box", "missing-image"]
    );

    // The tracks of a video are checked: in frame 7 another car takes the id.
    let shapes: String = (0..12)
        .map(|f| at(f, 0, f + if f >= 7 { 30 } else { 0 }))
        .collect();
    let xml = format!(
        "<annotations><meta><task><id>5</id><original_size><width>64</width><height>48</height></original_size></task></meta>\n{}\n</annotations>",
        track(3, "car", &shapes.replace("/><", "/>\n<")),
    );
    dir.write("annotations.xml", &xml);
    let (_, report) = json_lint(&[s(&dir.path().join("annotations.xml"))]);
    let jump = find(&report, "track-jump");
    assert_eq!(jump["line"], 9, "{report:#}");
    assert!(
        jump["message"]
            .as_str()
            .unwrap()
            .starts_with("track 3 moves 31 px between frames 6 and 7"),
        "{jump:#}"
    );
}

#[test]
fn checks_and_converts_a_label_studio_export() {
    let dir = TempDir::new("label-studio");
    dir.png("photos/cat 1.png", 200, 100, 1);
    dir.png("photos/dog.png", 200, 100, 2);
    let region = |id: &str, value: Value| {
        serde_json::json!({
            "id": id, "type": "rectanglelabels", "from_name": "label", "to_name": "image",
            "original_width": 200, "original_height": 100, "value": value
        })
    };
    let rect = |x: f64, rotation: f64, labels: &[&str]| {
        serde_json::json!({
            "x": x, "y": 20, "width": 20, "height": 20, "rotation": rotation,
            "rectanglelabels": labels
        })
    };
    let task = |id: u32, image: &str, annotations: Value| serde_json::json!({"id": id, "data": {"image": image}, "annotations": annotations});
    let tasks = serde_json::json!([
        task(
            11,
            "/data/upload/3/1a2b3c4d-cat%201.png",
            serde_json::json!([
                {"created_at": "2026-02-02T10:00:00Z", "result": []},
                {"created_at": "2026-02-01T10:00:00Z", "result": [
                    region("a", rect(10.0, 0.0, &["cat"])),
                    region("b", rect(10.5, 0.0, &["cat"])),
                    region("c", rect(60.0, 90.0, &["cat", "dog"])),
                    region("d", rect(70.0, 0.0, &[])),
                    {"id": "e", "type": "keypointlabels", "to_name": "image",
                     "value": {"x": 1, "y": 1, "width": 0.2, "keypointlabels": ["nose"]}},
                ]},
            ])
        ),
        task(12, "s3://bucket/photos/dog.png?x=1", serde_json::json!([])),
        task(
            13,
            "/data/upload/3/00000000-bird.png",
            serde_json::json!([{"was_cancelled": true, "result": []}])
        ),
    ]);
    dir.write("project-3.json", &tasks.to_string());

    let (code, report) = json_lint(&[s(dir.path()), "--images", s(&dir.path().join("photos"))]);
    assert_eq!(code, 1);
    assert_eq!(report["summary"]["format"], "labelstudio");
    // The skipped task is in no export.
    assert_eq!(report["summary"]["images"], 2);
    let mut found = messages(&report);
    found.sort_unstable();
    let expected = [
        "conflicting-labels: task 11, region 3 on `1a2b3c4d-cat 1.png`: box of class 1 (`dog`) overlaps region 3 of class 0 (`cat`) (IoU 1.00)",
        "duplicate-box: task 11, region 2 on `1a2b3c4d-cat 1.png`: box duplicates region 1 (same class, IoU 0.95)",
        "missing-label: task has no annotation",
        "not-checked: not checked: further annotations of a task (1), keypoints (1)",
        "parse-error: task 11, region 4 on `1a2b3c4d-cat 1.png`: has no label",
    ];
    assert_eq!(found.len(), expected.len(), "{found:#?}");
    for (message, start) in found.iter().zip(expected) {
        assert!(message.starts_with(start), "{message}");
    }

    let out = dir.path().join("yolo");
    let export = dir.path().join("project-3.json");
    let (code, _, stderr) = labelint(&["convert", s(&export), "--to", "yolo", "--out", s(&out)]);
    assert_eq!(code, 0, "{stderr}");
    let rows = fs::read_to_string(out.join("labels/all/1a2b3c4d-cat 1.txt")).unwrap();
    // A turned box is 40 x 20 px, not 20% x 20% of something.
    let turned = "0 0.600000 0.200000 0.600000 0.600000 0.500000 0.600000 0.500000 0.200000";
    assert!(rows.lines().any(|l| l == turned), "{rows}");

    // JSON-MIN has the same regions in another shape.
    let mut value = rect(10.0, 0.0, &["cat"]);
    value["original_width"] = 200.into();
    value["original_height"] = 100.into();
    let min =
        serde_json::json!([{"id": 11, "image": "photos/dog.png", "label": [value.clone(), value]}]);
    dir.write("min/export.json", &min.to_string());
    let (_, report) = json_lint(&[s(&dir.path().join("min"))]);
    assert_eq!(report["summary"]["annotations"], 2, "{report:#}");
    assert_eq!(rules_of(&report), ["duplicate-box"]);

    dir.write("min/export2.json", &min.to_string());
    let (code, _, stderr) = labelint(&["lint", s(&dir.path().join("min"))]);
    assert_eq!(code, 2);
    assert!(stderr.contains("2 Label Studio .json files"), "{stderr}");
}

#[test]
fn a_label_studio_box_far_outside_the_image_is_reported() {
    let dir = TempDir::new("label-studio-outside");
    dir.png("a.png", 100, 100, 1);
    dir.write(
        "export.json",
        r#"[{"id": 1, "image": "a.png", "label": [{"x": 90, "y": 10, "width": 120, "height": 20,
            "original_width": 100, "original_height": 100, "rectanglelabels": ["cat"]}]}]"#,
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(
        messages(&report),
        [
            "box-out-of-bounds: task 1, region 1 on `a.png`: box [90, 10, 210, 30] extends 110 px beyond the 100x100 image"
        ]
    );
}

#[test]
fn a_dataset_without_any_label_file_gets_a_hint() {
    // VisDrone and others keep their labels in `annotations/`.
    let dir = TempDir::new("no-labels-at-all");
    dir.png("images/a.png", 100, 100, 1);
    dir.png("images/b.png", 100, 100, 2);
    dir.write("annotations/a.txt", "68,40,20,10,1,4,0,0\n");
    let hint = "hint: none of the images has a label file";
    let (code, stdout, _) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(stdout.contains(hint), "{stdout}");
    dir.write("labels/a.txt", "0 0.5 0.5 0.2 0.2\n");
    let (_, stdout, _) = labelint(&["lint", s(dir.path())]);
    assert!(!stdout.contains(hint), "{stdout}");
}

#[test]
fn json_files_of_other_tools_are_errors_that_name_them() {
    let dir = TempDir::new("json-lists");
    // As Roboflow exports it. It was taken for a Label Studio project without
    // boxes, and nothing was wrong with it.
    dir.png("train/a.png", 100, 100, 1);
    dir.write(
        "train/_annotations.createml.json",
        r#"[{"image": "a.png", "annotations": [
            {"label": "cat", "coordinates": {"x": 40, "y": 40, "width": 30, "height": 20}}]}]"#,
    );
    dir.write(
        "results.json",
        r#"[{"image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4], "score": 0.5}]"#,
    );
    dir.write("broken.json", r#"{"images": 3}"#);
    dir.png("bdd/a.png", 100, 100, 1);
    dir.write(
        "bdd/labels.json",
        r#"[{"name": "a.png", "labels": [
            {"category": "car", "box2d": {"x1": 10, "y1": 10, "x2": 40, "y2": 30}}]}]"#,
    );
    for (path, why) in [
        ("train", "is a file of Create ML"),
        (
            "bdd",
            "holds a list in a layout that labelint does not know",
        ),
        ("results.json", "holds a list"),
        ("broken.json", "expected a sequence"),
    ] {
        let (code, _, stderr) = labelint(&["lint", s(&dir.path().join(path))]);
        assert_eq!(code, 2, "{stderr}");
        assert_eq!(stderr.matches(why).count(), 1, "{stderr}");
    }
}

#[test]
fn stats_and_rules_commands() {
    let dir = TempDir::new("stats");
    clean_yolo(&dir);
    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(v.get("videos").is_none());
    assert_eq!(v["images"], 4);
    assert_eq!(v["annotations"], 8);
    assert_eq!(v["classes"][1]["name"], "dog");
    assert_eq!(v["image_sizes"][0]["width"], 64);
    assert_eq!(v["class_balance"]["largest"]["name"], "dog");
    assert_eq!(v["class_balance"]["largest"]["images"], 4);
    assert_eq!(v["class_balance"]["smallest"]["name"], "cat");
    assert_eq!(v["class_balance"]["smallest"]["images"], 4);
    assert_eq!(v["class_balance"]["ratio"], 1.0);

    let (code, stdout, _) = labelint(&["stats", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains("yolo dataset: 4 images, 8 boxes"),
        "{stdout}"
    );
    assert!(
        stdout.contains("class balance: largest `dog` 4 images, smallest `cat` 4 images (1x)"),
        "{stdout}"
    );

    assert_eq!(v["labels_without_image"], 0);
    assert!(!stdout.contains("label files without images"));

    dir.write("labels/train/stray.txt", "0 0.5 0.5 0.2 0.2\n");
    let (code, stdout, _) = labelint(&["stats", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(
        stdout
            .lines()
            .any(|line| line == "label files without images: 1")
    );

    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["schema"], 1);
    assert_eq!(v["labelint"], env!("CARGO_PKG_VERSION"));
    assert_eq!(v["labels_without_image"], 1);
    assert_eq!(v["missing_images"], 0);
    assert_eq!(v["images"], 4);
    assert_eq!(v["annotations"], 8);

    let (code, stdout, _) = labelint(&["rules"]);
    assert_eq!(code, 0);
    let line_count = stdout.lines().count();
    assert_eq!(line_count, 53);
    assert!(stdout.contains("split-leakage") && stdout.contains("wrong-class"));

    let (code, stdout, _) = labelint(&["rules", "--output", "json"]);
    assert_eq!(code, 0);
    let rules_json: Value = serde_json::from_str(&stdout).unwrap();
    let arr = rules_json.as_array().unwrap();
    assert_eq!(arr.len(), line_count);
    let box_oob = arr
        .iter()
        .find(|r| r["code"] == "box-out-of-bounds")
        .unwrap();
    assert_eq!(box_oob["severity"], "warning");
    assert_eq!(box_oob["fixable"], true);
    assert!(!box_oob["summary"].as_str().unwrap().is_empty());
    assert!(!box_oob["advice"].as_str().unwrap().is_empty());

    let (code, stdout, _) = labelint(&["rules", "split-leakage", "--output", "json"]);
    assert_eq!(code, 0);
    let single: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(single["code"], "split-leakage");
    assert_eq!(single["severity"], "error");
    assert_eq!(single["fixable"], false);
    assert!(!single["summary"].as_str().unwrap().is_empty());
    assert!(!single["advice"].as_str().unwrap().is_empty());
}

#[test]
fn github_output_uses_workflow_commands() {
    let dir = TempDir::new("gh");
    clean_yolo(&dir);
    dir.write("labels/train/img0.txt", "0 0.5 0.5 1.5 0.2\n");
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "github"]);
    assert_eq!(code, 1);
    let line = stdout.lines().find(|l| l.starts_with("::error ")).unwrap();
    assert!(
        line.contains("img0.txt,line=1,title=labelint not-normalized::"),
        "{line}"
    );
}

#[test]
fn markdown_output_is_a_pull_request_comment() {
    let dir = TempDir::new("md");
    clean_yolo(&dir);
    dir.write("labels/train/img0.txt", "0 0.5 0.5 1.5 0.2\n");
    let out = dir.path().join("comment.md");
    let (code, stdout, stderr) = labelint(&[
        "lint",
        s(dir.path()),
        "--output",
        "markdown",
        "--output-file",
        s(&out),
    ]);
    assert_eq!(code, 1, "{stdout}{stderr}");
    let md = fs::read_to_string(&out).unwrap();
    assert!(md.starts_with("### labelint: 1 error"), "{md}");
    assert!(md.contains("<code>not-normalized</code>: 1 error"), "{md}");
    assert!(md.contains("img0.txt:1`"), "{md}");
}

#[test]
fn values_ultralytics_accepts_are_warnings_not_errors() {
    let dir = TempDir::new("tolerance");
    clean_yolo(&dir);
    // 0.5% past the border: Ultralytics loads the image, so only a warning.
    dir.write("labels/train/img0.txt", "0 1.005 0.5 0.2 0.2\n");
    // A polygon vertex past the border, as in DOTA crops.
    dir.write("labels/train/img1.txt", "1 -0.02 0.1 0.2 0.1 0.15 0.2\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    let rules = rules_of(&report);
    assert!(!rules.iter().any(|r| r == "not-normalized"), "{rules:?}");
    assert_eq!(
        rules.iter().filter(|r| *r == "box-out-of-bounds").count(),
        2,
        "{rules:?}"
    );
}

#[test]
fn utf8_bom_in_yolo_label_is_a_parse_error() {
    let dir = TempDir::new("bom");
    clean_yolo(&dir);
    dir.write(
        "labels/train/img0.txt",
        "\u{feff}0 0.25 0.25 0.2 0.2\n0 2.0 0.5 0.2 0.2\n",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    let bom = find(&report, "parse-error");
    assert_eq!(bom["line"], 1);
    assert!(
        bom["message"]
            .as_str()
            .unwrap()
            .contains("UTF-8 byte order mark")
    );
    let norm = find(&report, "not-normalized");
    assert_eq!(norm["line"], 2);
}

#[test]
fn truncated_jpeg_is_flagged_as_corrupt() {
    let dir = TempDir::new("trunc-jpg");
    clean_yolo(&dir);
    let mut buf = Vec::new();
    let img = image::RgbImage::from_fn(64, 48, |x, y| {
        image::Rgb([(x * 4) as u8, (y * 5) as u8, 128])
    });
    image::DynamicImage::ImageRgb8(img)
        .write_to(
            &mut std::io::Cursor::new(&mut buf),
            image::ImageFormat::Jpeg,
        )
        .unwrap();
    let jpg_path = dir.path().join("images/train/cut.jpg");
    fs::write(&jpg_path, &buf[..buf.len() / 2]).unwrap();
    dir.write("labels/train/cut.txt", "0 0.5 0.5 0.2 0.2\n");

    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    let issue = find(&report, "corrupt-image");
    assert_eq!(
        issue["message"],
        "JPEG is truncated: no end-of-image marker"
    );
}

#[test]
fn images_smaller_than_ten_pixels_are_flagged() {
    let dir = TempDir::new("tiny-img");
    clean_yolo(&dir);
    dir.png("images/train/img0.png", 8, 8, 99);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    let issue = find(&report, "image-too-small");
    assert_eq!(
        issue["message"],
        "image is 8x8 px; Ultralytics skips images under 10 px"
    );
}

#[test]
fn mixed_box_and_polygon_rows_are_flagged() {
    let dir = TempDir::new("mixed-rows");
    clean_yolo(&dir);
    dir.write(
        "labels/train/img0.txt",
        "0 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60\n1 0.3 0.6 0.1 0.1\n",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    let issue = find(&report, "mixed-label-rows");
    assert_eq!(issue["line"], 2);
}

/// The data embedded in an HTML report.
fn html_data(html: &str) -> Value {
    let start = r#"<script id="data" type="application/json">"#;
    let from = html.find(start).expect("data script") + start.len();
    let len = html[from..].find("</script>").expect("end of data script");
    serde_json::from_str(&html[from..from + len]).expect("report data is JSON")
}

#[test]
fn html_report_shows_each_issue_with_its_image() {
    let dir = TempDir::new("html");
    for i in 0..3 {
        dir.png(&format!("images/train/img{i}.png"), 64, 48, i + 1);
        dir.write(&format!("labels/train/img{i}.txt"), "0 0.5 0.5 0.4 0.4\n");
    }
    // A training image copied into val, and a box written twice.
    dir.png("images/val/copy.png", 64, 48, 1);
    dir.write("labels/val/copy.txt", "0 0.5 0.5 0.4 0.4\n");
    dir.write(
        "labels/train/img2.txt",
        "0 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.4 0.4\n",
    );
    // A class name that would end the data script if it were not escaped.
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: \"</script><b>x\"\n",
    );
    let yaml = dir.path().join("data.yaml");
    let (code, html, stderr) = labelint(&["lint", s(&yaml), "--deep", "-o", "html"]);
    assert_eq!(code, 1, "{stderr}");
    assert!(html.starts_with("<!DOCTYPE html>"), "{html}");
    assert!(!html.contains("</script><b>"));

    let data = html_data(&html);
    assert_eq!(data["classes"]["0"], "</script><b>x");
    let issues = data["issues"].as_array().unwrap();
    let find = |rule: &str| {
        issues
            .iter()
            .find(|i| i["rule"] == rule)
            .unwrap_or_else(|| panic!("no {rule}: {issues:?}"))
    };

    let leak = find("split-leakage");
    assert_eq!(leak["split"], "val");
    let (item, other) = (
        &data["items"][leak["item"].to_string()],
        &data["items"][leak["other"].to_string()],
    );
    assert!(
        item["name"]
            .as_str()
            .unwrap()
            .ends_with("images/val/copy.png"),
        "{item}"
    );
    assert!(
        other["name"]
            .as_str()
            .unwrap()
            .ends_with("images/train/img0.png"),
        "{other}"
    );
    for pic in [item, other] {
        assert!(
            pic["thumb"]
                .as_str()
                .unwrap()
                .starts_with("data:image/jpeg;base64,")
        );
        assert_eq!(pic["size"], serde_json::json!([64, 48]));
    }

    // The third line repeats the first: the report marks the third box.
    let dup = find("duplicate-box");
    assert_eq!(dup["line"], 3);
    assert_eq!(dup["annotation"], 2);
    let boxes = &data["items"][dup["item"].to_string()]["boxes"];
    assert_eq!(boxes[2], serde_json::json!([0, 0.3, 0.3, 0.7, 0.7]));

    // Only the first issue of each rule gets pictures with --max-per-rule 1.
    let (_, html, _) = labelint(&[
        "lint",
        s(&yaml),
        "--deep",
        "-o",
        "html",
        "--max-per-rule",
        "1",
    ]);
    let data = html_data(&html);
    let rules = data["rules"].as_array().unwrap().len();
    assert!(data["items"].as_object().unwrap().len() <= 2 * rules);

    let (code, _, stderr) = labelint(&["stats", s(&yaml), "-o", "html"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("invalid value 'html'"), "{stderr}");
}

#[test]
fn voc_image_in_two_image_sets_leaks() {
    let dir = TempDir::new("voc-leak");
    dir.png("JPEGImages/x.png", 64, 48, 1);
    dir.write(
        "Annotations/x.xml",
        "<annotation>\n  <filename>x.png</filename>\n  <size><width>64</width><height>48</height></size>\n  <object>\n    <name>car</name>\n    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox>\n  </object>\n</annotation>\n",
    );
    dir.write("ImageSets/Main/train.txt", "x\n");
    dir.write("ImageSets/Main/val.txt", "x\n");
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(rules_of(&report), ["split-leakage"]);
    let leak = find(&report, "split-leakage");
    assert!(
        leak["message"]
            .as_str()
            .unwrap()
            .contains("listed in splits `train`, `val`"),
        "{leak}"
    );
    assert!(leak["file"].as_str().unwrap().ends_with("JPEGImages/x.png"));
}

#[test]
fn a_split_folder_listed_twice_is_read_once() {
    let dir = TempDir::new("same-split");
    clean_yolo(&dir);
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/train\nnames:\n  0: cat\n  1: dog\n",
    );
    let (code, report) = json_lint(&[s(&dir.path().join("data.yaml"))]);
    assert_eq!(code, 1, "{report:#}");
    // One issue for the whole folder, and each image counted once.
    assert_eq!(rules_of(&report), ["split-leakage"]);
    let message = find(&report, "split-leakage")["message"].as_str().unwrap();
    assert!(
        message.starts_with("split `val` is the same as split `train` (`")
            && message.ends_with("images/train`): all 3 of its images are in both splits"),
        "{message}"
    );
    assert_eq!(report["summary"]["images"], 3);
}

#[test]
fn git_lfs_pointers_are_named() {
    let dir = TempDir::new("lfs");
    clean_yolo(&dir);
    dir.write(
        "images/train/img0.png",
        "version https://git-lfs.github.com/spec/v1\noid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\nsize 12345\n",
    );
    for deep in [false, true] {
        let mut args = vec![s(dir.path())];
        if deep {
            args.extend(["--deep", "--no-probe"]);
        }
        let (code, report) = json_lint(&args);
        assert_eq!(code, 1, "{report:#}");
        let corrupt = find(&report, "corrupt-image");
        assert!(
            corrupt["message"]
                .as_str()
                .unwrap()
                .contains("Git LFS pointer file, not the image: run `git lfs pull`"),
            "{corrupt}"
        );
    }
}

#[test]
fn pose_lines_without_kpt_shape_get_a_hint() {
    let dir = TempDir::new("pose-hint");
    clean_yolo(&dir);
    let line: Vec<String> = std::iter::once("0".to_string())
        .chain(std::iter::repeat_n("0.5".to_string(), 4 + 17 * 3))
        .collect();
    dir.write("labels/train/img0.txt", &format!("{}\n", line.join(" ")));
    let (_, report) = json_lint(&[s(dir.path())]);
    let err = find(&report, "parse-error");
    assert!(
        err["message"]
            .as_str()
            .unwrap()
            .ends_with("found 55; if these are keypoints, add `kpt_shape: [17, 3]` to data.yaml"),
        "{err}"
    );
}

/// A pose dataset with three keypoints: nose, left_eye and right_eye.
fn pose_yolo(dir: &TempDir, dims: usize, flip: &str, line: &str) {
    dir.write(
        "data.yaml",
        &format!(
            "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\nkpt_shape: [3, {dims}]\n{flip}kpt_names:\n  0: [nose, left_eye, right_eye]\n"
        ),
    );
    for split in ["train", "val"] {
        dir.png(&format!("images/{split}/a.png"), 64, 48, 1);
        dir.write(&format!("labels/{split}/a.txt"), &format!("{line}\n"));
    }
}

#[test]
fn good_pose_dataset_passes() {
    let dir = TempDir::new("pose-good");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0.55 0.35 2",
    );
    let (code, stdout, _) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("No problems found"), "{stdout}");
}

#[test]
fn keypoint_never_labelled_is_reported_once() {
    // `right_eye` is `0 0 0` in the only object of each split.
    let dir = TempDir::new("pose-never");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0 0 0",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    let issue = find(&report, "keypoint-never-labelled");
    assert_eq!(issue["severity"], "warning");
    assert_eq!(
        issue["message"],
        "keypoint `right_eye` (2) is labelled in none of the 2 objects, so a model never learns it"
    );
    assert_eq!(
        rules_of(&report)
            .iter()
            .filter(|r| *r == "keypoint-never-labelled")
            .count(),
        1
    );
}

#[test]
fn keypoint_labelled_in_one_split_is_not_never_labelled() {
    // `left_eye` is labelled in train only; `right_eye` in neither split.
    let dir = TempDir::new("pose-one-split");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0 0 0",
    );
    dir.write(
        "labels/val/a.txt",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0 0 0 0 0 0\n",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    let issue = find(&report, "keypoint-never-labelled");
    assert_eq!(
        issue["message"],
        "keypoint `right_eye` (2) is labelled in none of the 2 objects, so a model never learns it"
    );
}

#[test]
fn keypoints_never_labelled_range_is_named() {
    // `left_eye` and `right_eye` are `0 0 0` in both splits: a run reads `1 to 2`.
    let dir = TempDir::new("pose-range");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0 0 0 0 0 0",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    let issue = find(&report, "keypoint-never-labelled");
    assert_eq!(
        issue["message"],
        "keypoints `left_eye` and `right_eye` (1 to 2) are labelled in none of the 2 objects, so a model never learns them"
    );
}

#[test]
fn keypoints_never_labelled_without_names_counts_from_zero() {
    let dir = TempDir::new("pose-unnamed");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0 0 0 0 0 0",
    );
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\nkpt_shape: [3, 3]\nflip_idx: [0, 2, 1]\n",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    let issue = find(&report, "keypoint-never-labelled");
    assert_eq!(
        issue["message"],
        "keypoints 1 to 2 (counting from 0) are labelled in none of the 2 objects, so a model never learns them"
    );
}

#[test]
fn degenerate_polygon_is_reported() {
    // YOLO segment diagonal sliver: box has area, polygon has none.
    let yolo = TempDir::new("deg-poly-yolo");
    yolo.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cat\n",
    );
    for split in ["train", "val"] {
        yolo.png(&format!("images/{split}/a.png"), 64, 64, 1);
    }
    yolo.write("labels/train/a.txt", "0 0.1 0.1 0.2 0.2 0.3 0.3\n");
    yolo.write("labels/val/a.txt", "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n");

    let (code, report) = json_lint(&[s(yolo.path())]);
    assert_eq!(code, 0, "{report:#}");
    let found: Vec<&Value> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "degenerate-polygon")
        .collect();
    assert_eq!(found.len(), 1, "{found:#?}");
    assert_eq!(found[0]["severity"], "warning");
    assert_eq!(found[0]["line"], 1);
    assert!(
        found[0]["message"].as_str().unwrap().contains("empty mask"),
        "{}",
        found[0]
    );

    // COCO segmentation polygon with collinear points.
    let coco = TempDir::new("deg-poly-coco");
    coco.png("images/val/a.png", 64, 64, 1);
    coco.write(
        "annotations/instances_val.json",
        r#"{
  "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 64}],
  "categories": [{"id": 1, "name": "cat"}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
     "segmentation": [[10, 10, 20, 20, 30, 30]]},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 200, "iscrowd": 0,
     "segmentation": [[10, 10, 30, 10, 30, 30]]}
  ]
}"#,
    );
    let (_, report) = json_lint(&[s(coco.path())]);
    let found: Vec<&Value> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "degenerate-polygon")
        .collect();
    assert_eq!(found.len(), 1, "{found:#?}");
    assert_eq!(found[0]["annotation"], 0);
}

#[test]
fn pose_stats_counts_labelled_keypoints() {
    let dir = TempDir::new("pose-stats");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 1 0 0 0",
    );
    // Add a second object in train where only nose is labelled.
    dir.write(
        "labels/train/a.txt",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 1 0 0 0\n\
         0 0.2 0.2 0.2 0.2 0.2 0.15 2 0 0 0 0 0 0\n",
    );

    let (code, stdout, _) = labelint(&["stats", s(dir.path())]);
    assert_eq!(code, 0, "{stdout}");
    assert!(stdout.contains("Keypoints (train, 2 objects)"), "{stdout}");
    assert!(stdout.contains("nose"), "{stdout}");
    assert!(stdout.contains("100%"), "{stdout}");
    assert!(stdout.contains("50%"), "{stdout}");
    assert!(stdout.contains("Keypoints (val, 1 object)"), "{stdout}");

    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let train = &v["keypoints"][0];
    assert_eq!(train["name"], "train");
    assert_eq!(train["objects"], 2);
    assert_eq!(
        train["points"],
        serde_json::json!([
            {"name": "nose", "labelled": 2},
            {"name": "left_eye", "labelled": 1},
            {"name": "right_eye", "labelled": 0},
        ])
    );
}

#[test]
fn wrong_flip_idx_is_an_error() {
    let dir = TempDir::new("pose-flip");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 1, 2]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0.55 0.35 2",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    let issue = find(&report, "wrong-flip-idx");
    assert_eq!(issue["severity"], "error");
    assert_eq!(
        issue["message"],
        "`flip_idx` in `data.yaml` pairs `left_eye` (1) with itself, but its mirror twin is `right_eye` (2), so Ultralytics trains flipped images with keypoints in the wrong places; from the keypoint names, it should be `[0, 2, 1]`"
    );

    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0.55 0.35 2",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(
        find(&report, "wrong-flip-idx")["message"],
        "`flip_idx` in `data.yaml` has 2 entries, but `kpt_shape` gives 3 keypoints; Ultralytics refuses to train"
    );

    // Without flip_idx, Ultralytics turns flips off: another rule.
    pose_yolo(
        &dir,
        3,
        "",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0.45 0.35 2 0.55 0.35 2",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(rules_of(&report), ["no-flip-idx"]);
    let issue = find(&report, "no-flip-idx");
    assert_eq!(issue["severity"], "warning");
    assert_eq!(
        issue["message"],
        "`data.yaml` has no `flip_idx`, so Ultralytics turns off left-right flips for this pose dataset; from the keypoint names, it should be `flip_idx: [0, 2, 1]`"
    );
}

#[test]
fn keypoint_at_origin_with_two_values_per_point() {
    let dir = TempDir::new("pose-origin2");
    pose_yolo(
        &dir,
        2,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 0 0 0 0",
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    let issue = find(&report, "keypoint-at-origin");
    assert_eq!(issue["severity"], "warning");
    assert_eq!(issue["line"], 1);
    assert_eq!(
        issue["message"],
        "keypoints `left_eye` and `right_eye` are `0 0`; with 2 values per keypoint (`kpt_shape: [3, 2]`) Ultralytics cannot tell a missing point, so it trains them as points in the top-left corner"
    );
    // Both splits have the line.
    assert_eq!(
        rules_of(&report)
            .iter()
            .filter(|r| *r == "keypoint-at-origin")
            .count(),
        2
    );
}

#[test]
fn keypoint_at_origin_marked_visible() {
    let dir = TempDir::new("pose-origin3");
    pose_yolo(
        &dir,
        3,
        "flip_idx: [0, 2, 1]\n",
        "0 0.5 0.5 0.4 0.4 0.5 0.4 2 0 0 2 0 0 0",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(
        find(&report, "keypoint-at-origin")["message"],
        "keypoint `left_eye` is at (0, 0) with visibility 2, so trainers and evaluation take it for labelled; a missing point has visibility 0"
    );
}

#[test]
fn coco_keypoint_at_origin() {
    let dir = TempDir::new("coco-origin");
    dir.png("images/a.png", 64, 48, 1);
    dir.write(
        "annotations.json",
        r#"{"images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
            "categories": [{"id": 1, "name": "person", "keypoints": ["nose", "left_eye"], "skeleton": [[1, 2]]}],
            "annotations": [
              {"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 20], "area": 600, "iscrowd": 0,
               "keypoints": [20, 15, 2, 0, 0, 1], "num_keypoints": 2},
              {"id": 6, "image_id": 1, "category_id": 1, "bbox": [40, 10, 10, 20], "area": 200, "iscrowd": 0,
               "keypoints": [45, 15, 2, 0, 0, 0], "num_keypoints": 1}
            ]}"#,
    );
    let (_, report) = json_lint(&[s(&dir.path().join("annotations.json"))]);
    let found: Vec<&Value> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "keypoint-at-origin")
        .collect();
    assert_eq!(found.len(), 1, "{report:#}");
    assert_eq!(
        found[0]["message"],
        "annotation 5 on `a.png`: keypoint `left_eye` is at (0, 0) with visibility 1, so trainers and evaluation take it for labelled; a missing point has visibility 0"
    );
}

#[test]
fn coco_num_keypoints_and_keypoint_count() {
    let dir = TempDir::new("coco-num-kpts");
    dir.png("images/a.png", 64, 48, 1);
    // 5: points labelled, count 0. 6: nothing labelled, count 2. 7: right.
    // 8: two counts above 0 that differ do not matter to pycocotools or
    // MMPose. 9: three points for a category of two. 10: no count.
    dir.write(
        "annotations.json",
        r#"{"images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
            "categories": [{"id": 1, "name": "person", "keypoints": ["nose", "left_eye"]}],
            "annotations": [
              {"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 20], "area": 600, "iscrowd": 0,
               "keypoints": [20, 15, 2, 25, 15, 2], "num_keypoints": 0},
              {"id": 6, "image_id": 1, "category_id": 1, "bbox": [40, 10, 10, 20], "area": 200, "iscrowd": 0,
               "keypoints": [0, 0, 0, 0, 0, 0], "num_keypoints": 2},
              {"id": 7, "image_id": 1, "category_id": 1, "bbox": [40, 30, 10, 10], "area": 100, "iscrowd": 0,
               "keypoints": [45, 35, 2, 0, 0, 0], "num_keypoints": 1},
              {"id": 8, "image_id": 1, "category_id": 1, "bbox": [10, 30, 10, 10], "area": 100, "iscrowd": 0,
               "keypoints": [15, 35, 2, 0, 0, 0], "num_keypoints": 2},
              {"id": 9, "image_id": 1, "category_id": 1, "bbox": [20, 30, 10, 10], "area": 100, "iscrowd": 0,
               "keypoints": [25, 35, 2, 26, 35, 2, 27, 35, 2], "num_keypoints": 3},
              {"id": 10, "image_id": 1, "category_id": 1, "bbox": [30, 30, 10, 10], "area": 100, "iscrowd": 0,
               "keypoints": [35, 35, 2, 36, 35, 1]}
            ]}"#,
    );
    let (_, report) = json_lint(&[s(&dir.path().join("annotations.json"))]);
    let messages = |rule: &str| -> Vec<String> {
        report["issues"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["rule"] == rule)
            .map(|i| i["message"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(
        messages("wrong-num-keypoints"),
        [
            "1 annotation with keypoints has no `num_keypoints`; pycocotools' keypoint evaluation stops with a KeyError on the first one",
            "annotation 5 on `a.png`: `num_keypoints` is 0, but 2 keypoints are labelled, so COCO evaluation leaves the object out, and so does MMPose's top-down training",
            "annotation 6 on `a.png`: `num_keypoints` is 2, but no keypoint is labelled, so COCO evaluation expects a prediction for the object and scores it against the box",
        ],
        "{report:#}"
    );
    assert_eq!(
        messages("parse-error"),
        [
            "annotation 9 on `a.png`: `keypoints` has 9 values, but category `person` names 2 keypoints, which take 6 (x, y and visibility for each)"
        ],
        "{report:#}"
    );
}

#[test]
fn split_refuses_to_write_an_empty_split() {
    let dir = TempDir::new("split-empty");
    clean_yolo(&dir);
    // Every image name matches `img`, so all images form one group.
    let (code, stdout, stderr) = labelint(&[
        "split",
        s(dir.path()),
        "--group",
        "none",
        "--group-by",
        "^(img)",
    ]);
    assert_eq!(code, 2, "{stdout}");
    assert!(
        stderr.contains("split `val` would get no images"),
        "{stderr}"
    );
    assert!(!dir.path().join("train.txt").exists());
    let (code, _, stderr) = labelint(&["split", s(dir.path()), "--ratios", "1,0"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("must be positive"), "{stderr}");
    // Weights that do not add up to 1 are explained.
    let (code, stdout, _) =
        labelint(&["split", s(dir.path()), "--ratios", "3,1", "--group", "none"]);
    assert_eq!(code, 0, "{stdout}");
    assert!(
        stdout.contains(
            "the ratios add up to 4, not 1; they are used as weights: train 75.0%, val 25.0%"
        ),
        "{stdout}"
    );
}

#[test]
fn a_run_without_deep_says_what_it_skipped() {
    let dir = TempDir::new("hint");
    clean_yolo(&dir);
    let (code, stdout, _) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(stdout.contains("hint: add --deep"), "{stdout}");
    let (_, stdout, _) = labelint(&["lint", s(dir.path()), "--deep"]);
    assert!(!stdout.contains("hint"), "{stdout}");
}

/// The datasets the GitHub Action is tested on must keep giving the results
/// its workflow expects.
#[test]
fn action_fixtures_stay_valid() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let (code, report) = json_lint(&[s(&root.join("clean")), "--deep", "-D"]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
    let (code, report) = json_lint(&[s(&root.join("broken"))]);
    assert_eq!(code, 1);
    let mut rules = rules_of(&report);
    rules.sort();
    assert_eq!(
        rules,
        [
            "class-missing-in-split",
            "class-out-of-range",
            "missing-image",
            "not-normalized"
        ],
        "{report:#}"
    );
}

#[test]
fn predictions_find_label_errors() {
    let dir = TempDir::new("predict");
    clean_yolo(&dir);
    // Every image is labelled `cat` at x 0.15-0.35, y 0.15-0.35 and `dog` at
    // x 0.55-0.85, y 0.4-0.8.
    let both = "0 0.25 0.25 0.2 0.2 0.9\n1 0.70 0.60 0.3 0.4 0.95\n";
    dir.write("preds/img0.txt", both);
    // The model sees the dog as a cat.
    dir.write(
        "preds/img1.txt",
        "0 0.25 0.25 0.2 0.2 0.9\n0 0.70 0.60 0.3 0.4 0.88\n",
    );
    // A dog nobody labelled, and a guess below the confidence threshold.
    dir.write(
        "preds/img2.txt",
        &format!("{both}1 0.15 0.80 0.2 0.2 0.8\n0 0.9 0.1 0.1 0.1 0.3\n"),
    );
    // The model's cat box is much larger than the label.
    dir.write(
        "preds/img3.txt",
        "0 0.35 0.30 0.4 0.3 0.9\n1 0.70 0.60 0.3 0.4 0.95\n",
    );
    dir.write("preds/other.txt", "0 0.5 0.5 0.2 0.2 0.9\n");
    let preds = dir.path().join("preds");

    let (code, report) = json_lint(&[s(dir.path()), "--predictions", s(&preds)]);
    assert_eq!(code, 0, "{report:#}");
    let mut rules = rules_of(&report);
    rules.sort();
    assert_eq!(
        rules,
        [
            "misplaced-box",
            "unlabeled-object",
            "unusable-prediction",
            "wrong-class"
        ]
    );
    let wrong = find(&report, "wrong-class");
    assert!(wrong["file"].as_str().unwrap().ends_with("img1.txt"));
    assert_eq!(wrong["line"], 2);
    assert!(
        wrong["message"]
            .as_str()
            .unwrap()
            .contains("labelled 1 (`dog`), but the model predicts 0 (`cat`)"),
        "{wrong}"
    );
    let unlabeled = find(&report, "unlabeled-object");
    assert!(unlabeled["file"].as_str().unwrap().ends_with("img2.txt"));
    assert_eq!(unlabeled["region"]["class_id"], 1);
    assert!(
        find(&report, "misplaced-box")["message"]
            .as_str()
            .unwrap()
            .contains("IoU 0.33")
    );
    assert!(
        find(&report, "unusable-prediction")["message"]
            .as_str()
            .unwrap()
            .contains("1 of the predicted images match no image of the dataset (other)")
    );

    // Warnings fail the run with -D; a higher threshold hides the 0.8 dog.
    let (code, _) = json_lint(&[s(dir.path()), "--predictions", s(&preds), "-D"]);
    assert_eq!(code, 1);
    let (_, report) = json_lint(&[
        s(dir.path()),
        "--predictions",
        s(&preds),
        "--pred-conf",
        "0.85",
    ]);
    assert!(!rules_of(&report).contains(&String::from("unlabeled-object")));

    // The HTML report draws the model's box.
    let (_, html, _) = labelint(&[
        "lint",
        s(dir.path()),
        "--predictions",
        s(&preds),
        "-o",
        "html",
    ]);
    let data = html_data(&html);
    let issue = data["issues"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["rule"] == "unlabeled-object")
        .unwrap();
    assert!((issue["region"]["x0"].as_f64().unwrap() - 0.05).abs() < 1e-6);
}

#[test]
fn predictions_from_a_coco_results_file() {
    let dir = TempDir::new("predict-json");
    clean_yolo(&dir);
    // Ultralytics numbers the classes of a YOLO dataset from 1, so 2 is `dog`.
    // The cat of img0 is x 9.6-22.4, y 7.2-16.8 in pixels.
    dir.write(
        "results.json",
        r#"[
            {"image_id": "img0", "category_id": 2, "bbox": [9.6, 7.2, 12.8, 9.6], "score": 0.91},
            {"image_id": "img0", "category_id": 2, "bbox": [35.2, 19.2, 19.2, 19.2], "score": 0.9},
            {"image_id": "missing", "category_id": 1, "bbox": [1, 1, 5, 5], "score": 0.9}
        ]"#,
    );
    let results = dir.path().join("results.json");
    let (code, report) = json_lint(&[s(dir.path()), "--predictions", s(&results)]);
    assert_eq!(code, 0, "{report:#}");
    let mut rules = rules_of(&report);
    rules.sort();
    assert_eq!(rules, ["unusable-prediction", "wrong-class"], "{report:#}");
    let wrong = find(&report, "wrong-class");
    assert_eq!(wrong["line"], 1);
    assert!(wrong["file"].as_str().unwrap().ends_with("img0.txt"));

    // Predictions that match nothing are a mistake, not a clean result.
    dir.write(
        "bad.json",
        r#"[{"image_id": "x", "category_id": 1, "bbox": [1, 1, 5, 5], "score": 0.9}]"#,
    );
    let (code, _, stderr) = labelint(&[
        "lint",
        s(dir.path()),
        "--predictions",
        s(&dir.path().join("bad.json")),
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("matches an image"), "{stderr}");
}

#[test]
fn reports_can_go_to_a_file() {
    let dir = TempDir::new("out-file");
    clean_yolo(&dir);
    dir.write("labels/train/img0.txt", "7 0.5 0.5 0.2 0.2\n");
    let json = dir.path().join("report.json");
    let (code, stdout, _) = labelint(&[
        "lint",
        s(dir.path()),
        "-o",
        "json",
        "--output-file",
        s(&json),
    ]);
    assert_eq!(code, 1);
    assert!(stdout.is_empty(), "{stdout}");
    let report: Value = serde_json::from_str(&fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(rules_of(&report), ["class-out-of-range"]);

    // No colors in a file, even when asked for `auto`.
    let text = dir.path().join("report.txt");
    labelint(&["lint", s(dir.path()), "--output-file", s(&text)]);
    let written = fs::read_to_string(&text).unwrap();
    assert!(written.contains("error[class-out-of-range]") && !written.contains('\u{1b}'));

    let html = dir.path().join("report.html");
    let (code, stdout, _) = labelint(&[
        "lint",
        s(dir.path()),
        "-o",
        "html",
        "--output-file",
        s(&html),
    ]);
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(
        fs::read_to_string(&html)
            .unwrap()
            .starts_with("<!DOCTYPE html>")
    );

    let stats = dir.path().join("stats.json");
    let (code, _, _) = labelint(&[
        "stats",
        s(dir.path()),
        "-o",
        "json",
        "--output-file",
        s(&stats),
    ]);
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&fs::read_to_string(&stats).unwrap()).unwrap();
    assert_eq!(v["images"], 4);
}

#[test]
fn a_closed_pipe_is_not_an_error() {
    use std::process::Stdio;
    let dir = TempDir::new("pipe");
    clean_yolo(&dir);
    // Enough issues that the JSON report fills any pipe buffer.
    let lines: String = (0..4000).map(|_| "9 0.5 0.5 0.1 0.1\n").collect();
    dir.write("labels/train/img0.txt", &lines);
    let mut child = Command::new(env!("CARGO_BIN_EXE_labelint"))
        .args(["lint", s(dir.path()), "-o", "json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.is_empty(), "{stderr}");
    assert_eq!(out.status.code(), Some(0));
}

/// Saves the image at `src` rotated by `degrees` about its centre, with black
/// corners, as augmentation tools do.
fn tilt(src: &Path, dst: &Path, degrees: f64) {
    let img = image::open(src).unwrap().to_rgb8();
    let (w, h) = img.dimensions();
    let (cx, cy) = (f64::from(w) / 2.0, f64::from(h) / 2.0);
    let (sin, cos) = degrees.to_radians().sin_cos();
    let out = image::RgbImage::from_fn(w, h, |x, y| {
        let (dx, dy) = (f64::from(x) - cx, f64::from(y) - cy);
        let (sx, sy) = (cos * dx + sin * dy + cx, -sin * dx + cos * dy + cy);
        if sx >= 0.0 && sy >= 0.0 && (sx as u32) < w && (sy as u32) < h {
            *img.get_pixel(sx as u32, sy as u32)
        } else {
            image::Rgb([0, 0, 0])
        }
    });
    out.save(dst).unwrap();
}

#[test]
fn rotated_flipped_and_tilted_copies_leak() {
    let dir = TempDir::new("turned");
    dir.write("data.yaml", DATA_YAML);
    let rf = |source: &str, n: u32| format!("{source}_jpg.rf.{n:032x}.png");
    for (name, seed) in [
        ("a.png".to_string(), 1),
        ("b.png".to_string(), 2),
        ("c.png".to_string(), 3),
        (rf("car1", 1), 4),
        (rf("car2", 2), 5),
    ] {
        dir.png(&format!("images/train/{name}"), 96, 96, seed);
    }
    let train = |name: &str| image::open(dir.path().join("images/train").join(name)).unwrap();
    let val = |name: &str| dir.path().join("images/val").join(name);
    fs::create_dir_all(dir.path().join("images/val")).unwrap();
    train("a.png").fliph().save(val("mirrored.png")).unwrap();
    train("b.png").rotate90().save(val("turned.png")).unwrap();
    // A copy of car1, tilted: no hash survives that.
    tilt(
        &dir.path().join("images/train").join(rf("car1", 1)),
        &val(&rf("car1", 3)),
        12.0,
    );
    // Another photo that only shares a source name with car2.
    dir.noise(&format!("images/val/{}", rf("car2", 4)), 96, 96, 9);
    // An unrelated picture.
    dir.png("images/val/new.png", 96, 96, 10);

    let (_, report) = json_lint(&[s(dir.path()), "--deep"]);
    let leaks: Vec<(String, String)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "split-leakage")
        .map(|i| {
            let file = i["file"].as_str().unwrap().replace('\\', "/");
            let name = file.rsplit('/').next().unwrap().to_string();
            (name, i["message"].as_str().unwrap().to_string())
        })
        .collect();
    let message = |name: &str| {
        leaks
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, m)| m.as_str())
            .unwrap_or_else(|| panic!("{name} not reported: {leaks:?}"))
    };
    assert!(message("mirrored.png").contains("a.png` in split `train`, mirrored"));
    assert!(message("turned.png").contains("b.png` in split `train`, rotated 90"));
    assert!(
        message(&rf("car1", 3)).contains("are Roboflow exports of one source image `car1_jpg`"),
        "{leaks:?}"
    );
    assert_eq!(leaks.len(), 3, "{leaks:?}");
}

#[test]
fn split_keeps_roboflow_copies_together() {
    // Six source photos, each exported twice with different augmentation:
    // the copies look different, but their names give them away.
    let dir = TempDir::new("split-rf");
    for i in 0..12u32 {
        let name = format!("photo{}_jpg.rf.{:032x}", i / 2, i);
        dir.noise(&format!("images/{name}.png"), 64, 48, i + 1);
        dir.write(&format!("labels/{name}.txt"), "0 0.5 0.5 0.5 0.5\n");
    }
    dir.write("classes.txt", "a\n");
    let (code, stdout, stderr) =
        labelint(&["split", s(dir.path()), "--ratios", "0.5,0.5", "--seed", "3"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("Kept 12 images together in 6 groups (largest: 2 images)"),
        "{stdout}"
    );
}

#[test]
fn fix_shows_changes_then_writes_them_to_yolo_labels() {
    let dir = TempDir::new("fix-yolo");
    dir.write("data.yaml", DATA_YAML);
    dir.png("images/train/a.png", 64, 48, 1);
    dir.png("images/val/b.png", 64, 48, 2);
    // A duplicate (line 2), a box past the right edge (line 3) and one
    // without width (line 4), in a file with Windows line endings.
    let before = "0 0.5 0.5 0.2 0.2\r\n0 0.5 0.5 0.2 0.2\r\n1 0.9 0.5 0.4 0.2\r\n0 0.3 0.3 0 0.1\r\n1 0.2 0.2 0.1 0.1\r\n";
    dir.write("labels/train/a.txt", before);
    dir.write("labels/val/b.txt", "0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n");
    let label = dir.path().join("labels/train/a.txt");
    let path = s(dir.path());

    let (code, stdout, stderr) = labelint(&["fix", path]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    for want in [
        "remove[duplicate-box]: box duplicates line 1",
        "clip[box-out-of-bounds]: box [44.8, 19.2, 70.4, 28.8] extends 6.4 px",
        "  - 1 0.9 0.5 0.4 0.2\n  + 1 0.85 0.5 0.3 0.2\n",
        "remove[degenerate-box]",
        "Would fix 3 objects in 1 file: 1 clipped, 2 removed.",
        "run again with --write",
    ] {
        assert!(stdout.contains(want), "missing {want:?} in\n{stdout}");
    }
    assert_eq!(fs::read_to_string(&label).unwrap(), before);

    let (_, stdout, _) = labelint(&["fix", path, "--output", "json"]);
    let plan: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(plan["schema"], 1);
    assert_eq!(plan["written"], false);
    assert_eq!(plan["summary"]["changes"], 3);
    let change = &plan["files"][0]["changes"][1];
    assert_eq!(change["rule"], "box-out-of-bounds");
    assert_eq!(change["line"], 3);
    assert_eq!(change["after"], "1 0.85 0.5 0.3 0.2");
    assert_eq!(change["annotation"], 2);
    assert!(change["image"].as_str().unwrap().ends_with("a.png"));

    // Settings that allow a rule keep its issues.
    dir.write("labelint.toml", "[lint]\nallow = [\"duplicate-box\"]\n");
    let (_, stdout, _) = labelint(&["fix", path]);
    assert!(stdout.contains("Would fix 2 objects"), "{stdout}");
    fs::remove_file(dir.path().join("labelint.toml")).unwrap();

    let (code, stdout, stderr) = labelint(&["fix", path, "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("Fixed 3 objects in 1 file: 1 clipped, 2 removed"),
        "{stdout}"
    );
    assert_eq!(
        fs::read_to_string(&label).unwrap(),
        "0 0.5 0.5 0.2 0.2\r\n1 0.85 0.5 0.3 0.2\r\n1 0.2 0.2 0.1 0.1\r\n"
    );
    let (code, report) = json_lint(&[path]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
    let (_, stdout, _) = labelint(&["fix", path]);
    assert!(stdout.contains("Nothing to fix"), "{stdout}");
}

#[test]
fn fix_diff_prints_unified_diff_without_writing() {
    let dir = TempDir::new("fix-diff-yolo");
    dir.write("data.yaml", DATA_YAML);
    dir.png("images/train/a.png", 64, 48, 1);
    dir.png("images/val/b.png", 64, 48, 2);
    let before = "0 0.5 0.5 0.2 0.2\r\n0 0.5 0.5 0.2 0.2\r\n1 0.9 0.5 0.4 0.2\r\n0 0.3 0.3 0 0.1\r\n1 0.2 0.2 0.1 0.1\r\n";
    dir.write("labels/train/a.txt", before);
    dir.write("labels/val/b.txt", "0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n");
    let label = dir.path().join("labels/train/a.txt");
    let path = s(dir.path());

    let (code, stdout, stderr) = labelint(&["fix", path, "--diff"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    for want in [
        "--- a/labels/train/a.txt\n",
        "+++ b/labels/train/a.txt\n",
        "@@ -1,5 +1,3 @@",
        " 0 0.5 0.5 0.2 0.2\r\n",
        "-0 0.5 0.5 0.2 0.2\r\n",
        "-1 0.9 0.5 0.4 0.2\r\n",
        "+1 0.85 0.5 0.3 0.2\r\n",
        "-0 0.3 0.3 0 0.1\r\n",
        " 1 0.2 0.2 0.1 0.1\r\n",
    ] {
        assert!(stdout.contains(want), "missing {want:?} in\n{stdout}");
    }
    assert!(
        stderr.contains("Would fix 3 objects in 1 file (1 clipped, 2 removed)."),
        "missing summary on stderr:\n{stderr}"
    );
    assert_eq!(fs::read_to_string(&label).unwrap(), before);

    // If git is available, verify `git apply` applies the CRLF diff cleanly from the dataset root.
    if std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        use std::io::Write;
        let mut child = std::process::Command::new("git")
            .args(["apply", "-"])
            .current_dir(dir.path())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(stdout.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "git apply failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            fs::read_to_string(&label).unwrap(),
            "0 0.5 0.5 0.2 0.2\r\n1 0.85 0.5 0.3 0.2\r\n1 0.2 0.2 0.1 0.1\r\n"
        );
    }

    // Conflicts with --write and --output json.
    let (code, _, _) = labelint(&["fix", path, "--diff", "--write"]);
    assert_ne!(code, 0);
    let (code, _, _) = labelint(&["fix", path, "--diff", "--output", "json"]);
    assert_ne!(code, 0);
}

#[test]
fn fix_edits_coco_files_in_place() {
    let dir = TempDir::new("fix-coco");
    dir.png("images/val/a.png", 64, 48, 1);
    let json = r#"{
  "info": {"description": "keys keep their order"},
  "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [50, 10, 30, 20], "area": 600, "iscrowd": 0,
     "segmentation": [[50, 10, 80, 10, 80, 30, 50, 30]]},
    {"id": 3, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
    {"id": 4, "image_id": 1, "category_id": 1, "bbox": [5, 5, 0, 10], "area": 0, "iscrowd": 0}
  ],
  "categories": [{"id": 1, "name": "cat"}]
}
"#;
    dir.write("annotations/instances_val.json", json);
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("  - [50, 10, 30, 20]\n  + [50, 10, 14, 20]\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Fixed 3 objects in 1 file: 1 clipped, 2 removed"),
        "{stdout}"
    );
    let text = fs::read_to_string(dir.path().join("annotations/instances_val.json")).unwrap();
    assert!(
        text.starts_with("{\n  \"info\": {\n    \"description\""),
        "{text}"
    );
    assert!(text.ends_with("}\n"), "{text}");
    let doc: Value = serde_json::from_str(&text).unwrap();
    let anns = doc["annotations"].as_array().unwrap();
    assert_eq!(anns.len(), 2);
    assert_eq!(anns[1]["bbox"], serde_json::json!([50, 10, 14, 20]));
    assert_eq!(anns[1]["area"], serde_json::json!(280));
    assert_eq!(
        anns[1]["segmentation"],
        serde_json::json!([[50, 10, 64, 10, 64, 30, 50, 30]])
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
}

#[test]
fn fix_sets_num_keypoints_to_the_labelled_count() {
    let dir = TempDir::new("fix-num-keypoints");
    dir.png("images/val/a.png", 64, 48, 1);
    let json = r#"{
  "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
     "keypoints": [12, 12, 2, 20, 12, 2, 25, 25, 1], "num_keypoints": 0}
  ],
  "categories": [{"id": 1, "name": "person"}]
}
"#;
    dir.write("annotations/instances_val.json", json);
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), ["wrong-num-keypoints"], "{report:#}");
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("Fixed 1 object in 1 file"), "{stdout}");
    assert!(stdout.contains("  + num_keypoints 3\n"), "{stdout}");
    assert!(!stdout.contains("  - [10, 10, 20, 20]"), "{stdout}");
    let text = fs::read_to_string(dir.path().join("annotations/instances_val.json")).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["annotations"][0]["num_keypoints"], serde_json::json!(3));
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
}

#[test]
fn fix_sets_num_keypoints_to_zero_when_nothing_is_labelled() {
    let dir = TempDir::new("fix-num-keypoints-zero");
    dir.png("images/val/a.png", 64, 48, 1);
    let json = r#"{
  "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 48}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
     "keypoints": [0, 0, 0, 0, 0, 0, 0, 0, 0], "num_keypoints": 2}
  ],
  "categories": [{"id": 1, "name": "person"}]
}
"#;
    dir.write("annotations/instances_val.json", json);
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), ["wrong-num-keypoints"], "{report:#}");
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("  + num_keypoints 0\n"), "{stdout}");
    let text = fs::read_to_string(dir.path().join("annotations/instances_val.json")).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["annotations"][0]["num_keypoints"], serde_json::json!(0));
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
}

#[test]
fn fix_edits_voc_files_in_place() {
    let dir = TempDir::new("fix-voc");
    dir.png("JPEGImages/x.png", 64, 48, 1);
    let object = |box_: &str| {
        format!("  <object>\n    <name>car</name>\n    <bndbox>{box_}</bndbox>\n  </object>\n")
    };
    let head = "<annotation>\n  <!-- comments stay -->\n  <filename>x.png</filename>\n  <size><width>64</width><height>48</height></size>\n";
    let xml = format!(
        "{head}{}{}</annotation>\n",
        object("<xmin>10</xmin><ymin>10</ymin><xmax>90</xmax><ymax>30</ymax>"),
        object("<xmin>20</xmin><ymin>5</ymin><xmax>20</xmax><ymax>30</ymax>"),
    );
    dir.write("Annotations/x.xml", &xml);
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("  - [10, 10, 90, 30]\n  + [10, 10, 64, 30]\n"),
        "{stdout}"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("Annotations/x.xml")).unwrap(),
        format!(
            "{head}{}</annotation>\n",
            object("<xmin>10</xmin><ymin>10</ymin><xmax>64</xmax><ymax>30</ymax>")
        )
    );
}

#[test]
fn fix_only_takes_rules_it_can_fix() {
    let dir = TempDir::new("fix-rules");
    clean_yolo(&dir);
    let (code, _, stderr) = labelint(&["fix", s(dir.path()), "--rule", "tiny-box"]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("`tiny-box` has no automatic fix"),
        "{stderr}"
    );
    let (code, stdout, _) = labelint(&["fix", s(dir.path()), "--rule", "duplicate-box"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("Nothing to fix"), "{stdout}");
}

#[test]
fn fix_removes_a_polygon_only_when_it_is_an_exact_copy() {
    let dir = TempDir::new("fix-seg");
    dir.write("data.yaml", DATA_YAML);
    dir.png("images/train/a.png", 64, 48, 1);
    dir.png("images/val/b.png", 64, 48, 2);
    let poly = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9";
    // Same box, other shape: two objects that happen to fill one rectangle.
    let other = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.5 0.6 0.1 0.9";
    dir.write("labels/train/a.txt", &format!("{poly}\n{other}\n{poly}\n"));
    dir.write("labels/val/b.txt", &format!("{poly}\n"));
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("skipped[duplicate-box]: the boxes match but the polygons"),
        "{stdout}"
    );
    assert!(stdout.contains("Fixed 1 object in 1 file"), "{stdout}");
    assert_eq!(
        fs::read_to_string(dir.path().join("labels/train/a.txt")).unwrap(),
        format!("{poly}\n{other}\n")
    );
}

#[test]
fn show_turns_a_photo_as_its_exif_orientation_says() {
    use image::ImageEncoder;
    // A phone photo stored sideways: 64 x 32 pixels, dark on the left and
    // light on the right, with EXIF orientation 6 (turn 90 degrees
    // clockwise). Viewers and trainers show it 32 x 64 with the dark half on
    // top, and its label is drawn for that picture.
    let dir = TempDir::new("show-exif");
    clean_yolo(&dir);
    let stored = image::RgbImage::from_fn(64, 32, |x, _| {
        let v = if x < 32 { 30 } else { 220 };
        image::Rgb([v, v, v])
    });
    // A little-endian TIFF header whose first IFD has one entry:
    // orientation (0x0112), type SHORT, count 1, value 6.
    let exif = vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    ];
    let mut jpeg = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95);
    encoder.set_exif_metadata(exif).unwrap();
    encoder
        .write_image(stored.as_raw(), 64, 32, image::ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(dir.path().join("images/train/phone.jpg"), jpeg).unwrap();
    dir.write("labels/train/phone.txt", "0 0.5 0.25 0.8 0.4\n");

    let out = dir.path().join("phone.png");
    let (code, stdout, stderr) = labelint(&["show", s(dir.path()), "phone.jpg", "--out", s(&out)]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let picture = image::open(&out).unwrap().to_rgb8();
    // Enlarged four times: 32 x 64 becomes 128 x 256.
    assert_eq!(picture.dimensions(), (128, 256));
    // Turned clockwise, not counter-clockwise: the dark half is on top.
    let (top, bottom) = (picture.get_pixel(64, 64)[0], picture.get_pixel(64, 192)[0]);
    assert!(top < 80 && bottom > 170, "top {top}, bottom {bottom}");
}

#[test]
fn show_draws_an_image_with_its_labels() {
    let dir = TempDir::new("show");
    clean_yolo(&dir);
    let out = dir.path().join("x.jpg");
    let (code, stdout, stderr) = labelint(&[
        "show",
        s(dir.path()),
        "img1.png",
        "--annotation",
        "1",
        "--out",
        s(&out),
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("(64x48 px, split `train`): 2 objects"),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "1: `dog` (1) [35, 19, 54, 38] px (YOLO 0.7 0.6 0.3 0.4), line 2  <- highlighted"
        ),
        "{stdout}"
    );
    let picture = image::open(&out).unwrap();
    // Small images are enlarged, up to four times, so that the outlines and
    // numbers can be seen.
    assert_eq!((picture.width(), picture.height()), (256, 192));

    let (code, _, stderr) = labelint(&["show", s(dir.path()), "nope.png", "--out", s(&out)]);
    assert_eq!(code, 2);
    assert!(stderr.contains("no image `nope.png`"), "{stderr}");
    let (code, _, stderr) = labelint(&[
        "show",
        s(dir.path()),
        "img1.png",
        "--annotation",
        "5",
        "--out",
        s(&out),
    ]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("has 2 objects, so there is no object 5"),
        "{stderr}"
    );
}

#[test]
fn show_draws_a_second_image_beside_the_first() {
    let dir = TempDir::new("show_other");
    clean_yolo(&dir);
    let out = dir.path().join("pair.png");
    let (code, stdout, stderr) = labelint(&[
        "show",
        s(dir.path()),
        "img1.png",
        "--other",
        "img2.png",
        "--out",
        s(&out),
    ]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    // Two 64x48 images, each enlarged to 256x192, with an 8 px gap.
    let picture = image::open(&out).unwrap();
    assert_eq!((picture.width(), picture.height()), (256 * 2 + 8, 192));
    assert!(stdout.contains("img1.png (64x48 px"), "{stdout}");
    assert!(stdout.contains("img2.png (64x48 px"), "{stdout}");

    // A wide image next to a tall one stays within --max-size.
    dir.png("images/train/tall.png", 40, 800, 7);
    dir.png("images/train/wide.png", 800, 40, 8);
    let args = [
        "show",
        s(dir.path()),
        "tall.png",
        "--other",
        "wide.png",
        "--max-size",
        "500",
        "--out",
        s(&out),
    ];
    assert_eq!(labelint(&args).0, 0);
    let picture = image::open(&out).unwrap();
    assert_eq!((picture.width(), picture.height()), (1 + 8 + 500, 25));

    let (code, _, stderr) = labelint(&[
        "show",
        s(dir.path()),
        "img1.png",
        "--other",
        "nope.png",
        "--out",
        s(&out),
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("no image `nope.png`"), "{stderr}");
}

#[test]
fn rules_explains_one_rule() {
    let (code, stdout, _) = labelint(&["rules", "duplicate-box"]);
    assert_eq!(code, 0);
    assert!(stdout.starts_with("duplicate-box (warning)\n"), "{stdout}");
    assert!(
        stdout.contains("How to fix: Remove the extra box."),
        "{stdout}"
    );
    assert!(stdout.contains("`labelint fix` fixes it"), "{stdout}");
    let (_, stdout, _) = labelint(&["rules", "tiny-box"]);
    assert!(!stdout.contains("`labelint fix` fixes it"), "{stdout}");
}

/// Talks to `labelint mcp` the way an agent does: JSON-RPC, one message a line.
#[cfg(feature = "mcp")]
#[test]
fn mcp_server_lints_shows_and_fixes() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let dir = TempDir::new("mcp");
    clean_yolo(&dir);
    dir.write(
        "labels/train/img0.txt",
        "0 0.25 0.25 0.2 0.2\n0 0.25 0.25 0.2 0.2\n",
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_labelint"))
        .arg("mcp")
        .current_dir(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut next = 0;
    let mut request = |method: &str, params: Value| -> Value {
        next += 1;
        let msg =
            serde_json::json!({"jsonrpc": "2.0", "id": next, "method": method, "params": params});
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        loop {
            let mut line = String::new();
            assert!(
                stdout.read_line(&mut line).unwrap() > 0,
                "the server stopped"
            );
            let reply: Value = serde_json::from_str(&line).unwrap();
            if reply["id"] == next {
                return reply;
            }
        }
    };

    let init = request(
        "initialize",
        serde_json::json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "labelint", "{init}");
    let tools = request("tools/list", serde_json::json!({}));
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    for want in ["lint", "show_image", "plan_fixes", "apply_fixes"] {
        assert!(names.contains(&want), "{names:?}");
    }

    let call = |request: &mut dyn FnMut(&str, Value) -> Value, name: &str, args: Value| {
        let reply = request(
            "tools/call",
            serde_json::json!({"name": name, "arguments": args}),
        );
        reply["result"].clone()
    };
    let lint = call(&mut request, "lint", serde_json::json!({"path": "."}));
    let report: Value = serde_json::from_str(lint["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(report["issues"][0]["rule"], "duplicate-box", "{report}");
    assert_eq!(report["issues"][0]["annotation"], 1);

    let shown = call(
        &mut request,
        "show_image",
        serde_json::json!({"path": ".", "image": "img0.png", "annotation": 1}),
    );
    assert_eq!(shown["content"][0]["type"], "image", "{shown}");
    assert_eq!(shown["content"][0]["mimeType"], "image/jpeg");
    assert!(
        shown["content"][1]["text"]
            .as_str()
            .unwrap()
            .contains("<- highlighted")
    );

    let applied = call(
        &mut request,
        "apply_fixes",
        serde_json::json!({"path": "."}),
    );
    let plan: Value =
        serde_json::from_str(applied["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(plan["written"], true, "{plan}");
    assert_eq!(
        fs::read_to_string(dir.path().join("labels/train/img0.txt")).unwrap(),
        "0 0.25 0.25 0.2 0.2\n"
    );

    let missing = call(&mut request, "lint", serde_json::json!({"path": "nowhere"}));
    assert_eq!(missing["isError"], true, "{missing}");
    assert!(
        missing["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("does not exist")
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fix_does_not_clip_a_box_onto_another_object() {
    let dir = TempDir::new("fix-shifted");
    dir.write("data.yaml", DATA_YAML);
    dir.png("images/train/a.png", 64, 48, 1);
    dir.png("images/val/b.png", 64, 48, 2);
    // The left person's box moved right: past the border, and on top of the
    // right person once clipped. Clipping would hide the shift.
    let label = "0 0.81 0.54 0.53 0.48\n0 0.74 0.53 0.34 0.58\n";
    dir.write("labels/train/a.txt", label);
    dir.write("labels/val/b.txt", "0 0.5 0.5 0.2 0.2\n");
    let (code, stdout, stderr) = labelint(&["fix", s(dir.path()), "--write"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("skipped[box-out-of-bounds]: clipped, the box would lie on object 1 of the same class (IoU 0.65)"),
        "{stdout}"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("labels/train/a.txt")).unwrap(),
        label
    );
}

#[test]
fn class_folders_are_a_classification_dataset() {
    let dir = TempDir::new("classify");
    dir.noise("train/cat/a.png", 64, 48, 1);
    dir.noise("train/cat/nested/b.png", 64, 48, 2);
    dir.noise("train/dog/c.png", 64, 48, 3);
    dir.write("train/bird/readme.txt", "no pictures yet\n");
    dir.write("train/bird/anim.gif", "GIF89a");
    dir.noise("train/.ipynb_checkpoints/x.png", 64, 48, 6);
    dir.noise("val/cat/d.png", 64, 48, 4);
    // The same picture as train/dog/c.png, once as a dog and once as a cat.
    dir.noise("val/dog/e.png", 64, 48, 3);
    dir.noise("val/cat/f.png", 64, 48, 3);
    dir.noise("val/stray.png", 64, 48, 5);

    let (code, v) = json_lint(&[s(dir.path()), "--deep"]);
    assert_eq!(code, 1, "{v:#}");
    assert_eq!(v["summary"]["format"], "imagefolder");
    assert_eq!(v["summary"]["images"], 7);
    let conflicts: Vec<&Value> = v["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "conflicting-labels")
        .collect();
    assert_eq!(conflicts.len(), 1, "{v:#}");
    let message = conflicts[0]["message"].as_str().unwrap();
    assert!(
        conflicts[0]["file"].as_str().unwrap().ends_with("f.png"),
        "{message}"
    );
    assert!(
        message.starts_with("image of class `cat` is a copy of `")
            && message.ends_with("c.png` of class `dog`"),
        "{message}"
    );
    assert_eq!(v["summary"]["classes"], 3);
    let missing = find(&v, "missing-label");
    assert_eq!(missing["split"], "val");
    assert!(
        missing["message"]
            .as_str()
            .unwrap()
            .contains("not in a class folder"),
        "{missing:#}"
    );
    // One issue per dataset since #19, listing every unused class.
    assert_eq!(
        find(&v, "unused-class")["message"],
        "1 of 3 classes have no images: bird (0)"
    );
    assert!(
        find(&v, "hidden-class-folder")["message"]
            .as_str()
            .unwrap()
            .contains("`.ipynb_checkpoints`")
    );
    assert!(
        find(&v, "empty-class-folder")["message"]
            .as_str()
            .unwrap()
            .contains("class folder `train/bird` has no images")
    );
    assert!(
        find(&v, "ignored-image-file")["message"]
            .as_str()
            .unwrap()
            .contains("`.gif`")
    );
    assert!(
        find(&v, "class-folders-differ")["message"]
            .as_str()
            .unwrap()
            .contains("split `val` has no folder for class `bird`")
    );
    assert!(
        find(&v, "class-folders-differ")["message"]
            .as_str()
            .unwrap()
            .contains("numbers `cat` 0 there and 1 in `train`")
    );
    assert!(rules_of(&v).contains(&"split-leakage".to_string()), "{v:#}");

    let (_, stdout, _) = labelint(&["lint", s(dir.path())]);
    assert!(
        stdout.contains("7 images in 3 classes (imagefolder)"),
        "{stdout}"
    );

    let (code, stdout, _) = labelint(&["stats", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0);
    let st: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(st["annotations"], 0);
    assert_eq!(st["background_images"], 1);
    let cat = &st["classes"][1];
    assert_eq!(cat["name"], "cat");
    assert_eq!(cat["images"], 4);
    assert_eq!(cat["images_per_split"]["train"], 2);
    assert_eq!(cat["images_per_split"]["val"], 2);
    assert_eq!(st["class_balance"]["largest"]["name"], "cat");
    assert_eq!(st["class_balance"]["largest"]["images"], 4);
    assert_eq!(st["class_balance"]["smallest"]["name"], "dog");
    assert_eq!(st["class_balance"]["smallest"]["images"], 2);
    assert_eq!(st["class_balance"]["ratio"], 2.0);

    let (code, stdout, _) = labelint(&["stats", s(dir.path())]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains("imagefolder dataset: 7 images, 3 classes"),
        "{stdout}"
    );
    assert!(
        stdout.contains("class balance: largest `cat` 4 images, smallest `dog` 2 images (2x)"),
        "{stdout}"
    );
    assert!(stdout.contains("images outside class folders (no class): 1"));

    // Forcing the format works, and the empty class folder and the
    // differing class folders are errors even without --deep;
    // detection-only commands refuse.
    let (code, _, stderr) = labelint(&["lint", s(dir.path()), "--format", "imagefolder"]);
    assert_eq!(code, 1, "{stderr}");
    let out = dir.path().join("out");
    let (code, _, stderr) = labelint(&["convert", s(dir.path()), "--to", "yolo", "--out", s(&out)]);
    assert_ne!(code, 0);
    assert!(stderr.contains("classification dataset"), "{stderr}");
    assert!(!out.exists());
}

#[test]
fn a_dataset_without_images_is_an_error() {
    let dir = TempDir::new("no-images");
    // What is left when a download fails.
    dir.write("a/notes.txt", "hello\n");
    fs::create_dir_all(dir.path().join("b/images")).unwrap();
    for name in ["a", "b"] {
        let (code, _, stderr) = labelint(&["lint", s(&dir.path().join(name))]);
        assert_eq!(code, 2, "{stderr}");
        assert!(stderr.contains("there are no images in"), "{stderr}");
    }

    dir.write(
        "c/data.yaml",
        "train: images/train\nval: images/val\ntest: images/test\nnames: [cat]\n",
    );
    dir.png("c/images/train/a.png", 32, 32, 1);
    dir.write("c/labels/train/a.txt", "0 0.5 0.5 0.5 0.5\n");
    fs::create_dir_all(dir.path().join("c/images/val")).unwrap();
    let (code, report) = json_lint(&[s(&dir.path().join("c"))]);
    assert_eq!(code, 1);
    let found: Vec<(&str, bool, bool)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            assert_eq!(i["rule"], "images-not-found");
            let message = i["message"].as_str().unwrap();
            (
                i["severity"].as_str().unwrap(),
                message.starts_with("split `val`") && message.ends_with("holds no images"),
                message.starts_with("split `test`") && message.ends_with("does not exist"),
            )
        })
        .collect();
    // Training needs no `test`.
    assert_eq!(found, [("error", true, false), ("warning", false, true)]);
}

/// A Pascal VOC file with one box.
const VOC_XML: &str = "<annotation><size><width>32</width><height>32</height><depth>3</depth></size>\
    <object><name>cat</name><bndbox><xmin>2</xmin><ymin>2</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object></annotation>";

#[test]
fn a_folder_for_every_split_without_a_data_yaml() {
    let dir = TempDir::new("split-folders");
    // Roboflow's export as Pascal VOC, and YOLO. `valid` has a copy of the
    // image in `train`.
    for (split, name) in [("train", "a"), ("valid", "b")] {
        dir.png(&format!("voc/{split}/{name}.png"), 32, 32, 1);
        dir.write(&format!("voc/{split}/{name}.xml"), VOC_XML);
        dir.png(&format!("yolo/{split}/images/{name}.png"), 32, 32, 1);
        dir.write(
            &format!("yolo/{split}/labels/{name}.txt"),
            "0 0.5 0.5 0.5 0.5\n",
        );
    }
    for format in ["voc", "yolo"] {
        let (code, report) = json_lint(&[s(&dir.path().join(format)), "--deep"]);
        assert_eq!(code, 1, "{report:#}");
        assert_eq!(report["summary"]["format"], format);
        assert_eq!(report["summary"]["annotations"], 2, "{report:#}");
        let message = find(&report, "split-leakage")["message"].as_str().unwrap();
        assert!(message.contains("in split `train`"), "{message}");
    }
}

#[test]
fn the_folders_that_fiftyone_writes() {
    let dir = TempDir::new("fiftyone");
    let coco = serde_json::json!({
        "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 2, 18, 18], "area": 324, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "cat"}]
    });
    dir.write("coco/labels.json", &coco.to_string());
    dir.write("voc/labels/a.xml", VOC_XML);
    dir.write(
        "cvat/labels.xml",
        r#"<annotations><version>1.1</version><image id="0" name="a.png" width="32" height="32">
            <box label="cat" xtl="2" ytl="2" xbr="20" ybr="20"/></image></annotations>"#,
    );
    // Not FiftyOne's, but common: a COCO file in `labels/`.
    dir.write("coco2/labels/train.json", &coco.to_string());
    dir.png("coco2/images/a.png", 32, 32, 1);
    for (folder, format) in [
        ("coco", "coco"),
        ("voc", "voc"),
        ("cvat", "cvat"),
        ("coco2", "coco"),
    ] {
        dir.png(&format!("{folder}/data/a.png"), 32, 32, 1);
        let (code, report) = json_lint(&[s(&dir.path().join(folder))]);
        assert_eq!(code, 0, "{report:#}");
        assert_eq!(report["summary"]["format"], format);
        assert_eq!(report["summary"]["annotations"], 1);
        assert_eq!(rules_of(&report), Vec::<&str>::new(), "{report:#}");
    }
}

#[test]
fn dataset_one_folder_down_is_named() {
    let dir = TempDir::new("wrapped");
    dir.write("coco8-pose/data.yaml", DATA_YAML);
    dir.png("coco8-pose/images/train/img0.png", 64, 48, 1);
    dir.write("coco8-pose/labels/train/img0.txt", "0 0.25 0.25 0.2 0.2\n");
    let (code, _, stderr) = labelint(&["lint", s(dir.path())]);
    assert_ne!(code, 0);
    assert!(
        stderr.contains("it looks like the dataset is in"),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "is in `{}/coco8-pose`",
            s(dir.path()).replace('\\', "/")
        )),
        "{stderr}"
    );
}

#[test]
fn dataset_one_folder_down_names_up_to_three() {
    let dir = TempDir::new("wrapped-many");
    for name in ["a", "b", "c", "d"] {
        dir.write(&format!("{name}/data.yaml"), DATA_YAML);
        dir.png(&format!("{name}/images/train/img0.png"), 64, 48, 1);
        dir.write(
            &format!("{name}/labels/train/img0.txt"),
            "0 0.25 0.25 0.2 0.2\n",
        );
    }
    let (code, _, stderr) = labelint(&["lint", s(dir.path())]);
    assert_ne!(code, 0);
    assert!(
        stderr.contains("it looks like the dataset is in one of"),
        "{stderr}"
    );
    for name in ["/a`", "/b`", "/c`"] {
        assert!(stderr.contains(name), "{stderr}");
    }
    assert!(!stderr.contains("/d`"), "{stderr}");
}

#[test]
fn no_dataset_below_means_no_hint() {
    let dir = TempDir::new("plain");
    dir.write("notes.md", "nothing here\n");
    let (code, _, stderr) = labelint(&["lint", s(dir.path())]);
    assert_ne!(code, 0);
    assert!(
        stderr.contains("cannot detect the dataset format"),
        "{stderr}"
    );
    assert!(!stderr.contains("it looks like"), "{stderr}");
}

#[test]
fn data_yaml_nc_mismatch_is_an_error() {
    let dir = TempDir::new("nc-mismatch");
    dir.write("data.yaml", &format!("nc: 3\n{DATA_YAML}"));
    dir.png("images/train/img0.png", 64, 48, 1);
    dir.png("images/val/img1.png", 64, 48, 2);
    dir.write("labels/train/img0.txt", "0 0.5 0.5 0.2 0.2\n");
    dir.write("labels/val/img1.txt", "1 0.5 0.5 0.2 0.2\n");

    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 1, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "class-count-mismatch");
    assert_eq!(issue["severity"], "error");
    assert!(
        issue["message"]
            .as_str()
            .unwrap()
            .contains("`nc: 3` in `data.yaml`, but `names` lists 2 classes"),
        "{issue:#}"
    );
    assert!(
        issue["file"].as_str().unwrap().ends_with("data.yaml"),
        "{issue:#}"
    );

    // Matching nc produces no issue.
    dir.write("data.yaml", &format!("nc: 2\n{DATA_YAML}"));
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(!rules_of(&v).contains(&"class-count-mismatch".to_string()));
}

#[test]
fn data_yaml_class_id_gap_is_an_error() {
    let dir = TempDir::new("class-id-gap");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: buffalo\n  1: elephant\n  3: zebra\n",
    );
    dir.png("images/train/img0.png", 64, 48, 1);
    dir.png("images/val/img1.png", 64, 48, 2);
    dir.write("labels/train/img0.txt", "0 0.5 0.5 0.2 0.2\n");
    dir.write("labels/val/img1.txt", "1 0.5 0.5 0.2 0.2\n");

    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 1, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "class-id-gap");
    assert_eq!(issue["severity"], "error");
    assert!(
        issue["message"].as_str().unwrap().contains(
            "`names` in `data.yaml` has ids 0, 1, 3; Ultralytics needs 0-2 for 3 classes"
        ),
        "{issue:#}"
    );
    assert!(
        issue["file"].as_str().unwrap().ends_with("data.yaml"),
        "{issue:#}"
    );

    // Empty `names` gives an error too.
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames: {}\n",
    );
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 1, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "class-id-gap");
    assert!(
        issue["message"]
            .as_str()
            .unwrap()
            .contains("`names` in `data.yaml` is empty"),
        "{issue:#}"
    );

    // Ids 0 to n-1 in any order (and string keys like '0') give no issue.
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  1: elephant\n  '0': buffalo\n",
    );
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(!rules_of(&v).contains(&"class-id-gap".to_string()));
}

#[test]
fn duplicate_class_names_are_warned() {
    // YOLO data.yaml with `person` and `" Person"`.
    let dir = TempDir::new("dup-class-yolo");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nnames: [person, car, \" Person\"]\n",
    );
    dir.png("images/train/img0.png", 64, 48, 1);
    dir.png("images/val/img1.png", 64, 48, 2);
    dir.write(
        "labels/train/img0.txt",
        "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.2 0.2\n",
    );
    dir.write("labels/val/img1.txt", "2 0.5 0.5 0.2 0.2\n");

    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "duplicate-class-name");
    assert_eq!(issue["severity"], "warning");
    assert_eq!(
        issue["message"],
        "classes 0 `person` and 2 ` Person` have the same name; merge them or rename one"
    );

    // COCO file with two categories of the same name (case-insensitive).
    let coco_dir = TempDir::new("dup-class-coco");
    coco_dir.png("images/img0.png", 64, 48, 1);
    coco_dir.write(
        "annotations.json",
        r#"{
            "images": [{"id": 1, "file_name": "img0.png", "width": 64, "height": 48}],
            "categories": [
                {"id": 0, "name": "person"},
                {"id": 7, "name": "Person"}
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [4, 4, 16, 16]},
                {"id": 2, "image_id": 1, "category_id": 7, "bbox": [24, 24, 16, 16]}
            ]
        }"#,
    );
    let (code, stdout, _) = labelint(&[
        "lint",
        s(&coco_dir.path().join("annotations.json")),
        "--output",
        "json",
    ]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "duplicate-class-name");
    assert_eq!(issue["severity"], "warning");
    assert_eq!(
        issue["message"],
        "classes 0 `person` and 7 `Person` have the same name; merge them or rename one"
    );

    // A class list without repeats produces no issue.
    let clean = TempDir::new("dup-class-clean");
    clean_yolo(&clean);
    let (code, stdout, _) = labelint(&["lint", s(clean.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(!rules_of(&v).contains(&"duplicate-class-name".to_string()));
}

#[test]
fn same_source_in_splits_warns_without_deep_and_dedups_with_deep() {
    let dir = TempDir::new("same-source");
    dir.write("data.yaml", DATA_YAML);
    let a_train = "a_jpg.rf.00000000000000000000000000000001.png";
    let a_val = "a_jpg.rf.00000000000000000000000000000002.png";
    let b_train1 = "b_jpg.rf.00000000000000000000000000000003.png";
    let b_train2 = "b_jpg.rf.00000000000000000000000000000004.png";
    // Different pictures under the same Roboflow source across splits.
    dir.png(&format!("images/train/{a_train}"), 64, 48, 1);
    dir.png(&format!("images/val/{a_val}"), 64, 48, 5);
    // Two copies of one source inside train only: no cross-split warning.
    dir.png(&format!("images/train/{b_train1}"), 64, 48, 2);
    dir.png(&format!("images/train/{b_train2}"), 64, 48, 3);
    dir.write(
        "labels/train/a_jpg.rf.00000000000000000000000000000001.txt",
        "0 0.5 0.5 0.2 0.2\n",
    );
    dir.write(
        "labels/val/a_jpg.rf.00000000000000000000000000000002.txt",
        "1 0.5 0.5 0.2 0.2\n",
    );
    dir.write(
        "labels/train/b_jpg.rf.00000000000000000000000000000003.txt",
        "0 0.5 0.5 0.2 0.2\n",
    );
    dir.write(
        "labels/train/b_jpg.rf.00000000000000000000000000000004.txt",
        "0 0.5 0.5 0.2 0.2\n",
    );

    // Without --deep: warns about `a_jpg`, does not warn about `b_jpg`.
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--output", "json"]);
    assert_eq!(code, 0, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    let issue = find(&v, "same-source-in-splits");
    assert_eq!(issue["severity"], "warning");
    let msg = issue["message"].as_str().unwrap();
    assert!(
        msg.contains("`a_jpg` is in train (1 file) and val (1 file)"),
        "{msg}"
    );
    assert!(msg.contains(a_train) && msg.contains(a_val), "{msg}");
    assert!(!stdout.contains("b_jpg"), "{stdout}");

    // With --deep, when pixels DO match (`split-leakage`), the pair is not reported twice.
    let same_px = TempDir::new("same-source-deep");
    same_px.write("data.yaml", DATA_YAML);
    same_px.png(&format!("images/train/{a_train}"), 64, 48, 1);
    same_px.png(&format!("images/val/{a_val}"), 64, 48, 1);
    same_px.write(
        "labels/train/a_jpg.rf.00000000000000000000000000000001.txt",
        "0 0.5 0.5 0.2 0.2\n",
    );
    same_px.write(
        "labels/val/a_jpg.rf.00000000000000000000000000000002.txt",
        "1 0.5 0.5 0.2 0.2\n",
    );
    let (code, stdout, _) = labelint(&["lint", s(same_px.path()), "--deep", "--output", "json"]);
    assert_eq!(code, 1, "{stdout}");
    let v: Value = serde_json::from_str(&stdout).unwrap();
    assert!(rules_of(&v).contains(&"split-leakage".to_string()));
    assert!(!rules_of(&v).contains(&"same-source-in-splits".to_string()));
}

#[test]
fn completions_prints_a_script_for_each_shell() {
    for shell in ["bash", "zsh", "fish", "powershell"] {
        let (code, stdout, stderr) = labelint(&["completions", shell]);
        assert_eq!(code, 0, "{shell}: {stderr}");
        assert!(stdout.contains("labelint"), "{shell}: {stdout}");
        assert!(stdout.contains("lint"), "{shell}: {stdout}");
        // Rule names complete after `rules` and `--allow`. (The
        // PowerShell generator does not complete possible values at all.)
        if shell != "powershell" {
            assert!(stdout.contains("tiny-box"), "{shell}: {stdout}");
        }
    }
    let (code, _, _) = labelint(&["completions", "tcsh"]);
    assert_ne!(code, 0);

    // The 41 rule names stay out of `--help`.
    for args in [&["lint", "--help"][..], &["rules", "--help"][..]] {
        let (code, stdout, stderr) = labelint(args);
        assert_eq!(code, 0, "{args:?}: {stderr}");
        assert!(!stdout.contains("tiny-box"), "{args:?}: {stdout}");
    }

    // A wrong rule name still exits with 2.
    let (code, _, _) = labelint(&["rules", "tiny-bxo"]);
    assert_eq!(code, 2);

    // `--allow` still takes a comma-separated list.
    let dir = TempDir::new("allow-comma");
    clean_yolo(&dir);
    let (code, _, stderr) = labelint(&["lint", s(dir.path()), "-A", "tiny-box,empty-label"]);
    assert_eq!(code, 0, "{stderr}");
}

#[test]
fn init_writes_starter_config_and_refuses_overwrite() {
    let dir = TempDir::new("init");
    clean_yolo(&dir);

    let (code, stdout, stderr) = labelint(&["init", s(dir.path())]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("labelint.toml"), "{stdout}");
    let config_path = dir.path().join("labelint.toml");
    let contents = fs::read_to_string(&config_path).unwrap();
    assert!(contents.contains("# hash-distance = 4"), "{contents}");

    // `labelint lint` runs cleanly with the generated starter config.
    let (code, stdout, stderr) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("No problems found"), "{stdout}");

    // A second `init` fails without changing the existing file.
    fs::write(&config_path, "# custom\n").unwrap();
    let (code, _, stderr) = labelint(&["init", s(dir.path())]);
    assert_ne!(code, 0);
    assert!(stderr.contains("already exists"), "{stderr}");
    assert_eq!(fs::read_to_string(&config_path).unwrap(), "# custom\n");
}

/// Writes a `w` x `h` window at (`x`, `y`) of a large textured scene as a
/// PNG: smooth waves under a grain of 4 x 4 pixel cells.
fn scene_png(dir: &TempDir, rel: &str, x: u32, y: u32) {
    let p = dir.path().join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    let img = image::RgbImage::from_fn(128, 128, |px, py| {
        let (u, v) = (f64::from(px + x), f64::from(py + y));
        let waves = 60.0 * (u / 37.0 + 5.0).sin() * (v / 45.0 - 5.0).cos()
            + 30.0 * ((u + v) / 21.0 + 10.0).sin();
        let cell =
            ((px + x) / 4).wrapping_mul(73_856_093) ^ ((py + y) / 4).wrapping_mul(19_349_663);
        let grain = f64::from(cell.wrapping_mul(2_654_435_761) >> 27) - 16.0;
        let g = (128.0 + waves + grain).clamp(0.0, 255.0) as u8;
        image::Rgb([g, g, g])
    });
    img.save(&p).unwrap();
}

#[test]
fn a_classifier_finds_images_in_the_wrong_class_folder() {
    let dir = TempDir::new("classify-pred");
    for i in 0..6u32 {
        let class = ["cat", "dog"][i as usize % 2];
        dir.noise(&format!("ds/train/{class}/{i}.png"), 64, 48, i + 1);
    }
    // 4.png is in `cat/`, and the model is sure that it is a dog.
    dir.write(
        "probs.csv",
        "image,cat,dog\ncat/0.png,0.9,0.1\ndog/1.png,0.1,0.9\ncat/2.png,0.8,0.2\n\
         dog/3.png,0.2,0.8\ncat/4.png,0.01,0.99\ndog/5.png,0.05,0.95\n",
    );
    let (ds, probs) = (dir.path().join("ds"), dir.path().join("probs.csv"));
    let (code, report) = json_lint(&[s(&ds), "--predictions", s(&probs)]);
    assert_eq!(code, 0, "a warning: {report:#}");
    assert_eq!(rules_of(&report), ["wrong-class"]);
    let issue = find(&report, "wrong-class");
    assert!(issue["file"].as_str().unwrap().ends_with("cat/4.png"));
    assert_eq!(issue["region"]["class_id"], 1);
    assert_eq!(issue["region"]["confidence"], 0.99);

    // The same from the files that Ultralytics writes, one per image.
    for (i, text) in ["0.90 cat\n0.10 dog\n", "0.99 dog\n0.01 cat\n"]
        .iter()
        .enumerate()
    {
        dir.write(&format!("labels/{}.txt", [0, 4][i]), text);
    }
    dir.write("labels/1.txt", "0.95 dog\n0.05 cat\n");
    let labels = dir.path().join("labels");
    let (_, report) = json_lint(&[s(&ds), "--predictions", s(&labels)]);
    assert_eq!(rules_of(&report), ["wrong-class"], "{report:#}");

    // Boxes are not classes of images.
    dir.write("labels/2.txt", "0 0.5 0.5 0.2 0.2 0.9\n");
    let (code, _, stderr) = labelint(&["lint", s(&ds), "--predictions", s(&labels)]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("expected `confidence class-name`"),
        "{stderr}"
    );
}

#[test]
fn class_folders_in_images_are_not_a_yolo_dataset() {
    // The layout of CUB-200: images/<class>/, and lists next to it.
    let dir = TempDir::new("cub");
    for (i, rel) in ["001.gull/a", "001.gull/b", "002.wren/a"]
        .iter()
        .enumerate()
    {
        dir.png(&format!("images/{rel}.png"), 64, 48, i as u32 + 1);
    }
    dir.write("classes.txt", "1 001.gull\n2 002.wren\n");
    let (code, _, stderr) = labelint(&["lint", s(dir.path())]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("for a classification dataset, give `") && stderr.contains("/images`"),
        "{stderr}"
    );
    assert_eq!(labelint(&["lint", s(&dir.path().join("images"))]).0, 0);
    let (code, stdout, _) = labelint(&["lint", s(dir.path()), "--format", "yolo"]);
    assert!(code != 2 && stdout.contains("missing-label"), "{stdout}");

    // Split folders, and labels that are there, are a YOLO dataset as before.
    let dir = TempDir::new("cub-yolo");
    for (i, rel) in ["train/a", "val/b"].iter().enumerate() {
        dir.png(&format!("images/{rel}.png"), 64, 48, i as u32 + 1);
    }
    assert_ne!(labelint(&["lint", s(dir.path())]).0, 2);
}

#[test]
fn split_copies_class_folders() {
    let dir = TempDir::new("split-classes");
    // Ten cats and ten dogs, each saved twice; the same file names in both
    // splits; one fox; and an image that has no class.
    for i in 0..10u32 {
        for copy in 0..2 {
            let rel = |class| {
                format!(
                    "ds/{}/{class}/{}_{copy}.png",
                    ["train", "val"][i as usize % 2],
                    i / 2
                )
            };
            scene_png(&dir, &rel("cat"), 1000 * i, 0);
            scene_png(&dir, &rel("dog"), 1000 * i, 5000);
        }
    }
    scene_png(&dir, "ds/train/fox/0.png", 0, 9000);
    scene_png(&dir, "ds/train/unfiled.png", 1000, 9000);
    dir.write("ds/train/cat/clip.gif", "GIF89a");
    let (ds, out) = (dir.path().join("ds"), dir.path().join("new/split"));

    let (code, _, stderr) = labelint(&["split", s(&ds)]);
    assert_eq!(code, 2);
    assert!(stderr.contains("say where with --out DIR"), "{stderr}");
    let (code, _, stderr) = labelint(&["split", s(&ds), "--out", s(&ds.join("new"))]);
    assert_eq!(code, 2);
    assert!(stderr.contains("is inside the dataset"), "{stderr}");
    assert!(!ds.join("new").exists());

    let args = ["split", s(&ds), "--ratios", "0.5,0.5", "--out", s(&out)];
    let (code, stdout, stderr) = labelint(&args);
    assert_eq!(code, 0, "{stdout}{stderr}");
    for note in [
        "leaving out 1 image outside the class folders",
        "leaving out 1 image of a type torchvision does not load",
    ] {
        assert!(stderr.contains(note), "{stderr}");
    }
    assert!(
        stdout.contains("Kept 40 images together in 20 groups (largest: 2 images)")
            && stdout.contains("has no image of `fox` (1 in all)"),
        "{stdout}"
    );
    // Every image is there once, and both splits have all three classes.
    let files = |rel: &str| fs::read_dir(out.join(rel)).unwrap().count();
    for class in ["cat", "dog"] {
        assert_eq!(files(&format!("train/{class}")), 10, "{class}");
        assert_eq!(files(&format!("val/{class}")), 10, "{class}");
    }
    assert_eq!(files("train/fox") + files("val/fox"), 1);
    assert!(ds.join("val/dog/4_1.png").exists(), "the source is kept");
    // Nothing leaks: both copies of an image are in one split.
    let (_, report) = json_lint(&[s(&out), "--deep", "--allow", "duplicate-image"]);
    assert_eq!(rules_of(&report), ["empty-class-folder"], "{report:#}");

    let (code, _, stderr) = labelint(&args);
    assert_eq!(code, 2);
    assert!(stderr.contains("is not empty"), "{stderr}");
}

#[test]
fn split_refuses_classes_that_differ_only_in_case() {
    let dir = TempDir::new("split-case");
    for (i, rel) in ["train/fox/a", "train/cat/b", "val/Fox/c", "val/cat/d"]
        .iter()
        .enumerate()
    {
        dir.png(&format!("ds/{rel}.png"), 64, 48, i as u32 + 1);
    }
    let out = dir.path().join("out");
    let ds = dir.path().join("ds");
    let (code, _, stderr) = labelint(&["split", s(&ds), "--out", s(&out)]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("class folders `Fox` and `fox` differ only in case"),
        "{stderr}"
    );
    assert!(!out.exists());
}

#[test]
fn split_keeps_moved_copies_together() {
    // Six scenes, each with a copy moved 6 pixels right and 4 down.
    let dir = TempDir::new("split-moved");
    for i in 0..6u32 {
        for (copy, (dx, dy)) in [(0, 0), (6, 4)].into_iter().enumerate() {
            let name = format!("scene{i}_{copy}");
            scene_png(&dir, &format!("images/{name}.png"), 1000 * i + dx, dy);
            dir.write(&format!("labels/{name}.txt"), "0 0.5 0.5 0.5 0.5\n");
        }
    }
    dir.write("classes.txt", "a\n");
    let (code, stdout, stderr) = labelint(&["split", s(dir.path()), "--ratios", "0.5,0.5"]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stdout.contains("Kept 12 images together in 6 groups (largest: 2 images)"),
        "{stdout}"
    );
    let val = fs::read_to_string(dir.path().join("val.txt")).unwrap();
    for i in 0..6 {
        let copies = val.lines().filter(|l| l.contains(&format!("scene{i}_")));
        assert!(copies.count() % 2 == 0, "scene {i} was split: {val}");
    }
}

#[test]
fn a_moved_copy_in_val_leaks() {
    let dir = TempDir::new("moved-leak");
    dir.write("data.yaml", DATA_YAML);
    // The val picture is the train picture moved 6 pixels right and 4 down.
    scene_png(&dir, "images/train/a.png", 0, 0);
    scene_png(&dir, "images/val/b.png", 6, 4);
    for rel in ["labels/train/a.txt", "labels/val/b.txt"] {
        dir.write(rel, "0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n");
    }
    let yaml = dir.path().join("data.yaml");
    let (code, report) = json_lint(&[s(&yaml)]);
    assert_eq!(
        code, 0,
        "without --deep the pixels are not compared: {report:#}"
    );
    let (code, report) = json_lint(&[s(&yaml), "--deep"]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(rules_of(&report), ["split-leakage"]);
    let leak = find(&report, "split-leakage");
    let message = leak["message"].as_str().unwrap();
    assert!(
        message.starts_with("image in split `val` is a copy of `")
            && message.contains("a.png` in split `train`, shifted by about 5% of its size (pixel correlation 1.00 after trying shifts and zooms)"),
        "{message}"
    );
    assert!(leak["file"].as_str().unwrap().ends_with("b.png"));
}

#[test]
fn embed_says_what_it_needs() {
    let dir = TempDir::new("embed");
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_labelint"))
            .args(["lint", s(&dir.path().join("ds")), "--embed"])
            .args(args)
            .env("HF_HUB_CACHE", dir.path())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    for i in 0..10 {
        dir.noise(&format!("ds/train/cat/{i}.png"), 32, 32, i);
    }
    dir.noise("ds/train/dog/0.png", 32, 32, 100);
    // labelint does not download the model, but says how to get it.
    let err = run(&[]);
    assert!(err.contains("hf download facebook/dinov2-small model.safetensors"));
    assert!(err.contains("--embed-model"), "{err}");

    dir.write("other.safetensors", "not a model");
    let model = dir.path().join("other.safetensors");
    let err = run(&["--embed-model", s(&model)]);
    assert!(err.contains("only one with at least 10 examples"), "{err}");

    for i in 1..10 {
        dir.noise(&format!("ds/train/dog/{i}.png"), 32, 32, 100 + i);
    }
    let err = run(&["--embed-model", s(&model)]);
    assert!(
        err.contains("not the model.safetensors of facebook/dinov2-small"),
        "{err}"
    );
}

#[test]
fn csv_classes_in_the_folder_of_every_split() {
    // Roboflow exports a `_classes.csv` in the folder of every split.
    let dir = TempDir::new("csv-splits");
    dir.png("train/a.png", 32, 32, 1);
    dir.png("train/b.png", 32, 32, 2);
    // The same picture as `train/a.png`, and a different one.
    dir.png("valid/c.png", 32, 32, 1);
    dir.png("test/d.png", 32, 32, 3);
    dir.write(
        "train/_classes.csv",
        "filename, cat, dog\na.png, 1, 0\nb.png, 0, 1\n",
    );
    // The columns are in another order here, and `test` has a class of its own.
    dir.write("valid/_classes.csv", "filename, dog, cat\nc.png, 0, 1\n");
    dir.write("test/_classes.csv", "filename, bird, cat\nd.png, 1, 0\n");

    let (code, report) = json_lint(&[s(dir.path()), "--deep"]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["format"], "csv");
    assert_eq!(report["summary"]["images"], 4);
    // The ids come from the first file: `bird` is added at the end, and the
    // other files do not shift `cat` and `dog`.
    assert_eq!(report["summary"]["classes"], 3);
    assert!(
        rules_of(&report).contains(&"split-leakage".to_string()),
        "{report:#}"
    );
    let message = find(&report, "split-leakage")["message"].as_str().unwrap();
    assert!(
        message.starts_with("image in split `valid` is a copy of `")
            && message.contains("a.png` in split `train`"),
        "{message}"
    );
    // `valid` lists its columns as `dog, cat`, and still has only `cat`.
    let missing: Vec<&str> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "class-missing-in-split")
        .map(|i| i["message"].as_str().unwrap())
        .collect();
    assert!(
        missing.contains(&"split `valid` has no images of classes 1 (`dog`), 2 (`bird`)"),
        "{missing:?}"
    );
}

#[test]
fn csv_split_folder_without_labels_reports_missing_label() {
    let dir = TempDir::new("csv-split-missing");
    dir.png("train/a.png", 32, 32, 1);
    dir.write("train/_classes.csv", "filename, cat, dog\na.png, 1, 0\n");
    dir.png("valid/b.png", 32, 32, 1);
    dir.png("valid/c.png", 32, 32, 2);
    dir.write("test.csv", "filename\nc.png\n");
    dir.png("test/d.png", 32, 32, 3);

    let (code, report) = json_lint(&[s(dir.path()), "--deep"]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["format"], "csv");
    // `valid/b.png` is missing a label (and leaks from `train/a.png`); `valid/c.png`
    // is named in `test.csv` so it is left out; `test/d.png` is in `test/` so it
    // is left alone.
    let missing_files: Vec<&str> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "missing-label")
        .map(|i| i["file"].as_str().unwrap())
        .collect();
    assert_eq!(missing_files.len(), 1, "{missing_files:?}");
    assert!(
        missing_files[0].ends_with("valid/b.png"),
        "{missing_files:?}"
    );
    assert!(
        rules_of(&report).contains(&"split-leakage".to_string()),
        "{report:#}"
    );
}

#[test]
fn csv_split_folder_without_classes() {
    // `valid/` has no `_classes.csv`, and `test/` none either.
    let dir = TempDir::new("csv-splits-unlabelled");
    dir.png("train/a.png", 32, 32, 1);
    dir.png("train/b.png", 32, 32, 2);
    // The same picture as `train/a.png`.
    dir.png("valid/c.png", 32, 32, 1);
    // A CSV file without classes names this one.
    dir.png("valid/e.png", 32, 32, 4);
    dir.write("valid/listed.csv", "filename\ne.png\n");
    dir.png("test/d.png", 32, 32, 3);
    dir.write(
        "train/_classes.csv",
        "filename, cat, dog\na.png, 1, 0\nb.png, 0, 1\n",
    );

    let (code, report) = json_lint(&[s(dir.path()), "--deep"]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["format"], "csv");
    assert_eq!(report["summary"]["images"], 3, "{report:#}");
    let unlabelled: Vec<&str> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["rule"] == "missing-label")
        .map(|i| i["file"].as_str().unwrap())
        .collect();
    assert_eq!(unlabelled.len(), 1, "{report:#}");
    assert!(unlabelled[0].ends_with("valid/c.png"), "{unlabelled:?}");
    assert_eq!(
        find(&report, "missing-label")["message"],
        "split folder has no CSV file with classes, so this image has no class"
    );
    let message = find(&report, "split-leakage")["message"].as_str().unwrap();
    assert!(
        message.starts_with("image in split `valid` is a copy of `")
            && message.contains("a.png` in split `train`"),
        "{message}"
    );
}

#[test]
fn csv_two_class_files_in_a_split_folder_are_an_error() {
    let dir = TempDir::new("csv-splits-two");
    dir.png("train/a.png", 32, 32, 1);
    dir.png("valid/c.png", 32, 32, 1);
    dir.write("train/_classes.csv", "filename, cat, dog\na.png, 1, 0\n");
    dir.write("valid/_classes.csv", "filename, cat, dog\nc.png, 1, 0\n");
    dir.write("valid/more.csv", "filename, cat, dog\nc.png, 0, 1\n");

    // The split is not left out: the error names the files.
    let (code, stdout, stderr) = labelint(&["lint", s(dir.path())]);
    assert_ne!(code, 0, "{stdout}{stderr}");
    assert!(
        stderr.contains("holds 2 CSV files") && stderr.contains("_classes.csv"),
        "{stdout}{stderr}"
    );
    assert!(!stdout.contains("No problems found"), "{stdout}");
}

#[test]
fn lint_csv_classification_dataset() {
    let dir = TempDir::new("csv-cls");
    for (n, name) in ["0001", "0002", "extra"].into_iter().enumerate() {
        dir.png(&format!("train/{name}.png"), 32, 32, n as u32);
    }
    dir.write(
        "train.csv",
        "image,labels\n0001.png,cat\n0002.png,dog cat\n0001.png,cat\nghost.png,dog\n",
    );

    // The folder is recognised, and so is the file.
    for path in [dir.path().to_path_buf(), dir.path().join("train.csv")] {
        let (code, report) = json_lint(&[s(&path)]);
        assert_eq!(code, 1, "{report:#}");
        assert_eq!(report["summary"]["format"], "csv");
        assert_eq!(report["summary"]["classes"], 2);
        assert_eq!(report["summary"]["images"], 4);
        let issues = report["issues"].as_array().unwrap();
        let mut found: Vec<(&str, Option<u64>)> = issues
            .iter()
            .map(|i| (i["rule"].as_str().unwrap(), i["line"].as_u64()))
            .collect();
        found.sort_unstable();
        assert_eq!(
            found,
            [
                ("duplicate-image", Some(4)),
                ("missing-image", Some(5)),
                ("missing-label", None)
            ]
        );
    }
}

#[test]
fn split_turns_a_csv_file_into_class_folders() {
    let dir = TempDir::new("csv-split");
    let mut csv = String::from("id,breed\n");
    for n in 0..20u32 {
        dir.png(&format!("train/{n}.png"), 40, 40, 1000 * n);
        let class = if n % 2 == 0 {
            "golden retriever"
        } else {
            "pug"
        };
        csv.push_str(&format!("{n},{class}\n"));
    }
    csv.push_str("ghost,pug\nempty,\n");
    dir.write("train.csv", &csv);
    dir.png("train/empty.png", 40, 40, 7);

    let (code, stdout, _) = labelint(&["stats", s(dir.path().join("train.csv").as_path())]);
    assert_eq!(code, 0);
    assert!(stdout.contains("images without a class: 1"), "{stdout}");

    let parent = TempDir::new("csv-split-out");
    let out = parent.path().join("folders");
    let args = [
        "split",
        s(dir.path()),
        "--ratios",
        "0.8,0.2",
        "--group",
        "none",
    ];
    let args = [args.as_slice(), &["--format", "csv", "--out", s(&out)]].concat();
    let (code, stdout, stderr) = labelint(&args);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(
        stderr.contains("leaving out 1 image without a class"),
        "{stderr}"
    );
    assert!(
        stderr.contains("leaving out 1 image whose file does not exist"),
        "{stderr}"
    );
    let (code, report) = json_lint(&[s(&out)]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "imagefolder");
    assert_eq!(report["summary"]["images"], 20);
    assert_eq!(report["summary"]["classes"], 2);
    for split in ["train", "val"] {
        assert!(out.join(split).join("golden retriever").is_dir());
    }

    // An image in two classes has no folder to go to.
    dir.write("train.csv", "image,labels\n0,cat dog\n");
    let again = parent.path().join("again");
    let (code, _, stderr) = labelint(&["split", s(dir.path()), "--out", s(&again)]);
    assert_eq!(code, 2);
    assert!(stderr.contains("one class folder only"), "{stderr}");
}

#[test]
fn lint_labelme_dataset() {
    let dir = TempDir::new("labelme");
    dir.png("a.png", 100, 100, 1);
    dir.write(
        "a.json",
        r#"{
            "version": "5.0.1",
            "shapes": [
                {
                    "label": "cat",
                    "points": [[10, 20], [50, 60]],
                    "shape_type": "rectangle"
                },
                {
                    "label": "dog",
                    "points": [[10, 10], [40, 10], [40, 50]],
                    "shape_type": "polygon"
                },
                {
                    "label": "cat",
                    "points": [[120, 20], [160, 60]],
                    "shape_type": "rectangle"
                }
            ],
            "imagePath": "a.png",
            "imageWidth": 100,
            "imageHeight": 100
        }"#,
    );

    let (code, stdout, stderr) = labelint(&["lint", s(dir.path()), "-o", "json"]);
    assert_eq!(code, 0, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["summary"]["format"], "labelme");
    assert_eq!(report["summary"]["images"], 1);
    assert_eq!(report["summary"]["annotations"], 3);
    assert_eq!(report["summary"]["classes"], 2);
    let issues = report["issues"].as_array().unwrap();
    assert!(
        issues.iter().any(|i| i["rule"] == "box-out-of-bounds"),
        "expected box-out-of-bounds in {issues:?}"
    );

    let out_dir = TempDir::new("labelme_yolo");
    let (code, _, stderr) = labelint(&[
        "convert",
        s(dir.path()),
        "--to",
        "yolo",
        "--out",
        s(out_dir.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");
    assert!(out_dir.path().join("data.yaml").is_file());
    assert!(out_dir.path().join("labels/all/a.txt").is_file());
}

#[test]
fn convert_labelme_group_id_to_coco_joins_polygons() {
    let dir = TempDir::new("labelme_group_coco");
    dir.png("a.png", 100, 100, 1);
    dir.write(
        "a.json",
        r#"{
            "version": "5.4.1",
            "shapes": [
                {"label": "car", "points": [[10, 10], [30, 10], [30, 30]], "group_id": 1, "shape_type": "polygon"},
                {"label": "car", "points": [[50, 20], [80, 20], [80, 60]], "group_id": 1, "shape_type": "polygon"},
                {"label": "car", "points": [[85, 10], [95, 10], [95, 20]], "group_id": null, "shape_type": "polygon"}
            ],
            "imagePath": "a.png",
            "imageWidth": 100,
            "imageHeight": 100
        }"#,
    );

    let out_dir = TempDir::new("labelme_group_coco_out");
    let (code, _, stderr) = labelint(&[
        "convert",
        s(dir.path()),
        "--to",
        "coco",
        "--out",
        s(out_dir.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");

    let coco_text =
        fs::read_to_string(out_dir.path().join("annotations/instances_all.json")).unwrap();
    let coco: serde_json::Value = serde_json::from_str(&coco_text).unwrap();
    let anns = coco["annotations"].as_array().unwrap();
    assert_eq!(anns.len(), 2);
    assert_eq!(anns[0]["segmentation"].as_array().unwrap().len(), 2);
    assert_eq!(anns[0]["bbox"], serde_json::json!([10.0, 10.0, 70.0, 50.0]));
    assert_eq!(anns[1]["segmentation"].as_array().unwrap().len(), 1);
}

#[test]
fn track_gap_finds_short_gaps_and_respects_cvat_outside() {
    let dir = TempDir::new("track-gap");
    for f in 1..=5u32 {
        dir.png(&format!("mot/v1/img1/{f:06}.jpg"), 100, 100, f);
    }
    dir.write("mot/v1/seqinfo.ini", "[Sequence]\nname=v1\nimDir=img1\nframeRate=30\nseqLength=5\nimWidth=100\nimHeight=100\nimExt=.jpg\n");
    dir.write("mot/v1/gt/labels.txt", "pedestrian\n");
    // Track 1 is in frames 1, 2, 4, 5 (missing frame 3).
    dir.write(
        "mot/v1/gt/gt.txt",
        "1,1,10,10,20,40,1,1,1\n2,1,12,10,20,40,1,1,1\n4,1,16,10,20,40,1,1,1\n5,1,18,10,20,40,1,1,1\n",
    );
    let (code, stdout, stderr) = labelint(&["lint", s(&dir.path().join("mot")), "-o", "json"]);
    assert_eq!(code, 0, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let issues = report["issues"].as_array().unwrap();
    assert!(
        issues.iter().any(|i| i["rule"] == "track-gap"),
        "expected track-gap in {issues:?}"
    );

    // CVAT for video with outside="1" on frame 2 must not report track-gap.
    for f in 0..4u32 {
        dir.png(&format!("cvat/frame_{f:06}.png"), 100, 100, f);
    }
    dir.write(
        "cvat/annotations.xml",
        r#"<annotations>
  <meta><task><size>4</size><original_size><width>100</width><height>100</height></original_size></task></meta>
  <track id="0" label="person">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="10" ytl="10" xbr="30" ybr="50"/>
    <box frame="1" outside="0" occluded="0" keyframe="1" xtl="12" ytl="10" xbr="32" ybr="50"/>
    <box frame="2" outside="1" occluded="0" keyframe="1" xtl="14" ytl="10" xbr="34" ybr="50"/>
    <box frame="3" outside="0" occluded="0" keyframe="1" xtl="16" ytl="10" xbr="36" ybr="50"/>
  </track>
</annotations>"#,
    );
    let (code, stdout, stderr) = labelint(&["lint", s(&dir.path().join("cvat")), "-o", "json"]);
    assert_eq!(code, 0, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    let issues = report["issues"].as_array().unwrap();
    assert!(
        !issues.iter().any(|i| i["rule"] == "track-gap"),
        "unexpected track-gap in {issues:?}"
    );
}

/// A MOT video with two frames and the given lines in its `gt.txt`.
fn mot_video(dir: &TempDir, name: &str, gt: &str) {
    for f in 1..=2u32 {
        dir.png(&format!("mot/{name}/img1/{f:06}.jpg"), 100, 100, f);
    }
    dir.write(
        &format!("mot/{name}/seqinfo.ini"),
        &format!(
            "[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength=2\nimWidth=100\nimHeight=100\nimExt=.jpg\n"
        ),
    );
    dir.write(&format!("mot/{name}/gt/labels.txt"), "pedestrian\n");
    dir.write(&format!("mot/{name}/gt/gt.txt"), gt);
}

/// Converts `mot/` in `dir` to COCO; gives the summary and, for each object,
/// the file name of its image and its `track_id`.
fn mot_to_coco(dir: &TempDir, out: &TempDir) -> (String, Vec<(String, i64)>) {
    let (code, stdout, stderr) = labelint(&[
        "convert",
        s(&dir.path().join("mot")),
        "--to",
        "coco",
        "--out",
        s(out.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");
    let json = fs::read_to_string(out.path().join("annotations/instances_all.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    let images = v["images"].as_array().unwrap();
    let tracks = v["annotations"].as_array().unwrap().iter().map(|a| {
        let image = images.iter().find(|i| i["id"] == a["image_id"]).unwrap();
        let name = image["file_name"].as_str().unwrap().to_string();
        (name, a["track_id"].as_i64().unwrap())
    });
    (stdout, tracks.collect())
}

#[test]
fn convert_to_coco_keeps_the_track_ids_of_one_video() {
    let dir = TempDir::new("mot-to-coco");
    mot_video(
        &dir,
        "v1",
        "1,42,10,10,20,40,1,1,1\n2,42,12,10,20,40,1,1,1\n",
    );
    let out = TempDir::new("mot-to-coco-out");
    let (summary, tracks) = mot_to_coco(&dir, &out);
    assert_eq!(tracks.iter().map(|t| t.1).collect::<Vec<_>>(), [42, 42]);
    assert!(!summary.contains("new id"), "{summary}");

    // The COCO reader keeps them, so stats counts the track.
    let (code, stdout, _) = labelint(&["stats", s(out.path())]);
    assert_eq!(code, 0);
    assert!(stdout.contains("1 track"), "{stdout}");
}

#[test]
fn convert_to_coco_numbers_the_tracks_of_several_videos() {
    let dir = TempDir::new("mots-to-coco");
    // Both videos have a track 7, and they are two people.
    mot_video(
        &dir,
        "v1",
        "1,7,10,10,20,40,1,1,1\n2,7,12,10,20,40,1,1,1\n1,9,60,10,20,40,1,1,1\n",
    );
    mot_video(&dir, "v2", "1,7,50,50,20,40,1,1,1\n2,7,52,50,20,40,1,1,1\n");
    let out = TempDir::new("mots-to-coco-out");
    let (summary, tracks) = mot_to_coco(&dir, &out);
    let of = |video: &str| -> Vec<i64> {
        let mine = tracks.iter().filter(|t| t.0.starts_with(video));
        mine.map(|t| t.1).collect()
    };
    assert_eq!(of("v1"), [1, 2, 1]);
    assert_eq!(of("v2"), [3, 3]);
    assert!(summary.contains("3 tracks got a new id"), "{summary}");
}

#[test]
fn convert_to_coco_writes_videos_and_frame_ids() {
    let dir = TempDir::new("mots-coco-videos");
    mot_video(&dir, "v1", "1,7,10,10,20,40,1,1,1\n3,7,12,10,20,40,1,1,1\n");
    mot_video(&dir, "v2", "1,7,50,50,20,40,1,1,1\n");
    let out = TempDir::new("mots-coco-videos-out");
    let (_, _) = mot_to_coco(&dir, &out);
    let json = fs::read_to_string(out.path().join("annotations/instances_all.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        v["videos"],
        serde_json::json!([
            {"id": 1, "name": "v1"},
            {"id": 2, "name": "v2"},
        ])
    );
    let images: Vec<_> = v["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["video_id"].as_u64().unwrap(),
                i["frame_id"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(images, [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]);

    // The file of a split names a video without the folder of the split.
    let split = TempDir::new("mots-coco-split");
    mot_video(&split, "train/v1", "1,7,10,10,20,40,1,1,1\n");
    let split_out = TempDir::new("mots-coco-split-out");
    let (mot, to) = (split.path().join("mot"), s(split_out.path()).to_string());
    let (code, _, stderr) = labelint(&["convert", s(&mot), "--to", "coco", "--out", &to]);
    assert_eq!(code, 0, "{stderr}");
    let json =
        fs::read_to_string(split_out.path().join("annotations/instances_train.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["videos"], serde_json::json!([{"id": 1, "name": "v1"}]));

    // A dataset without videos writes neither videos nor video_id/frame_id.
    let img_dir = TempDir::new("yolo-coco-no-videos");
    img_dir.write("data.yaml", "train: images/train\nnames: [cat]\n");
    img_dir.png("images/train/a.png", 20, 20, 1);
    img_dir.write("labels/train/a.txt", "0 0.5 0.5 0.4 0.4\n");
    let img_out = TempDir::new("yolo-coco-no-videos-out");
    let (code, _, stderr) = labelint(&[
        "convert",
        s(img_dir.path()),
        "--to",
        "coco",
        "--out",
        s(img_out.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");
    let plain =
        fs::read_to_string(img_out.path().join("annotations/instances_train.json")).unwrap();
    let pv: serde_json::Value = serde_json::from_str(&plain).unwrap();
    assert!(pv.get("videos").is_none());
    assert!(pv["images"][0].get("video_id").is_none());
    assert!(pv["images"][0].get("frame_id").is_none());
}

#[test]
fn convert_to_mot_keeps_tracks_and_round_trips() {
    let dir = TempDir::new("mot-to-mot");
    mot_video(
        &dir,
        "v1",
        "1,42,10,10,20,40,1,1,1\n2,42,12,10,20,40,0,1,1\n",
    );
    mot_video(&dir, "v2", "1,7,50,50,20,40,1,1,1\n2,7,52,50,20,40,1,1,1\n");
    let out = TempDir::new("mot-to-mot-out");
    let (code, _, stderr) = labelint(&[
        "convert",
        s(&dir.path().join("mot")),
        "--to",
        "mot",
        "--copy-images",
        "--out",
        s(out.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");

    let v1_gt = fs::read_to_string(out.path().join("v1/gt/gt.txt")).unwrap();
    assert_eq!(v1_gt, "1,42,10,10,20,40,1,1,1\n2,42,12,10,20,40,0,1,1\n");
    let v1_labels = fs::read_to_string(out.path().join("v1/gt/labels.txt")).unwrap();
    assert_eq!(v1_labels, "pedestrian\n");
    let v1_ini = fs::read_to_string(out.path().join("v1/seqinfo.ini")).unwrap();
    assert!(v1_ini.contains("name=v1\n"), "{v1_ini}");
    assert!(v1_ini.contains("seqLength=2\n"), "{v1_ini}");
    assert!(v1_ini.contains("imWidth=100\n"), "{v1_ini}");
    assert!(out.path().join("v1/img1/000001.jpg").is_file());

    let (code, stdout, stderr) = labelint(&["stats", s(out.path())]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("4 images"), "{stdout}");
    assert!(stdout.contains("2 tracks"), "{stdout}");
}

#[test]
fn convert_cvat_video_to_mot_keeps_tracks() {
    let dir = TempDir::new("cvat-to-mot");
    dir.write(
        "annotations.xml",
        r#"<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <meta>
    <task>
      <size>2</size>
      <stop_frame>9</stop_frame>
      <original_size><width>100</width><height>80</height></original_size>
      <labels><label><name>car</name></label></labels>
    </task>
  </meta>
  <track id="7" label="car">
    <box frame="0" xtl="-6.5" ytl="20" xbr="30" ybr="40" outside="0" occluded="0"/>
    <box frame="1" xtl="12" ytl="20" xbr="32" ybr="40" outside="0" occluded="0"/>
  </track>
</annotations>"#,
    );
    dir.png("images/frame_000000.png", 100, 80, 1);
    dir.png("images/frame_000001.png", 100, 80, 2);
    let out = TempDir::new("cvat-to-mot-out");
    let (code, summary, stderr) = labelint(&[
        "convert",
        s(&dir.path().join("annotations.xml")),
        "--to",
        "mot",
        "--copy-images",
        "--out",
        s(out.path()),
    ]);
    assert_eq!(code, 0, "{stderr}");
    assert!(summary.contains("written as 30"), "{summary}");

    // CVAT counts the frames from 0 and MOT from 1, and MOT boxes go on past
    // the border of the picture.
    let gt = fs::read_to_string(out.path().join("seq/gt/gt.txt")).unwrap();
    assert_eq!(gt, "1,7,-6.5,20,36.5,20,1,1,1\n2,7,12,20,20,20,1,1,1\n");
    let first = fs::read(out.path().join("seq/img1/000001.png")).unwrap();
    let frame_0 = fs::read(dir.path().join("images/frame_000000.png")).unwrap();
    assert_eq!(first, frame_0);
    let labels = fs::read_to_string(out.path().join("seq/gt/labels.txt")).unwrap();
    assert_eq!(labels, "car\n");
    let ini = fs::read_to_string(out.path().join("seq/seqinfo.ini")).unwrap();
    assert!(ini.contains("seqLength=10\n"), "{ini}");
    let (code, stdout, stderr) = labelint(&["stats", s(out.path())]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("1 track"), "{stdout}");
}

#[test]
fn convert_mot_to_mot_keeps_class_ids_and_the_frame_rate() {
    let dir = TempDir::new("mot-ids");
    mot_video(
        &dir,
        "v1",
        "1,1,10,10,20,40,1,1,1\n1,2,50,10,20,40,0,7,0.5\n",
    );
    // MOT's own classes, of which 7 is a static person.
    fs::remove_file(dir.path().join("mot/v1/gt/labels.txt")).unwrap();
    let info = dir.path().join("mot/v1/seqinfo.ini");
    let text = fs::read_to_string(&info).unwrap();
    fs::write(&info, text.replace("frameRate=30", "frameRate=25")).unwrap();
    let out = TempDir::new("mot-ids-out");
    let mot = dir.path().join("mot");
    let (code, summary, stderr) =
        labelint(&["convert", s(&mot), "--to", "mot", "--out", s(out.path())]);
    assert_eq!(code, 0, "{stderr}");
    assert!(summary.contains("visibility"), "{summary}");
    assert!(!summary.contains("frame rate"), "{summary}");
    let gt = fs::read_to_string(out.path().join("v1/gt/gt.txt")).unwrap();
    assert_eq!(gt, "1,1,10,10,20,40,1,1,1\n1,2,50,10,20,40,0,7,1\n");
    assert!(!out.path().join("v1/gt/labels.txt").exists());
    let info = fs::read_to_string(out.path().join("v1/seqinfo.ini")).unwrap();
    assert!(info.contains("frameRate=25\n"), "{info}");
}

/// Writes a 12 x 12 mask: rows of 6 pixels with the first id, then the second.
fn mask(dir: &TempDir, name: &str, left: u8, right: u8) {
    let path = dir.path().join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let half = |x, _| image::Luma([if x < 6 { left } else { right }]);
    image::GrayImage::from_fn(12, 12, half).save(path).unwrap();
}

/// Rule, file name and message of every issue.
fn issues_of(report: &Value) -> Vec<(&str, &str, &str)> {
    let all = report["issues"].as_array().unwrap().iter();
    all.map(|i| {
        let text = |key: &str| i[key].as_str().unwrap_or_default();
        let file = text("file").rsplit('/').next().unwrap_or_default();
        (text("rule"), file, text("message"))
    })
    .collect()
}

#[test]
fn masks_named_in_a_data_yaml_are_checked() {
    let dir = TempDir::new("masks-yaml");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nmasks_dir: masks\n\
         names:\n  0: road\n  1: sky\n\
         label_mapping:\n  -1: ignore_label\n  0: ignore_label\n  7: 0\n  8: 1\n",
    );
    for (i, name) in ["train/a", "train/b", "train/c", "train/d", "val/e"]
        .into_iter()
        .enumerate()
    {
        dir.png(&format!("images/{name}.png"), 12, 12, i as u32);
    }
    mask(&dir, "masks/train/a.png", 7, 8);
    image::GrayImage::from_pixel(6, 12, image::Luma([7]))
        .save(dir.path().join("masks/train/b.png"))
        .unwrap();
    mask(&dir, "masks/train/d.png", 7, 9);
    mask(&dir, "masks/train/orphan.png", 7, 8);
    mask(&dir, "masks/val/e.png", 7, 0);

    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1, "{report:#}");
    assert_eq!(report["summary"]["format"], "masks");
    let mut found = issues_of(&report);
    found.sort_unstable();
    assert_eq!(
        found,
        [
            (
                "class-missing-in-split",
                "",
                "split `val` has no pixels of class 1 (`sky`)"
            ),
            (
                "class-out-of-range",
                "d.png",
                "mask has class id that the dataset does not define: 9 (72 pixels); 0 to 1 are classes and 255 is ignored, after `label_mapping`; Ultralytics skips the image"
            ),
            (
                "missing-image",
                "orphan.png",
                &format!(
                    "mask has no matching image in `{}/images/train`",
                    s(dir.path()).replace('\\', "/")
                )
            ),
            (
                "missing-label",
                "c.png",
                "image has no mask, so Ultralytics skips it"
            ),
            (
                "size-mismatch",
                "b.png",
                "mask is 6x12 but image `b.png` is 12x12; Ultralytics skips the image"
            ),
        ]
    );
}

/// Cityscapes keeps the labels of its test images secret: their masks are 255.
#[test]
fn a_split_without_labels_misses_no_class() {
    let dir = TempDir::new("masks-secret");
    let yaml = "path: .\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames: [a, b]\n";
    dir.write("data.yaml", yaml);
    dir.png("images/train/a.png", 12, 12, 1);
    mask(&dir, "masks/train/a.png", 0, 1);
    dir.png("images/val/b.png", 12, 12, 2);
    mask(&dir, "masks/val/b.png", 255, 255);
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(rules_of(&report), ["empty-label"], "{report:#}");
    mask(&dir, "masks/val/b.png", 0, 255);
    let (_, report) = json_lint(&[s(dir.path())]);
    let rules = rules_of(&report);
    assert!(
        rules.contains(&"class-missing-in-split".into()),
        "{rules:?}"
    );

    // The same with a CSV file: `test` has no classes, and `val` lacks one.
    let dir = TempDir::new("csv-secret");
    for (i, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
        dir.png(&format!("images/{name}.png"), 12, 12, i as u32);
    }
    let rows = "image,label,split\na,cat,train\nb,dog,train\nc,cat,val\nd,,test\n";
    dir.write("all.csv", rows);
    let (_, report) = json_lint(&[s(&dir.path().join("all.csv"))]);
    let messages: Vec<&str> = issues_of(&report).into_iter().map(|i| i.2).collect();
    assert_eq!(
        messages,
        [
            "image `d` has no class",
            "split `val` has no images of class 1 (`dog`)"
        ]
    );
}

#[test]
fn binary_masks_with_255_are_an_error_until_mapped() {
    let dir = TempDir::new("masks-binary");
    let yaml = "path: .\ntrain: images\nval: images\nnames: [polyp]\n";
    // The folder `masks` is enough for Ultralytics.
    dir.write(
        "data.yaml",
        &yaml.replace("val: images\n", "val: more/images\n"),
    );
    for (i, name) in ["images/a.png", "images/b.png", "more/images/c.png"]
        .into_iter()
        .enumerate()
    {
        dir.png(name, 12, 12, i as u32);
        mask(&dir, &name.replace("images/", "masks/"), 0, 255);
    }
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 1);
    assert_eq!(rules_of(&report), ["binary-mask-255"], "{report:#}");

    let fixed = format!(
        "{}label_mapping: {{255: 1}}\n",
        yaml.replace("val: images\n", "val: more/images\n")
    );
    dir.write("data.yaml", &fixed);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!((code, rules_of(&report).len()), (0, 0), "{report:#}");
}

#[test]
fn folders_of_images_and_masks_need_no_data_yaml() {
    let dir = TempDir::new("masks-folders");
    for (i, split) in ["train", "val"].into_iter().enumerate() {
        dir.png(&format!("images/{split}/a{i}.png"), 12, 12, i as u32);
    }
    mask(&dir, "masks/train/a0.png", 0, 1);
    // A JPEG, and a colour picture.
    mask(&dir, "masks/val/a1.jpg", 0, 200);
    dir.write("notes.json", r#"{"a1": [1, 2, 3, 4]}"#);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "masks");
    assert_eq!(rules_of(&report), ["lossy-mask", "no-class-names"]);

    fs::remove_file(dir.path().join("masks/val/a1.jpg")).unwrap();
    let red = |x, _| image::Rgb([if x < 6 { 0 } else { 128 }, 0, 0]);
    image::RgbImage::from_fn(12, 12, red)
        .save(dir.path().join("masks/val/a1.png"))
        .unwrap();
    dir.write("classes.txt", "background\ncat\ndog\n");
    let (_, report) = json_lint(&[s(dir.path())]);
    // `dog` may be in the picture that cannot be read, so it is not unused.
    assert_eq!(rules_of(&report), ["color-mask"], "{report:#}");

    // Label files go before masks: this is a YOLO segmentation dataset.
    dir.write("labels/train/a0.txt", "0 0.1 0.1 0.5 0.1 0.3 0.5\n");
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(report["summary"]["format"], "yolo");

    // `train/images` and `train/masks`, masks in `labels`, and FiftyOne's.
    for (image, label) in [
        ("train/images", "train/masks"),
        ("train/images", "train/labels"),
        ("data", "labels"),
    ] {
        let dir = TempDir::new("masks-split-first");
        dir.png(&format!("{image}/a.png"), 12, 12, 1);
        mask(&dir, &format!("{label}/a.png"), 0, 1);
        let (_, report) = json_lint(&[s(dir.path())]);
        assert_eq!(report["summary"]["format"], "masks", "{report:#}");
        assert_eq!(rules_of(&report), ["no-class-names"], "{report:#}");
    }
}

#[test]
fn masks_with_name_endings_work_without_data_yaml() {
    for ending in ["_mask", "_L", "_P", "_segmentation"] {
        let dir = TempDir::new("masks-ending");
        for (i, split) in ["train", "val"].into_iter().enumerate() {
            dir.png(&format!("images/{split}/000{i}.png"), 12, 12, i as u32);
            mask(&dir, &format!("masks/{split}/000{i}{ending}.png"), 0, 1);
        }
        let (code, report) = json_lint(&[s(dir.path())]);
        assert_eq!(code, 0, "{report:#}");
        assert_eq!(report["summary"]["format"], "masks", "{report:#}");
        assert_eq!(rules_of(&report), ["no-class-names"], "{report:#}");
    }

    // With data.yaml, Ultralytics expects the exact image stem, not an ending.
    let dir = TempDir::new("masks-ending-yaml");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames: [road]\n",
    );
    dir.png("images/train/0001.png", 12, 12, 1);
    mask(&dir, "masks/train/0001_mask.png", 0, 1);
    dir.png("images/val/0002.png", 12, 12, 2);
    mask(&dir, "masks/val/0002.png", 0, 1);
    let (_, report) = json_lint(&[s(dir.path())]);
    assert_eq!(
        rules_of(&report),
        ["missing-image", "missing-label"],
        "{report:#}"
    );
}

#[test]
fn cityscapes_masks_are_read_without_data_yaml() {
    let dir = TempDir::new("cityscapes");
    dir.png(
        "leftImg8bit/train/aachen/aachen_000000_000019_leftImg8bit.png",
        12,
        12,
        1,
    );
    mask(
        &dir,
        "gtFine/train/aachen/aachen_000000_000019_gtFine_labelIds.png",
        0,
        0,
    );
    mask(
        &dir,
        "gtFine/train/aachen/aachen_000000_000019_gtFine_color.png",
        0,
        1,
    );
    mask(
        &dir,
        "gtFine/train/aachen/aachen_000000_000019_gtFine_instanceIds.png",
        0,
        1,
    );
    dir.png(
        "leftImg8bit/train/berlin/berlin_000000_000019_leftImg8bit.png",
        12,
        12,
        2,
    );
    mask(
        &dir,
        "gtFine/train/berlin/berlin_000000_000019_gtFine_labelIds.png",
        0,
        0,
    );
    mask(
        &dir,
        "gtFine/train/berlin/berlin_000000_000019_gtFine_labelTrainIds.png",
        0,
        1,
    );
    dir.png(
        "leftImg8bit/train/aachen/aachen_000001_000019_leftImg8bit.png",
        12,
        12,
        3,
    );
    mask(
        &dir,
        "gtFine/train/aachen/aachen_000001_000019_gtFine_color.png",
        0,
        1,
    );

    dir.png(
        "leftImg8bit/train_extra/extra/extra_000000_000000_leftImg8bit.png",
        12,
        12,
        4,
    );
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "masks", "{report:#}");
    assert_eq!(report["summary"]["images"], 3, "{report:#}");
    assert_eq!(report["summary"]["classes"], 2, "{report:#}");
    assert_eq!(
        rules_of(&report),
        ["missing-label", "no-class-names"],
        "{report:#}"
    );
    let issues = issues_of(&report);
    assert!(
        issues.iter().any(|(rule, file, _)| {
            *rule == "missing-label" && *file == "aachen_000001_000019_leftImg8bit.png"
        }),
        "{report:#}"
    );
}

#[test]
fn yaml_masks_in_gtfine_keep_the_image_name() {
    let dir = TempDir::new("masks-yaml-gtfine");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images/train\nval: images/val\nmasks_dir: gtFine\nnames: [a, b]\n",
    );
    dir.png("images/train/p_leftImg8bit.png", 12, 12, 1);
    mask(&dir, "gtFine/train/p_leftImg8bit.png", 0, 1);
    dir.png("images/val/q_leftImg8bit.png", 12, 12, 2);
    mask(&dir, "gtFine/val/q_leftImg8bit.png", 0, 1);
    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "masks", "{report:#}");
    assert_eq!(report["summary"]["images"], 2, "{report:#}");
    assert!(rules_of(&report).is_empty(), "{report:#}");
}

#[test]
fn gif_masks_are_read_without_data_yaml() {
    let dir = TempDir::new("carvana-gif");
    dir.png("images/fff9b3a5373f_01.jpg", 12, 12, 1);
    let mut gif_bytes = Vec::new();
    {
        let palette = [0, 0, 0, 255, 255, 255];
        let mut encoder = gif::Encoder::new(&mut gif_bytes, 12, 12, &palette).unwrap();
        let mut pixels = vec![0u8; 12 * 12];
        pixels[0] = 1;
        let frame = gif::Frame::from_indexed_pixels(12, 12, pixels, None);
        encoder.write_frame(&frame).unwrap();
    }
    fs::create_dir_all(dir.path().join("masks")).unwrap();
    fs::write(dir.path().join("masks/fff9b3a5373f_01_mask.gif"), gif_bytes).unwrap();

    let (code, report) = json_lint(&[s(dir.path())]);
    assert_eq!(code, 0, "{report:#}");
    assert_eq!(report["summary"]["format"], "masks", "{report:#}");
    assert_eq!(rules_of(&report), ["no-class-names"], "{report:#}");
}

#[test]
fn stats_split_and_show_work_on_masks() {
    let dir = TempDir::new("masks-commands");
    dir.write(
        "data.yaml",
        "path: .\ntrain: images\nval: images\nmasks_dir: masks\nnames: [road, sky]\n",
    );
    for i in 0..10u32 {
        dir.png(&format!("images/{i}.png"), 12, 12, 1000 * i);
        mask(
            &dir,
            &format!("masks/{i}.png"),
            0,
            if i < 5 { 1 } else { 255 },
        );
    }
    let yaml = dir.path().join("data.yaml");
    let (code, stdout, stderr) = labelint(&["stats", s(&yaml)]);
    assert_eq!(code, 0, "{stderr}");
    let row = |name: &str| {
        let line = stdout.lines().find(|l| l.contains(name)).unwrap();
        line.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    assert_eq!(row("road"), "0 road 10 720 66.7%");
    assert_eq!(row("sky "), "1 sky 5 360 33.3%");
    assert_eq!(row("Ignored"), "Ignored (255): 360 pixels, 25.0% of all");
    let (_, json, _) = labelint(&["stats", s(&yaml), "-o", "json"]);
    let stats: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(stats["classes"][1]["pixels"], 360);
    assert_eq!(stats["masks"]["ignored_pixels"], 360);

    let args = ["split", s(&yaml), "--ratios", "0.6,0.4", "--group", "none"];
    let (code, _, stderr) = labelint(&args);
    assert_eq!(code, 0, "{stderr}");
    let val = fs::read_to_string(dir.path().join("val.txt")).unwrap();
    assert_eq!(val.lines().count(), 4, "{val}");
    // Stratified by what the masks hold.
    let sky = val
        .lines()
        .filter(|l| ('0'..'5').any(|n| l.contains(&format!("{n}.png"))));
    assert_eq!(sky.count(), 2, "{val}");

    let picture = dir.path().join("shown.png");
    let (code, stdout, stderr) = labelint(&["show", s(&yaml), "0.png", "--out", s(&picture)]);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stdout.contains("mask with `road` (0) 50.0%, `sky` (1) 50.0%"),
        "{stdout}"
    );
    assert!(picture.is_file());

    let out = dir.path().join("out");
    let (code, _, stderr) = labelint(&["convert", s(&yaml), "--to", "coco", "--out", s(&out)]);
    assert_eq!(code, 2);
    assert!(stderr.contains("this one has masks"), "{stderr}");
}

#[test]
fn split_puts_tiny_imagenet_val_images_in_their_class_folders() {
    let dir = TempDir::new("split-tiny-imagenet");
    for i in 0..6 {
        dir.png(&format!("ds/train/n01/images/n01_{i}.JPEG"), 64, 64, i);
        dir.png(
            &format!("ds/train/n02/images/n02_{i}.JPEG"),
            64,
            64,
            100 + i,
        );
    }
    dir.png("ds/val/images/val_0.JPEG", 64, 64, 200);
    dir.png("ds/val/images/val_1.JPEG", 64, 64, 201);
    dir.png("ds/test/images/test_0.JPEG", 64, 64, 300);
    dir.write(
        "ds/val/val_annotations.txt",
        "val_0.JPEG\tn02\t0\t1\t2\t3\nval_1.JPEG\tn01\t4\t5\t6\t7\n",
    );
    let (ds, out) = (dir.path().join("ds"), dir.path().join("out"));
    let (code, stdout, stderr) = labelint(&["split", s(&ds), "--out", s(&out)]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    let mut files = Vec::new();
    let mut todo = vec![out.clone()];
    while let Some(d) = todo.pop() {
        for e in fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                todo.push(p);
            } else {
                files.push(
                    p.strip_prefix(&out)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }
    // No class folder `images`: each val image is in the folder of its class.
    assert!(
        !files.iter().any(|f| f.contains("/images/val_")),
        "{files:?}"
    );
    assert!(
        files.iter().any(|f| f.ends_with("/n02/val_0.JPEG")),
        "{files:?}"
    );
    assert!(
        files.iter().any(|f| f.ends_with("/n01/val_1.JPEG")),
        "{files:?}"
    );
    assert_eq!(files.len(), 14, "{files:?}");
}

#[test]
fn lint_reports_each_tiny_imagenet_mistake_once() {
    let dir = TempDir::new("lint-tiny-imagenet");
    dir.png("train/n01/images/n01_0.JPEG", 64, 64, 1);
    dir.png("train/n02/images/n02_0.JPEG", 64, 64, 2);
    for i in 0..3 {
        dir.png(&format!("val/images/val_{i}.JPEG"), 64, 64, 10 + i);
    }
    dir.write(
        "val/val_annotations.txt",
        "val_0.JPEG\tn02\t0\t1\t2\t3\nval_1.JPEG\t\t4\t5\t6\t7\n",
    );
    let (_, report) = json_lint(&[s(dir.path())]);
    let found: Vec<(&str, &str)> = report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["rule"].as_str().unwrap(), i["message"].as_str().unwrap()))
        .collect();
    let unlisted = "image is not listed in val_annotations.txt, so it has no class";
    assert_eq!(
        found,
        [
            ("missing-label", unlisted),
            ("missing-label", "image `val_1.JPEG` has no class"),
        ]
    );
}
