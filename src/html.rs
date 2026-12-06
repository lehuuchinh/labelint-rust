//! A self-contained HTML report: each issue with a thumbnail of its image,
//! the boxes drawn on it and the problem box marked, so the dataset can be
//! reviewed in a browser.
//!
//! The report is one file with no outside resources: thumbnails are embedded
//! as JPEG data URIs and links to the original images are relative to the
//! working directory, so `labelint lint ... -o html > report.html` links them.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::Serialize;

use crate::model::{Dataset, Format, Item, Space};
use crate::report::Summary;
use crate::rules::{Issue, Region, Rule, Severity};

const TEMPLATE: &str = include_str!("report.html");
const DATA_MARK: &str = "/*LABELINT_DATA*/";

/// Longest side of the embedded thumbnails, in pixels.
const THUMB_SIZE: u32 = 640;
/// JPEG quality of the embedded thumbnails.
const THUMB_QUALITY: u8 = 72;

/// What goes into the HTML report besides the issues.
#[derive(Debug, Clone, Copy)]
pub struct HtmlOptions {
    /// Embed images for at most this many issues per rule (0 = all).
    pub max_per_rule: usize,
    /// Whether duplicate and leakage checks ran (`--deep`).
    pub deep: bool,
}

#[derive(Serialize)]
struct Data<'a> {
    labelint: &'static str,
    dataset: String,
    format: Format,
    deep: bool,
    max_per_rule: usize,
    summary: &'a Summary,
    classes: BTreeMap<i64, &'a str>,
    rules: Vec<RuleCount>,
    issues: Vec<IssueOut<'a>>,
    items: BTreeMap<usize, ItemOut>,
}

#[derive(Serialize)]
struct RuleCount {
    rule: Rule,
    severity: Severity,
    count: usize,
    about: &'static str,
}

#[derive(Serialize)]
struct IssueOut<'a> {
    rule: Rule,
    severity: Severity,
    message: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    file: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    split: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    item: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    annotation: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    other: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    region: Option<Region>,
}

/// One image shown in the report.
#[derive(Serialize)]
struct ItemOut {
    /// The image path as displayed in messages.
    name: String,
    split: String,
    /// Link to the original image, relative to the working directory.
    href: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<(u32, u32)>,
    /// `[class id, x0, y0, x1, y1]`, as fractions of the image size.
    boxes: Vec<(i64, f64, f64, f64, f64)>,
    /// JPEG data URI.
    #[serde(skip_serializing_if = "Option::is_none")]
    thumb: Option<String>,
    /// Why there is no thumbnail.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// Writes the HTML report.
pub fn write_html(
    w: &mut dyn Write,
    ds: &Dataset,
    issues: &[Issue],
    summary: &Summary,
    opts: HtmlOptions,
) -> io::Result<()> {
    let data = build(ds, issues, summary, opts);
    let json = serde_json::to_string(&data).map_err(io::Error::other)?;
    let (head, tail) = TEMPLATE
        .split_once(DATA_MARK)
        .expect("the report template has a data mark");
    w.write_all(head.as_bytes())?;
    w.write_all(script_safe(&json).as_bytes())?;
    w.write_all(tail.as_bytes())
}

fn build<'a>(
    ds: &'a Dataset,
    issues: &'a [Issue],
    summary: &'a Summary,
    opts: HtmlOptions,
) -> Data<'a> {
    let by_file = file_index(ds);
    let item_of = |issue: &Issue| {
        issue.item.or_else(|| {
            issue
                .file
                .as_ref()
                .and_then(|f| by_file.get(f.as_str()).copied().flatten())
        })
    };

    let mut counts: BTreeMap<Rule, usize> = BTreeMap::new();
    let mut wanted: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(issues.len());
    for issue in issues {
        let n = counts.entry(issue.rule).or_default();
        *n += 1;
        let item = item_of(issue);
        // Loader issues know the line, not the annotation.
        let annotation = issue.annotation.or_else(|| {
            let line = issue.line?;
            ds.items[item?]
                .annotations
                .iter()
                .position(|a| a.line == Some(line))
        });
        if opts.max_per_rule == 0 || *n <= opts.max_per_rule {
            wanted.extend(item);
            wanted.extend(issue.other);
        }
        out.push(IssueOut {
            rule: issue.rule,
            severity: issue.severity,
            message: &issue.message,
            file: issue.file.as_deref(),
            line: issue.line,
            split: item
                .map(|i| ds.items[i].split.as_str())
                .filter(|s| !s.is_empty()),
            item,
            annotation,
            other: issue.other,
            region: issue.region,
        });
    }
    wanted.sort_unstable();
    wanted.dedup();

    let mut rules: Vec<RuleCount> = counts
        .into_iter()
        .map(|(rule, count)| RuleCount {
            rule,
            severity: rule.severity(),
            count,
            about: rule.summary(),
        })
        .collect();
    rules.sort_by_key(|r| std::cmp::Reverse(r.severity));

    let items = wanted
        .par_iter()
        .map(|&i| (i, item_out(&ds.items[i])))
        .collect();

    Data {
        labelint: env!("CARGO_PKG_VERSION"),
        dataset: crate::model::display_path(&ds.root),
        format: ds.format,
        deep: opts.deep,
        max_per_rule: opts.max_per_rule,
        summary,
        classes: ds.classes.iter().map(|c| (c.id, c.name.as_str())).collect(),
        rules,
        issues: out,
        items,
    }
}

/// Maps the displayed image and label path of every item to the item, or to
/// `None` when several items share the path (a COCO file, for example).
fn file_index(ds: &Dataset) -> HashMap<String, Option<usize>> {
    let mut map: HashMap<String, Option<usize>> = HashMap::new();
    for (i, item) in ds.items.iter().enumerate() {
        for key in [item.image_display(), item.label_display()] {
            map.entry(key)
                .and_modify(|v| {
                    if *v != Some(i) {
                        *v = None;
                    }
                })
                .or_insert(Some(i));
        }
    }
    map
}

fn item_out(item: &Item) -> ItemOut {
    let (thumb, decoded_size, error) = if item.image_exists {
        match thumbnail(&item.image_path) {
            Ok((uri, size)) => (Some(uri), Some(size), None),
            Err(e) => (None, None, Some(e)),
        }
    } else {
        (None, None, Some(String::from("image not found")))
    };
    let size = item.size().or(decoded_size);
    let round = |v: f64| (v * 1e4).round() / 1e4;
    let boxes = item
        .annotations
        .iter()
        .filter_map(|a| {
            let (sx, sy) = match a.space {
                Space::Normalized => (1.0, 1.0),
                Space::Pixel => {
                    let (w, h) = size?;
                    (f64::from(w), f64::from(h))
                }
            };
            let b = a.bbox;
            Some((
                a.class_id,
                round(b.x0 / sx),
                round(b.y0 / sy),
                round(b.x1 / sx),
                round(b.y1 / sy),
            ))
        })
        .collect();
    ItemOut {
        name: item.image_display(),
        split: item.split.clone(),
        href: href(&item.image_display()),
        size,
        boxes,
        thumb,
        error,
    }
}

/// Decodes an image and returns a JPEG data URI of it, at most
/// [`THUMB_SIZE`] pixels on its longest side, and the image's real size.
fn thumbnail(path: &Path) -> Result<(String, (u32, u32)), String> {
    let img = crate::phash::decode(path).map_err(|e| format!("cannot decode image: {e}"))?;
    let size = (img.width(), img.height());
    let img = if size.0 > THUMB_SIZE || size.1 > THUMB_SIZE {
        img.thumbnail(THUMB_SIZE, THUMB_SIZE)
    } else {
        img
    };
    let mut jpeg = Vec::new();
    img.to_rgb8()
        .write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(
            &mut jpeg,
            THUMB_QUALITY,
        ))
        .map_err(|e| format!("cannot encode thumbnail: {e}"))?;
    Ok((format!("data:image/jpeg;base64,{}", base64(&jpeg)), size))
}

/// A link to a displayed path: relative paths stay relative (to the directory
/// the report is saved in, usually the working directory), absolute ones
/// become `file:` URLs.
fn href(display: &str) -> String {
    let encoded: String = display
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                char::from(b).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect();
    let bytes = display.as_bytes();
    if bytes.len() > 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        // `D:/data/x.jpg`: keep the colon after the drive letter.
        format!("file:///{}:{}", char::from(bytes[0]), &encoded[4..])
    } else if display.starts_with('/') {
        format!("file://{encoded}")
    } else {
        encoded
    }
}

/// Makes JSON safe inside a `<script>` element: `</script>` and `<!--` in a
/// string must not end the element or start a comment.
fn script_safe(json: &str) -> String {
    json.replace('<', "\\u003c")
}

fn base64(data: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(char::from(ABC[(n >> (18 - 6 * k)) as usize & 63]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_has_one_data_mark() {
        assert_eq!(TEMPLATE.matches(DATA_MARK).count(), 1);
    }

    #[test]
    fn base64_matches_the_rfc_examples() {
        let cases = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (input, want) in cases {
            assert_eq!(base64(input.as_bytes()), want, "{input}");
        }
    }

    #[test]
    fn json_cannot_close_the_script_element() {
        let json = serde_json::to_string("</script><script>alert(1)</script>").unwrap();
        let safe = script_safe(&json);
        assert!(!safe.contains('<'));
        let back: String = serde_json::from_str(&safe).unwrap();
        assert_eq!(back, "</script><script>alert(1)</script>");
    }

    #[test]
    fn links_keep_relative_paths_relative() {
        assert_eq!(href("data/images/a b#1.jpg"), "data/images/a%20b%231.jpg");
        assert_eq!(href("D:/data/x.jpg"), "file:///D:/data/x.jpg");
        assert_eq!(href("/home/u/x.jpg"), "file:///home/u/x.jpg");
    }

    #[test]
    fn shared_paths_map_to_no_item() {
        let mut ds = Dataset::new(Format::Coco, "ds");
        for name in ["a.jpg", "b.jpg"] {
            ds.items.push(Item {
                rel_name: name.into(),
                image_path: format!("ds/{name}").into(),
                label_path: Some("ds/ann.json".into()),
                ..Item::default()
            });
        }
        let map = file_index(&ds);
        assert_eq!(map["ds/a.jpg"], Some(0));
        assert_eq!(map["ds/b.jpg"], Some(1));
        assert_eq!(map["ds/ann.json"], None);
    }
}
