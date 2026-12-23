//! SARIF 2.1.0 reports, the format GitHub code scanning reads.
//!
//! One run holds every rule as a `reportingDescriptor` and one `result` per
//! issue. File paths are written relative to the current directory, with the
//! base `%SRCROOT%`, as GitHub recommends; run labelint from the repository
//! root so that they match the repository's files. A path outside the current
//! directory is written as an absolute `file://` URI.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::model::{Dataset, display_path};
use crate::rules::{Issue, Rule, Severity};

/// The most results GitHub code scanning accepts in one run; it rejects a
/// file with more.
pub const MAX_RESULTS: usize = 25_000;

/// The base that relative paths are resolved against.
const SRCROOT: &str = "%SRCROOT%";

/// Writes `issues` about `ds` as a SARIF 2.1.0 log. At most [`MAX_RESULTS`]
/// issues are written, in the order given (errors first, as
/// [`crate::lint::sort_issues`] leaves them); the number left out is returned.
pub fn write_sarif(w: &mut dyn Write, ds: &Dataset, issues: &[Issue]) -> io::Result<usize> {
    let cwd = std::env::current_dir().ok();
    let root = display_path(&ds.root);
    let kept = &issues[..issues.len().min(MAX_RESULTS)];
    let results: Vec<Value> = kept
        .iter()
        .map(|issue| result(issue, ds, &root, cwd.as_deref()))
        .collect();
    let mut run = json!({
        "tool": {
            "driver": {
                "name": "labelint",
                "version": env!("CARGO_PKG_VERSION"),
                "semanticVersion": env!("CARGO_PKG_VERSION"),
                "informationUri": env!("CARGO_PKG_REPOSITORY"),
                "rules": Rule::ALL.iter().map(|&r| descriptor(r)).collect::<Vec<_>>(),
            }
        },
        "results": results,
    });
    if let Some(cwd) = &cwd {
        let mut base = file_uri(cwd);
        if !base.ends_with('/') {
            base.push('/');
        }
        run["originalUriBaseIds"] = json!({ SRCROOT: { "uri": base } });
    }
    let log = json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [run],
    });
    serde_json::to_writer_pretty(&mut *w, &log)?;
    writeln!(w)?;
    Ok(issues.len() - kept.len())
}

/// A rule as a SARIF `reportingDescriptor`.
fn descriptor(rule: Rule) -> Value {
    json!({
        "id": rule.code(),
        "shortDescription": { "text": rule.summary() },
        "fullDescription": { "text": rule.summary() },
        "help": { "text": rule.advice(), "markdown": rule.advice() },
        "helpUri": concat!(env!("CARGO_PKG_REPOSITORY"), "#rules"),
        "defaultConfiguration": { "level": level(rule.severity()) },
        "properties": { "tags": ["dataset"] },
    })
}

fn level(severity: Severity) -> &'static str {
    match severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Note => "note",
    }
}

/// An issue as a SARIF `result`. An issue that names no file points at the
/// dataset itself, since GitHub shows only results with a location.
fn result(issue: &Issue, ds: &Dataset, root: &str, cwd: Option<&Path>) -> Value {
    let item = |i: Option<usize>| i.and_then(|i| ds.items.get(i));
    let file = issue.file.as_deref().unwrap_or(root);
    let mut physical = json!({ "artifactLocation": artifact(file, cwd) });
    if let Some(line) = issue.line.filter(|&l| l > 0) {
        physical["region"] = json!({ "startLine": line });
    }
    let mut out = json!({
        "ruleId": issue.rule.code(),
        "ruleIndex": Rule::ALL.iter().position(|&r| r == issue.rule).unwrap_or(0),
        "level": level(issue.severity),
        "message": { "text": issue.message },
        "locations": [{ "physicalLocation": physical }],
    });
    let mut related = Vec::new();
    let image = item(issue.item).map(|i| i.image_display());
    if let Some(image) = image.as_deref().filter(|&i| i != file) {
        related.push(("the image", image.to_string()));
    }
    if let Some(other) = item(issue.other).map(|i| i.image_display()) {
        related.push(("the other image", other));
    }
    if !related.is_empty() {
        out["relatedLocations"] = related
            .into_iter()
            .enumerate()
            .map(|(id, (what, path))| {
                json!({
                    "id": id + 1,
                    "message": { "text": what },
                    "physicalLocation": { "artifactLocation": artifact(&path, cwd) },
                })
            })
            .collect();
    }
    let mut props = serde_json::Map::new();
    if let Some(split) = item(issue.item)
        .map(|i| i.split.as_str())
        .filter(|s| !s.is_empty())
    {
        props.insert("split".into(), split.into());
    }
    if let Some(annotation) = issue.annotation {
        props.insert("annotation".into(), annotation.into());
    }
    if !props.is_empty() {
        out["properties"] = props.into();
    }
    out
}

/// An `artifactLocation` for a displayed path: relative to `%SRCROOT%` (the
/// current directory) when it lies inside it, otherwise an absolute
/// `file://` URI.
fn artifact(path: &str, cwd: Option<&Path>) -> Value {
    let p = Path::new(path);
    let relative = if p.is_absolute() {
        cwd.and_then(|c| p.strip_prefix(c).ok()).map(display_path)
    } else {
        Some(path.trim_start_matches("./").to_string())
    };
    match relative {
        Some(r) if !r.is_empty() => json!({ "uri": encode(&r), "uriBaseId": SRCROOT }),
        _ => json!({ "uri": file_uri(&absolute(p, cwd)) }),
    }
}

fn absolute(p: &Path, cwd: Option<&Path>) -> PathBuf {
    match cwd {
        Some(c) if !p.is_absolute() => c.join(p),
        _ => p.to_path_buf(),
    }
}

/// A `file://` URI for an absolute path: `file:///C:/data/a%20b.png` on
/// Windows, `file:///data/a%20b.png` elsewhere.
fn file_uri(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    // Windows verbatim paths (`\\?\C:\...`) lose their prefix.
    let s = s.strip_prefix("//?/").unwrap_or(&s);
    let s = s.trim_start_matches('/');
    format!("file:///{}", encode(s))
}

/// Percent-encodes a path for a URI: every byte except letters, digits and
/// `-._~/:!$&'()*+,;=@` (UTF-8 bytes of other characters too).
fn encode(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for &b in path.as_bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/:!$&'()*+,;=@".contains(&b) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_percent_encoded() {
        assert_eq!(encode("data/a b#1.png"), "data/a%20b%231.png");
        assert_eq!(encode("ảnh/x.jpg"), "%E1%BA%A3nh/x.jpg");
        assert_eq!(encode("a%b?.txt"), "a%25b%3F.txt");
    }

    #[test]
    fn relative_paths_use_srcroot() {
        let a = artifact("./data/labels/a b.txt", None);
        assert_eq!(a["uri"], "data/labels/a%20b.txt");
        assert_eq!(a["uriBaseId"], SRCROOT);
    }

    #[test]
    fn absolute_paths_inside_and_outside_the_current_directory() {
        let cwd = std::env::current_dir().unwrap();
        let inside = display_path(&cwd.join("data").join("a.txt"));
        let a = artifact(&inside, Some(&cwd));
        assert_eq!(a["uri"], "data/a.txt");
        assert_eq!(a["uriBaseId"], SRCROOT);

        let outside = if cfg!(windows) {
            "Z:/elsewhere/x y.txt"
        } else {
            "/elsewhere/x y.txt"
        };
        let a = artifact(outside, Some(&cwd));
        let want = if cfg!(windows) {
            "file:///Z:/elsewhere/x%20y.txt"
        } else {
            "file:///elsewhere/x%20y.txt"
        };
        assert_eq!(a["uri"], want);
        assert!(a.get("uriBaseId").is_none());
    }

    #[test]
    fn reports_stop_at_the_limit_github_takes() {
        let ds = Dataset::new(crate::model::Format::Yolo, ".");
        let issues: Vec<Issue> = (0..=MAX_RESULTS)
            .map(|i| Issue::new(Rule::ParseError, format!("bad line {i}")).file("a.txt"))
            .collect();
        let mut out = Vec::new();
        assert_eq!(write_sarif(&mut out, &ds, &issues).unwrap(), 1);
        let log: Value = serde_json::from_slice(&out).unwrap();
        let results = log["runs"][0]["results"].as_array().unwrap();
        assert_eq!(results.len(), MAX_RESULTS);
        assert_eq!(results[0]["message"]["text"], "bad line 0");
    }

    #[test]
    fn every_rule_has_the_fields_github_requires() {
        for &rule in Rule::ALL.iter() {
            let d = descriptor(rule);
            for key in ["shortDescription", "fullDescription", "help"] {
                let text = d[key]["text"].as_str().unwrap();
                assert!(!text.is_empty(), "{rule}: {key}");
                if key != "help" {
                    assert!(text.len() <= 1024, "{rule}: {key} is {} bytes", text.len());
                }
            }
        }
    }
}
