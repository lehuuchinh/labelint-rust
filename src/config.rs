//! Project settings from `labelint.toml` (or `[tool.labelint]` in
//! `pyproject.toml`): defaults for `lint`, per-rule severity and ignored paths.
//!
//! ```toml
//! [lint]
//! deep = true
//! allow = ["unused-class"]
//! baseline = "labelint-baseline.json"
//!
//! [severity]
//! missing-label = "note"
//! empty-label = "off"
//!
//! [[ignore]]
//! rules = ["duplicate-image"]
//! paths = ["images/train/frame_*"]
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use regex::Regex;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::rules::{Issue, Rule, Severity};

/// The name of the settings file.
pub const FILE_NAME: &str = "labelint.toml";

/// Returns a starter `labelint.toml` with every setting commented out at its
/// default value.
pub fn starter_toml() -> String {
    let d = crate::lint::LintOptions::default();
    format!(
        "\
# Settings for labelint (`labelint lint`). Command-line flags take precedence.

[lint]
# Decode every image: find corrupt files, duplicates and train/val leakage.
# deep = {deep}
# Exit with status 1 on warnings too, not only on errors.
# deny-warnings = false
# Rules to skip.
# allow = []
# Do not read image headers (faster; disables pixel-based checks for YOLO).
# no-probe = {no_probe}
# IoU at or above which two boxes are duplicates.
# iou = {iou}
# Minimum box width/height in pixels.
# min-box = {min_box}
# Maximum box aspect ratio.
# max-aspect = {max_aspect}
# Size Ultralytics trains at: YOLO boxes that shrink to 2 px or less at it are
# reported (vanishing-box); 0 turns this off.
# imgsz = 640
# Pixels a box may extend past the image border.
# bounds-tolerance = {bounds_tolerance}
# Max Hamming distance (0-64) between image hashes counted as duplicates (--deep).
# hash-distance = {hash_distance}
# Max issues per rule in text output or embedded in HTML (0 = all).
# max-per-rule = 20
# Ignore predictions below this confidence (--predictions).
# pred-conf = 0.5
# Hide issues listed in this baseline file, relative to labelint.toml.
# baseline = \"labelint-baseline.json\"

# Override rule severities: error, warning, note, or off.
# [severity]
# missing-label = \"note\"

# Drop issues in matching files (rules = all rules when left out).
# [[ignore]]
# rules = [\"duplicate-image\"]
# paths = [\"images/train/frame_*\"]
",
        deep = d.deep,
        no_probe = !d.probe_images,
        iou = d.iou_threshold,
        min_box = d.min_box_px,
        max_aspect = d.max_aspect,
        bounds_tolerance = d.bounds_tolerance_px,
        hash_distance = d.hash_distance,
    )
}

/// Settings read from a file.
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// The file the settings come from.
    pub path: PathBuf,
    /// Defaults for `labelint lint`. Command-line flags take precedence.
    pub lint: LintConfig,
    /// Severity changes; `None` turns a rule off.
    pub severity: BTreeMap<Rule, Option<Severity>>,
    /// Issues to drop, by file.
    pub ignore: Vec<Ignore>,
}

/// The `[lint]` table: defaults for the flags of `labelint lint`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct LintConfig {
    /// `--deep`.
    pub deep: Option<bool>,
    /// `--deny-warnings`.
    pub deny_warnings: Option<bool>,
    /// `--allow`: rules to skip.
    #[serde(default)]
    pub allow: Vec<String>,
    /// `--no-probe`.
    pub no_probe: Option<bool>,
    /// `--iou`.
    pub iou: Option<f64>,
    /// `--min-box`.
    pub min_box: Option<f64>,
    /// `--max-aspect`.
    pub max_aspect: Option<f64>,
    /// `--imgsz`.
    pub imgsz: Option<u32>,
    /// `--bounds-tolerance`.
    pub bounds_tolerance: Option<f64>,
    /// `--hash-distance`.
    pub hash_distance: Option<u32>,
    /// `--max-per-rule`.
    pub max_per_rule: Option<usize>,
    /// `--pred-conf`.
    pub pred_conf: Option<f64>,
    /// `--baseline`, relative to the settings file.
    pub baseline: Option<PathBuf>,
}

/// One `[[ignore]]` entry: issues of `rules` (all rules when empty) whose
/// file matches one of `paths`.
#[derive(Debug, Clone)]
pub struct Ignore {
    /// Rules to drop; empty means every rule.
    pub rules: Vec<Rule>,
    /// The patterns as written.
    pub paths: Vec<String>,
    patterns: Vec<Regex>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFile {
    #[serde(default)]
    lint: LintConfig,
    #[serde(default)]
    severity: BTreeMap<String, String>,
    #[serde(default)]
    ignore: Vec<RawIgnore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawIgnore {
    #[serde(default)]
    rules: Vec<String>,
    paths: Vec<String>,
}

#[derive(Deserialize)]
struct Pyproject {
    tool: Option<PyTool>,
}

#[derive(Deserialize)]
struct PyTool {
    labelint: Option<toml::Value>,
}

impl Config {
    /// Looks for settings in `start` (a dataset directory or file) and its
    /// parents: `labelint.toml` first, then a `pyproject.toml` with a
    /// `[tool.labelint]` table. Returns `None` when there are none.
    pub fn discover(start: &Path) -> Result<Option<Config>> {
        let abs = std::path::absolute(start).unwrap_or_else(|_| start.to_path_buf());
        let mut dir = if abs.is_dir() {
            Some(abs.as_path())
        } else {
            abs.parent()
        };
        while let Some(d) = dir {
            let file = d.join(FILE_NAME);
            if file.is_file() {
                return Config::load(&file).map(Some);
            }
            // Someone else's pyproject.toml that does not parse is not ours
            // to report.
            let py = d.join("pyproject.toml");
            if py.is_file() && matches!(pyproject_table(&py), Ok(Some(_))) {
                return Config::load(&py).map(Some);
            }
            dir = d.parent();
        }
        Ok(None)
    }

    /// Reads `path`: a `labelint.toml`, or a `pyproject.toml` whose
    /// `[tool.labelint]` table holds the settings.
    pub fn load(path: &Path) -> Result<Config> {
        let raw: RawFile = if path.file_name().is_some_and(|n| n == "pyproject.toml") {
            let table = pyproject_table(path)?.ok_or_else(|| {
                Error::Invalid(format!("{} has no [tool.labelint] table", path.display()))
            })?;
            table.try_into().map_err(|e| invalid(path, &e))?
        } else {
            let text = fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
            toml::from_str(&text).map_err(|e| invalid(path, &e))?
        };
        let rule = |name: &str| {
            name.parse::<Rule>()
                .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))
        };
        for name in &raw.lint.allow {
            rule(name)?;
        }
        let mut severity = BTreeMap::new();
        for (name, level) in &raw.severity {
            let level = match level.as_str() {
                "error" => Some(Severity::Error),
                "warning" => Some(Severity::Warning),
                "note" => Some(Severity::Note),
                "off" => None,
                other => {
                    return Err(Error::Invalid(format!(
                        "{}: severity of `{name}` is `{other}`; use error, warning, note or off",
                        path.display()
                    )));
                }
            };
            severity.insert(rule(name)?, level);
        }
        let mut ignore = Vec::new();
        for entry in raw.ignore {
            if entry.paths.is_empty() {
                return Err(Error::Invalid(format!(
                    "{}: an [[ignore]] entry needs `paths`",
                    path.display()
                )));
            }
            let rules = entry
                .rules
                .iter()
                .map(|n| rule(n))
                .collect::<Result<Vec<_>>>()?;
            let patterns = entry
                .paths
                .iter()
                .map(|p| glob_regex(p))
                .collect::<Vec<_>>();
            ignore.push(Ignore {
                rules,
                paths: entry.paths,
                patterns,
            });
        }
        Ok(Config {
            path: path.to_path_buf(),
            lint: raw.lint,
            severity,
            ignore,
        })
    }

    /// The directory paths in the settings are relative to.
    pub fn dir(&self) -> PathBuf {
        match self.path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        }
    }

    /// Rules listed in `allow`.
    pub fn allowed(&self) -> Vec<Rule> {
        self.lint
            .allow
            .iter()
            .filter_map(|n| n.parse().ok())
            .collect()
    }

    /// Applies `[severity]` and `[[ignore]]` to `issues`.
    pub fn apply(&self, issues: &mut Vec<Issue>) {
        let dir = std::path::absolute(self.dir()).unwrap_or_else(|_| self.dir());
        issues.retain_mut(|issue| {
            if let Some(&level) = self.severity.get(&issue.rule) {
                match level {
                    Some(s) => issue.severity = s,
                    None => return false,
                }
            }
            let Some(file) = &issue.file else {
                return true;
            };
            let rel = relative_to(Path::new(file), &dir);
            !self.ignore.iter().any(|ig| {
                (ig.rules.is_empty() || ig.rules.contains(&issue.rule))
                    && ig.patterns.iter().any(|re| re.is_match(&rel))
            })
        });
    }
}

fn invalid(path: &Path, e: &dyn std::fmt::Display) -> Error {
    Error::Invalid(format!("{}: {e}", path.display()))
}

/// The `[tool.labelint]` table of a `pyproject.toml`, if it has one.
fn pyproject_table(path: &Path) -> Result<Option<toml::Value>> {
    let text = fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    let py: Pyproject = toml::from_str(&text).map_err(|e| invalid(path, &e))?;
    Ok(py.tool.and_then(|t| t.labelint))
}

/// `path` relative to the absolute directory `dir`, with forward slashes.
/// Paths outside `dir` stay as they are.
pub(crate) fn relative_to(path: &Path, dir: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let rel = abs.strip_prefix(dir).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

/// Turns a glob into an anchored regex: `**` matches across directories,
/// `*` and `?` within one, and a leading `**/` also matches no directory.
fn glob_regex(glob: &str) -> Regex {
    let glob = glob.replace('\\', "/");
    let glob = glob.trim_start_matches("./");
    let mut re = String::from("^");
    let mut chars = glob.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' if chars.peek() == Some(&'*') => {
                chars.next();
                if chars.peek() == Some(&'/') {
                    chars.next();
                    re.push_str("(?:.*/)?");
                } else {
                    re.push_str(".*");
                }
            }
            '*' => re.push_str("[^/]*"),
            '?' => re.push_str("[^/]"),
            _ => re.push_str(&regex::escape(&c.to_string())),
        }
    }
    re.push('$');
    Regex::new(&re).expect("an escaped glob is a valid regex")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        let m = |g: &str, p: &str| glob_regex(g).is_match(p);
        assert!(m("images/train/frame_*", "images/train/frame_12.jpg"));
        assert!(!m("images/train/frame_*", "images/train/sub/frame_12.jpg"));
        assert!(m("images/**/*.jpg", "images/train/sub/a.jpg"));
        assert!(m("**/a.txt", "a.txt"));
        assert!(m("**/a.txt", "labels/val/a.txt"));
        assert!(m("./labels/a?.txt", "labels/a1.txt"));
        assert!(!m("labels/a?.txt", "labels/a12.txt"));
        assert!(m("data (1)/x+y.txt", "data (1)/x+y.txt"));
    }

    fn parse(text: &str) -> Result<Config> {
        // Tests run in parallel, so each gets its own directory.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("labelint-config-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE_NAME);
        fs::write(&path, text).unwrap();
        Config::load(&path)
    }

    #[test]
    fn reads_every_table() {
        let c = parse(
            r#"
[lint]
deep = true
allow = ["unused-class"]
iou = 0.9

[severity]
missing-label = "note"
empty-label = "off"

[[ignore]]
rules = ["duplicate-image"]
paths = ["images/train/*"]
"#,
        )
        .unwrap();
        assert_eq!(c.lint.deep, Some(true));
        assert_eq!(c.lint.iou, Some(0.9));
        assert_eq!(c.allowed(), vec![Rule::UnusedClass]);
        assert_eq!(c.severity[&Rule::MissingLabel], Some(Severity::Note));
        assert_eq!(c.severity[&Rule::EmptyLabel], None);
        assert_eq!(c.ignore[0].rules, vec![Rule::DuplicateImage]);
    }

    #[test]
    fn mistakes_are_errors() {
        let err = |text: &str| parse(text).unwrap_err().to_string();
        assert!(err("[lint]\ndepp = true\n").contains("depp"));
        assert!(err("[severity]\nno-such-rule = \"note\"\n").contains("unknown rule"));
        assert!(
            err("[severity]\nmissing-label = \"info\"\n").contains("error, warning, note or off")
        );
        assert!(err("[[ignore]]\nrules = [\"missing-label\"]\npaths = []\n").contains("paths"));
    }

    #[test]
    fn severity_and_ignore_apply() {
        let c = parse(
            "[severity]\nmissing-label = \"note\"\nempty-label = \"off\"\n\n[[ignore]]\npaths = [\"skip/*\"]\n",
        )
        .unwrap();
        let dir = c.dir();
        let file = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let mut issues = vec![
            Issue::new(Rule::MissingLabel, "a").file(file("keep/a.jpg")),
            Issue::new(Rule::EmptyLabel, "b").file(file("keep/b.txt")),
            Issue::new(Rule::DuplicateBox, "c").file(file("skip/c.txt")),
            Issue::new(Rule::DuplicateBox, "d"),
        ];
        c.apply(&mut issues);
        let left: Vec<(&str, Severity)> = issues
            .iter()
            .map(|i| (i.message.as_str(), i.severity))
            .collect();
        assert_eq!(left, vec![("a", Severity::Note), ("d", Severity::Warning)]);
    }

    /// The starter settings with every `# key = ...` line uncommented.
    fn uncommented_starter() -> String {
        starter_toml()
            .lines()
            .filter_map(|line| {
                let trimmed = line.strip_prefix("# ").unwrap_or(line);
                if trimmed.starts_with('[')
                    || trimmed.split_once(" = ").is_some_and(|(k, _)| {
                        !k.is_empty()
                            && k.chars()
                                .all(|c| c.is_ascii_lowercase() || c == '-' || c == '_')
                    })
                {
                    Some(trimmed)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn starter_toml_is_valid_when_uncommented() {
        let raw: RawFile = toml::from_str(&starter_toml()).unwrap();
        assert!(raw.lint.deep.is_none());

        let parsed: RawFile = toml::from_str(&uncommented_starter()).unwrap();
        assert_eq!(parsed.lint.hash_distance, Some(4));
        assert_eq!(parsed.lint.iou, Some(0.95));
        assert_eq!(parsed.lint.max_per_rule, Some(20));
        assert_eq!(parsed.lint.pred_conf, Some(0.5));
        assert_eq!(
            parsed.severity.get("missing-label").map(String::as_str),
            Some("note")
        );
        assert_eq!(parsed.ignore.len(), 1);
    }

    /// `schemas/labelint.schema.json` is what editors know about the settings.
    #[test]
    fn schema_has_every_rule_and_setting() {
        use serde_json::{Value, json};

        let schema: Value =
            serde_json::from_str(include_str!("../schemas/labelint.schema.json")).unwrap();
        let codes: Vec<&str> = Rule::ALL.iter().map(|r| r.code()).collect();
        assert_eq!(schema["definitions"]["rule"]["enum"], json!(codes));
        let severity = schema["properties"]["severity"]["properties"]
            .as_object()
            .unwrap();
        assert!(severity.keys().eq(&codes), "{severity:#?}");
        for rule in Rule::ALL {
            assert_eq!(
                severity[rule.code()],
                json!({
                    "description": rule.summary(),
                    "enum": ["error", "warning", "note", "off"],
                })
            );
        }

        let starter: toml::Table = toml::from_str(&uncommented_starter()).unwrap();
        let lint = schema["properties"]["lint"]["properties"]
            .as_object()
            .unwrap();
        let settings = starter["lint"].as_table().unwrap();
        assert_eq!(lint.len(), settings.len());
        for (key, value) in settings {
            // `baseline` has an example in the starter file, and no default.
            if key != "baseline" {
                let default = &lint[key]["default"];
                let same = match value.as_float() {
                    Some(v) => default.as_f64() == Some(v),
                    None => *default == json!(value),
                };
                assert!(same, "{key}: {value:?} and {default}");
            }
        }
    }
}
