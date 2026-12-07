//! Baselines: a file of known issues that `lint --baseline` hides, so that a
//! dataset with old problems can still fail CI on new ones.
//!
//! An issue is known when the baseline has an entry with the same rule, file
//! and message. Line numbers are left out, so editing other lines of a label
//! file does not make its known issues new. Files, and the paths that messages
//! quote, are stored relative to the baseline's directory, so the result does
//! not depend on where `labelint` runs from.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};

use crate::config::relative_to;
use crate::error::{Error, Result};
use crate::rules::{Issue, Rule};

/// The baseline format version.
const VERSION: u32 = 1;

/// A file of known issues.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Baseline {
    /// The labelint version that wrote it.
    pub labelint: String,
    /// Format version.
    pub version: u32,
    /// Known issues, sorted by file, rule and message.
    pub issues: Vec<Entry>,
}

/// One known issue, or several identical ones.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Entry {
    /// The file the issue points at, relative to the baseline's directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// The rule.
    pub rule: String,
    /// The message.
    pub message: String,
    /// How many identical issues there are.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub count: usize,
}

fn one() -> usize {
    1
}

fn is_one(n: &usize) -> bool {
    *n == 1
}

/// What [`Baseline::filter`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Filtered {
    /// Issues hidden because the baseline knows them.
    pub hidden: usize,
    /// Baseline issues that were not found again: fixed, or changed.
    pub gone: usize,
}

type Key = (Option<String>, String, String);

fn key(issue: &Issue, dir: &Path) -> Key {
    (
        issue
            .file
            .as_deref()
            .map(|f| relative_to(Path::new(f), dir)),
        issue.rule.code().to_string(),
        relative_message(&issue.message, dir),
    )
}

/// `message` with the existing files it quotes in backticks (such as the
/// training image a leaked image copies) made relative to `dir`.
fn relative_message(message: &str, dir: &Path) -> String {
    static QUOTED: OnceLock<Regex> = OnceLock::new();
    let re = QUOTED.get_or_init(|| Regex::new(r"`([^`\n]+)`").expect("valid regex"));
    re.replace_all(message, |c: &Captures| {
        let quoted = &c[1];
        let path = Path::new(quoted);
        if (quoted.contains('/') || quoted.contains('\\')) && path.exists() {
            format!("`{}`", relative_to(path, dir))
        } else {
            c[0].to_string()
        }
    })
    .into_owned()
}

fn absolute_dir(path: &Path) -> PathBuf {
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::path::absolute(&dir).unwrap_or(dir)
}

impl Baseline {
    /// A baseline of `issues`, to be saved at `path`.
    pub fn from_issues(issues: &[Issue], path: &Path) -> Baseline {
        let dir = absolute_dir(path);
        let mut counts: BTreeMap<Key, usize> = BTreeMap::new();
        for issue in issues {
            *counts.entry(key(issue, &dir)).or_default() += 1;
        }
        Baseline {
            labelint: env!("CARGO_PKG_VERSION").to_string(),
            version: VERSION,
            issues: counts
                .into_iter()
                .map(|((file, rule, message), count)| Entry {
                    file,
                    rule,
                    message,
                    count,
                })
                .collect(),
        }
    }

    /// Writes the baseline as pretty JSON.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut text = serde_json::to_string_pretty(self).map_err(|e| Error::Json {
            path: path.to_path_buf(),
            source: e,
        })?;
        text.push('\n');
        fs::write(path, text).map_err(|e| Error::io(path, e))
    }

    /// Reads a baseline written by [`Baseline::save`].
    pub fn load(path: &Path) -> Result<Baseline> {
        let text = fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        let b: Baseline = serde_json::from_str(&text).map_err(|e| Error::Json {
            path: path.to_path_buf(),
            source: e,
        })?;
        if b.version != VERSION {
            return Err(Error::Invalid(format!(
                "{}: baseline version {} is not supported; write it again with --write-baseline",
                path.display(),
                b.version
            )));
        }
        for e in &b.issues {
            e.rule
                .parse::<Rule>()
                .map_err(|err| Error::Invalid(format!("{}: {err}", path.display())))?;
        }
        Ok(b)
    }

    /// Removes the issues the baseline knows from `issues`. `path` is where
    /// the baseline was read from.
    pub fn filter(&self, issues: &mut Vec<Issue>, path: &Path) -> Filtered {
        let dir = absolute_dir(path);
        let mut left: BTreeMap<Key, usize> = BTreeMap::new();
        for e in &self.issues {
            *left
                .entry((e.file.clone(), e.rule.clone(), e.message.clone()))
                .or_default() += e.count;
        }
        let before = issues.len();
        issues.retain(|issue| match left.get_mut(&key(issue, &dir)) {
            Some(n) if *n > 0 => {
                *n -= 1;
                false
            }
            _ => true,
        });
        Filtered {
            hidden: before - issues.len(),
            gone: left.values().sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_issues_are_hidden_and_new_ones_kept() {
        let dir = std::env::temp_dir().join(format!("labelint-baseline-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("baseline.json");
        let file = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let old = vec![
            Issue::new(Rule::DuplicateBox, "same box").file(file("labels/a.txt")),
            Issue::new(Rule::DuplicateBox, "same box").file(file("labels/a.txt")),
            Issue::new(Rule::TinyBox, "tiny").file(file("labels/b.txt")),
            Issue::new(Rule::UnusedClass, "class 3 is never used"),
        ];
        let b = Baseline::from_issues(&old, &path);
        assert_eq!(b.issues.len(), 3);
        assert!(b.issues.iter().any(|e| e.count == 2));
        assert!(
            b.issues
                .iter()
                .any(|e| e.file.as_deref() == Some("labels/a.txt"))
        );
        b.save(&path).unwrap();
        let b = Baseline::load(&path).unwrap();

        // A third copy of the duplicate is new; the tiny box was fixed; the
        // line number of a known issue does not matter.
        let mut now = vec![
            Issue::new(Rule::DuplicateBox, "same box").at(file("labels/a.txt"), Some(7)),
            Issue::new(Rule::DuplicateBox, "same box").file(file("labels/a.txt")),
            Issue::new(Rule::DuplicateBox, "same box").file(file("labels/a.txt")),
            Issue::new(Rule::UnusedClass, "class 3 is never used"),
            Issue::new(Rule::MissingImage, "new").file(file("labels/c.txt")),
        ];
        let f = b.filter(&mut now, &path);
        assert_eq!(f, Filtered { hidden: 3, gone: 1 });
        let rules: Vec<Rule> = now.iter().map(|i| i.rule).collect();
        assert_eq!(rules, vec![Rule::DuplicateBox, Rule::MissingImage]);

        // A quoted path that exists is stored relative to the baseline; other
        // quoted text is left alone.
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::write(dir.join("images/t.jpg"), b"x").unwrap();
        let abs = std::path::absolute(&dir).unwrap();
        let msg = format!("copy of `{}` in split `train`", file("images/t.jpg"));
        assert_eq!(
            relative_message(&msg, &abs),
            "copy of `images/t.jpg` in split `train`"
        );
    }
}
