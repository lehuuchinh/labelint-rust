//! Rendering lint results as text, JSON or GitHub Actions annotations.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::time::Duration;

use anstyle::{AnsiColor, Style};
use serde::Serialize;

use crate::model::{Dataset, Format};
use crate::rules::{Issue, Rule, Severity};

/// Totals shown at the end of a report.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    /// Dataset format.
    pub format: Format,
    /// Images checked.
    pub images: usize,
    /// Annotations checked.
    pub annotations: usize,
    /// Classes defined (or seen, when the dataset has no class list).
    pub classes: usize,
    /// Number of errors.
    pub errors: usize,
    /// Number of warnings.
    pub warnings: usize,
    /// Number of notes.
    pub notes: usize,
    /// Wall time in milliseconds.
    pub elapsed_ms: u128,
    /// The settings file used, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<String>,
    /// What the baseline hid, if one was used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<BaselineSummary>,
}

/// What a baseline did to a report.
#[derive(Debug, Clone, Serialize)]
pub struct BaselineSummary {
    /// The baseline file.
    pub file: String,
    /// Known issues that were hidden.
    pub hidden: usize,
    /// Baseline entries that were not found again.
    pub gone: usize,
}

impl Summary {
    /// Counts issues by severity.
    pub fn new(ds: &Dataset, issues: &[Issue], elapsed: Duration) -> Self {
        let count = |s| issues.iter().filter(|i| i.severity == s).count();
        Summary {
            format: ds.format,
            images: ds.items.len(),
            annotations: ds.annotation_count(),
            classes: ds.classes.len(),
            errors: count(Severity::Error),
            warnings: count(Severity::Warning),
            notes: count(Severity::Note),
            elapsed_ms: elapsed.as_millis(),
            settings: None,
            baseline: None,
        }
    }
}

/// Text styles; every style is empty when color is off.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    /// Errors.
    pub error: Style,
    /// Warnings.
    pub warning: Style,
    /// Notes.
    pub note: Style,
    /// Emphasis.
    pub bold: Style,
    /// The `-->` location marker.
    pub arrow: Style,
    /// Success messages.
    pub ok: Style,
}

impl Palette {
    /// A colored palette, or a plain one when `color` is false.
    pub fn new(color: bool) -> Self {
        if !color {
            return Self::plain();
        }
        let colored = |c: AnsiColor| Style::new().bold().fg_color(Some(c.into()));
        Palette {
            error: colored(AnsiColor::Red),
            warning: colored(AnsiColor::Yellow),
            note: colored(AnsiColor::Cyan),
            bold: Style::new().bold(),
            arrow: colored(AnsiColor::Blue),
            ok: colored(AnsiColor::Green),
        }
    }

    /// No escape codes at all.
    pub fn plain() -> Self {
        let s = Style::new();
        Palette {
            error: s,
            warning: s,
            note: s,
            bold: s,
            arrow: s,
            ok: s,
        }
    }

    /// The style of a severity.
    pub fn severity(&self, severity: Severity) -> Style {
        match severity {
            Severity::Error => self.error,
            Severity::Warning => self.warning,
            Severity::Note => self.note,
        }
    }
}

/// Decides whether to color a stream: honors `NO_COLOR` and `CLICOLOR_FORCE`,
/// and on Windows only colors terminals known to understand ANSI codes.
pub fn color_enabled(is_terminal: bool) -> bool {
    let set = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty() && v != "0");
    if set("NO_COLOR") {
        return false;
    }
    if set("CLICOLOR_FORCE") {
        return true;
    }
    if !is_terminal {
        return false;
    }
    if cfg!(windows) {
        [
            "WT_SESSION",
            "TERM",
            "ANSICON",
            "ConEmuANSI",
            "TERM_PROGRAM",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some())
    } else {
        std::env::var("TERM").map_or(true, |t| t != "dumb")
    }
}

pub(crate) fn plural(n: usize, one: &str, many: &str) -> String {
    if n == 1 {
        format!("1 {one}")
    } else {
        format!("{} {many}", group_digits(n))
    }
}

/// `1234567` -> `1,234,567`.
pub fn group_digits(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Long `unused-class` messages (for example a long list of class names) are
/// shortened in the text report at a list separator; the JSON report keeps the
/// full text. Other rules are never shortened.
pub(crate) fn shorten_message(msg: &str) -> String {
    const MAX_CHARS: usize = 200;
    if msg.chars().count() <= MAX_CHARS {
        return msg.to_string();
    }
    let mut cut = 0;
    for (i, _) in msg.char_indices().take(MAX_CHARS) {
        if msg[i..].starts_with(", ") {
            cut = i;
        }
    }
    if cut == 0 {
        cut = msg
            .char_indices()
            .nth(MAX_CHARS)
            .map_or(msg.len(), |(i, _)| i);
        format!("{}…", &msg[..cut])
    } else {
        format!("{}, …", &msg[..cut])
    }
}

/// Human-readable report. At most `max_per_rule` issues of each rule are
/// printed (0 = all); the rest are counted.
pub fn write_text(
    w: &mut dyn Write,
    issues: &[Issue],
    summary: &Summary,
    max_per_rule: usize,
    p: &Palette,
) -> io::Result<()> {
    let (bold, arrow) = (p.bold, p.arrow);
    let mut shown: BTreeMap<Rule, usize> = BTreeMap::new();
    for issue in issues {
        let n = shown.entry(issue.rule).or_default();
        *n += 1;
        if max_per_rule > 0 && *n > max_per_rule {
            continue;
        }
        let s = p.severity(issue.severity);
        // Only `unused-class` carries a potentially huge class list, so only
        // its message is shortened; every other message keeps its full
        // evidence.
        let msg = if issue.rule == Rule::UnusedClass {
            shorten_message(&issue.message)
        } else {
            issue.message.clone()
        };
        writeln!(
            w,
            "{s}{}[{}]{s:#}{bold}: {}{bold:#}",
            issue.severity, issue.rule, msg
        )?;
        if let Some(file) = &issue.file {
            match issue.line {
                Some(line) => writeln!(w, "  {arrow}-->{arrow:#} {file}:{line}")?,
                None => writeln!(w, "  {arrow}-->{arrow:#} {file}")?,
            }
        }
        writeln!(w)?;
    }

    let mut by_rule: BTreeMap<(std::cmp::Reverse<Severity>, Rule), usize> = BTreeMap::new();
    for issue in issues {
        *by_rule
            .entry((std::cmp::Reverse(issue.severity), issue.rule))
            .or_default() += 1;
    }
    let hidden: usize = by_rule
        .iter()
        .map(|(_, &n)| {
            if max_per_rule > 0 {
                n.saturating_sub(max_per_rule)
            } else {
                0
            }
        })
        .sum();
    if !by_rule.is_empty() {
        writeln!(w, "{bold}Issues by rule{bold:#}")?;
        for ((sev, rule), n) in &by_rule {
            let s = p.severity(sev.0);
            writeln!(
                w,
                "  {:>7}  {s}{:<8}{s:#} {rule}",
                group_digits(*n),
                sev.0.as_str()
            )?;
        }
        if hidden > 0 {
            writeln!(
                w,
                "  ({} not shown above; use --max-per-rule 0 to list all)",
                plural(hidden, "issue", "issues")
            )?;
        }
        writeln!(w)?;
    }

    let elapsed = if summary.elapsed_ms < 10 {
        "<0.01s".to_string()
    } else {
        format!("{:.2}s", summary.elapsed_ms as f64 / 1000.0)
    };
    let contents = if summary.format.is_classification() {
        format!("in {}", plural(summary.classes, "class", "classes"))
    } else {
        format!("and {}", plural(summary.annotations, "box", "boxes"))
    };
    let checked = format!(
        "{} {contents} ({}) in {elapsed}",
        plural(summary.images, "image", "images"),
        summary.format,
    );
    if issues.is_empty() {
        let ok = p.ok;
        writeln!(w, "{ok}No problems found{ok:#} in {checked}")?;
    } else {
        writeln!(
            w,
            "Checked {checked}: {}{}{:#}, {}{}{:#}, {}",
            p.error,
            plural(summary.errors, "error", "errors"),
            p.error,
            p.warning,
            plural(summary.warnings, "warning", "warnings"),
            p.warning,
            plural(summary.notes, "note", "notes"),
        )?;
    }
    Ok(())
}

#[derive(Serialize)]
struct JsonReport<'a> {
    schema: u32,
    labelint: &'static str,
    summary: &'a Summary,
    issues: Vec<JsonIssue<'a>>,
}

/// An issue as written in the JSON report: its own fields, plus the image it
/// is about when the check knows it.
#[derive(Serialize)]
struct JsonIssue<'a> {
    #[serde(flatten)]
    issue: &'a Issue,
    #[serde(skip_serializing_if = "Option::is_none")]
    split: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    annotation: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    other_image: Option<String>,
}

/// The version of the JSON report format. Within a version, fields are only
/// added; see `docs/json-report.md`.
pub const JSON_SCHEMA: u32 = 1;

/// Machine-readable report. `ds` is the dataset the issues are about; it
/// gives the image of each issue.
pub fn write_json(
    w: &mut dyn Write,
    ds: &Dataset,
    issues: &[Issue],
    summary: &Summary,
) -> io::Result<()> {
    let item = |i: Option<usize>| i.and_then(|i| ds.items.get(i));
    let report = JsonReport {
        schema: JSON_SCHEMA,
        labelint: env!("CARGO_PKG_VERSION"),
        summary,
        issues: issues
            .iter()
            .map(|issue| {
                let it = item(issue.item);
                JsonIssue {
                    issue,
                    split: it.map(|i| i.split.as_str()).filter(|s| !s.is_empty()),
                    image: it.map(|i| i.image_display()),
                    annotation: issue.annotation,
                    other_image: item(issue.other).map(|i| i.image_display()),
                }
            })
            .collect(),
    };
    serde_json::to_writer_pretty(&mut *w, &report)?;
    writeln!(w)
}

/// GitHub Actions workflow commands, which show up as annotations on the files.
pub fn write_github(w: &mut dyn Write, issues: &[Issue], summary: &Summary) -> io::Result<()> {
    for issue in issues {
        let level = match issue.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "notice",
        };
        let mut props = Vec::new();
        if let Some(file) = &issue.file {
            props.push(format!("file={}", escape_property(file)));
        }
        if let Some(line) = issue.line {
            props.push(format!("line={line}"));
        }
        props.push(format!(
            "title={}",
            escape_property(&format!("labelint {}", issue.rule))
        ));
        writeln!(
            w,
            "::{level} {}::{}",
            props.join(","),
            escape_data(&issue.message)
        )?;
    }
    writeln!(
        w,
        "labelint: {}, {}, {} in {} ({})",
        plural(summary.errors, "error", "errors"),
        plural(summary.warnings, "warning", "warnings"),
        plural(summary.notes, "note", "notes"),
        plural(summary.images, "image", "images"),
        summary.format
    )
}

fn escape_data(s: &str) -> String {
    s.replace('%', "%25")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

fn escape_property(s: &str) -> String {
    escape_data(s).replace(':', "%3A").replace(',', "%2C")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary() -> Summary {
        Summary {
            format: Format::Yolo,
            images: 1200,
            annotations: 1,
            classes: 2,
            errors: 1,
            warnings: 2,
            notes: 0,
            elapsed_ms: 5,
            settings: None,
            baseline: None,
        }
    }

    #[test]
    fn digits_are_grouped() {
        assert_eq!(group_digits(0), "0");
        assert_eq!(group_digits(999), "999");
        assert_eq!(group_digits(1234567), "1,234,567");
    }

    #[test]
    fn text_report_truncates_per_rule() {
        let issues: Vec<Issue> = (0..5)
            .map(|i| Issue::new(Rule::TinyBox, format!("box {i}")).at("a.txt", Some(i + 1)))
            .collect();
        let mut out = Vec::new();
        write_text(&mut out, &issues, &summary(), 2, &Palette::plain()).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("a.txt:2"));
        assert!(!text.contains("a.txt:3"));
        assert!(text.contains("3 issues not shown"));
        assert!(text.contains("1,200 images and 1 box (yolo)"));
    }

    #[test]
    fn github_commands_are_escaped() {
        let issues = vec![Issue::new(Rule::ParseError, "100% bad\nline").at("d:/a,b.txt", Some(3))];
        let mut out = Vec::new();
        write_github(&mut out, &issues, &summary()).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with(
            "::error file=d%3A/a%2Cb.txt,line=3,title=labelint parse-error::100%25 bad%0Aline\n"
        ));
    }

    #[test]
    fn json_report_has_rule_codes() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        ds.items.push(crate::model::Item {
            split: "val".into(),
            image_path: "images/val/x.jpg".into(),
            ..Default::default()
        });
        let issues = vec![
            Issue::new(Rule::MissingLabel, "m").file("x.jpg").on(0),
            Issue::new(Rule::UnusedClass, "u"),
        ];
        let mut out = Vec::new();
        write_json(&mut out, &ds, &issues, &summary()).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["schema"], 1);
        assert_eq!(v["issues"][0]["rule"], "missing-label");
        assert_eq!(v["issues"][0]["severity"], "warning");
        assert_eq!(v["issues"][0]["split"], "val");
        assert_eq!(v["issues"][0]["image"], "images/val/x.jpg");
        assert!(v["issues"][1].get("image").is_none());
        assert_eq!(v["summary"]["images"], 1200);
        assert!(v["summary"].get("baseline").is_none());
    }

    #[test]
    fn long_messages_are_shortened_at_a_list_separator() {
        let list: Vec<String> = (0..60).map(|i| format!("class{i} ({i})")).collect();
        let long = format!("2 of 60 classes have no annotations: {}", list.join(", "));
        let short = shorten_message(&long);
        assert!(short.len() < long.len());
        assert!(short.ends_with(", …"));
        assert!(short.starts_with("2 of 60 classes have no annotations: class0 (0)"));
        // Short messages are kept as they are.
        assert_eq!(shorten_message("class 1 (`dog`)"), "class 1 (`dog`)");
    }

    #[test]
    fn long_messages_of_other_rules_stay_whole() {
        // A long `split-leakage` message carries path evidence that must not
        // be cut in the middle (#76 review).
        let long = format!(
            "2 images leak between splits: {} and {} (hash distance 3, pixel correlation 0.94)",
            "images/train/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.jpg",
            "images/val/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.jpg"
        );
        assert!(long.chars().count() > 200);
        let issues = vec![Issue::new(Rule::SplitLeakage, long.clone())];
        let mut out = Vec::new();
        write_text(&mut out, &issues, &summary(), 0, &Palette::plain()).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(&long), "message was cut: {text}");
        // The `unused-class` message is still shortened in the same report.
        let list: Vec<String> = (0..60).map(|i| format!("class{i} ({i})")).collect();
        let uc = format!("2 of 60 classes have no annotations: {}", list.join(", "));
        let issues = vec![
            Issue::new(Rule::SplitLeakage, long.clone()),
            Issue::new(Rule::UnusedClass, uc.clone()),
        ];
        let mut out = Vec::new();
        write_text(&mut out, &issues, &summary(), 0, &Palette::plain()).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains(&long),
            "split-leakage message was cut: {text}"
        );
        assert!(
            !text.contains(&uc),
            "unused-class message was not shortened"
        );
    }
}
