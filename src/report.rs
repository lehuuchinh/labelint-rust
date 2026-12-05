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
    /// Number of errors.
    pub errors: usize,
    /// Number of warnings.
    pub warnings: usize,
    /// Number of notes.
    pub notes: usize,
    /// Wall time in milliseconds.
    pub elapsed_ms: u128,
}

impl Summary {
    /// Counts issues by severity.
    pub fn new(ds: &Dataset, issues: &[Issue], elapsed: Duration) -> Self {
        let count = |s| issues.iter().filter(|i| i.severity == s).count();
        Summary {
            format: ds.format,
            images: ds.items.len(),
            annotations: ds.annotation_count(),
            errors: count(Severity::Error),
            warnings: count(Severity::Warning),
            notes: count(Severity::Note),
            elapsed_ms: elapsed.as_millis(),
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

fn plural(n: usize, one: &str, many: &str) -> String {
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
        writeln!(
            w,
            "{s}{}[{}]{s:#}{bold}: {}{bold:#}",
            issue.severity, issue.rule, issue.message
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
    let checked = format!(
        "{} and {} ({}) in {elapsed}",
        plural(summary.images, "image", "images"),
        plural(summary.annotations, "box", "boxes"),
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
    labelint: &'static str,
    summary: &'a Summary,
    issues: &'a [Issue],
}

/// Machine-readable report.
pub fn write_json(w: &mut dyn Write, issues: &[Issue], summary: &Summary) -> io::Result<()> {
    let report = JsonReport {
        labelint: env!("CARGO_PKG_VERSION"),
        summary,
        issues,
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
            errors: 1,
            warnings: 2,
            notes: 0,
            elapsed_ms: 5,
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
        let issues = vec![Issue::new(Rule::MissingLabel, "m").file("x.jpg")];
        let mut out = Vec::new();
        write_json(&mut out, &issues, &summary()).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["issues"][0]["rule"], "missing-label");
        assert_eq!(v["issues"][0]["severity"], "warning");
        assert_eq!(v["summary"]["images"], 1200);
    }
}
