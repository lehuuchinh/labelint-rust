//! Rendering lint results as text, JSON, GitHub Actions annotations or
//! Markdown.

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
    let checked = format!("{} in {elapsed}", checked(summary));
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

/// What a report covers: `1,200 images and 3 boxes (yolo)`.
fn checked(summary: &Summary) -> String {
    let contents = match summary.format {
        Format::Masks if summary.images == 1 => String::from("and its mask"),
        Format::Masks => String::from("and their masks"),
        f if f.is_classification() => {
            format!("in {}", plural(summary.classes, "class", "classes"))
        }
        _ => format!("and {}", plural(summary.annotations, "box", "boxes")),
    };
    format!(
        "{} {contents} ({})",
        plural(summary.images, "image", "images"),
        summary.format,
    )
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

/// A rule's table in the Markdown report is open when it lists at most this
/// many issues, and collapsed when it lists more.
const MARKDOWN_OPEN_ROWS: usize = 10;

/// A Markdown report for a pull-request comment: the counts, then one table
/// per rule, errors first, each in a `<details>` block. At most
/// `max_per_rule` issues of each rule are listed (0 = all); the rest are
/// counted. The run time is left out, so that the comment changes only when
/// the findings do.
pub fn write_markdown(
    w: &mut dyn Write,
    issues: &[Issue],
    summary: &Summary,
    max_per_rule: usize,
) -> io::Result<()> {
    if issues.is_empty() {
        writeln!(w, "### labelint: no problems found")?;
    } else {
        writeln!(
            w,
            "### labelint: {}, {}, {}",
            plural(summary.errors, "error", "errors"),
            plural(summary.warnings, "warning", "warnings"),
            plural(summary.notes, "note", "notes"),
        )?;
    }
    writeln!(w)?;
    writeln!(w, "Checked {}.", checked(summary))?;
    if let Some(b) = &summary.baseline {
        writeln!(w)?;
        writeln!(
            w,
            "{} hidden by the baseline {}.",
            plural(b.hidden, "known issue", "known issues"),
            table_text(&format!("`{}`", b.file))
        )?;
    }

    let mut by_rule: BTreeMap<(std::cmp::Reverse<Severity>, Rule), Vec<&Issue>> = BTreeMap::new();
    for issue in issues {
        by_rule
            .entry((std::cmp::Reverse(issue.severity), issue.rule))
            .or_default()
            .push(issue);
    }
    for ((sev, rule), found) in &by_rule {
        let listed = if max_per_rule > 0 {
            found.len().min(max_per_rule)
        } else {
            found.len()
        };
        let (one, many) = match sev.0 {
            Severity::Error => ("error", "errors"),
            Severity::Warning => ("warning", "warnings"),
            Severity::Note => ("note", "notes"),
        };
        let open = if listed <= MARKDOWN_OPEN_ROWS {
            " open"
        } else {
            ""
        };
        writeln!(w)?;
        writeln!(w, "<details{open}>")?;
        writeln!(
            w,
            "<summary><code>{rule}</code>: {}</summary>",
            plural(found.len(), one, many)
        )?;
        writeln!(w)?;
        writeln!(w, "| Location | Message |")?;
        writeln!(w, "| --- | --- |")?;
        for issue in &found[..listed] {
            let location = match (&issue.file, issue.line) {
                (Some(file), Some(line)) => table_text(&format!("`{file}:{line}`")),
                (Some(file), None) => table_text(&format!("`{file}`")),
                (None, _) => String::new(),
            };
            writeln!(w, "| {location} | {} |", table_text(&issue.message))?;
        }
        if listed < found.len() {
            writeln!(w)?;
            writeln!(
                w,
                "{} more; `--max-per-rule 0` lists them all.",
                group_digits(found.len() - listed)
            )?;
        }
        writeln!(w)?;
        writeln!(w, "</details>")?;
    }
    Ok(())
}

/// `s` as the text of a Markdown table cell: on one line, with pipes escaped,
/// and with `<`, `>` and `&` outside code spans written as entities, so that
/// a file name cannot start an HTML tag.
fn table_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_code = false;
    for c in s.chars() {
        match c {
            '`' => {
                in_code = !in_code;
                out.push(c);
            }
            '|' => out.push_str("\\|"),
            '\n' | '\r' => out.push(' '),
            '<' if !in_code => out.push_str("&lt;"),
            '>' if !in_code => out.push_str("&gt;"),
            '&' if !in_code => out.push_str("&amp;"),
            _ => out.push(c),
        }
    }
    out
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

    fn markdown(issues: &[Issue], summary: &Summary, max_per_rule: usize) -> String {
        let mut out = Vec::new();
        write_markdown(&mut out, issues, summary, max_per_rule).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// The cells of the table rows in `md`, split at the pipes that are not
    /// escaped, without the header and separator rows.
    fn rows(md: &str) -> Vec<Vec<String>> {
        md.lines()
            .filter(|l| {
                l.starts_with('|') && !l.starts_with("| Location") && !l.starts_with("| ---")
            })
            .map(|l| {
                let mut cells = vec![String::new()];
                let mut chars = l.trim().trim_matches('|').chars();
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            cells.last_mut().unwrap().push(c);
                            cells.last_mut().unwrap().extend(chars.next());
                        }
                        '|' => cells.push(String::new()),
                        _ => cells.last_mut().unwrap().push(c),
                    }
                }
                cells.iter().map(|c| c.trim().to_string()).collect()
            })
            .collect()
    }

    #[test]
    fn markdown_report_has_a_summary_and_a_table_per_rule() {
        let issues = vec![
            Issue::new(Rule::TinyBox, "box is only 1 x 1 px").at("labels/b.txt", Some(1)),
            Issue::new(Rule::ParseError, "bad label").at("labels/a.txt", Some(3)),
            Issue::new(Rule::TinyBox, "box is only 1 x 2 px").at("labels/b.txt", Some(2)),
            Issue::new(Rule::UnusedClass, "class 1 (`dog`) has no annotations"),
        ];
        let mut s = summary();
        s.warnings = 3;
        let md = markdown(&issues, &s, 0);
        assert_eq!(
            md.lines().next(),
            Some("### labelint: 1 error, 3 warnings, 0 notes")
        );
        assert!(
            md.contains("Checked 1,200 images and 1 box (yolo)."),
            "{md}"
        );
        // One table per rule, errors first, each under a heading that names
        // the rule, its severity and how many issues it has.
        let parse = md.find("<summary><code>parse-error</code>: 1 error</summary>");
        let tiny = md.find("<summary><code>tiny-box</code>: 2 warnings</summary>");
        let unused = md.find("<summary><code>unused-class</code>: 1 warning</summary>");
        assert!(parse < tiny && tiny < unused && parse.is_some(), "{md}");
        assert_eq!(
            rows(&md),
            [
                ["`labels/a.txt:3`", "bad label"],
                ["`labels/b.txt:1`", "box is only 1 x 1 px"],
                ["`labels/b.txt:2`", "box is only 1 x 2 px"],
                ["", "class 1 (`dog`) has no annotations"],
            ]
        );
        assert!(!md.contains("baseline"), "{md}");
    }

    #[test]
    fn markdown_cells_keep_their_two_columns() {
        let issues = vec![
            Issue::new(Rule::ParseError, "a | b `c|d<e>` <img src=x>\nline 2")
                .at("x|y<z>.txt", Some(1)),
        ];
        let md = markdown(&issues, &summary(), 0);
        let rows = rows(&md);
        assert_eq!(rows.len(), 1, "{md}");
        assert_eq!(rows[0].len(), 2, "{md}");
        assert!(rows[0][1].ends_with("line 2"), "{md}");
        assert!(!md.contains("<img"), "{md}");
        // A code span shows its text as it is, so only its pipe is escaped.
        assert!(rows[0][1].contains("`c\\|d<e>`"), "{md}");
        assert_eq!(rows[0][0], "`x\\|y<z>.txt:1`", "{md}");
    }

    #[test]
    fn markdown_report_truncates_per_rule() {
        let issues: Vec<Issue> = (0..5)
            .map(|i| Issue::new(Rule::TinyBox, format!("box {i}")).at("a.txt", Some(i + 1)))
            .collect();
        let md = markdown(&issues, &summary(), 2);
        assert_eq!(rows(&md).len(), 2, "{md}");
        assert!(
            md.contains("`a.txt:2`") && !md.contains("`a.txt:3`"),
            "{md}"
        );
        assert!(md.contains("3 more"), "{md}");
        // The heading counts every issue of the rule, not only those listed.
        assert!(md.contains("<code>tiny-box</code>: 5 warnings"), "{md}");
        let all = markdown(&issues, &summary(), 0);
        assert_eq!(rows(&all).len(), 5, "{all}");
        assert!(!all.contains("more"), "{all}");
    }

    #[test]
    fn long_markdown_tables_are_collapsed() {
        let tiny = |n: usize| -> Vec<Issue> {
            (0..n)
                .map(|i| Issue::new(Rule::TinyBox, "box").at("a.txt", Some(i + 1)))
                .collect()
        };
        let ten = markdown(&tiny(10), &summary(), 0);
        assert!(ten.contains("<details open>"), "{ten}");
        let eleven = markdown(&tiny(11), &summary(), 0);
        assert!(
            eleven.contains("<details>") && !eleven.contains("<details open>"),
            "{eleven}"
        );
        // What counts is the rows listed, not the issues found.
        let listed = markdown(&tiny(11), &summary(), 10);
        assert!(listed.contains("<details open>"), "{listed}");
    }

    #[test]
    fn markdown_report_without_issues() {
        let mut s = summary();
        (s.errors, s.warnings) = (0, 0);
        s.baseline = Some(BaselineSummary {
            file: "labelint-baseline.json".into(),
            hidden: 7,
            gone: 0,
        });
        let md = markdown(&[], &s, 20);
        assert_eq!(md.lines().next(), Some("### labelint: no problems found"));
        assert!(
            md.contains("Checked 1,200 images and 1 box (yolo)."),
            "{md}"
        );
        assert!(
            md.contains("7 known issues hidden by the baseline `labelint-baseline.json`"),
            "{md}"
        );
        assert!(!md.contains("<details"), "{md}");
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
