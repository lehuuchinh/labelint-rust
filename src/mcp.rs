//! `labelint mcp`: a Model Context Protocol server on standard input and
//! output, so that coding agents can lint a dataset, look at the flagged
//! images and fix labels.
//!
//! Each tool runs this same binary with the matching subcommand and returns
//! what it prints, so the server answers exactly as the command line does, and
//! an error in one call cannot stop the server.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{ErrorData, ServerHandler, ServiceExt, schemars, tool, tool_handler, tool_router};
use serde::Deserialize;
use serde_json::Value;

const INSTRUCTIONS: &str = "labelint checks computer-vision datasets (YOLO, COCO, Pascal VOC, CVAT and Label Studio detection datasets, and classification datasets with one folder per class) for label errors, missing files and images shared between train and val.

Start with `lint` on the dataset. Each issue names its rule, file, line, `image` and `annotation` (the object's number in the image). `explain_rule` says what a rule means and how to fix its issues. `show_image` draws an image with its labels and highlights one object, so you can see whether a label is right before you change it.

`plan_fixes` shows the fixes labelint can make by itself (boxes without area, duplicate boxes, boxes outside the image), and `apply_fixes` writes them to the label files: show the user the plan and ask before applying it. Other problems need judgement: describe what you found, with the images, and change label files only when the user agrees. Run `lint` again afterwards.

Relative paths start from the directory the server was started in.";

/// The dataset a tool works on.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct DatasetParams {
    /// Dataset directory, YOLO data.yaml, COCO or Label Studio .json, or CVAT
    /// .xml file. A relative path starts from the directory the server runs in.
    path: String,
    /// The format, if detection picks the wrong one.
    format: Option<FormatParam>,
    /// The image directory of a COCO, CVAT or Label Studio file, if it is not
    /// found automatically.
    images: Option<String>,
    /// A file of class names, one per line (YOLO without data.yaml, Pascal VOC).
    classes: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
enum FormatParam {
    Yolo,
    Coco,
    Voc,
    Masks,
    Csv,
    CsvBoxes,
    Cvat,
    LabelStudio,
    LabelMe,
    Mot,
}

impl FormatParam {
    fn as_str(self) -> &'static str {
        match self {
            FormatParam::Yolo => "yolo",
            FormatParam::Coco => "coco",
            FormatParam::Voc => "voc",
            FormatParam::Masks => "masks",
            FormatParam::Csv => "csv",
            FormatParam::CsvBoxes => "csvboxes",
            FormatParam::Cvat => "cvat",
            FormatParam::LabelStudio => "labelstudio",
            FormatParam::LabelMe => "labelme",
            FormatParam::Mot => "mot",
        }
    }
}

impl DatasetParams {
    /// The path and the flags that go with it.
    fn args(&self) -> Vec<OsString> {
        let mut args = vec![OsString::from(&self.path)];
        if let Some(f) = self.format {
            args.extend(["--format".into(), f.as_str().into()]);
        }
        if let Some(dir) = &self.images {
            args.extend(["--images".into(), dir.into()]);
        }
        if let Some(file) = &self.classes {
            args.extend(["--classes".into(), file.into()]);
        }
        args
    }
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct LintParams {
    #[serde(flatten)]
    dataset: DatasetParams,
    /// Also decode every image: finds corrupt files, duplicate images and
    /// near-copies shared between splits. Reads every pixel, so it can take
    /// minutes on a large dataset.
    #[serde(default)]
    deep: bool,
    /// A model's predictions to compare with the labels: a directory of YOLO
    /// .txt files with a confidence column, or a COCO results .json file. For a
    /// classification dataset: a .csv file with an `image` column and the
    /// probability of each class in a column named after it.
    predictions: Option<String>,
    /// Also look at every labelled object with the vision model DINOv2 and
    /// report those that look like another class (`suspect-class`). Needs no
    /// trained model. Takes minutes for ten thousand objects. If the weights
    /// are missing, the error says how the user can get them.
    #[serde(default)]
    embed: bool,
    /// Rules to leave out, such as `missing-label`.
    #[serde(default)]
    allow: Vec<String>,
    /// Issues to list for each rule; the others are only counted. Default 20,
    /// 0 lists all.
    max_per_rule: Option<usize>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct StatsParams {
    #[serde(flatten)]
    dataset: DatasetParams,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct RuleParams {
    /// A rule code, such as `box-out-of-bounds`. Leave it out to list all rules.
    rule: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ShowParams {
    #[serde(flatten)]
    dataset: DatasetParams,
    /// The image: the `image` of an issue, or the end of its path.
    image: String,
    /// The object to highlight: the `annotation` of an issue (0-based).
    annotation: Option<usize>,
    /// Show only the area around the highlighted object, enlarged. Use it
    /// for small objects.
    #[serde(default)]
    crop: bool,
    /// A second image to draw to the right of the first, to compare them: the
    /// `other_image` of a duplicate or leak.
    other_image: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct FixParams {
    #[serde(flatten)]
    dataset: DatasetParams,
    /// Rules to fix: any of `degenerate-box`, `duplicate-box` and
    /// `box-out-of-bounds`. Default: all three.
    #[serde(default)]
    rules: Vec<String>,
    /// Changes to list; the others are only counted. Default 50, 0 lists all.
    max_changes: Option<usize>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct SplitParams {
    #[serde(flatten)]
    dataset: DatasetParams,
    /// Split ratios such as `0.8,0.2`, `0.7,0.2,0.1` or `train=0.8,val=0.2`.
    /// Default `0.8,0.2`.
    ratios: Option<String>,
    /// Random seed; the same seed gives the same split. Default 0.
    seed: Option<u64>,
    /// Also keep together images whose paths give the same match of this
    /// regex (its first group, if any), such as a video or patient id.
    group_by: Option<String>,
    /// Where to write the lists. Default: the dataset directory. Required for
    /// a classification dataset of class folders: a new directory outside the
    /// dataset, which gets a copy of every image in `<split>/<class>/`.
    out: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ConvertParams {
    #[serde(flatten)]
    dataset: DatasetParams,
    /// The format to write.
    to: TargetParam,
    /// The output directory. It must be empty or not exist yet.
    out: String,
    /// Also copy the images into the output directory.
    #[serde(default)]
    copy_images: bool,
}

#[derive(Debug, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
enum TargetParam {
    Yolo,
    Coco,
    Voc,
    Mot,
}

/// The labelint MCP server.
#[derive(Clone)]
pub struct Labelint {
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl Labelint {
    fn new() -> Self {
        Labelint {
            tool_router: Self::tool_router(),
        }
    }

    /// Lints a dataset.
    #[tool(
        description = "Check a dataset for label errors, missing files and leakage between splits. Returns the JSON report: `summary` with counts, and `issues`, each with `rule`, `severity`, `message`, `file`, `line`, `image` and `annotation`. Settings in labelint.toml apply. Long lists are cut to `max_per_rule` issues per rule, and `omitted` counts the rest.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn lint(
        &self,
        Parameters(p): Parameters<LintParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut args: Vec<OsString> = vec!["lint".into(), "--output".into(), "json".into()];
        args.extend(p.dataset.args());
        if p.deep {
            args.push("--deep".into());
        }
        if let Some(pred) = &p.predictions {
            args.extend(["--predictions".into(), pred.into()]);
        }
        if p.embed {
            args.push("--embed".into());
        }
        for rule in &p.allow {
            args.extend(["--allow".into(), rule.into()]);
        }
        let max = p.max_per_rule.unwrap_or(20);
        // Exit status 1 means errors were found, which is a result.
        Ok(match run(args).await {
            Ok(out) if out.code <= 1 => text(cut_issues(&out.stdout, max)),
            other => failure(other),
        })
    }

    /// Dataset statistics.
    #[tool(
        description = "Statistics of a dataset as JSON: images, objects and background images per split, objects per class and split, box sizes and image sizes.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn stats(
        &self,
        Parameters(p): Parameters<StatsParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut args: Vec<OsString> = vec!["stats".into(), "--output".into(), "json".into()];
        args.extend(p.dataset.args());
        Ok(match run(args).await {
            Ok(out) if out.code == 0 => text(compact(&out.stdout)),
            other => failure(other),
        })
    }

    /// Explains a rule.
    #[tool(
        description = "Explain a lint rule: its severity, what it means and how to fix its issues, and whether `plan_fixes` can fix them. Without a rule, lists every rule with a one-line summary.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn explain_rule(
        &self,
        Parameters(p): Parameters<RuleParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut args: Vec<OsString> = vec!["rules".into()];
        args.extend(p.rule.map(OsString::from));
        Ok(match run(args).await {
            Ok(out) if out.code == 0 => text(out.stdout),
            other => failure(other),
        })
    }

    /// Draws an image with its labels.
    #[tool(
        description = "Draw an image of the dataset with its labels, to see what an issue is about. Every object is outlined in a color of its class and tagged with its number (the `annotation` of an issue); the one given as `annotation` is red. Returns the picture and a list of the objects with their classes and boxes. Use `crop` to enlarge a small object. For a duplicate or leak, pass its `other_image` as `other_image` to draw both images side by side.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn show_image(
        &self,
        Parameters(p): Parameters<ShowParams>,
    ) -> Result<CallToolResult, ErrorData> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let file =
            std::env::temp_dir().join(format!("labelint-mcp-{}-{n}.jpg", std::process::id()));
        let mut args: Vec<OsString> = vec!["show".into(), "--out".into(), file.clone().into()];
        if let Some(k) = p.annotation {
            args.extend(["--annotation".into(), k.to_string().into()]);
        }
        if p.crop && p.annotation.is_some() {
            args.push("--crop".into());
        }
        if let Some(other) = p.other_image {
            args.extend(["--other".into(), other.into()]);
        }
        args.extend(p.dataset.args());
        args.extend(["--".into(), p.image.into()]);
        let result = run(args).await;
        let picture = std::fs::read(&file);
        let _ = std::fs::remove_file(&file);
        Ok(match (result, picture) {
            (Ok(out), Ok(bytes)) if out.code == 0 => {
                let data = base64::engine::general_purpose::STANDARD.encode(bytes);
                CallToolResult::success(vec![
                    ContentBlock::image(data, "image/jpeg"),
                    ContentBlock::text(out.stdout),
                ])
            }
            (other, _) => failure(other),
        })
    }

    /// Plans the fixes.
    #[tool(
        description = "Show the fixes labelint can make by itself, without changing anything: remove boxes without area and second copies of duplicate boxes, and clip boxes that stick out of the image. Returns JSON: `summary`, then `files`, each with its `changes` (`rule`, `action`, `message`, `line` or `annotation_id`, and the object `before` and `after`), and `skipped` issues with the reason. Long lists are cut to `max_changes`.",
        annotations(read_only_hint = true, open_world_hint = false)
    )]
    async fn plan_fixes(
        &self,
        Parameters(p): Parameters<FixParams>,
    ) -> Result<CallToolResult, ErrorData> {
        Ok(fix(p, false).await)
    }

    /// Applies the fixes.
    #[tool(
        description = "Make the fixes `plan_fixes` shows: edit the label files in place. Only the fixed objects change. Show the user the plan and ask before calling this. Returns the same JSON as `plan_fixes`, with `written: true`.",
        annotations(
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn apply_fixes(
        &self,
        Parameters(p): Parameters<FixParams>,
    ) -> Result<CallToolResult, ErrorData> {
        Ok(fix(p, true).await)
    }

    /// Writes a split.
    #[tool(
        description = "Write a new stratified train/val/test split as Ultralytics image lists (train.txt, val.txt, ...), keeping near-identical images and frames of one scene in the same split, so that validation holds no copy of a training image. A classification dataset of class folders is copied into the new directory `out` as `<split>/<class>/<image>` instead. Hashes every image first. Never overwrites a list or an image. Returns the sizes of the splits and the lines to put in data.yaml.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn split(
        &self,
        Parameters(p): Parameters<SplitParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut args: Vec<OsString> = vec!["split".into()];
        args.extend(p.dataset.args());
        if let Some(r) = p.ratios {
            args.extend(["--ratios".into(), r.into()]);
        }
        if let Some(seed) = p.seed {
            args.extend(["--seed".into(), seed.to_string().into()]);
        }
        if let Some(re) = p.group_by {
            args.extend(["--group-by".into(), re.into()]);
        }
        if let Some(out) = p.out {
            args.extend(["--out".into(), out.into()]);
        }
        Ok(match run(args).await {
            Ok(out) if out.code == 0 => text(out.stdout),
            other => failure(other),
        })
    }

    /// Converts a dataset.
    #[tool(
        description = "Convert a dataset to YOLO, COCO, Pascal VOC or MOT in a new directory, with boxes, polygons and keypoints (Pascal VOC: boxes only; MOT: the boxes and track ids of videos). The source is not changed. Returns what was written and what had to change.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn convert(
        &self,
        Parameters(p): Parameters<ConvertParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let to = match p.to {
            TargetParam::Yolo => "yolo",
            TargetParam::Coco => "coco",
            TargetParam::Voc => "voc",
            TargetParam::Mot => "mot",
        };
        let mut args: Vec<OsString> = vec!["convert".into()];
        args.extend(p.dataset.args());
        args.extend(["--to".into(), to.into(), "--out".into(), p.out.into()]);
        if p.copy_images {
            args.push("--copy-images".into());
        }
        Ok(match run(args).await {
            Ok(out) if out.code == 0 => text(out.stdout),
            other => failure(other),
        })
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Labelint {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                Implementation::new("labelint", env!("CARGO_PKG_VERSION"))
                    .with_title("labelint")
                    .with_description("A linter for computer-vision datasets")
                    .with_website_url("https://github.com/lehuuchinh/labelint-rust"),
            )
            .with_instructions(INSTRUCTIONS)
    }
}

/// Serves until the client closes standard input.
pub fn serve() -> anyhow::Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let service = Labelint::new().serve(rmcp::transport::stdio()).await?;
        service.waiting().await?;
        anyhow::Ok(())
    })
}

async fn fix(p: FixParams, write: bool) -> CallToolResult {
    let mut args: Vec<OsString> = vec!["fix".into(), "--output".into(), "json".into()];
    if write {
        args.push("--write".into());
    }
    for rule in &p.rules {
        args.extend(["--rule".into(), rule.into()]);
    }
    args.extend(p.dataset.args());
    match run(args).await {
        Ok(out) if out.code == 0 => text(cut_changes(&out.stdout, p.max_changes.unwrap_or(50))),
        other => failure(other),
    }
}

/// What a run of labelint printed.
struct Output {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Runs this binary with `args`, off the async thread.
async fn run(args: Vec<OsString>) -> Result<Output, String> {
    let job = tokio::task::spawn_blocking(move || {
        let exe =
            std::env::current_exe().map_err(|e| format!("cannot find labelint itself: {e}"))?;
        let out = Command::new(exe)
            .args(["--color", "never"])
            .args(&args)
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("cannot run labelint: {e}"))?;
        Ok(Output {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    });
    job.await.map_err(|e| format!("labelint stopped: {e}"))?
}

fn text(s: String) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(s)])
}

/// The error of a run that failed, as a tool error the agent can read.
fn failure(out: Result<Output, String>) -> CallToolResult {
    let message = match out {
        Err(e) => e,
        Ok(o) => {
            // Command-line hints such as "try '--help'" mean nothing here.
            let err = o
                .stderr
                .lines()
                .filter(|l| !l.contains("--help"))
                .collect::<Vec<_>>()
                .join("\n");
            let err = err.trim();
            let err = err.strip_prefix("error: ").unwrap_or(err);
            if err.is_empty() {
                format!("labelint exited with status {}", o.code)
            } else {
                err.to_string()
            }
        }
    };
    CallToolResult::error(vec![ContentBlock::text(message)])
}

/// JSON on one line, which costs fewer tokens than the indented report.
fn compact(json: &str) -> String {
    serde_json::from_str::<Value>(json)
        .map(|v| v.to_string())
        .unwrap_or_else(|_| json.to_string())
}

/// Keeps `max` issues of each rule (all for 0) and counts the others in
/// `omitted`.
fn cut_issues(json: &str, max: usize) -> String {
    let Ok(mut report) = serde_json::from_str::<Value>(json) else {
        return json.to_string();
    };
    let mut omitted: BTreeMap<String, usize> = BTreeMap::new();
    if max > 0
        && let Some(issues) = report.get_mut("issues").and_then(Value::as_array_mut)
    {
        let mut seen: HashMap<String, usize> = HashMap::new();
        issues.retain(|issue| {
            let rule = issue["rule"].as_str().unwrap_or_default().to_string();
            let n = seen.entry(rule.clone()).or_default();
            *n += 1;
            if *n > max {
                *omitted.entry(rule).or_default() += 1;
            }
            *n <= max
        });
    }
    if !omitted.is_empty()
        && let Some(obj) = report.as_object_mut()
    {
        obj.insert(
            String::from("omitted"),
            serde_json::json!({
                "per_rule": max,
                "issues": omitted,
                "note": "only the first issues of these rules are listed; call lint with a larger max_per_rule (0 = all) to see the others",
            }),
        );
    }
    report.to_string()
}

/// Keeps the first `max` changes of a fix plan (all for 0) and counts the
/// others in `omitted_changes`.
fn cut_changes(json: &str, max: usize) -> String {
    let Ok(mut plan) = serde_json::from_str::<Value>(json) else {
        return json.to_string();
    };
    let mut left = if max == 0 { usize::MAX } else { max };
    let mut omitted = 0;
    if let Some(files) = plan.get_mut("files").and_then(Value::as_array_mut) {
        files.retain_mut(|f| {
            let Some(changes) = f.get_mut("changes").and_then(Value::as_array_mut) else {
                return true;
            };
            let keep = changes.len().min(left);
            omitted += changes.len() - keep;
            changes.truncate(keep);
            left -= keep;
            keep > 0
        });
    }
    if omitted > 0
        && let Some(obj) = plan.as_object_mut()
    {
        obj.insert(String::from("omitted_changes"), Value::from(omitted));
    }
    plan.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_reports_keep_a_few_issues_per_rule() {
        let report =
            r#"{"schema":1,"issues":[{"rule":"a"},{"rule":"a"},{"rule":"b"},{"rule":"a"}]}"#;
        let cut: Value = serde_json::from_str(&cut_issues(report, 2)).unwrap();
        assert_eq!(cut["issues"].as_array().unwrap().len(), 3);
        assert_eq!(cut["omitted"]["issues"]["a"], 1);
        let all: Value = serde_json::from_str(&cut_issues(report, 0)).unwrap();
        assert_eq!(all["issues"].as_array().unwrap().len(), 4);
        assert!(all.get("omitted").is_none());
    }

    #[test]
    fn long_plans_keep_the_first_changes() {
        let plan = r#"{"files":[{"file":"x","changes":[1,2]},{"file":"y","changes":[3]}]}"#;
        let cut: Value = serde_json::from_str(&cut_changes(plan, 2)).unwrap();
        assert_eq!(cut["files"].as_array().unwrap().len(), 1);
        assert_eq!(cut["omitted_changes"], 1);
    }

    #[test]
    fn every_tool_has_a_schema_and_hints() {
        let tools = Labelint::new().tool_router.list_all();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        assert_eq!(names.len(), 8, "{names:?}");
        for tool in &tools {
            assert!(tool.annotations.is_some(), "{}", tool.name);
            assert!(tool.description.as_ref().is_some_and(|d| d.len() > 40));
        }
        let lint = tools.iter().find(|t| t.name == "lint").unwrap();
        let props = &lint.input_schema["properties"];
        assert!(
            props.get("path").is_some() && props.get("deep").is_some(),
            "{props}"
        );
    }
}
