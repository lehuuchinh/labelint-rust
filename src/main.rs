use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::builder::{MapValueParser, PossibleValuesParser, TypedValueParser};
use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};

use labelint::baseline::Baseline;
use labelint::config::Config;
use labelint::convert::{ConvertOptions, Target};
use labelint::report::{self, Palette, Summary, color_enabled, group_digits};
use labelint::{Dataset, Format, LintOptions, LoadOptions, Rule};

#[cfg(feature = "mcp")]
mod mcp;

/// A fast linter for computer-vision datasets (YOLO, COCO, Pascal VOC, CVAT,
/// Label Studio).
#[derive(Parser)]
#[command(name = "labelint", version, about, max_term_width = 100)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// When to use colors
    #[arg(long, global = true, value_enum, default_value = "auto")]
    color: ColorArg,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ColorArg {
    Auto,
    Always,
    Never,
}

impl ColorArg {
    fn palette(self, is_terminal: bool) -> Palette {
        Palette::new(match self {
            ColorArg::Auto => color_enabled(is_terminal),
            ColorArg::Always => true,
            ColorArg::Never => false,
        })
    }
}

/// Parses a rule name, telling clap the possible values so shell
/// completions can offer them (`hide_possible_values` keeps the 41 names
/// out of `--help`).
fn rule_parser() -> MapValueParser<PossibleValuesParser, fn(String) -> Rule> {
    fn parse_rule(name: String) -> Rule {
        name.parse().expect("possible values are rule names")
    }
    PossibleValuesParser::new(Rule::ALL.iter().map(|rule| rule.code()))
        .map(parse_rule as fn(String) -> Rule)
}

#[derive(Subcommand)]
enum Command {
    /// Check a dataset for broken labels, missing files and train/val leakage
    Lint(Box<LintArgs>),
    /// Print dataset statistics
    Stats(StatsArgs),
    /// Convert a dataset to YOLO, COCO, Pascal VOC or MOT
    Convert(ConvertArgs),
    /// Write a stratified train/val/test split as Ultralytics image lists
    Split(SplitArgs),
    /// Fix the issues that have one right answer: clip boxes to the image and
    /// remove degenerate and duplicate boxes (shows the changes; --write
    /// applies them)
    Fix(FixArgs),
    /// Draw an image with its labels, numbered as in the reports
    Show(ShowArgs),
    /// List every lint rule, or explain one and how to fix it
    Rules(RulesArgs),
    /// Write a starter labelint.toml with every setting commented out
    Init(InitArgs),
    /// Print a shell completion script (bash, zsh, fish or PowerShell)
    Completions(CompletionsArgs),
    /// Serve labelint's commands to coding agents over the Model Context
    /// Protocol, on standard input and output
    #[cfg(feature = "mcp")]
    Mcp,
}

#[derive(Args)]
struct DatasetArgs {
    /// Dataset directory, YOLO data.yaml, COCO or Label Studio .json, or CVAT
    /// .xml (a directory of class folders is read as a classification dataset)
    path: PathBuf,
    /// Input format (detected when omitted)
    #[arg(long, value_enum)]
    format: Option<FormatArg>,
    /// Image directory for COCO, CVAT and Label Studio files (searched for when
    /// omitted)
    #[arg(long, value_name = "DIR")]
    images: Option<PathBuf>,
    /// Class names, one per line (YOLO without data.yaml, VOC, Label Studio)
    #[arg(long, value_name = "FILE")]
    classes: Option<PathBuf>,
}

impl DatasetArgs {
    fn load(&self) -> Result<Dataset> {
        self.load_with(false)
    }

    /// Loads the dataset, keeping polygons and keypoints when `geometry` is set.
    fn load_with(&self, geometry: bool) -> Result<Dataset> {
        let opts = LoadOptions {
            format: self.format.map(Format::from),
            images_dir: self.images.clone(),
            classes_file: self.classes.clone(),
            geometry,
        };
        labelint::load(&self.path, &opts)
            .with_context(|| format!("cannot load dataset `{}`", self.path.display()))
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum FormatArg {
    Yolo,
    Coco,
    Voc,
    /// A mask of class ids for every image (semantic segmentation)
    Masks,
    /// One folder per class (classification)
    #[value(name = "imagefolder")]
    ImageFolder,
    /// Classification labels in a CSV file next to an image folder
    Csv,
    /// Object boxes in a CSV file (TensorFlow / Roboflow _annotations.csv)
    #[value(name = "csvboxes")]
    CsvBoxes,
    /// CVAT for images or video 1.1 (annotations.xml)
    Cvat,
    /// Label Studio JSON or JSON-MIN export
    #[value(name = "labelstudio")]
    LabelStudio,
    /// LabelMe JSON files, one per image
    #[value(name = "labelme")]
    LabelMe,
    /// MOT Challenge tracking ground truth (gt/gt.txt per video)
    Mot,
}

impl From<FormatArg> for Format {
    fn from(f: FormatArg) -> Self {
        match f {
            FormatArg::Yolo => Format::Yolo,
            FormatArg::Coco => Format::Coco,
            FormatArg::Voc => Format::Voc,
            FormatArg::Masks => Format::Masks,
            FormatArg::ImageFolder => Format::ImageFolder,
            FormatArg::Csv => Format::Csv,
            FormatArg::CsvBoxes => Format::CsvBoxes,
            FormatArg::Cvat => Format::Cvat,
            FormatArg::LabelStudio => Format::LabelStudio,
            FormatArg::LabelMe => Format::LabelMe,
            FormatArg::Mot => Format::Mot,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Output {
    Text,
    Json,
    /// GitHub Actions annotations
    Github,
    /// Markdown for a pull-request comment
    Markdown,
    /// A self-contained HTML page with thumbnails, for review in a browser
    Html,
    /// SARIF 2.1.0, for GitHub code scanning
    Sarif,
}

#[derive(Args)]
struct LintArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// Decode every image: find corrupt files, duplicates and train/val leakage
    #[arg(long)]
    deep: bool,
    /// Report style
    #[arg(long, short, value_enum, default_value = "text")]
    output: Output,
    /// Rules to skip (repeatable or comma-separated)
    #[arg(
        long,
        short = 'A',
        value_name = "RULE",
        value_delimiter = ',',
        value_parser = rule_parser(),
        hide_possible_values = true
    )]
    allow: Vec<Rule>,
    /// Exit with status 1 on warnings too, not only on errors
    #[arg(long, short = 'D')]
    deny_warnings: bool,
    /// Text and Markdown output: show at most N issues per rule. HTML output:
    /// embed images for at most N issues per rule (0 = all) [default: 20]
    #[arg(long, value_name = "N")]
    max_per_rule: Option<usize>,
    /// Do not read image headers (faster; disables pixel-based checks for YOLO)
    #[arg(long)]
    no_probe: bool,
    /// IoU at or above which two boxes are duplicates [default: 0.95]
    #[arg(long, value_name = "IOU")]
    iou: Option<f64>,
    /// Minimum box width/height in pixels [default: 2]
    #[arg(long, value_name = "PX")]
    min_box: Option<f64>,
    /// Maximum box aspect ratio [default: 20]
    #[arg(long, value_name = "RATIO")]
    max_aspect: Option<f64>,
    /// Size Ultralytics trains at: YOLO boxes that shrink to 2 px or less at
    /// it are reported (vanishing-box); 0 turns this off [default: 640]
    #[arg(long, value_name = "PX")]
    imgsz: Option<u32>,
    /// Pixels a box may extend past the image border [default: 1]
    #[arg(long, value_name = "PX")]
    bounds_tolerance: Option<f64>,
    /// Max Hamming distance (0-64) between image hashes counted as duplicates
    /// (--deep) [default: 4]
    #[arg(long, value_name = "BITS")]
    hash_distance: Option<u32>,
    /// Compare the labels with a model's predictions: a directory of YOLO .txt
    /// files (`save_txt` + `save_conf`) or a COCO results .json file; for class
    /// folders, a .csv file with the probability of each class, or the .txt
    /// files of `yolo classify predict save_txt=True`
    #[arg(long, value_name = "PATH")]
    predictions: Option<PathBuf>,
    /// Ignore predictions below this confidence (--predictions) [default: 0.5]
    #[arg(long, value_name = "CONF")]
    pred_conf: Option<f64>,
    /// Look at every labelled object with DINOv2, a vision model, and report
    /// those that look like another class. Runs on the CPU: expect minutes for
    /// ten thousand objects
    #[arg(long)]
    embed: bool,
    /// The weights for --embed: the model.safetensors of
    /// facebook/dinov2-small [default: the copy in the Hugging Face cache]
    #[arg(long, value_name = "FILE", requires = "embed")]
    embed_model: Option<PathBuf>,
    /// Do not read or write the --embed vector cache
    #[arg(long, requires = "embed")]
    no_embed_cache: bool,
    /// Write the report to FILE instead of standard output
    #[arg(long, value_name = "FILE")]
    output_file: Option<PathBuf>,
    /// Read settings from FILE (default: the first labelint.toml, or
    /// pyproject.toml with [tool.labelint], in the dataset's directory or above)
    #[arg(long, value_name = "FILE", conflicts_with = "no_config")]
    config: Option<PathBuf>,
    /// Ignore labelint.toml and pyproject.toml
    #[arg(long)]
    no_config: bool,
    /// Hide the issues listed in FILE, so that only new ones are reported
    #[arg(long, value_name = "FILE")]
    baseline: Option<PathBuf>,
    /// Write the issues found to FILE as a baseline, instead of a report
    #[arg(long, value_name = "FILE", conflicts_with = "baseline")]
    write_baseline: Option<PathBuf>,
}

#[derive(Args)]
struct StatsArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// Report style
    #[arg(long, short, value_enum, default_value = "text")]
    output: StatsOutput,
    /// Size Ultralytics trains at: count YOLO boxes that shrink to 2 px or
    /// less at it; 0 turns this off
    #[arg(long, value_name = "PX", default_value_t = 640)]
    imgsz: u32,
    /// Write the report to FILE instead of standard output
    #[arg(long, value_name = "FILE")]
    output_file: Option<PathBuf>,
}

#[derive(Args)]
struct ShowArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// The image: its path as a report gives it (`image`), or the end of it
    image: String,
    /// Highlight this object, numbered from 0 as in the reports (`annotation`)
    #[arg(long, value_name = "N")]
    annotation: Option<usize>,
    /// Show only the area around the highlighted object, enlarged
    #[arg(long, requires = "annotation")]
    crop: bool,
    /// Draw this second image to the right of the first, at the same height,
    /// to compare them (the `other_image` of a duplicate or leak)
    #[arg(long, value_name = "IMAGE")]
    other: Option<String>,
    /// Longest side of the picture, or of each image with --other, in pixels
    #[arg(long, value_name = "PX", default_value_t = 1024)]
    max_size: u32,
    /// Where to write the picture (.jpg or .png)
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
}

#[derive(Args)]
struct RulesArgs {
    /// The rule to explain
    #[arg(value_parser = rule_parser(), hide_possible_values = true)]
    rule: Option<Rule>,
    /// Output format
    #[arg(long, short, value_enum, default_value = "text")]
    output: StatsOutput,
}

#[derive(Args)]
struct CompletionsArgs {
    /// The shell to print completions for
    #[arg(value_enum)]
    shell: clap_complete::Shell,
}

#[derive(Args)]
struct InitArgs {
    /// Directory to write labelint.toml into [default: current directory]
    #[arg(default_value = ".")]
    dir: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum StatsOutput {
    Text,
    Json,
}

#[derive(Args)]
struct FixArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// Change the label files (without it, the changes are only shown)
    #[arg(long)]
    write: bool,
    /// Print planned changes as a unified diff without writing
    /// (apply from the dataset directory with `git apply` or `patch -p1`)
    #[arg(long, conflicts_with = "write")]
    diff: bool,
    /// Rules to fix (repeatable or comma-separated) [default: degenerate-box,
    /// duplicate-box, box-out-of-bounds]
    #[arg(long, value_name = "RULE", value_delimiter = ',')]
    rule: Vec<Rule>,
    /// Report style
    #[arg(long, short, value_enum, default_value = "text")]
    output: StatsOutput,
    /// IoU at or above which two boxes are duplicates [default: 0.95]
    #[arg(long, value_name = "IOU")]
    iou: Option<f64>,
    /// Pixels a box may extend past the image border [default: 1]
    #[arg(long, value_name = "PX")]
    bounds_tolerance: Option<f64>,
    /// Read settings from FILE (default: as for `lint`)
    #[arg(long, value_name = "FILE", conflicts_with = "no_config")]
    config: Option<PathBuf>,
    /// Ignore labelint.toml and pyproject.toml
    #[arg(long)]
    no_config: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum TargetArg {
    Yolo,
    Coco,
    Voc,
    Mot,
}

#[derive(Args)]
struct ConvertArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// Output format
    #[arg(long, value_enum)]
    to: TargetArg,
    /// Output directory
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Also copy the images into the output directory
    #[arg(long)]
    copy_images: bool,
    /// Write into a non-empty output directory
    #[arg(long)]
    force: bool,
}

#[derive(Args)]
struct SplitArgs {
    #[command(flatten)]
    dataset: DatasetArgs,
    /// Split ratios: `0.8,0.2`, `0.7,0.2,0.1` or `train=0.8,val=0.2`
    #[arg(long, default_value = "0.8,0.2")]
    ratios: String,
    /// Random seed
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Where to write the lists (default: the dataset directory). Required for
    /// class folders: a new directory that gets a copy of every image, in
    /// `<split>/<class>/`
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Overwrite existing list files
    #[arg(long)]
    force: bool,
    /// Keep related images in the same split, so that val and test hold no
    /// near-copy of a training image
    #[arg(long, value_enum, default_value_t = Grouping::NearDuplicates)]
    group: Grouping,
    /// Also keep together images whose paths give the same match of this regex
    /// (its first group, if any), such as a clip or patient id: `^(.+)_\d+\.jpg$`
    #[arg(long, value_name = "REGEX")]
    group_by: Option<String>,
    /// Max Hamming distance (0-64) between image hashes counted as near-duplicates
    #[arg(long, value_name = "BITS", default_value_t = 4)]
    hash_distance: u32,
}

/// How `split` groups images before assigning them.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Grouping {
    /// Hash every image, as `lint --deep` does, and keep near-identical ones
    /// together (frames of one video, re-exported copies)
    NearDuplicates,
    /// Split image by image (faster; frames of one video can leak across splits)
    None,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let color = cli.color;
    match run(cli) {
        Ok(code) => code,
        // The reader went away (`labelint ... | head`): nothing left to say.
        Err(e) if is_broken_pipe(&e) => ExitCode::SUCCESS,
        Err(e) => {
            let red = color.palette(std::io::stderr().is_terminal()).error;
            let _ = writeln!(std::io::stderr(), "{red}error{red:#}: {}", describe(&e));
            ExitCode::from(2)
        }
    }
}

/// An error and its causes, without those that the text before them names.
fn describe(error: &anyhow::Error) -> String {
    let mut text = String::new();
    for cause in error.chain().map(ToString::to_string) {
        if text.is_empty() {
            text = cause;
        } else if !text.ends_with(&cause) {
            text = format!("{text}: {cause}");
        }
    }
    text
}

fn is_broken_pipe(e: &anyhow::Error) -> bool {
    use std::io::ErrorKind::BrokenPipe;
    e.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == BrokenPipe)
            || cause
                .downcast_ref::<serde_json::Error>()
                .and_then(serde_json::Error::io_error_kind)
                == Some(BrokenPipe)
    })
}

/// Where a report goes: the file given with `--output-file`, or standard
/// output. Written as UTF-8 either way, unlike a PowerShell 5 redirection.
fn open_output(file: Option<&Path>) -> Result<Box<dyn Write>> {
    Ok(match file {
        Some(path) => {
            let f = std::fs::File::create(path)
                .with_context(|| format!("cannot create `{}`", path.display()))?;
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::stdout().lock()),
    })
}

fn run(cli: Cli) -> Result<ExitCode> {
    // A report written to a file gets colors only with `--color always`.
    let palette = |to_file: bool| {
        cli.color
            .palette(!to_file && std::io::stdout().is_terminal())
    };
    match cli.command {
        Command::Lint(args) => {
            let p = palette(args.output_file.is_some());
            lint(&args, &p)
        }
        Command::Stats(args) => {
            let p = palette(args.output_file.is_some());
            stats(args, &p)
        }
        Command::Convert(args) => convert(args),
        Command::Split(args) => split(args),
        Command::Fix(args) => fix(args, &palette(false)),
        Command::Show(args) => show(args),
        Command::Rules(args) => rules(args),
        Command::Init(args) => init(args),
        Command::Completions(args) => completions(args),
        #[cfg(feature = "mcp")]
        Command::Mcp => mcp::serve().map(|()| ExitCode::SUCCESS),
    }
}

/// The settings to use: those in `config`, else the first settings file
/// found from the dataset upwards, or none with `no_config`.
fn settings(dataset: &Path, config: Option<&Path>, no_config: bool) -> Result<Option<Config>> {
    Ok(if no_config {
        None
    } else if let Some(path) = config {
        Some(Config::load(path)?)
    } else {
        Config::discover(dataset)?
    })
}

fn lint(args: &LintArgs, p: &Palette) -> Result<ExitCode> {
    let config = settings(&args.dataset.path, args.config.as_deref(), args.no_config)?;
    let c = config
        .as_ref()
        .map(|c| &c.lint)
        .cloned()
        .unwrap_or_default();
    let defaults = LintOptions::default();
    let deep = args.deep || c.deep.unwrap_or(false);
    let deny_warnings = args.deny_warnings || c.deny_warnings.unwrap_or(false);
    let max_per_rule = args.max_per_rule.or(c.max_per_rule).unwrap_or(20);
    let pred_conf = args.pred_conf.or(c.pred_conf).unwrap_or(0.5);
    let opts = LintOptions {
        probe_images: !(args.no_probe || c.no_probe.unwrap_or(false)),
        deep,
        iou_threshold: args.iou.or(c.iou).unwrap_or(defaults.iou_threshold),
        min_box_px: args.min_box.or(c.min_box).unwrap_or(defaults.min_box_px),
        max_aspect: args
            .max_aspect
            .or(c.max_aspect)
            .unwrap_or(defaults.max_aspect),
        imgsz: args
            .imgsz
            .or(c.imgsz)
            .map_or(defaults.imgsz, |n| (n > 0).then_some(n)),
        bounds_tolerance_px: args
            .bounds_tolerance
            .or(c.bounds_tolerance)
            .unwrap_or(defaults.bounds_tolerance_px),
        hash_distance: args
            .hash_distance
            .or(c.hash_distance)
            .unwrap_or(defaults.hash_distance),
        progress: std::io::stderr().is_terminal(),
    };
    // A baseline named in the settings is relative to the settings file.
    let baseline_path = args.baseline.clone().or_else(|| {
        let cfg = config.as_ref()?;
        Some(cfg.dir().join(cfg.lint.baseline.as_ref()?))
    });
    if !(0.0..=1.0).contains(&opts.iou_threshold) {
        bail!("--iou must be between 0 and 1");
    }
    if opts.hash_distance > 64 {
        bail!("--hash-distance must be between 0 and 64");
    }
    if !(0.0..=1.0).contains(&pred_conf) {
        bail!("--pred-conf must be between 0 and 1");
    }
    if args.output == Output::Html && args.output_file.is_none() && std::io::stdout().is_terminal()
    {
        bail!("the HTML report is a file: add `--output-file report.html`");
    }
    let start = Instant::now();
    let embed_model = args
        .embed
        .then(|| labelint::suspect::find_model(args.embed_model.as_deref()))
        .transpose()?;
    let mut ds = args.dataset.load()?;
    if ds.format == Format::Masks && (args.predictions.is_some() || embed_model.is_some()) {
        bail!("--predictions and --embed check boxes and classified images, not masks");
    }
    let mut allowed: HashSet<Rule> = args.allow.iter().copied().collect();
    if let Some(cfg) = &config {
        allowed.extend(cfg.allowed());
    }
    let mut issues = labelint::lint(&mut ds, &opts);
    if let Some(path) = &args.predictions {
        let context = || format!("cannot load predictions `{}`", path.display());
        if ds.format.is_classification() {
            let scores = labelint::classify::load(path, &ds).with_context(context)?;
            issues.extend(scores.issues.iter().cloned());
            issues.extend(labelint::classify::check(&ds, &scores, pred_conf));
        } else {
            let preds = labelint::predict::load(path, &ds).with_context(context)?;
            issues.extend(preds.issues.iter().cloned());
            issues.extend(labelint::predict::check(&ds, &preds, pred_conf));
        }
    }
    if let Some(model) = &embed_model {
        issues.extend(labelint::suspect::check_with_cache(
            &ds,
            model,
            opts.progress,
            !args.no_embed_cache,
        )?);
    }
    labelint::lint::sort_issues(&mut issues);
    issues.retain(|i| !allowed.contains(&i.rule));
    if let Some(cfg) = &config {
        cfg.apply(&mut issues);
        labelint::lint::sort_issues(&mut issues);
    }

    if let Some(path) = &args.write_baseline {
        Baseline::from_issues(&issues, path).save(path)?;
        println!(
            "Wrote a baseline of {} issues to `{}`",
            group_digits(issues.len()),
            path.display()
        );
        return Ok(ExitCode::SUCCESS);
    }
    let filtered = match &baseline_path {
        Some(path) => {
            if !path.exists() {
                bail!(
                    "baseline `{}` does not exist; create it with `--write-baseline {}`",
                    path.display(),
                    path.display()
                );
            }
            let b = Baseline::load(path)?;
            Some((path, b.filter(&mut issues, path)))
        }
        None => None,
    };

    let mut summary = Summary::new(&ds, &issues, start.elapsed());
    summary.settings = config.as_ref().map(|c| shown(&c.path));
    summary.baseline = filtered.as_ref().map(|(path, f)| report::BaselineSummary {
        file: shown(path),
        hidden: f.hidden,
        gone: f.gone,
    });
    let mut out = open_output(args.output_file.as_deref())?;
    match args.output {
        Output::Text => {
            report::write_text(&mut out, &issues, &summary, max_per_rule, p)?;
            if let Some(cfg) = &config {
                let note = p.note;
                writeln!(out, "{note}settings{note:#}: {}", shown(&cfg.path))?;
            }
            if let Some((path, f)) = &filtered {
                let note = p.note;
                write!(
                    out,
                    "{note}baseline{note:#}: {} known issues hidden ({})",
                    group_digits(f.hidden),
                    shown(path)
                )?;
                if f.gone > 0 {
                    write!(
                        out,
                        "; {} are gone, so --write-baseline would shrink it",
                        group_digits(f.gone)
                    )?;
                }
                writeln!(out)?;
            }
            if ds.format == Format::Yolo
                && !ds.items.is_empty()
                && ds.items.iter().all(|i| i.label_missing)
            {
                let note = p.note;
                writeln!(
                    out,
                    "{note}hint{note:#}: none of the images has a label file. YOLO keeps the labels of `images/a.jpg` in `labels/a.txt`; if this is another format, see --format"
                )?;
            } else if !deep && summary.errors == 0 {
                let note = p.note;
                writeln!(
                    out,
                    "{note}hint{note:#}: add --deep to also decode every image and find corrupt files, duplicate images and train/val leakage"
                )?;
            }
        }
        Output::Json => report::write_json(&mut out, &ds, &issues, &summary)?,
        Output::Github => report::write_github(&mut out, &issues, &summary)?,
        Output::Markdown => report::write_markdown(&mut out, &issues, &summary, max_per_rule)?,
        Output::Sarif => {
            let left_out = labelint::sarif::write_sarif(&mut out, &ds, &issues)?;
            if left_out > 0 {
                eprintln!(
                    "warning: the SARIF report holds the first {} of {} issues, errors first; GitHub code scanning takes at most {} results per run",
                    group_digits(issues.len() - left_out),
                    group_digits(issues.len()),
                    group_digits(labelint::sarif::MAX_RESULTS),
                );
            }
        }
        Output::Html => {
            let html = labelint::html::HtmlOptions { max_per_rule, deep };
            labelint::html::write_html(&mut out, &ds, &issues, &summary, html)?;
        }
    }
    out.flush()?;
    let failed = summary.errors > 0 || (deny_warnings && summary.warnings > 0);
    Ok(if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn fix(args: FixArgs, p: &Palette) -> Result<ExitCode> {
    use labelint::fix::FIXABLE;
    let config = settings(&args.dataset.path, args.config.as_deref(), args.no_config)?;
    let c = config
        .as_ref()
        .map(|c| &c.lint)
        .cloned()
        .unwrap_or_default();
    let defaults = LintOptions::default();
    let opts = LintOptions {
        iou_threshold: args.iou.or(c.iou).unwrap_or(defaults.iou_threshold),
        bounds_tolerance_px: args
            .bounds_tolerance
            .or(c.bounds_tolerance)
            .unwrap_or(defaults.bounds_tolerance_px),
        progress: std::io::stderr().is_terminal(),
        ..defaults
    };
    if args.diff && matches!(args.output, StatsOutput::Json) {
        bail!("--diff cannot be used with --output json");
    }
    if !(0.0..=1.0).contains(&opts.iou_threshold) {
        bail!("--iou must be between 0 and 1");
    }
    if let Some(rule) = args.rule.iter().find(|r| !FIXABLE.contains(r)) {
        let names: Vec<&str> = FIXABLE.iter().map(|r| r.code()).collect();
        bail!(
            "`{rule}` has no automatic fix; `labelint fix` fixes {}",
            names.join(", ")
        );
    }
    let rules = if args.rule.is_empty() {
        FIXABLE.to_vec()
    } else {
        args.rule.clone()
    };

    let mut ds = args.dataset.load_with(true)?;
    let mut issues = labelint::lint(&mut ds, &opts);
    if let Some(cfg) = &config {
        let allowed: HashSet<Rule> = cfg.allowed().into_iter().collect();
        issues.retain(|i| !allowed.contains(&i.rule));
        cfg.apply(&mut issues);
    }
    let plan = labelint::fix::plan(&ds, &issues, &rules);
    let mut out = std::io::stdout().lock();
    if args.diff {
        let runtime_skipped = labelint::fix::write_diff(&mut out, &plan, p)?;
        out.flush()?;
        eprintln!(
            "{}",
            labelint::fix::diff_summary(&plan, runtime_skipped.len())
        );
        return Ok(ExitCode::SUCCESS);
    }
    let applied = if args.write && !plan.is_empty() {
        Some(labelint::fix::apply(&plan)?)
    } else {
        None
    };
    match args.output {
        StatsOutput::Text => labelint::fix::write_text(&mut out, &plan, applied.as_ref(), p)?,
        StatsOutput::Json => labelint::fix::write_json(&mut out, &plan, applied.as_ref())?,
    }
    out.flush()?;
    Ok(ExitCode::SUCCESS)
}

/// A path as shown to users: relative to the current directory when it is
/// inside it.
fn shown(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let rel = std::env::current_dir()
        .ok()
        .and_then(|cwd| abs.strip_prefix(cwd).ok().map(Path::to_path_buf));
    labelint::model::display_path(rel.as_deref().unwrap_or(path))
}

fn stats(args: StatsArgs, p: &Palette) -> Result<ExitCode> {
    let mut ds = args.dataset.load()?;
    labelint::lint::probe_sizes(&mut ds, std::io::stderr().is_terminal());
    let s = labelint::stats::compute(&ds, args.imgsz);
    let mut out = open_output(args.output_file.as_deref())?;
    if args.output == StatsOutput::Json {
        #[derive(serde::Serialize)]
        struct StatsReport<'a> {
            schema: u32,
            labelint: &'static str,
            #[serde(flatten)]
            stats: &'a labelint::stats::Stats,
        }
        serde_json::to_writer_pretty(
            &mut out,
            &StatsReport {
                schema: labelint::report::JSON_SCHEMA,
                labelint: env!("CARGO_PKG_VERSION"),
                stats: &s,
            },
        )?;
        writeln!(out)?;
        out.flush()?;
        return Ok(ExitCode::SUCCESS);
    }
    if s.format.is_classification() {
        write_class_stats(&mut out, &s, p)?;
        out.flush()?;
        return Ok(ExitCode::SUCCESS);
    }
    if s.format == Format::Masks {
        write_mask_stats(&mut out, &s, p)?;
        out.flush()?;
        return Ok(ExitCode::SUCCESS);
    }
    let bold = p.bold;
    writeln!(
        out,
        "{bold}{}{bold:#} dataset: {} images, {} boxes, {} background images",
        s.format,
        group_digits(s.images),
        group_digits(s.annotations),
        group_digits(s.background_images)
    )?;
    if s.missing_images > 0 {
        writeln!(
            out,
            "missing image files: {}",
            group_digits(s.missing_images)
        )?;
    }
    if s.labels_without_image > 0 {
        writeln!(
            out,
            "label files without images: {}",
            group_digits(s.labels_without_image)
        )?;
    }
    writeln!(out, "\n{bold}Splits{bold:#}")?;
    for sp in &s.splits {
        let name = if sp.name.is_empty() {
            "(none)"
        } else {
            &sp.name
        };
        writeln!(
            out,
            "  {name:<12} {:>9} images {:>10} boxes {:>9} background",
            group_digits(sp.images),
            group_digits(sp.annotations),
            group_digits(sp.background_images)
        )?;
    }
    writeln!(out, "\n{bold}Classes{bold:#}")?;
    let name_width = s
        .classes
        .iter()
        .map(|c| c.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 30);
    writeln!(
        out,
        "  {:>5}  {:<name_width$}  {:>10}  {:>9}  {:>6}",
        "id", "name", "boxes", "images", "share"
    )?;
    for c in &s.classes {
        let share = if s.annotations > 0 {
            100.0 * c.annotations as f64 / s.annotations as f64
        } else {
            0.0
        };
        writeln!(
            out,
            "  {:>5}  {:<name_width$}  {:>10}  {:>9}  {:>5.1}%",
            c.id,
            c.name,
            group_digits(c.annotations),
            group_digits(c.images),
            share
        )?;
    }
    write_class_balance(&mut out, &s)?;
    let b = &s.boxes_per_image;
    writeln!(
        out,
        "\n{bold}Boxes per image{bold:#}: mean {:.2}, median {}, max {}",
        b.mean, b.median, b.max
    )?;
    let z = &s.box_sizes;
    write!(
        out,
        "{bold}Box sizes{bold:#} (COCO area): small {}, medium {}, large {}",
        group_digits(z.small),
        group_digits(z.medium),
        group_digits(z.large)
    )?;
    if z.unknown > 0 {
        write!(out, ", unknown {}", group_digits(z.unknown))?;
    }
    writeln!(out)?;
    if z.vanishing > 0 {
        let noun = if z.vanishing == 1 { "box" } else { "boxes" };
        writeln!(
            out,
            "At imgsz {}: {} {noun} of 2 px or less, which Ultralytics drops (vanishing-box)",
            args.imgsz,
            group_digits(z.vanishing),
        )?;
    }
    if !s.image_sizes.is_empty() {
        let sizes: Vec<String> = s
            .image_sizes
            .iter()
            .map(|i| format!("{}x{} ({})", i.width, i.height, group_digits(i.count)))
            .collect();
        writeln!(out, "{bold}Image sizes{bold:#}: {}", sizes.join(", "))?;
    }
    write_video_stats(&mut out, &s, p)?;
    write_keypoint_stats(&mut out, &s, p)?;
    out.flush()?;
    Ok(ExitCode::SUCCESS)
}

/// `stats` text for a dataset of masks: the pixels and images of each class.
fn write_mask_stats(out: &mut dyn Write, s: &labelint::stats::Stats, p: &Palette) -> Result<()> {
    let bold = p.bold;
    writeln!(
        out,
        "{bold}{}{bold:#} dataset: {} images, {} classes",
        s.format,
        group_digits(s.images),
        s.classes.len()
    )?;
    let m = s.masks.clone().unwrap_or_default();
    for (n, what) in [
        (s.missing_images, "missing image files"),
        (s.labels_without_image, "masks without images"),
        (s.images - m.masks, "images without a mask"),
        (
            m.not_counted,
            "masks that are JPEG files or colour pictures, whose pixels are not counted",
        ),
    ] {
        if n > 0 {
            writeln!(out, "{what}: {}", group_digits(n))?;
        }
    }
    let name_width = s
        .classes
        .iter()
        .map(|c| c.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 30);
    // Ignored pixels are not trained on, so shares leave them out.
    let classes: u64 = s.classes.iter().filter_map(|c| c.pixels).sum();
    let trained = classes + m.background_pixels;
    let share = |n: u64| 100.0 * n as f64 / trained.max(1) as f64;
    let counted = m.masks > m.not_counted;
    if counted {
        writeln!(out, "\n{bold}Classes{bold:#}")?;
        writeln!(
            out,
            "  {:>5}  {:<name_width$}  {:>9}  {:>15}  {:>6}",
            "id", "name", "images", "pixels", "share"
        )?;
    }
    for c in s.classes.iter().filter(|c| counted && c.pixels.is_some()) {
        let pixels = c.pixels.unwrap_or(0);
        writeln!(
            out,
            "  {:>5}  {:<name_width$}  {:>9}  {:>15}  {:>5.1}%",
            c.id,
            c.name,
            group_digits(c.images),
            group_digits(pixels as usize),
            share(pixels)
        )?;
    }
    let of_all = (trained + m.ignored_pixels + m.undefined_pixels).max(1) as f64;
    for (n, what) in [
        (m.background_pixels, "Background (0)"),
        (m.ignored_pixels, "Ignored (255)"),
        (m.undefined_pixels, "Not defined"),
    ] {
        if n > 0 {
            writeln!(
                out,
                "{bold}{what}{bold:#}: {} pixels, {:.1}% of all",
                group_digits(n as usize),
                100.0 * n as f64 / of_all
            )?;
        }
    }
    write_class_balance(out, s)?;
    if !s.image_sizes.is_empty() {
        let sizes: Vec<String> = s
            .image_sizes
            .iter()
            .map(|i| format!("{}x{} ({})", i.width, i.height, group_digits(i.count)))
            .collect();
        writeln!(out, "\n{bold}Image sizes{bold:#}: {}", sizes.join(", "))?;
    }
    Ok(())
}

/// `stats` text for a classification dataset: images per class and split.
fn write_class_stats(out: &mut dyn Write, s: &labelint::stats::Stats, p: &Palette) -> Result<()> {
    let bold = p.bold;
    writeln!(
        out,
        "{bold}{}{bold:#} dataset: {} images, {} classes",
        s.format,
        group_digits(s.images),
        s.classes.len()
    )?;
    if s.background_images > 0 {
        let what = match s.format {
            Format::ImageFolder => "images outside class folders (no class)",
            _ => "images without a class",
        };
        writeln!(out, "{what}: {}", group_digits(s.background_images))?;
    }
    let splits: Vec<&str> = s.splits.iter().map(|sp| sp.name.as_str()).collect();
    let heading = |name: &str| if name.is_empty() { "images" } else { name }.to_string();
    let width = |name: &str| heading(name).chars().count().max(8);
    let name_width = s
        .classes
        .iter()
        .map(|c| c.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 30);
    let labelled: usize = s.classes.iter().map(|c| c.images).sum();
    write!(
        out,
        "
  {:>5}  {:<name_width$}",
        "id", "name"
    )?;
    for name in &splits {
        write!(out, "  {:>w$}", heading(name), w = width(name))?;
    }
    writeln!(out, "  {:>6}", "share")?;
    for c in &s.classes {
        write!(out, "  {:>5}  {:<name_width$}", c.id, c.name)?;
        for name in &splits {
            let n = c.images_per_split.get(*name).copied().unwrap_or(0);
            // A class with no images in a split stands out.
            let cell = format!("{:>w$}", group_digits(n), w = width(name));
            if n == 0 {
                let warn = p.warning;
                write!(out, "  {warn}{cell}{warn:#}")?;
            } else {
                write!(out, "  {cell}")?;
            }
        }
        let share = 100.0 * c.images as f64 / labelled.max(1) as f64;
        writeln!(out, "  {share:>5.1}%")?;
    }
    if splits.len() > 1 {
        write!(out, "  {:>5}  {:<name_width$}", "", "all")?;
        for (name, sp) in splits.iter().zip(&s.splits) {
            write!(out, "  {:>w$}", group_digits(sp.images), w = width(name))?;
        }
        writeln!(out)?;
    }
    write_class_balance(out, s)?;
    if !s.image_sizes.is_empty() {
        let sizes: Vec<String> = s
            .image_sizes
            .iter()
            .map(|i| format!("{}x{} ({})", i.width, i.height, group_digits(i.count)))
            .collect();
        writeln!(
            out,
            "
{bold}Image sizes{bold:#}: {}",
            sizes.join(", ")
        )?;
    }
    Ok(())
}

fn write_video_stats(out: &mut dyn Write, s: &labelint::stats::Stats, p: &Palette) -> Result<()> {
    let Some(v) = &s.videos else {
        return Ok(());
    };
    let bold = p.bold;
    writeln!(
        out,
        "\n{bold}Videos{bold:#}: {} {}, {} {}",
        group_digits(v.videos),
        if v.videos == 1 { "video" } else { "videos" },
        group_digits(v.tracks),
        if v.tracks == 1 { "track" } else { "tracks" },
    )?;
    if v.splits.len() > 1 || v.splits.iter().any(|sp| !sp.name.is_empty()) {
        for sp in &v.splits {
            let name = if sp.name.is_empty() {
                "(none)"
            } else {
                &sp.name
            };
            writeln!(
                out,
                "  {name:<12} {:>9} {} {:>10} {}",
                group_digits(sp.videos),
                if sp.videos == 1 { "video" } else { "videos" },
                group_digits(sp.tracks),
                if sp.tracks == 1 { "track" } else { "tracks" },
            )?;
        }
    }
    if let Some(tl) = &v.track_length {
        writeln!(
            out,
            "{bold}Track length{bold:#} (frames): shortest {}, median {}, longest {}",
            group_digits(tl.min),
            tl.median,
            group_digits(tl.max),
        )?;
    }
    Ok(())
}

fn write_keypoint_stats(
    out: &mut dyn Write,
    s: &labelint::stats::Stats,
    p: &Palette,
) -> Result<()> {
    let Some(splits) = &s.keypoints else {
        return Ok(());
    };
    let bold = p.bold;
    for sp in splits {
        let count = group_digits(sp.objects);
        let word = if sp.objects == 1 { "object" } else { "objects" };
        if sp.name.is_empty() {
            writeln!(out, "\n{bold}Keypoints{bold:#} ({count} {word})")?;
        } else {
            writeln!(
                out,
                "\n{bold}Keypoints{bold:#} ({}, {count} {word})",
                sp.name
            )?;
        }
        let name_width = sp
            .points
            .iter()
            .map(|pt| pt.name.chars().count())
            .max()
            .unwrap_or(1)
            .clamp(1, 30);
        let count_width = sp
            .points
            .iter()
            .map(|pt| group_digits(pt.labelled).len())
            .max()
            .unwrap_or(1)
            .max(5);
        for pt in &sp.points {
            let pct = (100.0 * pt.labelled as f64 / sp.objects.max(1) as f64).round() as usize;
            writeln!(
                out,
                "  {:<name_width$}  {:>count_width$}  {:>3}%",
                pt.name,
                group_digits(pt.labelled),
                pct,
            )?;
        }
    }
    Ok(())
}

fn format_ratio(ratio: f64) -> String {
    if ratio >= 10.0 {
        return format!("{ratio:.0}x");
    }
    let s = format!("{ratio:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("{trimmed}x")
}

fn write_class_balance(out: &mut dyn Write, s: &labelint::stats::Stats) -> Result<()> {
    let Some(b) = &s.class_balance else {
        return Ok(());
    };
    let ratio = format_ratio(b.ratio);
    let noun = |n: usize| if n == 1 { "image" } else { "images" };
    writeln!(
        out,
        "\nclass balance: largest `{}` {} {}, smallest `{}` {} {} ({ratio})",
        b.largest.name,
        group_digits(b.largest.images),
        noun(b.largest.images),
        b.smallest.name,
        group_digits(b.smallest.images),
        noun(b.smallest.images),
    )?;
    Ok(())
}

fn convert(args: ConvertArgs) -> Result<ExitCode> {
    let mut ds = args.dataset.load_with(true)?;
    if ds.format.is_classification() {
        bail!(
            "convert writes detection datasets (YOLO, COCO, Pascal VOC, MOT), and this is a classification dataset"
        );
    }
    if ds.format == Format::Masks {
        bail!(
            "convert writes detection datasets (YOLO, COCO, Pascal VOC, MOT), and this one has masks, whose touching objects cannot be told apart"
        );
    }
    labelint::lint::probe_sizes(&mut ds, std::io::stderr().is_terminal());
    let opts = ConvertOptions {
        target: match args.to {
            TargetArg::Yolo => Target::Yolo,
            TargetArg::Coco => Target::Coco,
            TargetArg::Voc => Target::Voc,
            TargetArg::Mot => Target::Mot,
        },
        out_dir: args.out.clone(),
        copy_images: args.copy_images,
        force: args.force,
    };
    let r = labelint::convert::convert(&ds, &opts)?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "Wrote {} images and {} objects to `{}` ({} files)",
        group_digits(r.images),
        group_digits(r.annotations),
        args.out.display(),
        group_digits(r.files_written)
    )?;
    if r.polygons_reduced > 0 {
        let why = match opts.target {
            Target::Voc => {
                "polygons and oriented boxes were written as their bounding boxes, because Pascal VOC holds upright boxes only"
            }
            Target::Mot => {
                "polygons and oriented boxes were written as their bounding boxes, because MOT holds upright boxes only"
            }
            _ => {
                "polygons were written as boxes, because a YOLO pose line holds a box and keypoints only"
            }
        };
        writeln!(out, "  warning: {} {why}", group_digits(r.polygons_reduced))?;
    }
    if r.keypoints_dropped > 0 {
        let target_name = match opts.target {
            Target::Mot => "MOT",
            _ => "Pascal VOC",
        };
        writeln!(
            out,
            "  warning: the keypoints of {} objects were left out, because {target_name} has no place for them",
            group_digits(r.keypoints_dropped)
        )?;
    }
    if r.renamed > 0 {
        let why = match args.to {
            TargetArg::Voc => {
                "Pascal VOC keeps all images in one folder, under names without spaces"
            }
            _ => {
                "Ultralytics does not find the label of an image in another folder named `images`, and `a.jpg` and `a.png` would share one"
            }
        };
        writeln!(
            out,
            "  {} images were given a new name, because {why}",
            group_digits(r.renamed)
        )?;
    }
    if r.boxes_as_polygons > 0 {
        writeln!(
            out,
            "  {} boxes were written as rectangles, because every line of a YOLO segmentation dataset must be a polygon",
            group_digits(r.boxes_as_polygons)
        )?;
    }
    if r.polygons_joined > 0 {
        writeln!(
            out,
            "  {} polygons with several parts were joined into one, because a YOLO line holds one polygon",
            group_digits(r.polygons_joined)
        )?;
    }
    if r.keypoints_cleared > 0 {
        writeln!(
            out,
            "  {} labelled keypoints outside the image were written as not labelled",
            group_digits(r.keypoints_cleared)
        )?;
    }
    if r.tracks_renumbered > 0 {
        writeln!(
            out,
            "  {} tracks got a new id, because each video counts its tracks from the start again and a COCO track_id is one track of the whole dataset",
            group_digits(r.tracks_renumbered)
        )?;
    }
    if r.clipped > 0 {
        writeln!(
            out,
            "  clipped to the image border: {} objects",
            group_digits(r.clipped)
        )?;
    }
    if r.skipped_annotations > 0 {
        writeln!(
            out,
            "  skipped: {} objects (crowd regions in YOLO, undefined class, or empty after clipping)",
            group_digits(r.skipped_annotations)
        )?;
    }
    if r.skipped_images > 0 {
        let why = match opts.target {
            Target::Mot => "that are no frame of a video",
            _ => "whose size is unknown (missing or unreadable file)",
        };
        writeln!(
            out,
            "  skipped: {} images {why}",
            group_digits(r.skipped_images)
        )?;
    }
    if r.frame_rates_unknown > 0 {
        writeln!(
            out,
            "  frame rate not in the dataset, written as 30 in seqinfo.ini: {} videos",
            group_digits(r.frame_rates_unknown)
        )?;
    }
    if opts.target == Target::Mot && ds.format == Format::Mot {
        writeln!(
            out,
            "  the visibility of the objects was not kept, and is written as 1"
        )?;
    }
    if !args.copy_images {
        writeln!(
            out,
            "  images were not copied; pass --copy-images to include them"
        )?;
    }
    Ok(ExitCode::SUCCESS)
}

fn split(args: SplitArgs) -> Result<ExitCode> {
    let ratios = labelint::split::parse_ratios(&args.ratios).map_err(anyhow::Error::msg)?;
    if args.hash_distance > 64 {
        bail!("--hash-distance must be between 0 and 64");
    }
    let mut ds = args.dataset.load()?;
    // Class folders are copied, as neither torchvision nor the classify task
    // of Ultralytics reads image lists. Check the target before hashing.
    let class_folders = ds.format.is_classification();
    if class_folders {
        let Some(dir) = &args.out else {
            bail!(
                "split copies a classification dataset into the class folders of a new one; say where with --out DIR"
            );
        };
        labelint::split::check_class_folders(&ds, dir)?;
        let without_class = match ds.format {
            Format::ImageFolder => "outside the class folders",
            _ => "without a class",
        };
        let all = ds.items.len();
        ds.items.retain(|item| !item.labels.is_empty());
        let labelled = ds.items.len();
        ds.items.retain(|item| item.image_exists);
        // Pictures such as `.gif`, which neither labelint nor torchvision reads.
        let unread = |i: &&labelint::Issue| {
            let file = i.file.as_deref().unwrap_or_default();
            i.rule == Rule::IgnoredImageFile && !labelint::model::is_image(Path::new(file))
        };
        for (n, why) in [
            (all - labelled, without_class),
            (labelled - ds.items.len(), "whose file does not exist"),
            (
                ds.issues.iter().filter(unread).count(),
                "of a type torchvision does not load",
            ),
        ] {
            if n > 0 {
                let s = if n == 1 { "" } else { "s" };
                eprintln!("note: leaving out {} image{s} {why}", group_digits(n));
            }
        }
    }
    // The frames of a video always stay together.
    let mut links = labelint::split::sequence_links(&ds);
    if args.group == Grouping::NearDuplicates {
        links.extend(labelint::phash::near_duplicate_links(
            &ds,
            args.hash_distance,
            std::io::stderr().is_terminal(),
        ));
    }
    let mut unmatched = 0;
    if let Some(pattern) = &args.group_by {
        let (by_name, missed) = labelint::split::name_links(&ds, pattern)?;
        links.extend(by_name);
        unmatched = missed;
    }
    let groups = labelint::split::groups_from_links(ds.items.len(), &links);
    let plan = labelint::split::grouped_split(&ds, &ratios, args.seed, &groups);
    // An empty list breaks training or makes validation meaningless.
    if let Some((name, _)) = plan.iter().find(|(_, items)| items.is_empty()) {
        let placed: usize = plan.iter().map(|(_, items)| items.len()).sum();
        let mut sizes: HashMap<usize, usize> = HashMap::new();
        for &i in plan.iter().flat_map(|(_, items)| items) {
            *sizes.entry(groups[i]).or_insert(0) += 1;
        }
        let largest = sizes.into_values().max().unwrap_or(0);
        bail!(
            "split `{name}` would get no images ({} images in all, the largest group of related images holds {}); nothing was written. Use more images, a larger ratio for `{name}`, a narrower --group-by or --group none",
            group_digits(placed),
            group_digits(largest)
        );
    }
    let out_dir = match &args.out {
        Some(dir) => dir.clone(),
        None => ds.root.clone(),
    };
    let files = if class_folders {
        labelint::split::write_class_folders(&ds, &plan, &out_dir, std::io::stderr().is_terminal())?
    } else {
        labelint::split::write_lists(&ds, &plan, &out_dir, args.force)?
    };

    let mut out = std::io::stdout().lock();
    if args.group == Grouping::NearDuplicates || args.group_by.is_some() {
        let mut sizes: HashMap<usize, usize> = HashMap::new();
        for &i in plan.iter().flat_map(|(_, items)| items) {
            *sizes.entry(groups[i]).or_insert(0) += 1;
        }
        let multi: Vec<usize> = sizes.into_values().filter(|&n| n > 1).collect();
        if multi.is_empty() {
            writeln!(
                out,
                "No related images found: each image was placed on its own"
            )?;
        } else {
            let groups = multi.len();
            writeln!(
                out,
                "Kept {} images together in {} group{} (largest: {} images)",
                group_digits(multi.iter().sum()),
                group_digits(groups),
                if groups == 1 { "" } else { "s" },
                group_digits(multi.iter().copied().max().unwrap_or(0))
            )?;
        }
        if unmatched > 0 {
            writeln!(
                out,
                "  --group-by did not match {} image{}; each was placed on its own",
                group_digits(unmatched),
                if unmatched == 1 { "" } else { "s" }
            )?;
        }
    }
    for ((name, items), file) in plan.iter().zip(&files) {
        let classes: HashSet<i64> = items
            .iter()
            .flat_map(|&i| labelint::split::classes_of(&ds.items[i]))
            .collect();
        write!(out, "{name:<8} {:>9} images ", group_digits(items.len()))?;
        if !class_folders {
            let boxes: usize = items.iter().map(|&i| ds.items[i].annotations.len()).sum();
            write!(out, "{:>10} boxes ", group_digits(boxes))?;
        }
        writeln!(
            out,
            "{:>5} classes  -> {}",
            classes.len(),
            labelint::model::display_path(file)
        )?;
    }
    let placed: usize = plan.iter().map(|(_, items)| items.len()).sum();
    let total: f64 = ratios.iter().map(|(_, r)| r).sum();
    if (total - 1.0).abs() > 1e-9 {
        let shares: Vec<String> = ratios
            .iter()
            .map(|(name, r)| format!("{name} {:.1}%", r / total * 100.0))
            .collect();
        writeln!(
            out,
            "  note: the ratios add up to {total}, not 1; they are used as weights: {}",
            shares.join(", ")
        )?;
    }
    for ((name, items), (_, r)) in plan.iter().zip(&ratios) {
        let (got, want) = (items.len() as f64 / placed.max(1) as f64, r / total);
        if (got - want).abs() > 0.02 {
            writeln!(
                out,
                "  note: `{name}` has {:.1}% of the images, not {:.1}%: some groups are large",
                got * 100.0,
                want * 100.0
            )?;
        }
    }
    if class_folders {
        write_missing_classes(&mut out, &ds, &plan)?;
        let dir = std::path::absolute(&out_dir)?;
        let dir = dir.to_string_lossy().replace('\\', "/");
        writeln!(
            out,
            "\nThe images were copied; the old dataset is unchanged. Train on `{dir}`"
        )?;
        return Ok(ExitCode::SUCCESS);
    }
    if ds.format != Format::Yolo {
        writeln!(
            out,
            "\nUltralytics reads YOLO labels, and this is a {} dataset: run `labelint convert --to yolo --copy-images` first, and split the result.",
            ds.format
        )?;
        return Ok(ExitCode::SUCCESS);
    }
    writeln!(out, "\nAdd to your data.yaml:")?;
    for (name, _) in &plan {
        let file = std::path::absolute(out_dir.join(format!("{name}.txt")))?;
        writeln!(
            out,
            "  {name}: {}",
            file.to_string_lossy().replace('\\', "/")
        )?;
    }
    Ok(ExitCode::SUCCESS)
}

/// Names the classes that a new split of class folders has no image of.
fn write_missing_classes(
    out: &mut impl Write,
    ds: &Dataset,
    plan: &[(String, Vec<usize>)],
) -> std::io::Result<()> {
    let mut images: HashMap<i64, usize> = HashMap::new();
    for id in ds.items.iter().flat_map(|item| &item.labels) {
        *images.entry(*id).or_insert(0) += 1;
    }
    for (name, items) in plan {
        let here: HashSet<i64> = items
            .iter()
            .flat_map(|&i| ds.items[i].labels.iter().copied())
            .collect();
        let missing: Vec<String> = ds
            .classes
            .iter()
            .filter(|c| !here.contains(&c.id))
            .filter_map(|c| Some(format!("`{}` ({} in all)", c.name, images.get(&c.id)?)))
            .collect();
        if missing.is_empty() {
            continue;
        }
        let more = match missing.len() {
            0..=5 => String::new(),
            n => format!(" and {} more", n - 5),
        };
        writeln!(
            out,
            "  note: `{name}` has no image of {}{more}; an empty class folder keeps the class ids the same in every split (torchvision needs `allow_empty=True` to load it)",
            missing[..missing.len().min(5)].join(", ")
        )?;
    }
    Ok(())
}

fn show(args: ShowArgs) -> Result<ExitCode> {
    let ds = args.dataset.load_with(true)?;
    let Some(index) = labelint::draw::find_item(&ds, &args.image) else {
        bail!(
            "no image `{}` in the dataset, or more than one whose path ends like that; use the `image` of a report",
            args.image
        );
    };
    let opts = labelint::draw::DrawOptions {
        highlight: args.annotation,
        crop: args.crop,
        max_side: args.max_size,
    };
    let mut drawing = labelint::draw::draw(&ds, index, &opts)?;
    if let Some(name) = &args.other {
        let Some(other) = labelint::draw::find_item(&ds, name) else {
            bail!(
                "no image `{name}` in the dataset, or more than one whose path ends like that; use the `other_image` of a report"
            );
        };
        // The second image shows its own labels, without a highlight.
        let second = labelint::draw::DrawOptions {
            highlight: None,
            crop: false,
            max_side: args.max_size,
        };
        let second = labelint::draw::draw(&ds, other, &second)?;
        drawing = labelint::draw::side_by_side(drawing, second, args.max_size);
    }
    let ext = args
        .out
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let file = std::fs::File::create(&args.out)
        .with_context(|| format!("cannot create `{}`", args.out.display()))?;
    let mut file = std::io::BufWriter::new(file);
    match ext.as_str() {
        "jpg" | "jpeg" => {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 85)
                .encode_image(&drawing.image)?;
        }
        "png" => drawing.image.write_to(&mut file, image::ImageFormat::Png)?,
        _ => bail!("--out must end in .jpg or .png"),
    }
    file.flush()?;
    print!("{}", drawing.legend);
    Ok(ExitCode::SUCCESS)
}

#[derive(serde::Serialize)]
struct RuleInfo {
    code: &'static str,
    severity: labelint::Severity,
    summary: &'static str,
    advice: &'static str,
    fixable: bool,
}

impl RuleInfo {
    fn from_rule(rule: Rule) -> Self {
        Self {
            code: rule.code(),
            severity: rule.severity(),
            summary: rule.summary(),
            advice: rule.advice(),
            fixable: labelint::fix::FIXABLE.contains(&rule),
        }
    }
}

fn completions(args: CompletionsArgs) -> Result<ExitCode> {
    let mut cmd = Cli::command();
    let name = cmd.get_name().to_string();
    // Generate into memory first: `generate` panics on a broken pipe
    // (`labelint completions bash | head`), writing the buffer does not.
    let mut script = Vec::new();
    clap_complete::generate(args.shell, &mut cmd, name, &mut script);
    std::io::stdout().lock().write_all(&script)?;
    Ok(ExitCode::SUCCESS)
}

fn rules(args: RulesArgs) -> Result<ExitCode> {
    let mut out = std::io::stdout().lock();
    if args.output == StatsOutput::Json {
        if let Some(rule) = args.rule {
            serde_json::to_writer_pretty(&mut out, &RuleInfo::from_rule(rule))?;
        } else {
            let infos: Vec<RuleInfo> = Rule::ALL.into_iter().map(RuleInfo::from_rule).collect();
            serde_json::to_writer_pretty(&mut out, &infos)?;
        }
        writeln!(out)?;
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(rule) = args.rule {
        writeln!(out, "{rule} ({})", rule.severity())?;
        writeln!(out, "{}", rule.summary())?;
        writeln!(out, "\nHow to fix: {}", rule.advice())?;
        if labelint::fix::FIXABLE.contains(&rule) {
            writeln!(
                out,
                "\n`labelint fix` fixes it: run it to see the changes, and add --write to make them. Through `labelint mcp`, use the `plan_fixes` and `apply_fixes` tools."
            )?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    for rule in Rule::ALL {
        writeln!(
            out,
            "{:<22} {:<8} {}",
            rule.code(),
            rule.severity().as_str(),
            rule.summary()
        )?;
    }
    Ok(ExitCode::SUCCESS)
}

fn init(args: InitArgs) -> Result<ExitCode> {
    let path = args.dir.join(labelint::config::FILE_NAME);
    if path.exists() {
        bail!("{} already exists", labelint::model::display_path(&path));
    }
    std::fs::create_dir_all(&args.dir)
        .with_context(|| format!("cannot create `{}`", args.dir.display()))?;
    std::fs::write(&path, labelint::config::starter_toml())
        .with_context(|| format!("cannot write `{}`", path.display()))?;
    println!("Wrote {}", labelint::model::display_path(&path));
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::format_ratio;

    #[test]
    fn class_balance_ratio_formatting() {
        assert_eq!(format_ratio(389.0 / 372.0), "1.05x");
        assert_eq!(format_ratio(1.96), "1.96x");
        assert_eq!(format_ratio(2.03), "2.03x");
        assert_eq!(format_ratio(2.0), "2x");
        assert_eq!(format_ratio(2.5), "2.5x");
        assert_eq!(format_ratio(9.996), "10x");
        assert_eq!(format_ratio(10.0), "10x");
        assert_eq!(format_ratio(26.4), "26x");
        assert_eq!(format_ratio(937.2), "937x");
    }
}
