//! # labelint
//!
//! A fast linter for computer-vision datasets. It loads YOLO, COCO and Pascal
//! VOC detection datasets, the exports of CVAT and Label Studio, and
//! classification datasets with one folder per class, into one model and finds
//! the problems that silently hurt training: labels a trainer will discard, boxes outside the image,
//! duplicate or conflicting boxes, missing files, and the same image in both
//! the training and the validation split.
//!
//! ```no_run
//! use std::path::Path;
//! use labelint::{LintOptions, LoadOptions, Severity};
//!
//! let mut ds = labelint::load(Path::new("datasets/coco8/data.yaml"), &LoadOptions::default())?;
//! let issues = labelint::lint(&mut ds, &LintOptions::default());
//! for issue in issues.iter().filter(|i| i.severity == Severity::Error) {
//!     println!("{}: {}", issue.rule, issue.message);
//! }
//! # Ok::<(), labelint::Error>(())
//! ```

#![warn(missing_docs)]

pub mod baseline;
pub mod classify;
pub mod config;
pub mod convert;
mod dinov2;
pub mod draw;
pub mod error;
pub mod fix;
mod fsutil;
pub mod html;
pub mod io;
pub mod lint;
pub mod masks;
mod matrix;
pub mod model;
mod obb;
pub mod phash;
mod pose;
pub mod predict;
mod progress;
pub mod report;
pub mod rules;
pub mod sarif;
pub mod split;
pub mod stats;
pub mod suspect;
pub mod track;

pub use error::{Error, Result};
pub use io::{LoadOptions, detect_format, load};
pub use lint::{LintOptions, lint};
pub use model::{Annotation, BBox, Class, Dataset, Format, Geometry, Item, Shape, Space};
pub use rules::{Issue, Region, Rule, Severity};
