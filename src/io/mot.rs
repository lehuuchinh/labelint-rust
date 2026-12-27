//! MOT Challenge tracking ground truth, as used by MOT15 to MOT20,
//! DanceTrack, SportsMOT and the "MOT 1.1" export of CVAT: one folder per
//! video with `gt/gt.txt`, the frames in `img1/` and, optionally,
//! `seqinfo.ini` and `gt/labels.txt`.
//!
//! A line of `gt.txt` is `frame,id,left,top,width,height`, then the "consider"
//! flag (0 for a box that evaluation ignores), the class and the visibility.
//! MOT15 has no class and ends with three world coordinates of -1.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use super::{LoadOptions, read_class_names};
use crate::error::{Error, Result};
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Frame, Item, Shape, Space, display_path,
};
use crate::rules::{Issue, Rule};

/// The classes of MOT16, MOT17 and MOT20, from id 1, named as TrackEval
/// names them.
const MOT_CLASSES: [&str; 13] = [
    "pedestrian",
    "person_on_vehicle",
    "car",
    "bicycle",
    "motorbike",
    "non_mot_vehicle",
    "static_person",
    "distractor",
    "occluder",
    "occluder_on_ground",
    "occluder_full",
    "reflection",
    "crowd",
];

/// Picture types tried for the frames when `seqinfo.ini` does not say.
const FRAME_EXTENSIONS: [&str; 5] = [".jpg", ".png", ".jpeg", ".JPG", ".PNG"];

/// Whether `path` is the `gt.txt` of a sequence.
pub(crate) fn is_gt_file(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == "gt.txt")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|n| n == "gt")
}

/// Whether `dir` is a MOT sequence, or holds sequences one or two folders
/// down (`MOT17/train/MOT17-02-SDP`).
pub(crate) fn looks_like(dir: &Path) -> bool {
    !find_sequences(dir).is_empty()
}

struct Sequence {
    dir: PathBuf,
    split: String,
}

fn has_gt(dir: &Path) -> bool {
    dir.join("gt").join("gt.txt").is_file()
}

fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    dirs.sort();
    dirs
}

fn dir_name(dir: &Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The sequences at `dir`: itself, its folders, or the folders of its
/// folders, which are then splits (`train`, `test`). A folder without
/// `gt/gt.txt`, such as a MOT test sequence, is left out.
fn find_sequences(dir: &Path) -> Vec<Sequence> {
    if has_gt(dir) {
        return vec![Sequence {
            dir: dir.to_path_buf(),
            split: String::new(),
        }];
    }
    let mut out = Vec::new();
    for child in subdirs(dir) {
        if has_gt(&child) {
            out.push(Sequence {
                dir: child,
                split: String::new(),
            });
            continue;
        }
        let split = dir_name(&child);
        for grand in subdirs(&child) {
            if has_gt(&grand) {
                out.push(Sequence {
                    dir: grand,
                    split: split.clone(),
                });
            }
        }
    }
    out
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let (root, sequences) = if path.is_file() {
        let seq = path
            .parent()
            .and_then(Path::parent)
            .filter(|_| is_gt_file(path))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "{}: a MOT file is `<sequence>/gt/gt.txt`",
                    path.display()
                ))
            })?;
        let sequence = Sequence {
            dir: seq.to_path_buf(),
            split: String::new(),
        };
        (seq.to_path_buf(), vec![sequence])
    } else {
        (path.to_path_buf(), find_sequences(path))
    };
    if sequences.is_empty() {
        return Err(Error::Invalid(format!(
            "`{}` has no MOT sequence: a folder with `gt/gt.txt`",
            path.display()
        )));
    }
    let mut ds = Dataset::new(Format::Mot, root);
    let one = sequences.len() == 1;
    for seq in &sequences {
        let frames_dir = opts.images_dir.clone().filter(|_| one);
        read_sequence(&mut ds, seq, frames_dir)?;
    }
    set_classes(&mut ds, &sequences, opts)?;
    Ok(ds)
}

/// The `key=value` lines of `seqinfo.ini`, with lowercase keys.
fn read_seqinfo(path: &Path) -> HashMap<String, String> {
    let Ok(text) = fs::read_to_string(path) else {
        return HashMap::new();
    };
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_ascii_lowercase(), v.trim().to_string()))
        })
        .collect()
}

/// The frame rate that the `seqinfo.ini` of a video gives, from the path of
/// its `gt/gt.txt`.
pub(crate) fn frame_rate(gt: &Path) -> Option<String> {
    let info = gt.parent()?.parent()?.join("seqinfo.ini");
    let rate = read_seqinfo(&info).remove("framerate")?;
    rate.parse().is_ok_and(|r: f64| r > 0.0).then_some(rate)
}

/// One line of `gt.txt`.
struct Row {
    frame: u64,
    track: i64,
    bbox: BBox,
    consider: bool,
    class: i64,
}

fn parse_row(line: &str) -> std::result::Result<Row, String> {
    let fields: Vec<&str> = if line.contains(',') {
        line.split(',').map(str::trim).collect()
    } else {
        line.split_whitespace().collect()
    };
    if fields.len() < 6 {
        return Err(format!(
            "expected at least 6 values, `frame,id,left,top,width,height`, and found {}",
            fields.len()
        ));
    }
    let num = |i: usize, what: &str| {
        fields[i]
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{what} `{}` is not a number", fields[i]))
    };
    let whole = |i: usize, what: &str| {
        let v = num(i, what)?;
        if v.fract() == 0.0 && v.abs() < 9e15 {
            Ok(v as i64)
        } else {
            Err(format!("{what} `{}` is not a whole number", fields[i]))
        }
    };
    let frame = whole(0, "frame")?;
    let frame = u64::try_from(frame).map_err(|_| format!("frame `{}` is negative", fields[0]))?;
    let track = whole(1, "track id")?;
    let (x, y, w, h) = (
        num(2, "left")?,
        num(3, "top")?,
        num(4, "width")?,
        num(5, "height")?,
    );
    let consider = match fields.get(6) {
        Some(_) => num(6, "flag")? != 0.0,
        None => true,
    };
    // MOT15 and plain `frame,id,box` files have no class: every object is a
    // pedestrian. In MOT15, the eighth value is the first world coordinate.
    let class = match fields.get(7) {
        Some(_) if fields.len() >= 10 && fields[7..10].iter().all(|f| f.parse() == Ok(-1.0)) => 1,
        Some(_) => whole(7, "class")?,
        None => 1,
    };
    Ok(Row {
        frame,
        track,
        bbox: BBox::from_xywh(x, y, w, h),
        consider,
        class,
    })
}

/// The frame numbers of the pictures in `dir` named by number
/// (`000001.jpg`), with the extension of the first.
fn numbered_frames(dir: &Path) -> (BTreeSet<u64>, Option<String>) {
    let mut frames = BTreeSet::new();
    let mut ext = None;
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if !crate::model::is_image(&path) {
            continue;
        }
        let Some(n) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse().ok())
        else {
            continue;
        };
        frames.insert(n);
        if ext.is_none() {
            ext = path
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()));
        }
    }
    (frames, ext)
}

fn read_sequence(ds: &mut Dataset, seq: &Sequence, frames_dir: Option<PathBuf>) -> Result<()> {
    let info = read_seqinfo(&seq.dir.join("seqinfo.ini"));
    let name = dir_name(&seq.dir);
    let sequence = if seq.split.is_empty() {
        name.clone()
    } else {
        format!("{}/{name}", seq.split)
    };
    let im_dir = info
        .get("imdir")
        .filter(|d| !d.is_empty())
        .cloned()
        .unwrap_or_else(|| String::from("img1"));
    let frames_dir = frames_dir.unwrap_or_else(|| seq.dir.join(&im_dir));
    let dim = |key: &str| {
        info.get(key)
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|v| *v > 0)
    };
    let size = dim("imwidth").zip(dim("imheight"));
    let length = info.get("seqlength").and_then(|v| v.parse::<u64>().ok());

    let gt = seq.dir.join("gt").join("gt.txt");
    let bytes = fs::read(&gt).map_err(|e| Error::io(&gt, e))?;
    let text = String::from_utf8_lossy(&bytes);
    let gt_display = display_path(&gt);
    let mut boxes: BTreeMap<u64, Vec<Annotation>> = BTreeMap::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        match parse_row(line) {
            Ok(row) => boxes.entry(row.frame).or_default().push(Annotation {
                class_id: row.class,
                bbox: row.bbox,
                space: Space::Pixel,
                // A box that evaluation ignores, like a COCO crowd region.
                crowd: !row.consider,
                shape: Shape::Box,
                geometry: None,
                degenerate_polygon: false,
                line: Some(i + 1),
                source_id: None,
                track: (row.track >= 0).then_some(row.track),
            }),
            Err(why) => ds.issues.push(
                Issue::new(Rule::ParseError, format!("MOT line: {why}"))
                    .at(gt_display.clone(), Some(i + 1)),
            ),
        }
    }

    // Every frame of the video, labelled or not, then frames that only the
    // labels name.
    let found_dir = frames_dir.is_dir();
    let (on_disk, disk_ext) = if found_dir {
        numbered_frames(&frames_dir)
    } else {
        (BTreeSet::new(), None)
    };
    let mut frames: BTreeSet<u64> = match length {
        Some(n) => (1..=n).collect(),
        None => on_disk.clone(),
    };
    frames.extend(boxes.keys().copied());
    let ext = info
        .get("imext")
        .filter(|e| !e.is_empty())
        .map(|e| {
            if e.starts_with('.') {
                e.clone()
            } else {
                format!(".{e}")
            }
        })
        .or(disk_ext)
        .or_else(|| {
            let first = frames.first()?;
            FRAME_EXTENSIONS
                .iter()
                .find(|e| frames_dir.join(format!("{first:06}{e}")).is_file())
                .map(|e| e.to_string())
        })
        .unwrap_or_else(|| String::from(".jpg"));
    if !found_dir {
        ds.issues.push(
            Issue::new(
                Rule::ImagesNotFound,
                format!("the frames of `{sequence}` are not in `{im_dir}/`"),
            )
            .file(display_path(&frames_dir)),
        );
    }
    let im_rel = frames_dir
        .strip_prefix(&seq.dir)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| im_dir.clone());
    for number in frames {
        let file = format!("{number:06}{ext}");
        let image_path = frames_dir.join(&file);
        let image_exists = on_disk.contains(&number) && image_path.is_file();
        ds.items.push(Item {
            split: seq.split.clone(),
            rel_name: format!("{name}/{im_rel}/{file}"),
            image_exists,
            image_unresolved: !found_dir,
            image_path,
            label_path: Some(gt.clone()),
            source_id: Some(number.to_string()),
            declared_size: size,
            annotations: boxes.remove(&number).unwrap_or_default(),
            frame: Some(Frame {
                sequence: sequence.clone(),
                number,
            }),
            ..Item::default()
        });
    }
    Ok(())
}

/// Classes from `--classes`, else from the `gt/labels.txt` of the first
/// sequence that has one (CVAT writes it, ids from 1), else MOT's own.
fn set_classes(ds: &mut Dataset, sequences: &[Sequence], opts: &LoadOptions) -> Result<()> {
    let file = opts.classes_file.clone().or_else(|| {
        sequences
            .iter()
            .map(|s| s.dir.join("gt").join("labels.txt"))
            .find(|p| p.is_file())
    });
    ds.classes = match file {
        Some(file) => read_class_names(&file)?
            .into_iter()
            .zip(1..)
            .map(|(name, id)| Class { id, name })
            .collect(),
        None => {
            // Only the classes in use: DanceTrack has pedestrians only, and
            // the other twelve would all be reported as unused.
            let used: BTreeSet<i64> = ds
                .items
                .iter()
                .flat_map(|i| i.annotations.iter().map(|a| a.class_id))
                .collect();
            used.into_iter()
                .filter_map(|id| {
                    let name = MOT_CLASSES.get(usize::try_from(id - 1).ok()?)?;
                    Some(Class {
                        id,
                        name: name.to_string(),
                    })
                })
                .collect()
        }
    };
    ds.classes_known = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_each_mot_version() {
        // MOT17: flag, class, visibility.
        let r = parse_row("3, 7, 10.5, 20, 30, 40, 0, 7, 0.25").unwrap();
        assert_eq!((r.frame, r.track, r.class, r.consider), (3, 7, 7, false));
        assert_eq!(r.bbox, BBox::from_xywh(10.5, 20.0, 30.0, 40.0));
        // MOT15: confidence and three world coordinates, no class.
        let r = parse_row("1,1,1367,393,95,301,1,-1,-1,-1").unwrap();
        assert_eq!((r.class, r.consider), (1, true));
        // Six values, separated by spaces.
        let r = parse_row("5 2 1 2 3 4").unwrap();
        assert_eq!((r.frame, r.track, r.class, r.consider), (5, 2, 1, true));
    }

    #[test]
    fn bad_rows_say_what_is_wrong() {
        let err = |l| parse_row(l).err().unwrap();
        assert!(err("1,2,3,4,5").contains("at least 6 values"));
        assert!(err("1,x,3,4,5,6").contains("track id `x`"));
        assert!(err("1.5,2,3,4,5,6").contains("not a whole number"));
        assert!(err("-1,2,3,4,5,6").contains("negative"));
        assert!(err("1,2,3,4,5,6,1,car,1").contains("class `car`"));
    }
}
