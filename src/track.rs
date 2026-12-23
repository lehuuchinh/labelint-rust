//! Checks of the objects that a video follows from frame to frame (MOT, CVAT
//! for video). A track id names one object: it has one box per frame, keeps
//! its class, and moves by about as much from one frame to the next as it
//! did in the frames around.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::lint::{fmt_num, locate};
use crate::model::{BBox, Dataset};
use crate::rules::{Issue, Rule};

/// A step counts as a jump when the box moves by at least this many times
/// its size...
const JUMP_MIN: f64 = 0.5;
/// ...and by this many times its usual step in the frames around.
const JUMP_RATIO: f64 = 5.0;
/// The size changes this many times in one step, and by little around it.
const GROWTH_MIN: f64 = 2.0;
/// Steps around a jump that tell how the track moves.
const AROUND: usize = 3;
/// ...and its box overlaps the one before by less than this.
const JUMP_IOU: f64 = 0.3;
/// Frames without the object after which it may come back anywhere.
const MAX_GAP: u64 = 10;
/// Short gaps of up to this many labelled frames inside a track are reported.
const GAP_MAX: u64 = 3;
/// A frame without any box counts as labelled when at least this share of the
/// frames from the first to the last one with boxes has some. A video of which
/// only every second frame is labelled has at most two thirds.
const DENSE: f64 = 0.75;

/// One box of a track.
#[derive(Debug, Clone, Copy)]
struct Seen {
    frame: u64,
    item: usize,
    ann: usize,
}

/// Runs the track checks.
pub fn check_tracks(ds: &Dataset) -> Vec<Issue> {
    let mut tracks: HashMap<(&str, i64), Vec<Seen>> = HashMap::new();
    let video_frames = labelled_frames(ds);
    for (i, item) in ds.items.iter().enumerate() {
        let Some(frame) = &item.frame else {
            continue;
        };
        for (a, ann) in item.annotations.iter().enumerate() {
            if let Some(track) = ann.track {
                tracks
                    .entry((frame.sequence.as_str(), track))
                    .or_default()
                    .push(Seen {
                        frame: frame.number,
                        item: i,
                        ann: a,
                    });
            }
        }
    }
    let videos = video_frames.len();
    let mut keys: Vec<(&str, i64)> = tracks.keys().copied().collect();
    keys.sort_unstable();
    let mut out = Vec::new();
    for key in keys {
        let mut seen = tracks.remove(&key).unwrap_or_default();
        seen.sort_by_key(|s| (s.frame, s.item, s.ann));
        let name = match key {
            (seq, id) if videos > 1 && !seq.is_empty() => format!("track {id} of `{seq}`"),
            (_, id) => format!("track {id}"),
        };
        out.extend(repeated(ds, &name, &mut seen));
        if let Some(frames) = video_frames.get(key.0) {
            out.extend(gaps(ds, key.0, key.1, &name, &seen, frames));
        }
        out.extend(class_change(ds, &name, &seen));
        out.extend(jumps(ds, &name, &seen));
    }
    out
}

fn issue(ds: &Dataset, rule: Rule, s: Seen, message: String) -> Issue {
    let item = &ds.items[s.item];
    let at = locate(ds.format, item, &item.annotations[s.ann]);
    Issue::new(rule, format!("{}{message}", at.prefix))
        .at(at.file, at.line)
        .on(s.item)
        .annotation(s.ann)
}

fn bbox(ds: &Dataset, s: Seen) -> BBox {
    let item = &ds.items[s.item];
    let ann = &item.annotations[s.ann];
    ann.pixel_bbox(item.size()).unwrap_or(ann.bbox)
}

/// Reports a second box of the track in one frame, and keeps the first.
fn repeated(ds: &Dataset, name: &str, seen: &mut Vec<Seen>) -> Vec<Issue> {
    let mut out = Vec::new();
    let mut kept: Vec<Seen> = Vec::with_capacity(seen.len());
    for &s in seen.iter() {
        match kept.last() {
            Some(first) if first.frame == s.frame => {
                let item = &ds.items[first.item];
                let other = locate(ds.format, item, &item.annotations[first.ann]);
                out.push(issue(
                    ds,
                    Rule::RepeatedTrackId,
                    s,
                    format!(
                        "{name} has another box in frame {} ({}); one id is one object",
                        s.frame, other.name
                    ),
                ));
            }
            _ => kept.push(s),
        }
    }
    *seen = kept;
    out
}

/// The labelled frames of each video, where a track in the picture has a box.
fn labelled_frames(ds: &Dataset) -> HashMap<&str, BTreeSet<u64>> {
    let mut videos: HashMap<&str, (BTreeSet<u64>, BTreeSet<u64>)> = HashMap::new();
    for item in &ds.items {
        let Some(frame) = &item.frame else {
            continue;
        };
        let (all, with_boxes) = videos.entry(frame.sequence.as_str()).or_default();
        all.insert(frame.number);
        if !item.annotations.is_empty() {
            with_boxes.insert(frame.number);
        }
    }
    videos
        .into_iter()
        .map(|(video, (all, with_boxes))| {
            let between = match (with_boxes.first(), with_boxes.last()) {
                (Some(a), Some(b)) => all.range(a..=b).count(),
                _ => 0,
            };
            let dense = with_boxes.len() as f64 >= DENSE * between as f64;
            (video, if dense { all } else { with_boxes })
        })
        .collect()
}

/// Reports short gaps (1 to `GAP_MAX` labelled frames) inside a track,
/// unless CVAT marked `outside="1"` in the gap.
fn gaps(
    ds: &Dataset,
    seq: &str,
    track_id: i64,
    name: &str,
    seen: &[Seen],
    video_frames: &BTreeSet<u64>,
) -> Vec<Issue> {
    let mut out = Vec::new();
    for w in seen.windows(2) {
        let (from, to) = (w[0], w[1]);
        if to.frame <= from.frame + 1 {
            continue;
        }
        let mut gap_frames = video_frames
            .range((from.frame + 1)..to.frame)
            .copied()
            .peekable();
        let Some(first) = gap_frames.peek().copied() else {
            continue;
        };
        let mut count = 0u64;
        let mut last = first;
        for f in gap_frames {
            count += 1;
            last = f;
            if count > GAP_MAX {
                break;
            }
        }
        if count > GAP_MAX {
            continue;
        }
        if !ds.track_outside.is_empty()
            && ((from.frame + 1)..to.frame)
                .any(|f| ds.track_outside.contains(&(seq.to_string(), track_id, f)))
        {
            continue;
        }
        let what = if count == 1 {
            format!(
                "{name} is missing in frame {first} (between frames {} and {})",
                from.frame, to.frame
            )
        } else {
            format!(
                "{name} is missing in {count} frames ({first} to {last}) between frames {} and {}",
                from.frame, to.frame
            )
        };
        out.push(issue(ds, Rule::TrackGap, to, what).other(from.item));
    }
    out
}

fn class_name(ds: &Dataset, id: i64) -> String {
    match ds.classes.iter().find(|c| c.id == id) {
        Some(c) if ds.classes_known => format!("`{}`", c.name),
        _ => format!("class {id}"),
    }
}

/// Reports the first box of a track whose class differs from its first box.
fn class_change(ds: &Dataset, name: &str, seen: &[Seen]) -> Option<Issue> {
    let class = |s: &Seen| ds.items[s.item].annotations[s.ann].class_id;
    let first = class(seen.first()?);
    let change = seen.iter().position(|s| class(s) != first)?;
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for s in seen {
        *counts.entry(class(s)).or_insert(0) += 1;
    }
    let mut counts: Vec<(i64, usize)> = counts.into_iter().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let counts: Vec<String> = counts
        .iter()
        .map(|&(id, n)| format!("{} in {n}", class_name(ds, id)))
        .collect();
    let s = seen[change];
    Some(issue(
        ds,
        Rule::TrackClassChange,
        s,
        format!(
            "{name} is {} up to frame {} and {} in frame {} ({} frames)",
            class_name(ds, first),
            seen[change - 1].frame,
            class_name(ds, class(&s)),
            s.frame,
            counts.join(", ")
        ),
    ))
}

/// How a box changes from one frame to a later one.
#[derive(Debug, Clone, Copy)]
struct Step {
    /// How far the centre moves per frame, in sizes of the box.
    moved: f64,
    /// How many times larger (or smaller) the box gets per frame.
    grown: f64,
    /// How much the two boxes overlap.
    iou: f64,
    /// The distance in pixels and the frames it took.
    pixels: f64,
    frames: u64,
}

fn step(a: &BBox, b: &BBox, frames: u64) -> Option<Step> {
    let size = |b: &BBox| (b.width().max(0.0) * b.height().max(0.0)).sqrt();
    let (sa, sb) = (size(a), size(b));
    if sa <= 0.0 || sb <= 0.0 || frames == 0 {
        return None;
    }
    let centre = |b: &BBox| ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
    let ((ax, ay), (bx, by)) = (centre(a), centre(b));
    let pixels = (bx - ax).hypot(by - ay);
    let n = frames as f64;
    Some(Step {
        moved: pixels / ((sa + sb) / 2.0) / n,
        grown: (sa.max(sb) / sa.min(sb)).powf(1.0 / n),
        iou: a.iou(b),
        pixels,
        frames,
    })
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// Reports a box that lands far from where the track was going, or changes
/// size at once: often another object that took the id, or a typo.
fn jumps(ds: &Dataset, name: &str, seen: &[Seen]) -> Vec<Issue> {
    let boxes: Vec<BBox> = seen.iter().map(|&s| bbox(ds, s)).collect();
    let steps: Vec<Option<Step>> = seen
        .windows(2)
        .zip(boxes.windows(2))
        .map(|(s, b)| {
            let frames = s[1].frame - s[0].frame;
            (frames <= MAX_GAP)
                .then(|| step(&b[0], &b[1], frames))
                .flatten()
        })
        .collect();
    let mut out = Vec::new();
    let mut last_reported = None;
    for (k, st) in steps.iter().enumerate() {
        let Some(st) = st else { continue };
        // The steps around, without the one before when that was a jump:
        // a single box out of place makes two jumps, out and back.
        let around: Vec<Step> = steps[k.saturating_sub(AROUND)..k]
            .iter()
            .chain(steps.iter().skip(k + 1).take(AROUND))
            .flatten()
            .copied()
            .collect();
        if around.len() < 2 || last_reported == Some(k.wrapping_sub(1)) {
            continue;
        }
        let usual_move = median(around.iter().map(|s| s.moved).collect()).unwrap_or(0.0);
        let usual_growth = median(around.iter().map(|s| s.grown).collect()).unwrap_or(1.0);
        let moved =
            st.moved >= JUMP_MIN && st.iou < JUMP_IOU && st.moved >= JUMP_RATIO * usual_move;
        let grew = st.grown >= GROWTH_MIN && usual_growth < 1.0 + (GROWTH_MIN - 1.0) / JUMP_RATIO;
        if !moved && !grew {
            continue;
        }
        let (from, to) = (seen[k], seen[k + 1]);
        let between = if st.frames == 1 {
            format!("between frames {} and {}", from.frame, to.frame)
        } else {
            format!(
                "between frames {} and {}, {} frames apart",
                from.frame, to.frame, st.frames
            )
        };
        let change = {
            let (a, b) = (boxes[k], boxes[k + 1]);
            let ratio = (b.area() / a.area()).sqrt();
            if ratio >= 1.0 {
                format!("grows {} times", fmt_num((ratio * 10.0).round() / 10.0))
            } else {
                format!("shrinks {} times", fmt_num((10.0 / ratio).round() / 10.0))
            }
        };
        let pixels = fmt_num(st.pixels.round());
        let what = if moved && grew {
            format!("moves {pixels} px and {change} {between}")
        } else if moved {
            let usual = if usual_move > 0.0 {
                format!(
                    "and {} times its usual step",
                    fmt_num((st.moved / usual_move).round())
                )
            } else {
                String::from("while it stood still in the frames around")
            };
            format!(
                "moves {pixels} px {between}, {} times its size {usual}",
                fmt_num((st.moved * st.frames as f64 * 10.0).round() / 10.0),
            )
        } else {
            format!("{change} {between}")
        };
        let mut found = issue(
            ds,
            Rule::TrackJump,
            to,
            format!("{name} {what}: is this box another object, or a typo?"),
        )
        .other(from.item);
        found.rank = (st.moved.max(st.grown) * 100.0).min(f64::from(u32::MAX)) as u32;
        out.push(found);
        last_reported = Some(k);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Annotation, Class, Format, Frame, Item, Shape, Space};

    /// A video of `boxes.len()` frames: per frame, `(track, class, x)` of
    /// 20x40 boxes at y = 100.
    fn video(boxes: &[&[(i64, i64, f64)]]) -> Dataset {
        let mut ds = Dataset::new(Format::Mot, ".");
        ds.classes = vec![
            Class {
                id: 1,
                name: String::from("pedestrian"),
            },
            Class {
                id: 3,
                name: String::from("car"),
            },
        ];
        ds.classes_known = true;
        let mut line = 0;
        for (n, frame) in boxes.iter().enumerate() {
            let annotations = frame
                .iter()
                .map(|&(track, class_id, x)| {
                    line += 1;
                    Annotation {
                        class_id,
                        bbox: BBox::from_xywh(x, 100.0, 20.0, 40.0),
                        space: Space::Pixel,
                        crowd: false,
                        shape: Shape::Box,
                        geometry: None,
                        degenerate_polygon: false,
                        line: Some(line),
                        source_id: None,
                        track: Some(track),
                    }
                })
                .collect();
            ds.items.push(Item {
                rel_name: format!("v/img1/{:06}.jpg", n + 1),
                declared_size: Some((1920, 1080)),
                annotations,
                frame: Some(Frame {
                    sequence: String::from("v"),
                    number: n as u64 + 1,
                }),
                ..Item::default()
            });
        }
        ds
    }

    fn rules(ds: &Dataset) -> Vec<(Rule, Option<usize>)> {
        check_tracks(ds).iter().map(|i| (i.rule, i.line)).collect()
    }

    /// Track 1 walks right by `speed` px per frame.
    fn walk(n: usize, speed: f64) -> Vec<Vec<(i64, i64, f64)>> {
        (0..n)
            .map(|f| vec![(1, 1, 100.0 + speed * f as f64)])
            .collect()
    }

    fn refs(frames: &[Vec<(i64, i64, f64)>]) -> Vec<&[(i64, i64, f64)]> {
        frames.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn smooth_tracks_pass() {
        for speed in [0.0, 2.0, 15.0, 40.0] {
            let frames = walk(30, speed);
            assert_eq!(rules(&video(&refs(&frames))), vec![], "speed {speed}");
        }
    }

    #[test]
    fn two_boxes_of_one_track_in_a_frame() {
        let mut frames = walk(5, 2.0);
        frames[2].push((1, 1, 500.0));
        let found = check_tracks(&video(&refs(&frames)));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rule, Rule::RepeatedTrackId);
        assert_eq!(found[0].line, Some(4));
        assert_eq!(
            found[0].message,
            "track 1 has another box in frame 3 (line 3); one id is one object"
        );
    }

    #[test]
    fn class_change_is_reported_once() {
        let mut frames = walk(6, 2.0);
        for f in &mut frames[3..] {
            f[0].1 = 3;
        }
        frames[5][0].1 = 1;
        let found = check_tracks(&video(&refs(&frames)));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rule, Rule::TrackClassChange);
        assert_eq!(found[0].line, Some(4));
        assert_eq!(
            found[0].message,
            "track 1 is `pedestrian` up to frame 3 and `car` in frame 4 (`pedestrian` in 4, `car` in 2 frames)"
        );
    }

    #[test]
    fn id_taken_by_another_object() {
        // From frame 11 the id follows somebody 300 px to the right.
        let mut frames = walk(20, 2.0);
        for f in &mut frames[10..] {
            f[0].2 += 300.0;
        }
        let found = check_tracks(&video(&refs(&frames)));
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].rule, Rule::TrackJump);
        assert_eq!(found[0].line, Some(11));
        assert_eq!(found[0].other, Some(9));
        assert!(
            found[0]
                .message
                .starts_with("track 1 moves 302 px between frames 10 and 11, 10.7 times its size"),
            "{}",
            found[0].message
        );
    }

    #[test]
    fn one_box_out_of_place_is_one_issue() {
        let mut frames = walk(20, 2.0);
        frames[10][0].2 += 300.0;
        let found = rules(&video(&refs(&frames)));
        assert_eq!(found, vec![(Rule::TrackJump, Some(11))]);
    }

    #[test]
    fn size_typo() {
        let mut ds = video(&refs(&walk(20, 2.0)));
        let b = &mut ds.items[10].annotations[0].bbox;
        *b = BBox::from_xywh(b.x0, b.y0, 80.0, 160.0);
        let found = check_tracks(&ds);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0]
                .message
                .starts_with("track 1 moves 68 px and grows 4 times between frames 10 and 11"),
            "{}",
            found[0].message
        );
    }

    #[test]
    fn a_fast_object_is_not_a_jump() {
        // 60 px a frame, three times its size, all the way.
        let frames = walk(20, 60.0);
        assert_eq!(rules(&video(&refs(&frames))), vec![]);
    }

    #[test]
    fn coming_back_after_a_long_gap_is_not_a_jump() {
        let mut frames = walk(40, 2.0);
        for f in &mut frames[10..25] {
            f.clear();
        }
        for f in &mut frames[25..] {
            f[0].2 += 400.0;
        }
        assert_eq!(rules(&video(&refs(&frames))), vec![]);
    }

    #[test]
    fn tracks_of_other_videos_are_apart() {
        let mut ds = video(&refs(&walk(4, 2.0)));
        let mut other = ds.items[1].clone();
        other.frame = Some(Frame {
            sequence: String::from("w"),
            number: 2,
        });
        ds.items.push(other);
        assert_eq!(rules(&ds), vec![]);
    }

    #[test]
    fn short_track_gap_is_reported() {
        let mut frames = walk(10, 2.0);
        frames[4].clear();
        frames[5].clear();
        let ds = video(&refs(&frames));
        assert_eq!(rules(&ds), vec![(Rule::TrackGap, Some(5))]);
    }

    #[test]
    fn long_gap_and_missing_video_frame_are_not_track_gaps() {
        let mut frames = walk(12, 2.0);
        for f in &mut frames[4..8] {
            f.clear();
        }
        let ds = video(&refs(&frames));
        assert_eq!(rules(&ds), vec![]);

        let mut ds_dropped = video(&refs(&walk(10, 2.0)));
        ds_dropped.items.remove(4);
        assert_eq!(rules(&ds_dropped), vec![]);
    }

    #[test]
    fn frames_without_labels_are_not_gaps() {
        // Every second frame is labelled.
        let mut frames = walk(20, 2.0);
        for f in frames.iter_mut().skip(1).step_by(2) {
            f.clear();
        }
        assert_eq!(rules(&video(&refs(&frames))), vec![]);
        // One labelled frame in which the track has no box, and another has.
        frames[8] = vec![(2, 1, 400.0)];
        frames[10].push((2, 1, 400.0));
        assert_eq!(
            rules(&video(&refs(&frames))),
            vec![(Rule::TrackGap, Some(6))]
        );
    }

    #[test]
    fn cvat_outside_gap_is_not_reported() {
        let mut frames = walk(10, 2.0);
        frames[4].clear();
        let mut ds = video(&refs(&frames));
        ds.track_outside.insert((String::from("v"), 1, 5));
        assert_eq!(rules(&ds), vec![]);
    }
}
