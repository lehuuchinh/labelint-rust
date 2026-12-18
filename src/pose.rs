//! Pose datasets: keypoint names and `flip_idx`.
//!
//! A left-right flip mirrors the picture, so after a flip the left eye is
//! where the right eye was. Ultralytics swaps the keypoints with `flip_idx`
//! from data.yaml: point `i` of a flipped object is point `flip_idx[i]` of the
//! original. A mirror swaps points in pairs, so `flip_idx` must pair every
//! point with its mirror twin (or with itself, for a point on the middle line
//! such as the nose).

use std::collections::HashMap;

/// The name of the mirror twin of keypoint `name`: the words `left` and
/// `right` of the name swapped (`left_eye` gives `right_eye`), in any case.
/// `None` when the name has neither word.
pub(crate) fn mirror_name(name: &str) -> Option<String> {
    let mut out = String::with_capacity(name.len() + 1);
    let mut swapped = false;
    let mut rest = name;
    while !rest.is_empty() {
        let end = rest
            .find(|c: char| !c.is_alphanumeric())
            .unwrap_or(rest.len());
        let (word, tail) = rest.split_at(end);
        let twin = match word.to_ascii_lowercase().as_str() {
            "left" => Some("right"),
            "right" => Some("left"),
            _ => None,
        };
        match twin {
            Some(t) => {
                out.push_str(&same_case(word, t));
                swapped = true;
            }
            None => out.push_str(word),
        }
        let gap = tail.find(char::is_alphanumeric).unwrap_or(tail.len());
        out.push_str(&tail[..gap]);
        rest = &tail[gap..];
    }
    swapped.then_some(out)
}

/// `twin` written in the case of `word`: `LEFT` gives `RIGHT`, `Left` gives `Right`.
fn same_case(word: &str, twin: &str) -> String {
    if word.chars().all(|c| c.is_ascii_uppercase()) {
        twin.to_ascii_uppercase()
    } else if word.starts_with(|c: char| c.is_ascii_uppercase()) {
        let mut s = twin.to_string();
        s[..1].make_ascii_uppercase();
        s
    } else {
        twin.to_string()
    }
}

/// The `flip_idx` the keypoint names call for: each left point paired with
/// its right twin and the others with themselves. `None` when no name has a
/// twin, or when a left point has no right one in the list.
pub(crate) fn flip_idx_from_names(names: &[String]) -> Option<Vec<usize>> {
    let index: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut swapped = false;
    let idx = names
        .iter()
        .enumerate()
        .map(|(i, n)| match mirror_name(n) {
            Some(twin) => {
                swapped = true;
                index.get(twin.as_str()).copied()
            }
            None => Some(i),
        })
        .collect::<Option<Vec<usize>>>()?;
    swapped.then_some(idx)
}

/// What is wrong with `flip` as the `flip_idx` of a pose dataset with
/// `points` keypoints, or `None` when nothing is. `names` holds the keypoint
/// names of each class that has them.
///
/// Ultralytics refuses to train when the length is wrong, and stops at the
/// first flipped image when an entry is not a keypoint. Entries that do not
/// pair the points, or pair a point with another than its mirror twin, give
/// no error: flipped images are trained with keypoints in the wrong places.
pub(crate) fn flip_idx_problem(
    flip: &[i64],
    points: usize,
    names: &[Vec<String>],
) -> Option<String> {
    if flip.len() != points {
        return Some(format!(
            "has {} entries, but `kpt_shape` gives {points} keypoints; Ultralytics refuses to train",
            flip.len()
        ));
    }
    if let Some((i, v)) = flip
        .iter()
        .enumerate()
        .find(|&(_, &v)| usize::try_from(v).map_or(true, |v| v >= points))
    {
        return Some(format!(
            "has {v} at position {i}, but the keypoints are numbered 0 to {}; Ultralytics stops at the first image it flips",
            points - 1
        ));
    }
    let flip: Vec<usize> = flip.iter().map(|&v| v as usize).collect();
    let named = names.iter().find(|n| n.len() == points);
    let point = |i: usize| match named {
        Some(n) => format!("`{}` ({i})", n[i]),
        None => format!("keypoint {i}"),
    };
    let should = named
        .and_then(|n| flip_idx_from_names(n))
        .map(|f| {
            let list: Vec<String> = f.iter().map(usize::to_string).collect();
            format!(
                "; from the keypoint names, it should be `[{}]`",
                list.join(", ")
            )
        })
        .unwrap_or_default();
    // A mirror swaps points in pairs: flipping twice gives the object back.
    if let Some(a) = (0..points).find(|&a| flip[flip[a]] != a) {
        let b = flip[a];
        let back = if flip[b] == b {
            String::from("with itself")
        } else {
            format!("with {}", point(flip[b]))
        };
        return Some(format!(
            "pairs {} with {}, but {} {back}: a flip swaps keypoints in pairs, so Ultralytics trains flipped images with keypoints in the wrong places{should}",
            point(a),
            point(b),
            point(b)
        ));
    }
    for names in names.iter().filter(|n| n.len() == points) {
        let index: HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        for (a, name) in names.iter().enumerate() {
            let Some(twin) = mirror_name(name).and_then(|t| index.get(t.as_str()).copied()) else {
                continue;
            };
            if flip[a] != twin {
                let to = if flip[a] == a {
                    String::from("itself")
                } else {
                    format!("`{}` ({})", names[flip[a]], flip[a])
                };
                return Some(format!(
                    "pairs `{name}` ({a}) with {to}, but its mirror twin is `{}` ({twin}), so Ultralytics trains flipped images with keypoints in the wrong places{should}",
                    names[twin]
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn mirror_names() {
        assert_eq!(mirror_name("left_eye").as_deref(), Some("right_eye"));
        assert_eq!(
            mirror_name("front_right_paw").as_deref(),
            Some("front_left_paw")
        );
        assert_eq!(mirror_name("Left Hand").as_deref(), Some("Right Hand"));
        assert_eq!(mirror_name("RIGHT-KNEE").as_deref(), Some("LEFT-KNEE"));
        assert_eq!(mirror_name("nose"), None);
        // Only whole words: "upright" has no twin.
        assert_eq!(mirror_name("upright_post"), None);
    }

    #[test]
    fn flip_idx_swaps_left_and_right() {
        let n = names(&["nose", "left_eye", "right_eye", "left_ear", "right_ear"]);
        assert_eq!(flip_idx_from_names(&n), Some(vec![0, 2, 1, 4, 3]));
        assert_eq!(flip_idx_from_names(&names(&["a", "b"])), None);
        // A left point without a right one gives no flip_idx.
        assert_eq!(flip_idx_from_names(&names(&["left_hand"])), None);
    }

    #[test]
    fn good_flip_idx_passes() {
        let n = names(&["nose", "left_eye", "right_eye"]);
        assert_eq!(
            flip_idx_problem(&[0, 2, 1], 3, std::slice::from_ref(&n)),
            None
        );
        assert_eq!(flip_idx_problem(&[0, 2, 1], 3, &[]), None);
        // Points without left and right may stay in place.
        let hand = names(&["wrist", "thumb", "index"]);
        assert_eq!(flip_idx_problem(&[0, 1, 2], 3, &[hand]), None);
    }

    #[test]
    fn flip_idx_problems() {
        let n = names(&["nose", "left_eye", "right_eye"]);
        let found = |flip: &[i64]| flip_idx_problem(flip, 3, std::slice::from_ref(&n)).unwrap();
        assert!(found(&[0, 2]).starts_with("has 2 entries, but `kpt_shape` gives 3"));
        assert!(found(&[0, 3, 1]).starts_with("has 3 at position 1"));
        assert!(found(&[0, -1, 1]).starts_with("has -1 at position 1"));
        let not_paired = found(&[1, 2, 0]);
        assert!(
            not_paired.starts_with(
                "pairs `nose` (0) with `left_eye` (1), but `left_eye` (1) with `right_eye` (2)"
            ),
            "{not_paired}"
        );
        assert!(
            not_paired.ends_with("it should be `[0, 2, 1]`"),
            "{not_paired}"
        );
        let doubled = found(&[0, 2, 2]);
        assert!(
            doubled.starts_with(
                "pairs `left_eye` (1) with `right_eye` (2), but `right_eye` (2) with itself"
            ),
            "{doubled}"
        );
        // Pairs that are pairs, but not of mirror twins.
        let kept = found(&[0, 1, 2]);
        assert!(
            kept.starts_with(
                "pairs `left_eye` (1) with itself, but its mirror twin is `right_eye` (2)"
            ),
            "{kept}"
        );
        let n = names(&["left_eye", "right_eye", "left_ear", "right_ear"]);
        let crossed = flip_idx_problem(&[2, 3, 0, 1], 4, &[n]).unwrap();
        assert!(
            crossed.starts_with(
                "pairs `left_eye` (0) with `left_ear` (2), but its mirror twin is `right_eye` (1)"
            ),
            "{crossed}"
        );
        // Without names, a pairing is all that can be checked.
        assert!(
            flip_idx_problem(&[1, 2, 0], 3, &[])
                .unwrap()
                .starts_with("pairs keypoint 0 with keypoint 1")
        );
    }
}
