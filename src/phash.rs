//! Perceptual hashing for duplicate and leakage detection.
//!
//! Each image is reduced to a 64-bit difference hash (dHash): the image is
//! shrunk to 9x8 grey pixels and every bit says whether a pixel is brighter
//! than its right neighbour. Re-encoded, resized or slightly recolored copies
//! of an image get hashes that differ in only a few bits.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use crate::model::Dataset;
use crate::rules::{Issue, Rule};

/// Computes the 64-bit difference hash of the image at `path`.
pub fn dhash(path: &Path) -> Result<u64, image::ImageError> {
    let img = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?;
    let small = img.thumbnail_exact(9, 8).to_luma8();
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            let left = small.get_pixel(x, y)[0];
            let right = small.get_pixel(x + 1, y)[0];
            hash = (hash << 1) | u64::from(left > right);
        }
    }
    Ok(hash)
}

/// Finds all pairs `(i, j, distance)` with `i < j` whose hashes differ in at
/// most `max_dist` bits.
///
/// Uses multi-index hashing: the hash is cut into `max_dist + 1` chunks, and
/// two hashes within `max_dist` bits must agree exactly on at least one chunk,
/// so only hashes sharing a chunk value are compared.
pub fn near_duplicate_pairs(hashes: &[u64], max_dist: u32) -> Vec<(usize, usize, u32)> {
    let chunks = (max_dist as usize + 1).min(64);
    let mut pairs = HashSet::new();
    for c in 0..chunks {
        let start = c * 64 / chunks;
        let end = (c + 1) * 64 / chunks;
        let width = end - start;
        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
        for (i, h) in hashes.iter().enumerate() {
            buckets.entry((h >> start) & mask).or_default().push(i);
        }
        for members in buckets.values() {
            for (a, &i) in members.iter().enumerate() {
                for &j in &members[a + 1..] {
                    if (hashes[i] ^ hashes[j]).count_ones() <= max_dist {
                        pairs.insert((i, j));
                    }
                }
            }
        }
    }
    let mut out: Vec<(usize, usize, u32)> = pairs
        .into_iter()
        .map(|(i, j)| (i, j, (hashes[i] ^ hashes[j]).count_ones()))
        .collect();
    out.sort_unstable();
    out
}

/// Hashes every image of `ds` and reports duplicates and split leakage.
///
/// When `probed` is true, images whose header could not be read were already
/// reported, so only decode failures of readable headers are reported here.
pub fn find_duplicates(ds: &Dataset, max_dist: u32, probed: bool) -> Vec<Issue> {
    // One entry per distinct image file.
    let mut seen = HashSet::new();
    let candidates: Vec<usize> = ds
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.image_exists && seen.insert(&item.image_path))
        .map(|(i, _)| i)
        .collect();

    let hashing = crate::lint::Progress::new("hashing images", candidates.len());
    let results: Vec<(usize, Result<u64, String>)> = candidates
        .par_iter()
        .map(|&i| {
            hashing.step();
            (i, dhash(&ds.items[i].image_path).map_err(|e| e.to_string()))
        })
        .collect();
    hashing.finish();

    let mut issues = Vec::new();
    let mut owners = Vec::new();
    let mut hashes = Vec::new();
    for (i, result) in results {
        match result {
            Ok(h) => {
                owners.push(i);
                hashes.push(h);
            }
            Err(e) => {
                let item = &ds.items[i];
                if !probed || item.actual_size.is_some() {
                    issues.push(
                        Issue::new(Rule::CorruptImage, format!("cannot decode image: {e}"))
                            .file(item.image_display()),
                    );
                }
            }
        }
    }

    for cluster in clusters(hashes.len(), &near_duplicate_pairs(&hashes, max_dist)) {
        let members: Vec<usize> = cluster.iter().map(|&k| owners[k]).collect();
        let rep_pos = members
            .iter()
            .position(|&m| ds.items[m].split.contains("train"))
            .unwrap_or(0);
        let rep = members[rep_pos];
        let rep_item = &ds.items[rep];
        for (pos, &m) in members.iter().enumerate() {
            if pos == rep_pos {
                continue;
            }
            let item = &ds.items[m];
            let dist = (hashes[cluster[pos]] ^ hashes[cluster[rep_pos]]).count_ones();
            let what = if dist == 0 {
                String::from("visually identical to")
            } else {
                String::from("a near-duplicate of")
            };
            let issue = if item.split != rep_item.split {
                Issue::new(
                    Rule::SplitLeakage,
                    format!(
                        "image in split `{}` is {what} `{}` in split `{}` (hash distance {dist})",
                        item.split,
                        rep_item.image_display(),
                        rep_item.split
                    ),
                )
            } else {
                Issue::new(
                    Rule::DuplicateImage,
                    format!(
                        "image is {what} `{}` (hash distance {dist})",
                        rep_item.image_display()
                    ),
                )
            };
            issues.push(issue.file(item.image_display()));
        }
    }
    issues
}

/// Groups `0..n` into connected components of `pairs`; singletons are dropped.
fn clusters(n: usize, pairs: &[(usize, usize, u32)]) -> Vec<Vec<usize>> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b, _) in pairs {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for x in 0..n {
        let r = find(&mut parent, x);
        groups.entry(r).or_default().push(x);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_pairs_within_distance() {
        let hashes = [0u64, 0b111, u64::MAX, 0b1, u64::MAX ^ 0b11];
        let pairs = near_duplicate_pairs(&hashes, 3);
        assert_eq!(pairs, vec![(0, 1, 3), (0, 3, 1), (1, 3, 2), (2, 4, 2)]);
    }

    #[test]
    fn matches_brute_force() {
        // Deterministic pseudo-random hashes with some planted near-duplicates.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut hashes: Vec<u64> = (0..300).map(|_| next()).collect();
        for k in 0..50 {
            let flipped = hashes[k] ^ (1 << (k % 64)) ^ (1 << ((k * 7) % 64));
            hashes.push(flipped);
        }
        for max in [0, 2, 5] {
            let mut brute = Vec::new();
            for i in 0..hashes.len() {
                for j in i + 1..hashes.len() {
                    let d = (hashes[i] ^ hashes[j]).count_ones();
                    if d <= max {
                        brute.push((i, j, d));
                    }
                }
            }
            assert_eq!(near_duplicate_pairs(&hashes, max), brute, "max_dist {max}");
        }
    }

    #[test]
    fn clusters_are_connected_components() {
        let pairs = [(0, 1, 0), (1, 2, 0), (4, 5, 1)];
        assert_eq!(clusters(6, &pairs), vec![vec![0, 1, 2], vec![4, 5]]);
    }
}
