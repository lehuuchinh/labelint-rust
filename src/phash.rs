//! Perceptual hashing for duplicate and leakage detection.
//!
//! Each image is reduced to a 64-bit difference hash (dHash): the image is
//! shrunk to 9x8 grey pixels and every bit says whether a pixel is brighter
//! than its right neighbour. Re-encoded, resized or slightly recolored copies
//! of an image get hashes that differ in only a few bits.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use crate::model::Dataset;
use crate::rules::{Issue, Rule};

/// Computes the 64-bit difference hash of the image at `path`.
pub fn dhash(path: &Path) -> Result<u64, image::ImageError> {
    Ok(fingerprint_of(&decode(path)?).hash)
}

/// Decodes the image at `path`, guessing the format from its content.
pub(crate) fn decode(path: &Path) -> Result<image::DynamicImage, image::ImageError> {
    image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()
}

/// Two neighbouring thumbnail pixels this close are a tie: the hash bit they
/// produce says nothing about the picture.
const TIE: u8 = 2;
/// A 64-bit hash with this many ties or more is weak (35% of its bits).
const WEAK_TIES: u32 = 23;

/// What [`find_duplicates`] keeps of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fingerprint {
    /// 9x8 difference hash, used to find candidate pairs.
    hash: u64,
    /// 17x16 difference hash, used to confirm pairs of weak hashes.
    fine: [u64; 4],
    /// Large flat areas (black scan backgrounds, blank paper, sky) make many
    /// bits ties, which agree between any two such images: brain scans of
    /// different patients can get the same 64-bit hash. Pairs involving a
    /// weak hash must also match on the fine hash.
    weak: bool,
}

fn fingerprint_of(img: &image::DynamicImage) -> Fingerprint {
    let small = img.thumbnail_exact(9, 8).to_luma8();
    let mut hash = 0u64;
    let mut ties = 0;
    for y in 0..8 {
        for x in 0..8 {
            let left = small.get_pixel(x, y)[0];
            let right = small.get_pixel(x + 1, y)[0];
            hash = (hash << 1) | u64::from(left > right);
            ties += u32::from(left.abs_diff(right) <= TIE);
        }
    }
    let big = img.thumbnail_exact(17, 16).to_luma8();
    let mut fine = [0u64; 4];
    for y in 0..16 {
        for x in 0..16 {
            let bit = u64::from(big.get_pixel(x, y)[0] > big.get_pixel(x + 1, y)[0]);
            let word = &mut fine[(y / 4) as usize];
            *word = (*word << 1) | bit;
        }
    }
    Fingerprint {
        hash,
        fine,
        weak: ties >= WEAK_TIES,
    }
}

/// Whether a pair found on the 64-bit hash holds: always for two informative
/// hashes, and only with at most `2 * max_dist` of the 256 fine bits apart
/// when either hash is weak.
fn confirmed(a: &Fingerprint, b: &Fingerprint, max_dist: u32) -> bool {
    if !a.weak && !b.weak {
        return true;
    }
    let fine: u32 = a
        .fine
        .iter()
        .zip(&b.fine)
        .map(|(x, y)| (x ^ y).count_ones())
        .sum();
    fine <= 2 * max_dist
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

/// Decodes and fingerprints every distinct image file of `ds` in parallel.
/// Returns each item index with its fingerprint or decode error.
fn fingerprint_all(ds: &Dataset) -> Vec<(usize, Result<Fingerprint, String>)> {
    let mut seen = HashSet::new();
    let candidates: Vec<usize> = ds
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.image_exists && seen.insert(&item.image_path))
        .map(|(i, _)| i)
        .collect();
    candidates
        .par_iter()
        .map(|&i| {
            let found = decode(&ds.items[i].image_path).map(|img| fingerprint_of(&img));
            (i, found.map_err(|e| e.to_string()))
        })
        .collect()
}

/// Pairs of items whose images are near-duplicates, judged exactly as
/// [`find_duplicates`] judges them: within `max_dist` bits, confirmed on the
/// fine hash for flat images. Items that share an image file are paired too.
/// Unreadable images are left out.
///
/// Joining these pairs transitively groups the frames of one clip, which is
/// what a split needs: no frame of the clip may end up on the other side.
pub fn near_duplicate_links(ds: &Dataset, max_dist: u32) -> Vec<(usize, usize)> {
    let mut links = Vec::new();
    let mut first: HashMap<&std::path::PathBuf, usize> = HashMap::new();
    for (i, item) in ds
        .items
        .iter()
        .enumerate()
        .filter(|(_, it)| it.image_exists)
    {
        match first.entry(&item.image_path) {
            Entry::Occupied(e) => links.push((*e.get(), i)),
            Entry::Vacant(e) => {
                e.insert(i);
            }
        }
    }
    let found: Vec<(usize, Fingerprint)> = fingerprint_all(ds)
        .into_iter()
        .filter_map(|(i, r)| r.ok().map(|f| (i, f)))
        .collect();
    let hashes: Vec<u64> = found.iter().map(|(_, f)| f.hash).collect();
    for (a, b, _) in near_duplicate_pairs(&hashes, max_dist) {
        if confirmed(&found[a].1, &found[b].1, max_dist) {
            links.push((found[a].0, found[b].0));
        }
    }
    links
}

/// Hashes every image of `ds` and reports duplicates and split leakage.
///
/// When `probed` is true, images whose header could not be read were already
/// reported, so only decode failures of readable headers are reported here.
pub fn find_duplicates(ds: &Dataset, max_dist: u32, probed: bool) -> Vec<Issue> {
    let results = fingerprint_all(ds);
    let mut issues = Vec::new();
    let mut owners = Vec::new();
    let mut prints = Vec::new();
    for (i, result) in results {
        match result {
            Ok(f) => {
                owners.push(i);
                prints.push(f);
            }
            Err(e) => {
                let item = &ds.items[i];
                if !probed || item.actual_size.is_some() {
                    let message = if crate::lint::is_lfs_pointer(&item.image_path) {
                        String::from(crate::lint::LFS_POINTER)
                    } else {
                        format!("cannot decode image: {e}")
                    };
                    issues.push(
                        Issue::new(Rule::CorruptImage, message)
                            .file(item.image_display())
                            .on(i),
                    );
                }
            }
        }
    }

    let hashes: Vec<u64> = prints.iter().map(|f| f.hash).collect();
    let splits: Vec<&str> = owners.iter().map(|&i| ds.items[i].split.as_str()).collect();
    let holds = |a: usize, b: usize| confirmed(&prints[a], &prints[b], max_dist);
    for (k, found) in matches(&hashes, &splits, max_dist, holds)
        .into_iter()
        .enumerate()
    {
        let Some(m) = found else { continue };
        let item = &ds.items[owners[k]];
        let other = &ds.items[owners[m.other]];
        let what = if m.dist == 0 {
            "visually identical to"
        } else {
            "a near-duplicate of"
        };
        let dist = m.dist;
        let issue = if m.leak {
            Issue::new(
                Rule::SplitLeakage,
                format!(
                    "image in split `{}` is {what} `{}` in split `{}` (hash distance {dist})",
                    item.split,
                    other.image_display(),
                    other.split
                ),
            )
        } else {
            Issue::new(
                Rule::DuplicateImage,
                format!(
                    "image is {what} `{}` (hash distance {dist})",
                    other.image_display()
                ),
            )
        };
        issues.push(
            issue
                .file(item.image_display())
                .on(owners[k])
                .other(owners[m.other]),
        );
    }
    issues
}

/// The image another one is reported against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Match {
    /// Index of the earlier image.
    other: usize,
    /// Hamming distance between the two hashes, at most `max_dist`.
    dist: u32,
    /// The two images are in different splits.
    leak: bool,
}

/// For every hash, the earlier hash it duplicates, if any.
///
/// "Earlier" puts train splits first, then val, then the rest, then load
/// order, so it is the val or test copy of a train image that gets reported.
/// A match in another split (leakage) wins over one in the same split, then
/// the closest one wins. Only direct pairs count: a chain of small steps
/// (consecutive video frames or scan slices, A~B and B~C) never makes A and C
/// duplicates of each other. `holds` can veto a pair (see [`confirmed`]).
fn matches(
    hashes: &[u64],
    splits: &[&str],
    max_dist: u32,
    holds: impl Fn(usize, usize) -> bool,
) -> Vec<Option<Match>> {
    let rank = |k: usize| {
        let split = splits[k];
        let tier: u8 = if split.contains("train") {
            0
        } else if split.contains("val") {
            1
        } else {
            2
        };
        (tier, k)
    };
    let key = |m: &Match| (!m.leak, m.dist, rank(m.other));
    let mut best: Vec<Option<Match>> = vec![None; hashes.len()];
    for (a, b, dist) in near_duplicate_pairs(hashes, max_dist) {
        if !holds(a, b) {
            continue;
        }
        let (early, late) = if rank(a) < rank(b) { (a, b) } else { (b, a) };
        let found = Match {
            other: early,
            dist,
            leak: splits[early] != splits[late],
        };
        if best[late].as_ref().is_none_or(|cur| key(&found) < key(cur)) {
            best[late] = Some(found);
        }
    }
    best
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

    fn m(other: usize, dist: u32, leak: bool) -> Option<Match> {
        Some(Match { other, dist, leak })
    }

    fn any(_: usize, _: usize) -> bool {
        true
    }

    #[test]
    fn chains_of_near_duplicates_are_judged_pair_by_pair() {
        // A~B and B~C are 4 bits apart, A and C are 8 bits apart: C is a
        // near-duplicate of B, never of A, and no reported distance exceeds 4.
        let hashes = [0, 0b1111, 0b1111_1111];
        let found = matches(&hashes, &["train"; 3], 4, any);
        assert_eq!(found, vec![None, m(0, 4, false), m(1, 4, false)]);

        // Far apart in both splits: nothing at all.
        let found = matches(&[0, 0b1111_1111], &["train", "val"], 4, any);
        assert_eq!(found, vec![None, None]);
    }

    #[test]
    fn the_copy_outside_train_is_reported_and_leakage_wins() {
        // Three identical images: the train one is the original, and the
        // second val copy is reported as leakage, not as a duplicate of the
        // first val copy.
        let found = matches(&[7, 7, 7], &["val", "train", "val"], 4, any);
        assert_eq!(found, vec![m(1, 0, true), None, m(1, 0, true)]);

        // Inside one split, every copy points at the first one.
        let found = matches(&[7, 7, 7], &["train"; 3], 0, any);
        assert_eq!(found, vec![None, m(0, 0, false), m(0, 0, false)]);

        // val before test when no train copy exists.
        let found = matches(&[7, 7], &["test", "val"], 0, any);
        assert_eq!(found, vec![m(1, 0, true), None]);
    }

    #[test]
    fn a_vetoed_pair_is_not_reported() {
        let found = matches(&[7, 7, 7], &["train", "val", "val"], 0, |a, b| {
            (a, b) != (0, 1)
        });
        // The first val copy no longer matches the train image, and its other
        // copy comes after it; the second val copy still leaks.
        assert_eq!(found, vec![None, None, m(0, 0, true)]);
    }

    /// A black square image with a white `w` x `h` block at (`x`, `y`): the
    /// shape of a scan, mostly flat background.
    fn scan(x: u32, y: u32, w: u32, h: u32) -> image::DynamicImage {
        let img = image::GrayImage::from_fn(144, 128, |px, py| {
            let inside = (x..x + w).contains(&px) && (y..y + h).contains(&py);
            image::Luma([if inside { 200 } else { 0 }])
        });
        image::DynamicImage::ImageLuma8(img)
    }

    #[test]
    fn flat_images_are_weak_and_need_the_fine_hash() {
        // Two different "scans": the coarse hashes agree because the black
        // background makes most bits ties, but the fine hashes do not.
        let a = fingerprint_of(&scan(48, 40, 48, 48));
        let b = fingerprint_of(&scan(48, 40, 40, 48));
        assert!(a.weak && b.weak);
        assert!((a.hash ^ b.hash).count_ones() <= 4);
        assert!(!confirmed(&a, &b, 4));
        // An exact copy is still a duplicate.
        assert!(confirmed(&a, &a, 4));

        // A picture without flat areas is not weak, so its pairs need no
        // confirmation.
        let busy = image::GrayImage::from_fn(144, 128, |x, y| {
            image::Luma([(x * 200 / 144 + y * 50 / 128) as u8])
        });
        let busy = fingerprint_of(&image::DynamicImage::ImageLuma8(busy));
        assert!(!busy.weak);
        assert!(confirmed(&busy, &busy, 0));
    }
}
