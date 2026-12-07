//! Perceptual hashing for duplicate and leakage detection.
//!
//! Each image gets a 64-bit difference hash (dHash): shrunk to 9x8 grey
//! pixels, every bit says whether a pixel is brighter than its right
//! neighbour. Re-encoded, resized or recoloured copies of an image get hashes
//! that differ in only a few bits. The image is also hashed turned each of the
//! eight ways quarter turns and mirroring allow, so that copies an
//! augmentation step rotated or flipped are found too.
//!
//! A close hash only makes two images candidates: low-texture surfaces
//! (concrete, cracks), black corners left by rotation and dark scan
//! backgrounds give unrelated images close hashes. Every pair is confirmed on
//! the pixels of the middle of the image (its central half, where such frames
//! are rarest): their grey levels and their fine detail must both correlate.
//!
//! Exports from Roboflow name each copy of a source image
//! `<source>.rf.<hash>.<ext>`. Copies of one source in different splits are
//! compared once more with small rotations as well, because augmentation also
//! tilts images by a few degrees, which no hash survives.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use image::GrayImage;
use rayon::prelude::*;

use crate::model::Dataset;
use crate::rules::{Issue, Rule};

/// Computes the 64-bit difference hash of the image at `path`, as stored.
pub fn dhash(path: &Path) -> Result<u64, image::ImageError> {
    Ok(fingerprint_of(&decode(path)?, false).hashes[0])
}

/// Decodes the image at `path`, guessing the format from its content.
pub(crate) fn decode(path: &Path) -> Result<image::DynamicImage, image::ImageError> {
    image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()
}

/// Side of the grey thumbnail that hashes and pixel checks are made from.
const GRID: u32 = 64;
/// Side of the grey thumbnail whose middle confirms a pair.
const PIX: u32 = 32;
/// Side of the middles compared: the central half of the image, PIX / 2
/// pixels for grey levels and GRID / 2 for fine detail.
const MID: u32 = PIX / 2;
/// See [`MID`].
const DETAIL: u32 = GRID / 2;
/// A pair found without turning counts as a copy when the grey levels of the
/// middles correlate at least this well, and their fine detail (each pixel of
/// the GRID thumbnail minus the mean of its 5x5 neighbourhood) at least
/// [`MIN_DETAIL`]. Measured on Roboflow exports, where file names tell copies
/// apart: this kept 335 of 371 real pairs in carparts-seg and rejected all
/// 1,143 different-photo pairs in crack-seg.
const MIN_CORRELATION: f64 = 0.92;
/// See [`MIN_CORRELATION`].
const MIN_DETAIL: f64 = 0.4;
/// The same for a pair found by turning one image: trying eight turns finds
/// eight times the chance matches, so the bar is higher.
const MIN_TURNED_CORRELATION: f64 = 0.95;
/// See [`MIN_TURNED_CORRELATION`].
const MIN_TURNED_DETAIL: f64 = 0.5;
/// Frames of one scene taken seconds apart are not copies: what moved changes
/// their fine detail. They still belong in one split, so `split` keeps two
/// images with close hashes together when the grey levels of their middles
/// correlate at least this well. On KITTI, splits made with the copy test
/// alone left 57 pairs of such frames on both sides.
///
/// Scans on a black background (MRI, X-ray) share their outline, so different
/// patients pass this test and chain into one group that holds most of the
/// dataset. Images with half or more of their PIX x PIX thumbnail at or below
/// [`DARK`] are only grouped as copies.
const MIN_SCENE_CORRELATION: f64 = 0.8;
/// See [`MIN_SCENE_CORRELATION`].
const DARK: u8 = 20;
/// Copies of one Roboflow source in different splits count as leaked when the
/// centres of their thumbnails correlate at least this well at the best turn
/// and tilt. Different photos that share a source name stay below it.
const MIN_SOURCE_CORRELATION: f64 = 0.75;
/// Tilts tried for copies of one Roboflow source, in degrees.
const TILTS: [f64; 13] = [
    -30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0,
];

/// The eight ways to turn an image by quarter turns, with or without
/// mirroring it first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Turn {
    Same,
    Right,
    Half,
    Left,
    Mirror,
    MirrorRight,
    Upside,
    MirrorLeft,
}

const TURNS: [Turn; 8] = [
    Turn::Same,
    Turn::Right,
    Turn::Half,
    Turn::Left,
    Turn::Mirror,
    Turn::MirrorRight,
    Turn::Upside,
    Turn::MirrorLeft,
];

impl Turn {
    /// Where pixel (`x`, `y`) of a `w` x `h` image turned this way comes from.
    fn source(self, w: u32, h: u32, x: u32, y: u32) -> (u32, u32) {
        let (r, b) = (w - 1, h - 1);
        match self {
            Turn::Same => (x, y),
            Turn::Right => (y, b - x),
            Turn::Half => (r - x, b - y),
            Turn::Left => (r - y, x),
            Turn::Mirror => (r - x, y),
            Turn::MirrorRight => (r - y, b - x),
            Turn::Upside => (x, b - y),
            Turn::MirrorLeft => (y, x),
        }
    }

    /// Whether the turn swaps width and height.
    fn swaps_sides(self) -> bool {
        matches!(
            self,
            Turn::Right | Turn::Left | Turn::MirrorRight | Turn::MirrorLeft
        )
    }

    /// The turn that undoes this one.
    fn inverse(self) -> Turn {
        match self {
            Turn::Right => Turn::Left,
            Turn::Left => Turn::Right,
            other => other,
        }
    }

    /// How a copy was turned, for messages: empty for [`Turn::Same`].
    fn describe(self) -> &'static str {
        match self {
            Turn::Same => "",
            Turn::Right => "rotated 90\u{b0} clockwise",
            Turn::Half => "rotated 180\u{b0}",
            Turn::Left => "rotated 90\u{b0} counter-clockwise",
            Turn::Mirror => "mirrored",
            Turn::MirrorRight => "mirrored and rotated 90\u{b0} clockwise",
            Turn::Upside => "flipped upside down",
            Turn::MirrorLeft => "mirrored and rotated 90\u{b0} counter-clockwise",
        }
    }
}

/// `img` turned `turn`.
fn turned(img: &GrayImage, turn: Turn) -> GrayImage {
    let (w, h) = img.dimensions();
    let (tw, th) = if turn.swaps_sides() { (h, w) } else { (w, h) };
    GrayImage::from_fn(tw, th, |x, y| {
        let (sx, sy) = turn.source(w, h, x, y);
        *img.get_pixel(sx, sy)
    })
}

/// What [`find_duplicates`] keeps of an image.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fingerprint {
    /// 9x8 difference hash of the thumbnail turned each of [`TURNS`] ways.
    hashes: [u64; 8],
    /// Grey levels of the middle of the PIX x PIX thumbnail, row by row.
    middle: [u8; (MID * MID) as usize],
    /// Fine detail of the middle of the GRID thumbnail: each pixel minus the
    /// mean of its 5x5 neighbourhood, clamped to the i8 range.
    detail: [i8; (DETAIL * DETAIL) as usize],
    /// How many pixels of the PIX x PIX thumbnail are at or below [`DARK`].
    dark: u16,
    /// The GRID x GRID thumbnail, kept only for images that may have tilted
    /// copies in another split (see [`MIN_SOURCE_CORRELATION`]).
    grid: Option<GrayImage>,
}

fn fingerprint_of(img: &image::DynamicImage, keep_grid: bool) -> Fingerprint {
    // The hashes come from thumbnails of the image itself: shrinking the GRID
    // thumbnail again to 9x8 rounds twice, which moved copies 3 to 6 bits
    // further apart. Turning a thumbnail is the same as shrinking the turned
    // image, so one 9x8 and one 8x9 thumbnail give all eight hashes.
    let wide = img.thumbnail_exact(9, 8).to_luma8();
    let tall = img.thumbnail_exact(8, 9).to_luma8();
    let grid = img.thumbnail_exact(GRID, GRID).to_luma8();
    let mut hashes = [0u64; 8];
    for (k, turn) in TURNS.iter().enumerate() {
        let small = turned(if turn.swaps_sides() { &tall } else { &wide }, *turn);
        let mut hash = 0u64;
        for y in 0..8 {
            for x in 0..8 {
                let left = small.get_pixel(x, y)[0];
                let right = small.get_pixel(x + 1, y)[0];
                hash = (hash << 1) | u64::from(left > right);
            }
        }
        hashes[k] = hash;
    }
    let pixels = image::imageops::thumbnail(&grid, PIX, PIX);
    let dark = pixels.pixels().filter(|p| p[0] <= DARK).count() as u16;
    let mut middle = [0u8; (MID * MID) as usize];
    let offset = (PIX - MID) / 2;
    for y in 0..MID {
        for x in 0..MID {
            middle[(y * MID + x) as usize] = pixels.get_pixel(x + offset, y + offset)[0];
        }
    }
    let mut detail = [0i8; (DETAIL * DETAIL) as usize];
    let offset = (GRID - DETAIL) / 2;
    let at = |x: u32, y: u32| i32::from(grid.get_pixel(x, y)[0]);
    for y in 0..DETAIL {
        for x in 0..DETAIL {
            let (px, py) = (x + offset, y + offset);
            let mut sum = 0;
            for sy in py - 2..=py + 2 {
                for sx in px - 2..=px + 2 {
                    sum += at(sx, sy);
                }
            }
            let diff = (25 * at(px, py) - sum) as f64 / 25.0;
            detail[(y * DETAIL + x) as usize] = diff.round().clamp(-128.0, 127.0) as i8;
        }
    }
    Fingerprint {
        hashes,
        middle,
        detail,
        dark,
        grid: keep_grid.then_some(grid),
    }
}

/// Pearson correlation of two equally long sequences. Two flat ones
/// correlate fully when their levels are about the same, else not at all.
fn correlation<T: Copy + Into<f64>>(a: impl Iterator<Item = T>, b: impl Iterator<Item = T>) -> f64 {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.zip(b) {
        let (x, y): (f64, f64) = (x.into(), y.into());
        n += 1.0;
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    if n == 0.0 {
        return 0.0;
    }
    let va = n * saa - sa * sa;
    let vb = n * sbb - sb * sb;
    // Less spread than one grey level per pixel: a flat image.
    let flat = |v: f64| v < n * n;
    match (flat(va), flat(vb)) {
        (true, true) => {
            if (sa - sb).abs() / n <= 4.0 {
                1.0
            } else {
                0.0
            }
        }
        (true, false) | (false, true) => 0.0,
        (false, false) => (n * sab - sa * sb) / (va * vb).sqrt(),
    }
}

/// Whether image `a` turned `turn` has the pixels of image `b` as stored;
/// if so, the correlation of their middles.
fn pixel_match(a: &Fingerprint, b: &Fingerprint, turn: Turn) -> Option<f64> {
    let (min_grey, min_detail) = if turn == Turn::Same {
        (MIN_CORRELATION, MIN_DETAIL)
    } else {
        (MIN_TURNED_CORRELATION, MIN_TURNED_DETAIL)
    };
    let grey = grey_correlation(a, b, turn);
    if grey < min_grey {
        return None;
    }
    let from = |i: u32| {
        let (sx, sy) = turn.source(DETAIL, DETAIL, i % DETAIL, i / DETAIL);
        (sy * DETAIL + sx) as usize
    };
    let detail = correlation(
        (0..DETAIL * DETAIL).map(|i| f64::from(a.detail[from(i)])),
        b.detail.iter().map(|&d| f64::from(d)),
    );
    (detail >= min_detail).then_some(grey)
}

/// Correlation of the grey levels of the middles of `a` turned `turn` and `b`.
fn grey_correlation(a: &Fingerprint, b: &Fingerprint, turn: Turn) -> f64 {
    let from = |i: u32| {
        let (sx, sy) = turn.source(MID, MID, i % MID, i / MID);
        (sy * MID + sx) as usize
    };
    correlation(
        (0..MID * MID).map(|i| a.middle[from(i)]),
        b.middle.iter().copied(),
    )
}

/// The central half of a GRID thumbnail, row by row.
fn centre(img: &GrayImage) -> Vec<u8> {
    let quarter = GRID / 4;
    (quarter..GRID - quarter)
        .flat_map(|y| (quarter..GRID - quarter).map(move |x| img.get_pixel(x, y)[0]))
        .collect()
}

/// The centres of a GRID thumbnail turned every way and tilted by each of
/// [`TILTS`].
fn tilted_centres(a: &GrayImage) -> Vec<Vec<u8>> {
    TURNS
        .iter()
        .flat_map(|&turn| {
            let t = turned(a, turn);
            TILTS.iter().map(move |&tilt| centre(&tilted(&t, tilt)))
        })
        .collect()
}

/// The best correlation of the centre of `b` with any of `centres`.
fn tilted_match(centres: &[Vec<u8>], b: &GrayImage) -> f64 {
    let target = centre(b);
    centres
        .iter()
        .map(|c| correlation(c.iter().copied(), target.iter().copied()))
        .fold(f64::MIN, f64::max)
}

/// `img` rotated by `degrees` (clockwise) about its centre, bilinear.
fn tilted(img: &GrayImage, degrees: f64) -> GrayImage {
    if degrees == 0.0 {
        return img.clone();
    }
    let (w, h) = img.dimensions();
    let (cx, cy) = (f64::from(w - 1) / 2.0, f64::from(h - 1) / 2.0);
    let (sin, cos) = degrees.to_radians().sin_cos();
    GrayImage::from_fn(w, h, |x, y| {
        let (dx, dy) = (f64::from(x) - cx, f64::from(y) - cy);
        // Inverse rotation: where this output pixel comes from.
        let sx = cos * dx + sin * dy + cx;
        let sy = -sin * dx + cos * dy + cy;
        let x0 = sx.floor().clamp(0.0, f64::from(w - 1));
        let y0 = sy.floor().clamp(0.0, f64::from(h - 1));
        let (fx, fy) = ((sx - x0).clamp(0.0, 1.0), (sy - y0).clamp(0.0, 1.0));
        let px = |xx: f64, yy: f64| {
            let xi = xx.min(f64::from(w - 1)) as u32;
            let yi = yy.min(f64::from(h - 1)) as u32;
            f64::from(img.get_pixel(xi, yi)[0])
        };
        let v = px(x0, y0) * (1.0 - fx) * (1.0 - fy)
            + px(x0 + 1.0, y0) * fx * (1.0 - fy)
            + px(x0, y0 + 1.0) * (1.0 - fx) * fy
            + px(x0 + 1.0, y0 + 1.0) * fx * fy;
        image::Luma([v.round().clamp(0.0, 255.0) as u8])
    })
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

/// Candidate pairs: image `a` turned `turn` has a hash within `max_dist` bits
/// of image `b`'s hash as stored. Each unordered pair comes once, with its
/// smallest distance, preferring no turn on a tie.
fn turned_pairs(hashes: &[[u64; 8]], max_dist: u32) -> Vec<Candidate> {
    let chunks = (max_dist as usize + 1).min(64);
    let mut best: HashMap<(usize, usize), Candidate> = HashMap::new();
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
            buckets.entry((h[0] >> start) & mask).or_default().push(i);
        }
        for (a, h) in hashes.iter().enumerate() {
            for (k, turn) in TURNS.iter().enumerate() {
                let Some(members) = buckets.get(&((h[k] >> start) & mask)) else {
                    continue;
                };
                for &b in members {
                    if a == b {
                        continue;
                    }
                    let dist = (h[k] ^ hashes[b][0]).count_ones();
                    if dist > max_dist {
                        continue;
                    }
                    let found = Candidate {
                        a,
                        b,
                        dist,
                        turn: *turn,
                    };
                    let key = (a.min(b), a.max(b));
                    let better = |cur: &Candidate| {
                        (found.dist, found.turn != Turn::Same) < (cur.dist, cur.turn != Turn::Same)
                    };
                    if best.get(&key).is_none_or(better) {
                        best.insert(key, found);
                    }
                }
            }
        }
    }
    let mut out: Vec<Candidate> = best.into_values().collect();
    out.sort_unstable_by_key(|c| (c.a.min(c.b), c.a.max(c.b)));
    out
}

/// Two images whose hashes match: `a` turned `turn` looks like `b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Candidate {
    a: usize,
    b: usize,
    dist: u32,
    turn: Turn,
}

/// The distinct image files of `ds` that exist, as item indices.
fn distinct_images(ds: &Dataset) -> Vec<usize> {
    let mut seen = HashSet::new();
    ds.items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.image_exists && seen.insert(&item.image_path))
        .map(|(i, _)| i)
        .collect()
}

/// The source name in a Roboflow export file name: `car12_jpg` for
/// `car12_jpg.rf.0123456789abcdef0123456789abcdef.jpg`.
pub(crate) fn roboflow_source(file_name: &str) -> Option<&str> {
    let (stem, _ext) = file_name.rsplit_once('.')?;
    let (source, hash) = stem.rsplit_once(".rf.")?;
    let is_hash = hash.len() == 32 && hash.bytes().all(|b| b.is_ascii_hexdigit());
    (is_hash && !source.is_empty()).then_some(source)
}

/// Item indices grouped by Roboflow source name, for sources with copies in
/// more than one split.
fn sources_across_splits(ds: &Dataset, items: &[usize]) -> Vec<Vec<usize>> {
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for &i in items {
        let name = ds.items[i].image_path.file_name().and_then(|n| n.to_str());
        if let Some(source) = name.and_then(roboflow_source) {
            groups.entry(source).or_default().push(i);
        }
    }
    let mut out: Vec<Vec<usize>> = groups
        .into_values()
        .filter(|g| {
            let first = &ds.items[g[0]].split;
            g.iter().any(|&i| &ds.items[i].split != first)
        })
        .collect();
    out.sort();
    out
}

/// Decodes and fingerprints `items` in parallel, keeping the GRID thumbnail
/// of those in `keep_grid`. Returns each item index with its fingerprint or
/// decode error.
fn fingerprint_all(
    ds: &Dataset,
    items: &[usize],
    keep_grid: &HashSet<usize>,
) -> Vec<(usize, Result<Fingerprint, String>)> {
    items
        .par_iter()
        .map(|&i| {
            let found = decode(&ds.items[i].image_path)
                .map(|img| fingerprint_of(&img, keep_grid.contains(&i)));
            (i, found.map_err(|e| e.to_string()))
        })
        .collect()
}

/// Pairs of items whose images are copies, judged as [`find_duplicates`]
/// judges them (hash match within `max_dist` bits, in any turn, confirmed on
/// the pixels), plus items that share an image file and items exported from
/// the same Roboflow source. Unreadable images are left out.
///
/// Joining these pairs transitively groups the frames of one clip, which is
/// what a split needs: no frame of the clip may end up on the other side.
pub fn near_duplicate_links(ds: &Dataset, max_dist: u32) -> Vec<(usize, usize)> {
    let mut links = Vec::new();
    let mut first: HashMap<&std::path::PathBuf, usize> = HashMap::new();
    let mut sources: HashMap<&str, usize> = HashMap::new();
    for (i, item) in ds
        .items
        .iter()
        .enumerate()
        .filter(|(_, it)| it.image_exists)
    {
        if let Some(&j) = first.get(&item.image_path) {
            links.push((j, i));
            continue;
        }
        first.insert(&item.image_path, i);
        let name = item.image_path.file_name().and_then(|n| n.to_str());
        if let Some(source) = name.and_then(roboflow_source) {
            match sources.get(source) {
                Some(&j) => links.push((j, i)),
                None => {
                    sources.insert(source, i);
                }
            }
        }
    }
    let found: Vec<(usize, Fingerprint)> =
        fingerprint_all(ds, &distinct_images(ds), &HashSet::new())
            .into_iter()
            .filter_map(|(i, r)| r.ok().map(|f| (i, f)))
            .collect();
    let hashes: Vec<[u64; 8]> = found.iter().map(|(_, f)| f.hashes).collect();
    // Only links between groups matter: skip the pixel check inside one.
    let mut group: Vec<usize> = (0..found.len()).collect();
    fn root(group: &mut [usize], mut x: usize) -> usize {
        while group[x] != x {
            group[x] = group[group[x]];
            x = group[x];
        }
        x
    }
    let mut candidates = turned_pairs(&hashes, max_dist);
    candidates.sort_by_key(|c| c.dist);
    for c in candidates {
        let (ra, rb) = (root(&mut group, c.a), root(&mut group, c.b));
        if ra == rb {
            continue;
        }
        let (a, b) = (&found[c.a].1, &found[c.b].1);
        let on_black = |f: &Fingerprint| u32::from(f.dark) * 2 >= PIX * PIX;
        let linked = if c.turn == Turn::Same && !on_black(a) && !on_black(b) {
            grey_correlation(a, b, c.turn) >= MIN_SCENE_CORRELATION
        } else {
            pixel_match(a, b, c.turn).is_some()
        };
        if linked {
            group[ra] = rb;
            links.push((found[c.a].0, found[c.b].0));
        }
    }
    links
}

/// Hashes every image of `ds` and reports duplicates and split leakage.
///
/// When `probed` is true, images whose header could not be read were already
/// reported, so only decode failures of readable headers are reported here.
pub fn find_duplicates(ds: &Dataset, max_dist: u32, probed: bool) -> Vec<Issue> {
    let items = distinct_images(ds);
    let groups = sources_across_splits(ds, &items);
    let keep: HashSet<usize> = groups.iter().flatten().copied().collect();
    let results = fingerprint_all(ds, &items, &keep);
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

    let hashes: Vec<[u64; 8]> = prints.iter().map(|f| f.hashes).collect();
    let splits: Vec<&str> = owners.iter().map(|&i| ds.items[i].split.as_str()).collect();
    let found = matches(&turned_pairs(&hashes, max_dist), &splits, |c| {
        pixel_match(&prints[c.a], &prints[c.b], c.turn)
    });
    let mut leaked = vec![false; owners.len()];
    for (k, m) in found.iter().enumerate() {
        let Some(m) = m else { continue };
        leaked[k] = m.leak;
        let item = &ds.items[owners[k]];
        let other = &ds.items[owners[m.other]];
        let what = if m.correlation >= 0.98 {
            "a copy of"
        } else {
            "a near-duplicate of"
        };
        // The match says how this image must turn to look like the other;
        // the message says how the other was turned to make this one.
        let how = match m.turn.inverse().describe() {
            "" => String::new(),
            how => format!(", {how}"),
        };
        let evidence = format!(
            "hash distance {}, pixel correlation {:.2}",
            m.dist, m.correlation
        );
        // In a classification dataset a copy in another class folder is
        // worse than a duplicate: the same picture has two labels, so at
        // least one of them is wrong. Copies with the same class stay
        // duplicate-image or split-leakage as before.
        let class_name = |id: i64| {
            ds.classes
                .iter()
                .find(|c| c.id == id)
                .map(|c| c.name.as_str())
        };
        let mine = item.labels.first().and_then(|id| class_name(*id));
        let theirs = other.labels.first().and_then(|id| class_name(*id));
        let issue = match (mine, theirs) {
            (Some(mine), Some(theirs)) if mine != theirs => Issue::new(
                Rule::ConflictingClass,
                format!(
                    "image is {what} `{}`, which is in class `{theirs}`, not `{mine}`{how} ({evidence})",
                    other.image_display()
                ),
            ),
            _ if m.leak => Issue::new(
                Rule::SplitLeakage,
                format!(
                    "image in split `{}` is {what} `{}` in split `{}`{how} ({evidence})",
                    item.split,
                    other.image_display(),
                    other.split
                ),
            ),
            _ => Issue::new(
                Rule::DuplicateImage,
                format!(
                    "image is {what} `{}`{how} ({evidence})",
                    other.image_display()
                ),
            ),
        };
        issues.push(
            issue
                .file(item.image_display())
                .on(owners[k])
                .other(owners[m.other]),
        );
    }

    // Copies of one Roboflow source, tilted beyond what a hash survives.
    let index: HashMap<usize, usize> = owners.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut work = Vec::new();
    for group in &groups {
        let members: Vec<usize> = group.iter().filter_map(|i| index.get(i).copied()).collect();
        for &late in &members {
            if leaked[late] || tier(splits[late]) == 0 || prints[late].grid.is_none() {
                continue;
            }
            let earlier: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&early| {
                    (tier(splits[early]), early) < (tier(splits[late]), late)
                        && splits[early] != splits[late]
                        && prints[early].grid.is_some()
                })
                .collect();
            if !earlier.is_empty() {
                work.push((late, earlier));
            }
        }
    }
    let tilted_leaks: Vec<(usize, usize, f64)> = work
        .par_iter()
        .filter_map(|(late, earlier)| {
            let centres = tilted_centres(prints[*late].grid.as_ref()?);
            earlier
                .iter()
                .filter_map(|&early| {
                    Some((early, tilted_match(&centres, prints[early].grid.as_ref()?)))
                })
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .filter(|(_, r)| *r >= MIN_SOURCE_CORRELATION)
                .map(|(early, r)| (*late, early, r))
        })
        .collect();
    for (late, early, r) in tilted_leaks {
        let item = &ds.items[owners[late]];
        let other = &ds.items[owners[early]];
        let name = item.image_path.file_name().and_then(|n| n.to_str());
        let source = name.and_then(roboflow_source).unwrap_or_default();
        issues.push(
            Issue::new(
                Rule::SplitLeakage,
                format!(
                    "image in split `{}` and `{}` in split `{}` are Roboflow exports of one source image `{source}`, and their pixels match once rotated (correlation {r:.2})",
                    item.split,
                    other.image_display(),
                    other.split
                ),
            )
            .file(item.image_display())
            .on(owners[late])
            .other(owners[early]),
        );
    }
    issues
}

/// Train splits first, then val, then the rest: the copy in the later tier
/// is the one reported.
fn tier(split: &str) -> u8 {
    if split.contains("train") {
        0
    } else if split.contains("val") {
        1
    } else {
        2
    }
}

/// The image another one is reported against.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Match {
    /// Index of the earlier image.
    other: usize,
    /// Hamming distance between the two hashes, at most `max_dist`.
    dist: u32,
    /// How the reported image must be turned to match the earlier one.
    turn: Turn,
    /// Correlation of the two thumbnails, turned that way.
    correlation: f64,
    /// The two images are in different splits.
    leak: bool,
}

/// For every image, the earlier image it copies, if any.
///
/// "Earlier" puts train splits first, then val, then the rest, then load
/// order, so it is the val or test copy of a train image that gets reported.
/// A match in another split (leakage) wins over one in the same split, then
/// the closest one wins. Only direct pairs count: a chain of small steps
/// (consecutive video frames or scan slices, A~B and B~C) never makes A and C
/// copies of each other. `confirm` gives a pair's pixel correlation, or
/// `None` to veto it; it is asked only until each image has its match.
fn matches(
    candidates: &[Candidate],
    splits: &[&str],
    confirm: impl Fn(&Candidate) -> Option<f64>,
) -> Vec<Option<Match>> {
    let rank = |k: usize| (tier(splits[k]), k);
    // Each candidate, seen from its later image.
    let mut per_late: HashMap<usize, Vec<(Candidate, usize)>> = HashMap::new();
    for c in candidates {
        let (late, early, c) = if rank(c.a) > rank(c.b) {
            (c.a, c.b, *c)
        } else {
            // b turned the inverse way looks like a.
            (
                c.b,
                c.a,
                Candidate {
                    a: c.b,
                    b: c.a,
                    dist: c.dist,
                    turn: c.turn.inverse(),
                },
            )
        };
        per_late.entry(late).or_default().push((c, early));
    }
    let mut best: Vec<Option<Match>> = vec![None; splits.len()];
    for (late, mut options) in per_late {
        options.sort_by_key(|(c, early)| {
            (
                splits[*early] == splits[late],
                c.dist,
                c.turn != Turn::Same,
                rank(*early),
            )
        });
        for (c, early) in options {
            if let Some(correlation) = confirm(&c) {
                best[late] = Some(Match {
                    other: early,
                    dist: c.dist,
                    turn: c.turn,
                    correlation,
                    leak: splits[early] != splits[late],
                });
                break;
            }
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
            // Without turns, the turned search finds the same pairs.
            let same: Vec<[u64; 8]> = hashes.iter().map(|&h| [h; 8]).collect();
            let found: Vec<(usize, usize, u32)> = turned_pairs(&same, max)
                .into_iter()
                .map(|c| (c.a.min(c.b), c.a.max(c.b), c.dist))
                .collect();
            assert_eq!(found, brute, "turned, max_dist {max}");
        }
    }

    /// A busy test picture: 8x8 cells of two grey levels picked by `seed`.
    fn picture(w: u32, h: u32, seed: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let cell = (x * 8 / w) + (y * 8 / h) * 8;
            let on =
                (cell.wrapping_mul(2_654_435_761).wrapping_add(seed * 97) >> 7).is_multiple_of(2);
            image::Luma([if on { 40 } else { 210 }])
        })
    }

    fn print(img: &GrayImage) -> Fingerprint {
        fingerprint_of(&image::DynamicImage::ImageLuma8(img.clone()), true)
    }

    #[test]
    fn turns_match_the_image_crate() {
        use image::imageops::{flip_horizontal, flip_vertical, rotate90, rotate180, rotate270};
        let img = picture(24, 24, 3);
        let expected = [
            img.clone(),
            rotate90(&img),
            rotate180(&img),
            rotate270(&img),
            flip_horizontal(&img),
            rotate90(&flip_horizontal(&img)),
            flip_vertical(&img),
            rotate270(&flip_horizontal(&img)),
        ];
        for (turn, want) in TURNS.iter().zip(&expected) {
            assert_eq!(&turned(&img, *turn), want, "{turn:?}");
            assert_eq!(
                turned(&turned(&img, *turn), turn.inverse()),
                img,
                "{turn:?}"
            );
        }
    }

    #[test]
    fn turned_copies_are_found_and_confirmed() {
        use image::imageops::{flip_horizontal, rotate90};
        let img = picture(96, 96, 7);
        let other = print(&picture(96, 96, 8));
        for copy in [rotate90(&img), flip_horizontal(&img)] {
            let (a, b) = (print(&img), print(&copy));
            let found = turned_pairs(&[a.hashes, b.hashes, other.hashes], 4);
            assert_eq!(found.len(), 1, "{found:?}");
            let c = found[0];
            assert_eq!((c.a.min(c.b), c.a.max(c.b), c.dist), (0, 1, 0));
            assert_ne!(c.turn, Turn::Same);
            let (x, y) = if c.a == 0 { (&a, &b) } else { (&b, &a) };
            let r = pixel_match(x, y, c.turn).expect("a turned copy is confirmed");
            assert!(r > 0.99, "{r}");
            // Not turned, the copy does not match.
            assert_eq!(pixel_match(&a, &b, Turn::Same), None);
        }
    }

    /// A black image with a white `w` x `h` block at (`x`, `y`): the shape
    /// of a scan, mostly flat background.
    fn scan(x: u32, y: u32, w: u32, h: u32) -> GrayImage {
        GrayImage::from_fn(144, 128, |px, py| {
            let inside = (x..x + w).contains(&px) && (y..y + h).contains(&py);
            image::Luma([if inside { 200 } else { 0 }])
        })
    }

    #[test]
    fn a_shared_frame_is_not_a_copy() {
        // Two different pictures inside the same black frame, as rotation
        // augmentation leaves it: the frame dominates the whole image.
        let framed = |seed| {
            let inner = picture(80, 80, seed);
            GrayImage::from_fn(144, 144, |x, y| {
                if (32..112).contains(&x) && (32..112).contains(&y) {
                    *inner.get_pixel(x - 32, y - 32)
                } else {
                    image::Luma([0])
                }
            })
        };
        let (a, b) = (print(&framed(1)), print(&framed(2)));
        assert_eq!(pixel_match(&a, &b, Turn::Same), None);
        assert!(pixel_match(&a, &a, Turn::Same).is_some());

        // Two scans with different content.
        let (a, b) = (print(&scan(30, 30, 60, 40)), print(&scan(70, 50, 30, 60)));
        assert_eq!(pixel_match(&a, &b, Turn::Same), None);
        // Blank images are copies of each other.
        let blank = print(&GrayImage::new(50, 40));
        assert_eq!(pixel_match(&blank, &blank, Turn::Same), Some(1.0));
    }

    #[test]
    fn tilted_copies_match_and_others_do_not() {
        let img = picture(128, 128, 11);
        let grid = |g: &GrayImage| print(g).grid.unwrap();
        let centres = tilted_centres(&grid(&tilted(&img, 10.0)));
        assert!(tilted_match(&centres, &grid(&img)) >= MIN_SOURCE_CORRELATION);
        let unrelated = grid(&picture(128, 128, 12));
        assert!(tilted_match(&centres, &unrelated) < MIN_SOURCE_CORRELATION);
    }

    #[test]
    fn roboflow_names_give_their_source() {
        let hash = "a2a62c4f3c8af7837e5ee62d1b806750";
        assert_eq!(
            roboflow_source(&format!("car25_jpg.rf.{hash}.jpg")),
            Some("car25_jpg")
        );
        assert_eq!(
            roboflow_source(&format!("1616.rf.{hash}.png")),
            Some("1616")
        );
        assert_eq!(roboflow_source("car25.jpg"), None);
        assert_eq!(roboflow_source("car25_jpg.rf.short.jpg"), None);
        assert_eq!(roboflow_source(&format!(".rf.{hash}.jpg")), None);
    }

    fn cands(hashes: &[u64], max: u32) -> Vec<Candidate> {
        let all: Vec<[u64; 8]> = hashes.iter().map(|&h| [h; 8]).collect();
        turned_pairs(&all, max)
    }

    fn m(other: usize, dist: u32, leak: bool) -> Option<(usize, u32, bool)> {
        Some((other, dist, leak))
    }

    fn judge(
        hashes: &[u64],
        splits: &[&str],
        max: u32,
        confirm: impl Fn(&Candidate) -> Option<f64>,
    ) -> Vec<Option<(usize, u32, bool)>> {
        matches(&cands(hashes, max), splits, confirm)
            .into_iter()
            .map(|x| x.map(|m| (m.other, m.dist, m.leak)))
            .collect()
    }

    fn any(_: &Candidate) -> Option<f64> {
        Some(1.0)
    }

    #[test]
    fn chains_of_near_duplicates_are_judged_pair_by_pair() {
        // A~B and B~C are 4 bits apart, A and C are 8 bits apart: C is a
        // near-duplicate of B, never of A, and no reported distance exceeds 4.
        let found = judge(&[0, 0b1111, 0b1111_1111], &["train"; 3], 4, any);
        assert_eq!(found, vec![None, m(0, 4, false), m(1, 4, false)]);

        // Far apart in both splits: nothing at all.
        let found = judge(&[0, 0b1111_1111], &["train", "val"], 4, any);
        assert_eq!(found, vec![None, None]);
    }

    #[test]
    fn the_copy_outside_train_is_reported_and_leakage_wins() {
        // Three identical images: the train one is the original, and the
        // second val copy is reported as leakage, not as a duplicate of the
        // first val copy.
        let found = judge(&[7, 7, 7], &["val", "train", "val"], 4, any);
        assert_eq!(found, vec![m(1, 0, true), None, m(1, 0, true)]);

        // Inside one split, every copy points at the first one.
        let found = judge(&[7, 7, 7], &["train"; 3], 0, any);
        assert_eq!(found, vec![None, m(0, 0, false), m(0, 0, false)]);

        // val before test when no train copy exists.
        let found = judge(&[7, 7], &["test", "val"], 0, any);
        assert_eq!(found, vec![m(1, 0, true), None]);
    }

    #[test]
    fn a_vetoed_pair_is_not_reported() {
        let veto = |c: &Candidate| ((c.a.min(c.b), c.a.max(c.b)) != (0, 1)).then_some(1.0);
        let found = judge(&[7, 7, 7], &["train", "val", "val"], 0, veto);
        // The first val copy no longer matches the train image, and its other
        // copy comes after it; the second val copy still leaks.
        assert_eq!(found, vec![None, None, m(0, 0, true)]);
    }
}
