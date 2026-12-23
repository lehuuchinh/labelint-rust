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
//! A copy in a later split that was moved, cropped or zoomed a little, as
//! CIFAR's test set has of its training set, keeps neither its hash nor its
//! pixels in place. [`moved_copies`] picks candidates from coarse block means
//! and confirms them on the pixels at a range of shifts and zooms.
//!
//! Exports from Roboflow name each copy of a source image
//! `<source>.rf.<hash>.<ext>`. Copies of one source in different splits are
//! compared once more with small rotations as well, because augmentation also
//! tilts images by a few degrees, which no hash survives.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use image::GrayImage;
use image::imageops::FilterType;
use rayon::prelude::*;

use crate::model::{Dataset, Item};
use crate::progress::Progress;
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
/// Images smaller than the `PIX x PIX` thumbnail (e.g. Fashion-MNIST at
/// `28 x 28`) have no fine detail beyond the thumbnail, and the middle of a
/// garment or product is often flat, so different products of the same kind
/// reach 0.92 to 0.97 on the middle check. Their whole thumbnails must also
/// correlate this well. On its own that would not do: it is mostly outline
/// and background, so two shirts of one cut with different prints pass it.
const MIN_SMALL_CORRELATION: f64 = 0.98;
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
/// A few strokes on a dark ground (handwritten digits, sketches) look alike
/// in the middle of the image even when they differ: on MNIST, `1`s written
/// by different people passed the copy test at 0.95, some of them only after
/// mirroring. Images with half or more of their PIX x PIX thumbnail at or
/// below [`DARK`] are therefore also hashed, and compared, on thumbnails made
/// with a symmetric filter, which keeps a thin stroke where it is. A pair of
/// two such images is confirmed on their whole thumbnails instead of their
/// middles, counting only the pixels where either image is brighter than
/// [`DARK`] (see [`MIN_STROKES`]), and on their fine detail made with that
/// filter.
const SPARSE_SHARE: u32 = 2;
/// Two mostly dark images (see [`SPARSE_SHARE`]) are copies when their
/// strokes correlate at least this well, at any turn. Strokes leave little to
/// tell apart: on MNIST, digits by different hands reached 0.987. Copies of
/// digits and of MRI scans, mirrored, turned, enlarged, halved, blurred, made
/// 30% brighter or re-encoded as JPEG quality 30, reached 0.995 or more; copies
/// tilted by 3 degrees, 0.93 to 0.97, are missed, as on other images.
const MIN_STROKES: f64 = 0.99;
/// On a dark ground most hash bits compare two background pixels, and JPEG
/// noise of a grey level or two flips them: re-encoded digits drifted 5 to 9
/// bits from their originals. For mostly dark images a bit is set only when
/// the left pixel is brighter by more than this many grey levels.
const SPARSE_MARGIN: u8 = 4;
/// See [`SPARSE_SHARE`].
const EVEN_BASE: u32 = 4 * GRID;
/// Objects on a white ground (product photos, clip art) share their outline
/// in the middle of the image the way strokes on a dark ground do: in
/// CIFAR-100, a pear and a fir tree, each on white, passed the copy test at
/// 0.94. Images with half or more of their PIX x PIX thumbnail at or above
/// this grey level are compared like mostly dark ones (see
/// [`SPARSE_SHARE`]), on their negative.
const LIGHT: u8 = 255 - DARK;
/// Two mostly light images (see [`LIGHT`]) are copies when their ink, the
/// pixels where either is darker than [`LIGHT`], correlates at least this
/// well. Objects are solid where strokes are thin, so the bar is lower than
/// [`MIN_STROKES`]: in CIFAR-100, different bottles on white reached 0.85,
/// and copies of objects on white, enlarged, blurred, made 30% brighter or
/// re-encoded as JPEG quality 30, 0.91 or more. Different insects on white
/// with their legs spread the same way can still pass, at 0.92 to 0.95.
const MIN_INK: f64 = 0.9;
/// The same for a pair found by turning one image. In CIFAR-100, different
/// cockroaches on white matched mirrored or turned at 0.93 to 0.95; mirrored
/// and turned copies reached 0.96 or more.
const MIN_TURNED_INK: f64 = 0.96;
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
    /// The whole PIX x PIX thumbnail, row by row, for images that are neither
    /// mostly dark nor mostly light (see [`moved_copies`]).
    thumb: Option<Box<[u8]>>,
    /// Fine detail of the middle of the GRID thumbnail: each pixel minus the
    /// mean of its 5x5 neighbourhood, clamped to the i8 range.
    detail: [i8; (DETAIL * DETAIL) as usize],
    /// How many pixels of the PIX x PIX thumbnail are at or below [`DARK`].
    dark: u16,
    /// Whether the source image is smaller than `PIX` on its shorter side.
    small: bool,
    /// The same made with a symmetric filter, for mostly dark images and,
    /// on their negative, mostly light ones only (see [`SPARSE_SHARE`] and
    /// [`LIGHT`]).
    even: Option<Box<Even>>,
    /// The GRID x GRID thumbnail, kept only for images that may have tilted
    /// copies in another split (see [`MIN_SOURCE_CORRELATION`]).
    grid: Option<GrayImage>,
}

/// What a mostly dark or mostly light image keeps besides, made with a
/// symmetric filter. A mostly light image keeps these of its negative.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Even {
    /// Whether these are of the negative of a mostly light image.
    negative: bool,
    /// Hashes as [`Fingerprint::hashes`], with [`SPARSE_MARGIN`].
    hashes: [u64; 8],
    /// The whole PIX x PIX thumbnail, row by row.
    pixels: Box<[u8]>,
    /// Fine detail as [`Fingerprint::detail`].
    detail: Box<[i8]>,
}

fn fingerprint_of(img: &image::DynamicImage, keep_grid: bool) -> Fingerprint {
    // The hashes come from thumbnails of the image itself: shrinking the GRID
    // thumbnail again to 9x8 rounds twice, which moved copies 3 to 6 bits
    // further apart. Turning a thumbnail is the same as shrinking the turned
    // image, so one 9x8 and one 8x9 thumbnail give all eight hashes.
    let grid = img.thumbnail_exact(GRID, GRID).to_luma8();
    let pixels = image::imageops::thumbnail(&grid, PIX, PIX);
    let dark = pixels.pixels().filter(|p| p[0] <= DARK).count() as u16;
    let light = pixels.pixels().filter(|p| p[0] >= LIGHT).count() as u32;
    let mostly = |n: u32| n * SPARSE_SHARE >= PIX * PIX;
    let negative = !mostly(u32::from(dark)) && mostly(light);
    let hashes = turned_hashes(
        &img.thumbnail_exact(9, 8).to_luma8(),
        &img.thumbnail_exact(8, 9).to_luma8(),
        0,
    );
    let even = (mostly(u32::from(dark)) || negative).then(|| {
        // Filtering a large image is slow, so it is first shrunk the fast
        // way to EVEN_BASE: what that moves is a fraction of a GRID pixel.
        let mut base = if img.width().min(img.height()) > EVEN_BASE {
            img.thumbnail(EVEN_BASE, EVEN_BASE).to_luma8()
        } else {
            img.to_luma8()
        };
        if negative {
            image::imageops::invert(&mut base);
        }
        let even = |g: &GrayImage, w, h| image::imageops::resize(g, w, h, FilterType::Triangle);
        let grid = even(&base, GRID, GRID);
        Box::new(Even {
            negative,
            hashes: turned_hashes(&even(&grid, 9, 8), &even(&grid, 8, 9), SPARSE_MARGIN),
            pixels: even(&grid, PIX, PIX).into_raw().into_boxed_slice(),
            detail: fine_detail(&grid).into_boxed_slice(),
        })
    });
    let mut middle = [0u8; (MID * MID) as usize];
    let offset = (PIX - MID) / 2;
    for y in 0..MID {
        for x in 0..MID {
            middle[(y * MID + x) as usize] = pixels.get_pixel(x + offset, y + offset)[0];
        }
    }
    let mut detail = [0i8; (DETAIL * DETAIL) as usize];
    detail.copy_from_slice(&fine_detail(&grid));
    Fingerprint {
        hashes,
        middle,
        thumb: even.is_none().then(|| pixels.into_raw().into_boxed_slice()),
        detail,
        dark,
        small: img.width().min(img.height()) < PIX,
        even,
        grid: keep_grid.then_some(grid),
    }
}

/// Fine detail of the middle of a GRID x GRID thumbnail, row by row: each
/// pixel minus the mean of its 5x5 neighbourhood, clamped to the i8 range.
fn fine_detail(grid: &GrayImage) -> Vec<i8> {
    let offset = (GRID - DETAIL) / 2;
    let at = |x: u32, y: u32| i32::from(grid.get_pixel(x, y)[0]);
    let mut detail = Vec::with_capacity((DETAIL * DETAIL) as usize);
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
            detail.push(diff.round().clamp(-128.0, 127.0) as i8);
        }
    }
    detail
}

/// The difference hashes of a 9x8 and an 8x9 thumbnail turned each of the
/// [`TURNS`] ways. A bit is set when the left pixel is brighter than the right
/// one by more than `margin` grey levels.
fn turned_hashes(wide: &GrayImage, tall: &GrayImage, margin: u8) -> [u64; 8] {
    let mut hashes = [0u64; 8];
    for (k, turn) in TURNS.iter().enumerate() {
        let small = turned(if turn.swaps_sides() { tall } else { wide }, *turn);
        let mut hash = 0u64;
        for y in 0..8 {
            for x in 0..8 {
                let left = small.get_pixel(x, y)[0];
                let right = small.get_pixel(x + 1, y)[0];
                hash = (hash << 1) | u64::from(left > right.saturating_add(margin));
            }
        }
        hashes[k] = hash;
    }
    hashes
}

/// Pearson correlation of two equally long sequences. Two flat ones
/// correlate fully when their levels are about the same, else not at all.
fn correlation<T: Copy + Into<f64>>(a: impl Iterator<Item = T>, b: impl Iterator<Item = T>) -> f64 {
    pair_correlation(a.zip(b).map(|(x, y)| (x.into(), y.into())))
}

/// [`correlation`] of the first and the second values of `pairs`.
fn pair_correlation(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in pairs {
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
    if let (Some(ea), Some(eb)) = (&a.even, &b.even) {
        if ea.negative != eb.negative {
            // One is mostly dark and the other mostly light.
            return None;
        }
        let strokes = strokes_correlation(&ea.pixels, &eb.pixels, turn);
        let min_strokes = match (ea.negative, turn == Turn::Same) {
            (false, _) => MIN_STROKES,
            (true, true) => MIN_INK,
            (true, false) => MIN_TURNED_INK,
        };
        let fits = strokes >= min_strokes
            && detail_correlation(&ea.detail, &eb.detail, turn) >= min_detail;
        return fits.then_some(strokes);
    }
    if (a.small || b.small)
        && let (Some(ta), Some(tb)) = (&a.thumb, &b.thumb)
        && whole_grey_correlation(ta, tb, turn) < MIN_SMALL_CORRELATION
    {
        return None;
    }
    let grey = grey_correlation(a, b, turn);
    let fits = grey >= min_grey && detail_correlation(&a.detail, &b.detail, turn) >= min_detail;
    fits.then_some(grey)
}

/// Confirms candidate `c` among `prints` on their pixels: at its turn, or
/// else at another turn whose hashes are also within `max_dist`, the closest
/// first. Nearly symmetric images, such as brain scans, hash alike turned
/// several ways, and the pixels of a copy match at its own turn only. Gives
/// the candidate at the turn that matched, with its correlation.
fn confirm_pair(prints: &[&Fingerprint], c: &Candidate, max_dist: u32) -> Option<(Candidate, f64)> {
    let (a, b) = (prints[c.a], prints[c.b]);
    if let Some(r) = pixel_match(a, b, c.turn) {
        return Some((*c, r));
    }
    let (ha, hb) = match (&a.even, &b.even) {
        (Some(ea), Some(eb)) => (&ea.hashes, &eb.hashes),
        _ => (&a.hashes, &b.hashes),
    };
    let mut others: Vec<Candidate> = TURNS
        .iter()
        .enumerate()
        .filter(|&(_, &turn)| turn != c.turn)
        .map(|(k, &turn)| Candidate {
            dist: (ha[k] ^ hb[0]).count_ones(),
            turn,
            ..*c
        })
        .filter(|o| o.dist <= max_dist)
        .collect();
    others.sort_by_key(|o| (o.dist, o.turn != Turn::Same));
    others
        .into_iter()
        .find_map(|o| pixel_match(a, b, o.turn).map(|r| (o, r)))
}

/// Correlation of the fine detail of `a` turned `turn` and that of `b`.
fn detail_correlation(a: &[i8], b: &[i8], turn: Turn) -> f64 {
    let from = |i: u32| {
        let (sx, sy) = turn.source(DETAIL, DETAIL, i % DETAIL, i / DETAIL);
        (sy * DETAIL + sx) as usize
    };
    correlation(
        (0..DETAIL * DETAIL).map(|i| f64::from(a[from(i)])),
        b.iter().map(|&d| f64::from(d)),
    )
}

/// Correlation of two mostly dark PIX x PIX thumbnails, `a` turned `turn`,
/// over the pixels where either is brighter than [`DARK`]. Two images that
/// are dark all over correlate fully.
fn strokes_correlation(a: &[u8], b: &[u8], turn: Turn) -> f64 {
    let mut pairs = (0..PIX * PIX)
        .map(|i| {
            let (sx, sy) = turn.source(PIX, PIX, i % PIX, i / PIX);
            (a[(sy * PIX + sx) as usize], b[i as usize])
        })
        .filter(|&(x, y)| x > DARK || y > DARK)
        .map(|(x, y)| (f64::from(x), f64::from(y)))
        .peekable();
    if pairs.peek().is_none() {
        return 1.0;
    }
    pair_correlation(pairs)
}

/// Correlation of the grey levels of two whole PIX x PIX thumbnails, `a`
/// turned `turn` and `b`.
fn whole_grey_correlation(a: &[u8], b: &[u8], turn: Turn) -> f64 {
    let from = |i: u32| {
        let (sx, sy) = turn.source(PIX, PIX, i % PIX, i / PIX);
        (sy * PIX + sx) as usize
    };
    correlation((0..PIX * PIX).map(|i| a[from(i)]), b.iter().copied())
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

/// The classes of two images of a classification dataset, as messages show
/// them, when they differ: one of the labels of a copy is wrong, or the image
/// fits more than one class.
fn different_classes(
    ds: &Dataset,
    class_index: &HashMap<i64, usize>,
    a: &Item,
    b: &Item,
) -> Option<(String, String)> {
    let sorted = |item: &Item| {
        let mut ids = item.labels.clone();
        ids.sort_unstable();
        ids.dedup();
        ids
    };
    let (ia, ib) = (sorted(a), sorted(b));
    if !ds.format.is_classification() || ia.is_empty() || ib.is_empty() || ia == ib {
        return None;
    }
    let show = |ids: &[i64]| {
        let names: Vec<String> = ids
            .iter()
            .map(|id| match class_index.get(id) {
                Some(&i) => format!("`{}`", ds.classes[i].name),
                None => id.to_string(),
            })
            .collect();
        let noun = if names.len() == 1 { "class" } else { "classes" };
        format!("{noun} {}", names.join(", "))
    };
    Some((show(&ia), show(&ib)))
}

/// The closer way of pairing images `x` and `y`, whose hashes are `hx` and
/// `hy`: `x` turned to look like `y`, or `y` turned to look like `x`, at the
/// smallest distance, unturned on a tie. `None` when no turn is within
/// `max_dist`.
fn closest(hx: &[u64; 8], hy: &[u64; 8], x: usize, y: usize, max_dist: u32) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    for (a, b, ha, hb) in [(x, y, hx, hy), (y, x, hy, hx)] {
        for (k, &turn) in TURNS.iter().enumerate() {
            let dist = (ha[k] ^ hb[0]).count_ones();
            let found = Candidate { a, b, dist, turn };
            let better = |cur: Candidate| {
                (found.dist, found.turn != Turn::Same) < (cur.dist, cur.turn != Turn::Same)
            };
            if dist <= max_dist && best.is_none_or(better) {
                best = Some(found);
            }
        }
    }
    best
}

/// Hashes of some images, looked up chunk by chunk as in
/// [`near_duplicate_pairs`].
struct HashIndex {
    /// The images, as numbers given to [`HashIndex::new`].
    ids: Vec<usize>,
    /// Their hashes, turned each of the [`TURNS`] ways.
    hashes: Vec<[u64; 8]>,
    max_dist: u32,
    /// Where each chunk starts, and its mask.
    chunks: Vec<(usize, u64)>,
    /// For each chunk, the images by that chunk of their hash as stored.
    stored: Vec<HashMap<u64, Vec<u32>>>,
    /// For each chunk, the images by that chunk of each of their hashes.
    turned: Vec<HashMap<u64, Vec<u32>>>,
}

impl HashIndex {
    fn new(images: impl Iterator<Item = (usize, [u64; 8])>, max_dist: u32) -> Self {
        let (ids, hashes): (Vec<usize>, Vec<[u64; 8]>) = images.unzip();
        let count = (max_dist as usize + 1).min(64);
        let chunks: Vec<(usize, u64)> = (0..count)
            .map(|c| {
                let start = c * 64 / count;
                let width = (c + 1) * 64 / count - start;
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                (start, mask)
            })
            .collect();
        let by_chunk = |turns: std::ops::Range<usize>| -> Vec<HashMap<u64, Vec<u32>>> {
            chunks
                .par_iter()
                .map(|&(start, mask)| {
                    let mut map: HashMap<u64, Vec<u32>> = HashMap::new();
                    for (i, h) in hashes.iter().enumerate() {
                        for &t in &h[turns.clone()] {
                            map.entry((t >> start) & mask).or_default().push(i as u32);
                        }
                    }
                    map
                })
                .collect()
        };
        let (stored, turned) = (by_chunk(0..1), by_chunk(0..8));
        HashIndex {
            ids,
            hashes,
            max_dist,
            chunks,
            stored,
            turned,
        }
    }

    /// The images within `max_dist` of an image whose hashes are `query`,
    /// either way round: `query` turned near an image's stored hash, or an
    /// image turned near `query` as stored. Two hashes within `max_dist`
    /// bits agree on at least one of the `max_dist + 1` chunks.
    fn near(&self, query: &[u64; 8]) -> Vec<usize> {
        let mut found = Vec::new();
        let close = |x: u64, y: u64| (x ^ y).count_ones() <= self.max_dist;
        for (c, &(start, mask)) in self.chunks.iter().enumerate() {
            for &q in query {
                if let Some(images) = self.stored[c].get(&((q >> start) & mask)) {
                    let near = images
                        .iter()
                        .filter(|&&i| close(q, self.hashes[i as usize][0]));
                    found.extend(near.map(|&i| self.ids[i as usize]));
                }
            }
            if let Some(images) = self.turned[c].get(&((query[0] >> start) & mask)) {
                let near = images
                    .iter()
                    .filter(|&&i| self.hashes[i as usize].iter().any(|&t| close(t, query[0])));
                found.extend(near.map(|&i| self.ids[i as usize]));
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// Looks up the images that may be copies of one image. Two images that are
/// mostly dark or mostly light are compared with their even hashes, any
/// other two with their hashes: on a plain ground, the hashes of the fast
/// thumbnails drift.
struct Lookup<'a> {
    prints: &'a [&'a Fingerprint],
    max_dist: u32,
    /// The images that are neither mostly dark nor mostly light.
    bright: HashIndex,
    /// The mostly dark and mostly light images, by their hashes.
    dark: HashIndex,
    /// The mostly dark and mostly light images, by their even hashes.
    even: HashIndex,
}

impl<'a> Lookup<'a> {
    fn new(prints: &'a [&'a Fingerprint], max_dist: u32) -> Self {
        let all = || prints.iter().map(|f| (f, f.even.as_ref())).enumerate();
        let bright = all().filter(|(_, (_, e))| e.is_none());
        let dark = all().filter(|(_, (_, e))| e.is_some());
        let even = all().filter_map(|(i, (_, e))| e.map(|e| (i, e.hashes)));
        Lookup {
            prints,
            max_dist,
            bright: HashIndex::new(bright.map(|(i, (f, _))| (i, f.hashes)), max_dist),
            dark: HashIndex::new(dark.map(|(i, (f, _))| (i, f.hashes)), max_dist),
            even: HashIndex::new(even, max_dist),
        }
    }

    /// The candidate pairs of image `x` with every other image.
    fn of(&self, x: usize) -> Vec<Candidate> {
        let p = self.prints[x];
        let mut others = self.bright.near(&p.hashes);
        others.extend(match &p.even {
            Some(e) => self.even.near(&e.hashes),
            None => self.dark.near(&p.hashes),
        });
        others
            .into_iter()
            .filter(|&y| y != x)
            .filter_map(|y| {
                let (hx, hy) = match (&p.even, &self.prints[y].even) {
                    (Some(ex), Some(ey)) => (&ex.hashes, &ey.hashes),
                    _ => (&p.hashes, &self.prints[y].hashes),
                };
                closest(hx, hy, x, y, self.max_dist)
            })
            .collect()
    }
}

/// All candidate pairs among `prints`, as [`Lookup`] finds them, each once.
fn candidates(prints: &[&Fingerprint], max_dist: u32) -> Vec<Candidate> {
    let lookup = Lookup::new(prints, max_dist);
    let mut out: Vec<Candidate> = (0..prints.len())
        .into_par_iter()
        .flat_map_iter(|x| {
            let pairs = lookup.of(x);
            pairs.into_iter().filter(move |c| c.a.min(c.b) == x)
        })
        .collect();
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
/// decode error. `progress` draws a one-line progress on stderr.
fn fingerprint_all(
    ds: &Dataset,
    items: &[usize],
    keep_grid: &HashSet<usize>,
    progress: bool,
) -> Vec<(usize, Result<Fingerprint, String>)> {
    let hashing = Progress::new("hashing images", items.len(), progress);
    let results = items
        .par_iter()
        .map(|&i| {
            let found = decode(&ds.items[i].image_path)
                .map(|img| fingerprint_of(&img, keep_grid.contains(&i)));
            hashing.step();
            (i, found.map_err(|e| e.to_string()))
        })
        .collect();
    hashing.finish();
    results
}

/// Pairs of items whose images are copies, judged as [`find_duplicates`]
/// judges them (hash match within `max_dist` bits, in any turn, confirmed on
/// the pixels, or moved, cropped or zoomed a little), plus items that share an
/// image file and items exported from the same Roboflow source. Unreadable
/// images are left out.
///
/// Joining these pairs transitively groups the frames of one clip, which is
/// what a split needs: no frame of the clip may end up on the other side.
/// `progress` draws a one-line progress on stderr while hashing and comparing
/// images.
pub fn near_duplicate_links(ds: &Dataset, max_dist: u32, progress: bool) -> Vec<(usize, usize)> {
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
        fingerprint_all(ds, &distinct_images(ds), &HashSet::new(), progress)
            .into_iter()
            .filter_map(|(i, r)| r.ok().map(|f| (i, f)))
            .collect();
    let prints: Vec<&Fingerprint> = found.iter().map(|(_, f)| f).collect();
    // Only links between groups matter: skip the pixel check inside one.
    let mut group: Vec<usize> = (0..found.len()).collect();
    fn root(group: &mut [usize], mut x: usize) -> usize {
        while group[x] != x {
            group[x] = group[group[x]];
            x = group[x];
        }
        x
    }
    let mut pairs = candidates(&prints, max_dist);
    pairs.sort_by_key(|c| c.dist);
    for c in pairs {
        let (ra, rb) = (root(&mut group, c.a), root(&mut group, c.b));
        if ra == rb {
            continue;
        }
        let (a, b) = (prints[c.a], prints[c.b]);
        let on_black = |f: &Fingerprint| u32::from(f.dark) * 2 >= PIX * PIX;
        let linked = if c.turn == Turn::Same && !on_black(a) && !on_black(b) && !a.small && !b.small
        {
            grey_correlation(a, b, c.turn) >= MIN_SCENE_CORRELATION
        } else {
            confirm_pair(&prints, &c, max_dist).is_some()
        };
        if linked {
            group[ra] = rb;
            links.push((found[c.a].0, found[c.b].0));
        }
    }
    // Copies that were moved, cropped or zoomed a little, in any two groups.
    // The window of one image that fits the other differs from the other way
    // round, so each pair is compared in both directions.
    let groups: Vec<usize> = (0..found.len()).map(|k| root(&mut group, k)).collect();
    let moved = moved_copies(
        &prints,
        |_| true,
        |other, image| groups[other] != groups[image],
        MIN_MOVED_GREY,
        MIN_MOVED_DETAIL,
        MAX_MOVED_HASH,
        progress,
    );
    for (late, copies) in moved.into_iter().enumerate() {
        links.extend(copies.iter().map(|&(k, _)| (found[k].0, found[late].0)));
    }
    links
}

/// Hashes every image of `ds` and reports duplicates and split leakage.
///
/// When `probed` is true, images whose header could not be read were already
/// reported, so only decode failures of readable headers are reported here.
/// `progress` draws a one-line progress on stderr while hashing and
/// comparing images.
pub fn find_duplicates(ds: &Dataset, max_dist: u32, probed: bool, progress: bool) -> Vec<Issue> {
    let items = distinct_images(ds);
    let groups = sources_across_splits(ds, &items);
    let keep: HashSet<usize> = groups.iter().flatten().copied().collect();
    let results = fingerprint_all(ds, &items, &keep, progress);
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

    let refs: Vec<&Fingerprint> = prints.iter().collect();
    let splits: Vec<&str> = owners.iter().map(|&i| ds.items[i].split.as_str()).collect();
    let lookup = Lookup::new(&refs, max_dist);
    let found = matches(
        &splits,
        |x| lookup.of(x),
        |c| confirm_pair(&refs, c, max_dist),
    );
    let mut leaked = vec![false; owners.len()];
    let class_index = ds.class_index();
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
        let issue = if m.leak {
            Issue::new(
                Rule::SplitLeakage,
                format!(
                    "image in split `{}` is {what} `{}` in split `{}`{how} ({evidence})",
                    item.split,
                    other.image_display(),
                    other.split
                ),
            )
        } else {
            Issue::new(
                Rule::DuplicateImage,
                format!(
                    "image is {what} `{}`{how} ({evidence})",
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
        if let Some((mine, theirs)) = different_classes(ds, &class_index, item, other) {
            issues.push(
                Issue::new(
                    Rule::ConflictingLabels,
                    format!(
                        "image of {mine} is {what} `{}` of {theirs}{how}",
                        other.image_display()
                    ),
                )
                .file(item.image_display())
                .on(owners[k])
                .other(owners[m.other]),
            );
        }
    }

    // Copies in a later split moved, cropped or zoomed a little, which the
    // hashes and the aligned pixel check miss.
    let tiers: Vec<u8> = splits.iter().map(|split| tier(split)).collect();
    let rank = |k: usize| (tiers[k], k);
    let moved = moved_copies(
        &refs,
        |late| !leaked[late] && tiers[late] > 0,
        |early, late| rank(early) < rank(late) && splits[early] != splits[late],
        MIN_MOVED_GREY,
        MIN_MOVED_DETAIL,
        MAX_MOVED_HASH,
        progress,
    );
    for (k, found) in moved.into_iter().enumerate() {
        let Some((early, m)) = best_moved(found) else {
            continue;
        };
        leaked[k] = true;
        let item = &ds.items[owners[k]];
        let other = &ds.items[owners[early]];
        let mut how = Vec::new();
        if m.mirror {
            how.push(String::from("mirrored"));
        }
        let shift = m.dx.abs().max(m.dy.abs()) / PIX as f32 * 100.0;
        if shift >= 1.5 {
            how.push(format!("shifted by about {shift:.0}% of its size"));
        }
        let zoom = (m.zoom - 1.0).abs() * 100.0;
        if zoom >= 5.0 {
            how.push(format!("zoomed by about {zoom:.0}%"));
        }
        let how = match how.len() {
            0 => String::new(),
            1 => format!(", {}", how[0]),
            n => format!(", {} and {}", how[..n - 1].join(", "), how[n - 1]),
        };
        let what = if m.grey >= 0.98 {
            "a copy of"
        } else {
            "a near-duplicate of"
        };
        issues.push(
            Issue::new(
                Rule::SplitLeakage,
                format!(
                    "image in split `{}` is {what} `{}` in split `{}`{how} (pixel correlation {:.2} after trying shifts and zooms)",
                    item.split,
                    other.image_display(),
                    other.split,
                    m.grey
                ),
            )
            .file(item.image_display())
            .on(owners[k])
            .other(owners[early]),
        );
        if let Some((mine, theirs)) = different_classes(ds, &class_index, item, other) {
            issues.push(
                Issue::new(
                    Rule::ConflictingLabels,
                    format!(
                        "image of {mine} is {what} `{}` of {theirs}{how}",
                        other.image_display()
                    ),
                )
                .file(item.image_display())
                .on(owners[k])
                .other(owners[early]),
            );
        }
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
        leaked[late] = true;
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
    let confirmed: HashSet<usize> = leaked
        .iter()
        .enumerate()
        .filter_map(|(k, &is_leaked)| is_leaked.then_some(owners[k]))
        .collect();
    issues.extend(same_source_issues(ds, &groups, &confirmed));
    issues
}

/// Reports Roboflow exports of the same source photo that appear in more than
/// one split, based on file names alone.
pub fn find_same_source_in_splits(ds: &Dataset) -> Vec<Issue> {
    let items = distinct_images(ds);
    let groups = sources_across_splits(ds, &items);
    same_source_issues(ds, &groups, &HashSet::new())
}

fn same_source_issues(
    ds: &Dataset,
    groups: &[Vec<usize>],
    confirmed: &HashSet<usize>,
) -> Vec<Issue> {
    let mut out = Vec::new();
    for group in groups {
        let remaining: Vec<usize> = group
            .iter()
            .copied()
            .filter(|i| !confirmed.contains(i))
            .collect();
        if remaining.is_empty() {
            continue;
        }
        let first_split = &ds.items[remaining[0]].split;
        if !remaining.iter().any(|&i| &ds.items[i].split != first_split) {
            continue;
        }
        let mut by_split: Vec<(&str, Vec<usize>)> = Vec::new();
        for &i in &remaining {
            let split = ds.items[i].split.as_str();
            if let Some((_, list)) = by_split.iter_mut().find(|(s, _)| *s == split) {
                list.push(i);
            } else {
                by_split.push((split, vec![i]));
            }
        }
        by_split.sort_by(|(a, _), (b, _)| (tier(a), *a).cmp(&(tier(b), *b)));

        let split_parts: Vec<String> = by_split
            .iter()
            .map(|(s, list)| {
                let n = list.len();
                let noun = if n == 1 { "file" } else { "files" };
                format!("{s} ({n} {noun})")
            })
            .collect();
        let split_summary = match split_parts.as_slice() {
            [first @ .., last] => format!("{} and {last}", first.join(", ")),
            [] => unreachable!(),
        };
        let files: Vec<String> = by_split
            .iter()
            .flat_map(|(_, list)| list.iter().map(|&i| ds.items[i].image_display()))
            .collect();
        let rep = *by_split.last().and_then(|(_, l)| l.first()).unwrap();
        let source = ds.items[rep]
            .image_path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(roboflow_source)
            .unwrap_or_default();
        out.push(
            Issue::new(
                Rule::SameSourceInSplits,
                format!(
                    "`{source}` is in {split_summary}: Roboflow exported them from one photo ({})",
                    files.join(", ")
                ),
            )
            .file(ds.items[rep].image_display())
            .on(rep),
        );
    }
    out
}

/// Side of the grid of block means that picks candidate pairs for
/// [`moved_copies`]: each block averages 4 x 4 pixels of the PIX thumbnail.
const COARSE: u32 = 8;
/// An image and one in an earlier split are compared for a moved copy when
/// their COARSE x COARSE block means correlate at least this well, either as
/// they are or with one of them cut to its middle [`COARSE_ZOOM`].
const MIN_COARSE: f64 = 0.9;
/// A copy with 8% cut from every side keeps the middle 84% of its source: the
/// blocks of the whole images then fall in different places, and on
/// african-wildlife they correlated at 0.64 to 0.97.
const COARSE_ZOOM: f32 = 0.84;
/// The most candidates compared for one image, the closest first.
const MAX_MOVED_CANDIDATES: usize = 16;
/// Side of the middle of the PIX thumbnail that is compared, in pixels.
const MOVED_MID: u32 = 20;
/// Shifts tried, in whole PIX pixels each way: 4 is an eighth of the image.
const MAX_SHIFT: i32 = 4;
/// Zooms tried.
const ZOOMS: [f32; 7] = [0.82, 0.88, 0.94, 1.0, 1.06, 1.12, 1.18];
/// A moved copy needs its middle to correlate at least this well with the
/// matching window of the earlier image, at the best shift and zoom; their
/// fine detail (each pixel minus the mean of its 3 x 3 neighbourhood) at
/// least [`MIN_MOVED_DETAIL`]; and the difference hashes of the two windows
/// to differ in at most [`MAX_MOVED_HASH`] bits. Trying some 640 alignments
/// finds chance matches the aligned check never sees: on CIFAR-100, horizons
/// over fields or sea, and cans photographed alike, passed the grey levels
/// with fine detail correlating at 0.5 to 0.7, but the hashes of their
/// windows, where flat sky gives random bits, stayed 11 or more bits apart.
/// With these values, `--deep` finds 522 of the 870 CIFAR-10 and CIFAR-100
/// test images that ciFAIR (Barz & Denzler, 2020) lists as the same shot as a
/// training image, against 148 without this search.
const MIN_MOVED_GREY: f64 = 0.92;
/// See [`MIN_MOVED_GREY`].
const MIN_MOVED_DETAIL: f64 = 0.72;
/// See [`MIN_MOVED_GREY`].
const MAX_MOVED_HASH: u32 = 10;

/// Block sums of a PIX thumbnail, or of its middle `zoom`, less their mean,
/// with their norm; `None` for a flat image.
fn coarse(thumb: &[u8], zoom: f32) -> Option<([i16; (COARSE * COARSE) as usize], f64)> {
    let block = PIX / COARSE;
    let grid = window(thumb, 0.0, 0.0, zoom, PIX);
    let mut v = [0i32; (COARSE * COARSE) as usize];
    for y in 0..PIX {
        for x in 0..PIX {
            v[((y / block) * COARSE + x / block) as usize] +=
                grid[(y * PIX + x) as usize].round() as i32;
        }
    }
    let mean = v.iter().sum::<i32>() / v.len() as i32;
    let mut out = [0i16; (COARSE * COARSE) as usize];
    let mut norm = 0f64;
    for (o, &x) in out.iter_mut().zip(&v) {
        *o = (x - mean) as i16;
        norm += f64::from(*o) * f64::from(*o);
    }
    // Less than one grey level of spread per pixel.
    let flat = norm.sqrt() < f64::from(block * block) * f64::from(COARSE);
    (!flat).then(|| (out, norm.sqrt()))
}

/// Grey level of `thumb` at (`x`, `y`) in pixel units, bilinear, the border
/// repeated beyond the edges.
fn sample(thumb: &[u8], x: f32, y: f32) -> f32 {
    let last = (PIX - 1) as f32;
    let (x, y) = ((x - 0.5).clamp(0.0, last), (y - 0.5).clamp(0.0, last));
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as u32, y0 as u32);
    let (x1, y1) = ((x0 + 1).min(PIX - 1), (y0 + 1).min(PIX - 1));
    let p = |x: u32, y: u32| f32::from(thumb[(y * PIX + x) as usize]);
    let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
    let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The `side` x `side` window of `thumb` centred `dx`, `dy` pixels off its
/// centre and zoomed by `zoom` (more than 1 takes in more of the image).
fn window(thumb: &[u8], dx: f32, dy: f32, zoom: f32, side: u32) -> Vec<f32> {
    let centre = PIX as f32 / 2.0;
    let half = side as f32 / 2.0;
    let mut out = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            let u = centre + dx + (x as f32 + 0.5 - half) * zoom;
            let v = centre + dy + (y as f32 + 0.5 - half) * zoom;
            out.push(sample(thumb, u, v));
        }
    }
    out
}

/// Each value of a `side + 2` square window minus the mean of its 3 x 3
/// neighbourhood, for the `side` x `side` values inside the border.
fn fine(wide: &[f32], side: u32) -> Vec<f32> {
    let w = (side + 2) as usize;
    let mut out = Vec::with_capacity((side * side) as usize);
    for y in 1..=side as usize {
        for x in 1..=side as usize {
            let mut sum = 0.0;
            for row in wide[(y - 1) * w..].chunks(w).take(3) {
                sum += row[x - 1] + row[x] + row[x + 1];
            }
            out.push(wide[y * w + x] - sum / 9.0);
        }
    }
    out
}

/// The difference hash of a MOVED_MID square window: 9 x 8 cell means, each
/// bit set when a cell is brighter than the one to its right.
fn window_hash(w: &[f32]) -> u64 {
    let side = MOVED_MID as usize;
    let mut hash = 0u64;
    for r in 0..8 {
        let (y0, y1) = (r * side / 8, (r + 1) * side / 8);
        let cell = |c: usize| {
            let (x0, x1) = (c * side / 9, (c + 1) * side / 9);
            let sum: f32 = (y0..y1)
                .flat_map(|y| w[y * side + x0..y * side + x1].iter())
                .sum();
            sum / ((x1 - x0) * (y1 - y0)) as f32
        };
        let cells: Vec<f32> = (0..9).map(cell).collect();
        for c in 0..8 {
            hash = (hash << 1) | u64::from(cells[c] > cells[c + 1]);
        }
    }
    hash
}

fn correlation_f32(a: &[f32], b: &[f32]) -> f64 {
    pair_correlation(a.iter().zip(b).map(|(&x, &y)| (f64::from(x), f64::from(y))))
}

/// How an image was moved to make a copy of another.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Moved {
    /// The copy is mirrored.
    mirror: bool,
    /// Shift and zoom, in PIX pixels.
    dx: f32,
    dy: f32,
    zoom: f32,
    /// Correlation of the grey levels and of the fine detail.
    grey: f64,
    detail: f64,
    /// Bits in which the difference hashes of the two windows differ.
    hash: u32,
}

/// Where the middle of `a` sits in `b`, found by trying shifts and zooms:
/// the best correlation of its grey levels and, there, of its fine detail
/// and the distance of the hashes of the two windows.
fn moved_match(
    a_mid: &[f32],
    a_fine: &[f32],
    a_hash: u64,
    b: &[u8],
) -> (f32, f32, f32, f64, f64, u32) {
    let mut best = (0f32, 0f32, 1f32, f64::MIN);
    for &zoom in &ZOOMS {
        for dy in -MAX_SHIFT..=MAX_SHIFT {
            for dx in -MAX_SHIFT..=MAX_SHIFT {
                let (dx, dy) = (dx as f32, dy as f32);
                let r = correlation_f32(a_mid, &window(b, dx, dy, zoom, MOVED_MID));
                if r > best.3 {
                    best = (dx, dy, zoom, r);
                }
            }
        }
    }
    let (cx, cy, cz, _) = best;
    for &zoom in &[cz - 0.03, cz, cz + 0.03] {
        for sy in -2..=2 {
            for sx in -2..=2 {
                let (dx, dy) = (cx + sx as f32 * 0.25, cy + sy as f32 * 0.25);
                let r = correlation_f32(a_mid, &window(b, dx, dy, zoom, MOVED_MID));
                if r > best.3 {
                    best = (dx, dy, zoom, r);
                }
            }
        }
    }
    let (dx, dy, zoom, grey) = best;
    let detail = correlation_f32(
        a_fine,
        &fine(&window(b, dx, dy, zoom, MOVED_MID + 2), MOVED_MID),
    );
    let hash = (a_hash ^ window_hash(&window(b, dx, dy, zoom, MOVED_MID))).count_ones();
    (dx, dy, zoom, grey, detail, hash)
}

/// Number of low-frequency 2D DCT components used to index `COARSE x COARSE`
/// block means in [`moved_copies`].
const COARSE_PROJ_DIM: usize = 12;

/// Squared Euclidean distance bound in projected space for unit vectors with
/// cosine similarity at least [`MIN_COARSE`]: `2 * (1 - MIN_COARSE)` plus a
/// small margin for `f32` rounding.
const MAX_COARSE_PROJ_DIST_SQ: f32 = 2.0 * (1.0 - MIN_COARSE as f32) + 1e-3;

const KD_LEAF_SIZE: usize = 32;

type CoarseBlocks = ([i16; (COARSE * COARSE) as usize], f64);

/// Orthonormal 2D DCT-II basis vectors for the lowest-frequency AC components
/// of an `8 x 8` grid (zig-zag order, skipping DC).
fn coarse_dct_basis() -> [[f32; (COARSE * COARSE) as usize]; COARSE_PROJ_DIM] {
    const FREQS: [(usize, usize); COARSE_PROJ_DIM] = [
        (0, 1),
        (1, 0),
        (2, 0),
        (1, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (2, 1),
        (3, 0),
        (4, 0),
        (3, 1),
        (2, 2),
    ];
    let n = COARSE as usize;
    let mut basis = [[0.0f32; (COARSE * COARSE) as usize]; COARSE_PROJ_DIM];
    for (d, &(u, v)) in FREQS.iter().enumerate() {
        let au = if u == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        let av = if v == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        for y in 0..n {
            let cy = (std::f64::consts::PI * (2 * y + 1) as f64 * v as f64 / (2 * n) as f64).cos();
            for x in 0..n {
                let cx =
                    (std::f64::consts::PI * (2 * x + 1) as f64 * u as f64 / (2 * n) as f64).cos();
                basis[d][y * n + x] = (au * av * cy * cx) as f32;
            }
        }
    }
    basis
}

fn project_coarse(
    basis: &[[f32; (COARSE * COARSE) as usize]; COARSE_PROJ_DIM],
    blocks: &CoarseBlocks,
) -> [f32; COARSE_PROJ_DIM] {
    let mut proj = [0.0f32; COARSE_PROJ_DIM];
    let inv_norm = 1.0 / blocks.1;
    for (d, b) in basis.iter().enumerate() {
        let mut dot = 0.0f64;
        for (&cell, &w) in blocks.0.iter().zip(b.iter()) {
            dot += f64::from(cell) * f64::from(w);
        }
        proj[d] = (dot * inv_norm) as f32;
    }
    proj
}

struct CoarseEntry {
    early: usize,
    proj: [f32; COARSE_PROJ_DIM],
    blocks: CoarseBlocks,
}

enum CoarseNode {
    Leaf {
        min: [f32; COARSE_PROJ_DIM],
        max: [f32; COARSE_PROJ_DIM],
        start: usize,
        end: usize,
    },
    Split {
        min: [f32; COARSE_PROJ_DIM],
        max: [f32; COARSE_PROJ_DIM],
        left: usize,
        right: usize,
    },
}

struct CoarseIndex {
    entries: Vec<CoarseEntry>,
    nodes: Vec<CoarseNode>,
    root: Option<usize>,
}

impl CoarseIndex {
    fn build(mut entries: Vec<CoarseEntry>) -> Self {
        let len = entries.len();
        let mut nodes = Vec::new();
        let root = if len == 0 {
            None
        } else {
            Some(Self::build_node(&mut entries, 0, len, &mut nodes))
        };
        Self {
            entries,
            nodes,
            root,
        }
    }

    fn build_node(
        entries: &mut [CoarseEntry],
        start: usize,
        end: usize,
        nodes: &mut Vec<CoarseNode>,
    ) -> usize {
        let mut min = entries[start].proj;
        let mut max = entries[start].proj;
        for entry in &entries[start + 1..end] {
            for d in 0..COARSE_PROJ_DIM {
                min[d] = min[d].min(entry.proj[d]);
                max[d] = max[d].max(entry.proj[d]);
            }
        }
        if end - start <= KD_LEAF_SIZE {
            let idx = nodes.len();
            nodes.push(CoarseNode::Leaf {
                min,
                max,
                start,
                end,
            });
            return idx;
        }
        let mut best_axis = 0;
        let mut best_span = -1.0f32;
        for d in 0..COARSE_PROJ_DIM {
            let span = max[d] - min[d];
            if span > best_span {
                best_span = span;
                best_axis = d;
            }
        }
        if best_span <= 1e-6 {
            let idx = nodes.len();
            nodes.push(CoarseNode::Leaf {
                min,
                max,
                start,
                end,
            });
            return idx;
        }
        let mid = (start + end) / 2;
        entries[start..end].select_nth_unstable_by(mid - start, |a, b| {
            a.proj[best_axis].total_cmp(&b.proj[best_axis])
        });
        let left = Self::build_node(entries, start, mid, nodes);
        let right = Self::build_node(entries, mid, end, nodes);
        let idx = nodes.len();
        nodes.push(CoarseNode::Split {
            min,
            max,
            left,
            right,
        });
        idx
    }

    fn query(
        &self,
        q: &[f32; COARSE_PROJ_DIM],
        max_dist_sq: f32,
        mut visit: impl FnMut(&CoarseEntry),
    ) {
        let Some(root) = self.root else {
            return;
        };
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = root;
        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            match &self.nodes[node_idx] {
                CoarseNode::Leaf {
                    min,
                    max,
                    start,
                    end,
                } => {
                    if bbox_dist_sq(q, min, max) > max_dist_sq {
                        continue;
                    }
                    for entry in &self.entries[*start..*end] {
                        let mut d2 = 0.0f32;
                        for i in 0..COARSE_PROJ_DIM {
                            let diff = q[i] - entry.proj[i];
                            d2 += diff * diff;
                        }
                        if d2 <= max_dist_sq {
                            visit(entry);
                        }
                    }
                }
                CoarseNode::Split {
                    min,
                    max,
                    left,
                    right,
                } => {
                    if bbox_dist_sq(q, min, max) > max_dist_sq {
                        continue;
                    }
                    stack[sp] = *right;
                    stack[sp + 1] = *left;
                    sp += 2;
                }
            }
        }
    }
}

#[inline]
fn bbox_dist_sq(
    q: &[f32; COARSE_PROJ_DIM],
    min: &[f32; COARSE_PROJ_DIM],
    max: &[f32; COARSE_PROJ_DIM],
) -> f32 {
    let mut d = 0.0f32;
    for i in 0..COARSE_PROJ_DIM {
        let v = if q[i] < min[i] {
            min[i] - q[i]
        } else if q[i] > max[i] {
            q[i] - max[i]
        } else {
            0.0
        };
        d += v * v;
    }
    d
}

/// For every image that is `wanted`, the images it is a moved copy of, among
/// those that `against(other, image)` picks: shifted, cropped or zoomed a
/// little, and perhaps mirrored. Only images that are neither mostly dark nor
/// mostly light are compared. This is the slowest step of `--deep` (about 9 s
/// on CIFAR-10), so `progress` draws a one-line progress on stderr.
fn moved_copies(
    prints: &[&Fingerprint],
    wanted: impl Fn(usize) -> bool + Sync,
    against: impl Fn(usize, usize) -> bool + Sync,
    min_grey: f64,
    min_detail: f64,
    max_hash: u32,
    progress: bool,
) -> Vec<Vec<(usize, Moved)>> {
    let comparing = Progress::new("comparing images", prints.len(), progress);
    let basis = coarse_dct_basis();
    let earlier: Vec<(usize, CoarseBlocks, Option<CoarseBlocks>)> = (0..prints.len())
        .into_par_iter()
        .filter_map(|k| {
            let thumb = prints[k].thumb.as_deref()?;
            Some((k, coarse(thumb, 1.0)?, coarse(thumb, COARSE_ZOOM)))
        })
        .collect();
    let mut whole_entries = Vec::with_capacity(earlier.len());
    let mut middle_entries = Vec::with_capacity(earlier.len());
    for &(early, whole, middle) in &earlier {
        whole_entries.push(CoarseEntry {
            early,
            proj: project_coarse(&basis, &whole),
            blocks: whole,
        });
        if let Some(mid) = middle {
            middle_entries.push(CoarseEntry {
                early,
                proj: project_coarse(&basis, &mid),
                blocks: mid,
            });
        }
    }
    let whole_index = CoarseIndex::build(whole_entries);
    let middle_index = CoarseIndex::build(middle_entries);

    let mirrored = |&(mut cells, norm): &CoarseBlocks| {
        // Mirroring the thumbnail only reverses the columns of its block
        // sums. The centering mean and exact sum of squares do not change.
        for row in cells.as_chunks_mut::<{ COARSE as usize }>().0 {
            row.reverse();
        }
        (cells, norm)
    };
    let cosine = |a: &CoarseBlocks, b: &CoarseBlocks| {
        let dot: i32 =
            a.0.iter()
                .zip(&b.0)
                .map(|(&x, &y)| i32::from(x) * i32::from(y))
                .sum();
        f64::from(dot) / (a.1 * b.1)
    };
    let copies_of = |late: usize| -> Vec<(usize, Moved)> {
        let mut found = Vec::new();
        if !wanted(late) {
            return found;
        }
        let blocks = earlier.binary_search_by_key(&late, |&(k, _, _)| k);
        let (Some(thumb), Ok(blocks)) = (prints[late].thumb.as_deref(), blocks) else {
            return found;
        };
        let (_, whole, middle) = &earlier[blocks];
        let ways = [
            (false, *whole, *middle),
            (true, mirrored(whole), middle.as_ref().map(mirrored)),
        ];
        let mut picks: Vec<(f64, usize, bool)> = Vec::new();
        let mut hits: Vec<(usize, f64)> = Vec::new();
        for (mirror, own_whole, own_middle) in &ways {
            hits.clear();
            let own_whole_proj = project_coarse(&basis, own_whole);
            whole_index.query(&own_whole_proj, MAX_COARSE_PROJ_DIST_SQ, |entry| {
                if against(entry.early, late) {
                    let r = cosine(own_whole, &entry.blocks);
                    if r >= MIN_COARSE {
                        hits.push((entry.early, r));
                    }
                }
            });
            middle_index.query(&own_whole_proj, MAX_COARSE_PROJ_DIST_SQ, |entry| {
                if against(entry.early, late) {
                    let r = cosine(own_whole, &entry.blocks);
                    if r >= MIN_COARSE {
                        hits.push((entry.early, r));
                    }
                }
            });
            if let Some(own_middle) = own_middle {
                let own_mid_proj = project_coarse(&basis, own_middle);
                whole_index.query(&own_mid_proj, MAX_COARSE_PROJ_DIST_SQ, |entry| {
                    if against(entry.early, late) {
                        let r = cosine(own_middle, &entry.blocks);
                        if r >= MIN_COARSE {
                            hits.push((entry.early, r));
                        }
                    }
                });
            }
            hits.sort_unstable_by_key(|&(early, _)| early);
            let mut i = 0;
            while i < hits.len() {
                let early = hits[i].0;
                let mut best_r = hits[i].1;
                i += 1;
                while i < hits.len() && hits[i].0 == early {
                    best_r = best_r.max(hits[i].1);
                    i += 1;
                }
                picks.push((best_r, early, *mirror));
            }
        }
        picks.sort_by(|x, y| {
            y.0.total_cmp(&x.0)
                .then_with(|| x.1.cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
        });
        picks.truncate(MAX_MOVED_CANDIDATES);
        for mirror in [false, true] {
            if !picks.iter().any(|p| p.2 == mirror) {
                continue;
            }
            let own: Vec<u8> = if mirror {
                (0..PIX * PIX)
                    .map(|i| thumb[((i / PIX) * PIX + PIX - 1 - i % PIX) as usize])
                    .collect()
            } else {
                thumb.to_vec()
            };
            let a_mid = window(&own, 0.0, 0.0, 1.0, MOVED_MID);
            let a_fine = fine(&window(&own, 0.0, 0.0, 1.0, MOVED_MID + 2), MOVED_MID);
            let a_hash = window_hash(&a_mid);
            for &(_, early, _) in picks.iter().filter(|p| p.2 == mirror) {
                let Some(b) = prints[early].thumb.as_deref() else {
                    continue;
                };
                let (dx, dy, zoom, grey, detail, hash) = moved_match(&a_mid, &a_fine, a_hash, b);
                if grey >= min_grey && detail >= min_detail && hash <= max_hash {
                    let m = Moved {
                        mirror,
                        dx,
                        dy,
                        zoom,
                        grey,
                        detail,
                        hash,
                    };
                    found.push((early, m));
                }
            }
        }
        found
    };
    let moved = (0..prints.len())
        .into_par_iter()
        .map(|late| {
            let found = copies_of(late);
            comparing.step();
            found
        })
        .collect();
    comparing.finish();
    moved
}

/// The match of [`moved_copies`] whose grey levels correlate best.
fn best_moved(found: Vec<(usize, Moved)>) -> Option<(usize, Moved)> {
    found.into_iter().reduce(|best, next| {
        if next.1.grey > best.1.grey {
            next
        } else {
            best
        }
    })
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
/// copies of each other. `confirm` gives a pair at the turn its pixels match,
/// with their correlation, or `None` to veto it; it is asked only until each
/// image has its match.
fn matches(
    splits: &[&str],
    candidates_of: impl Fn(usize) -> Vec<Candidate> + Sync,
    confirm: impl Fn(&Candidate) -> Option<(Candidate, f64)> + Sync,
) -> Vec<Option<Match>> {
    let rank = |k: usize| (tier(splits[k]), k);
    (0..splits.len())
        .into_par_iter()
        .map(|late| {
            // The candidates with earlier images, seen from `late`: if the
            // other image turned looks like `late`, `late` turned the inverse
            // way looks like it.
            let mut options: Vec<(Candidate, usize)> = candidates_of(late)
                .into_iter()
                .filter_map(|c| {
                    let (c, early) = if c.a == late {
                        (c, c.b)
                    } else {
                        let turn = c.turn.inverse();
                        (
                            Candidate {
                                a: c.b,
                                b: c.a,
                                turn,
                                ..c
                            },
                            c.a,
                        )
                    };
                    (rank(early) < rank(late)).then_some((c, early))
                })
                .collect();
            options.sort_by_key(|(c, early)| {
                (
                    splits[*early] == splits[late],
                    c.dist,
                    c.turn != Turn::Same,
                    rank(*early),
                )
            });
            options.into_iter().find_map(|(c, early)| {
                confirm(&c).map(|(c, correlation)| Match {
                    other: early,
                    dist: c.dist,
                    turn: c.turn,
                    correlation,
                    leak: splits[early] != splits[late],
                })
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All candidate pairs among `hashes`, each once, as [`HashIndex`] and
    /// [`closest`] find them: image `a` turned `turn` has a hash within
    /// `max_dist` bits of image `b`'s hash as stored, at the smallest
    /// distance, unturned on a tie.
    fn turned_pairs(hashes: &[[u64; 8]], max_dist: u32) -> Vec<Candidate> {
        let index = HashIndex::new(hashes.iter().copied().enumerate(), max_dist);
        let mut out: Vec<Candidate> = (0..hashes.len())
            .into_par_iter()
            .flat_map_iter(|x| {
                index
                    .near(&hashes[x])
                    .into_iter()
                    .filter(move |&y| x < y)
                    .filter_map(move |y| closest(&hashes[x], &hashes[y], x, y, max_dist))
            })
            .collect();
        out.sort_unstable_by_key(|c| (c.a.min(c.b), c.a.max(c.b)));
        out
    }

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

    #[test]
    fn turned_pairs_brute_force() {
        // Turned hashes that differ, with copies that only one of the two
        // images finds: image j's stored hash is near image i turned, while j
        // turned is nowhere near i.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut hashes: Vec<[u64; 8]> = (0..200).map(|_| [0; 8].map(|_| next())).collect();
        for k in 0..60 {
            let mut copy = [0; 8].map(|_| next());
            copy[0] = hashes[k][k % 8] ^ (1 << (k % 64)) ^ (1 << ((k * 5) % 64));
            hashes.push(copy);
        }
        for max in [0, 1, 2, 4] {
            let mut brute = Vec::new();
            for i in 0..hashes.len() {
                for j in i + 1..hashes.len() {
                    let dists = (0..8).flat_map(|k| {
                        [(i, j), (j, i)].map(|(a, b)| {
                            let d = (hashes[a][k] ^ hashes[b][0]).count_ones();
                            (d, TURNS[k] != Turn::Same)
                        })
                    });
                    if let Some(best) = dists.filter(|&(d, _)| d <= max).min() {
                        brute.push((i, j, best));
                    }
                }
            }
            let found: Vec<(usize, usize, (u32, bool))> = turned_pairs(&hashes, max)
                .into_iter()
                .map(|c| (c.a.min(c.b), c.a.max(c.b), (c.dist, c.turn != Turn::Same)))
                .collect();
            // The copies are two bits away, or none for a few.
            assert!(max < 2 || brute.len() >= 60, "max_dist {max}");
            assert_eq!(found, brute, "max_dist {max}");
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

    /// A 32 x 32 white image with a bottle in the middle, `left` grey on its
    /// left edge shading to `right` on its right edge, and a label of grey
    /// `label` on its rows `band`.
    fn bottle(left: f64, right: f64, band: std::ops::Range<f64>, label: f64) -> GrayImage {
        GrayImage::from_fn(32, 32, |x, y| {
            let (px, py) = (f64::from(x) + 0.5 - 16.0, f64::from(y) + 0.5);
            let half = match py {
                py if !(4.0..=29.0).contains(&py) => -1.0,
                py if py < 11.0 => 2.0,
                py if py < 14.0 => 2.0 + 3.0 * (py - 11.0) / 3.0,
                _ => 5.0,
            };
            if px.abs() > half {
                return image::Luma([255]);
            }
            let t = (px + half) / (2.0 * half);
            let glass = left + (right - left) * t;
            image::Luma([if band.contains(&py) { label } else { glass } as u8])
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

    /// A 28 x 28 black image with a white stroke from (`x0`, `y0`) to
    /// (`x1`, `y1`), `width` pixels wide and bent sideways by `bend` pixels
    /// in the middle: a handwritten `1`.
    fn stroke(x0: f64, y0: f64, x1: f64, y1: f64, width: f64, bend: f64) -> GrayImage {
        GrayImage::from_fn(28, 28, |x, y| {
            let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let t = ((py - y0) / (y1 - y0)).clamp(0.0, 1.0);
            let centre = x0 + (x1 - x0) * t + bend * 4.0 * t * (1.0 - t);
            let along = (y0 - width / 2.0..=y1 + width / 2.0).contains(&py);
            let ink = (width / 2.0 + 0.5 - (px - centre).abs()).clamp(0.0, 1.0);
            image::Luma([if along { (ink * 255.0) as u8 } else { 0 }])
        })
    }

    #[test]
    fn different_strokes_on_black_are_not_copies() {
        // Two `1`s by different hands. Their middles look alike on the shared
        // black ground: the check of the middles alone took them for copies.
        let a = print(&stroke(13.0, 4.0, 14.0, 24.0, 2.5, 0.0));
        let b = print(&stroke(12.0, 4.0, 15.0, 24.0, 3.0, 0.0));
        assert!(a.even.is_some() && b.even.is_some());
        assert!(grey_correlation(&a, &b, Turn::Same) >= MIN_CORRELATION);
        assert!(detail_correlation(&a.detail, &b.detail, Turn::Same) >= MIN_DETAIL);
        for turn in TURNS {
            assert_eq!(pixel_match(&a, &b, turn), None, "{turn:?}");
        }
    }

    #[test]
    fn a_mirrored_copy_of_a_symmetric_scan_is_found() {
        // A brain scan seen from above: an oval, brighter towards the middle
        // and the same on both sides, with a small bright spot on the left.
        // It hashes alike mirrored or not, so the pair is found unturned; only
        // the pixels show that the copy is mirrored.
        let img = GrayImage::from_fn(96, 96, |x, y| {
            let (dx, dy) = ((f64::from(x) - 47.5) / 34.0, (f64::from(y) - 47.5) / 42.0);
            let d = dx * dx + dy * dy;
            let oval = if d < 1.0 {
                60.0 + 120.0 * (1.0 - d)
            } else {
                0.0
            };
            let (sx, sy) = (f64::from(x) - 30.0, f64::from(y) - 40.0);
            let spot = if sx * sx + sy * sy < 9.0 { 60.0 } else { 0.0 };
            image::Luma([(oval + spot) as u8])
        });
        let original = print(&img);
        let copy = print(&image::imageops::flip_horizontal(&img));
        let prints = [&copy, &original];
        let found = candidates(&prints, 4);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].turn, Turn::Same);
        assert_eq!(pixel_match(&copy, &original, Turn::Same), None);
        let (c, _) = confirm_pair(&prints, &found[0], 4).expect("the mirrored copy is confirmed");
        assert_eq!(c.turn, Turn::Mirror);
    }

    #[test]
    fn copies_of_strokes_on_black_are_found() {
        // The hashes of the fast thumbnails put the mirrored and the JPEG
        // copy 7 and 8 bits away from the original.
        use image::codecs::jpeg::JpegEncoder;
        let img = stroke(12.0, 4.0, 15.0, 24.0, 2.5, 2.0);
        let original = print(&img);
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(&mut buf, 70)
            .encode_image(&image::DynamicImage::ImageLuma8(img.clone()))
            .unwrap();
        let jpeg = image::load_from_memory(&buf).unwrap().to_luma8();
        let copies = [
            (image::imageops::flip_horizontal(&img), Turn::Mirror),
            (
                image::imageops::resize(&img, 56, 56, FilterType::CatmullRom),
                Turn::Same,
            ),
            (jpeg, Turn::Same),
        ];
        for (copy, turn) in &copies {
            let copy = print(copy);
            let found = candidates(&[&copy, &original], 4);
            assert_eq!(found.len(), 1, "{turn:?}");
            assert_eq!(found[0].turn, *turn);
            assert!(pixel_match(&copy, &original, *turn).is_some(), "{turn:?}");
        }
    }

    #[test]
    fn different_bottles_on_white_are_not_copies() {
        // A brown bottle and a clear one with a white cap, the same shape.
        // Their middles look alike on the shared white ground: the check of
        // the middles alone took them for copies, as it took different
        // bottles in CIFAR-100.
        let a = print(&bottle(40.0, 10.0, 0.0..0.0, 0.0));
        let b = print(&bottle(30.0, 150.0, 4.0..8.0, 230.0));
        assert!(a.even.as_ref().is_some_and(|e| e.negative));
        assert!(b.even.as_ref().is_some_and(|e| e.negative));
        assert!(grey_correlation(&a, &b, Turn::Same) >= MIN_CORRELATION);
        assert!(detail_correlation(&a.detail, &b.detail, Turn::Same) >= MIN_DETAIL);
        for turn in TURNS {
            assert_eq!(pixel_match(&a, &b, turn), None, "{turn:?}");
        }
    }

    #[test]
    fn copies_of_a_bottle_on_white_are_found() {
        // The hashes of the fast thumbnails put the mirrored, the enlarged
        // and the JPEG copy 5, 6 and 10 bits away from the original.
        use image::codecs::jpeg::JpegEncoder;
        let img = bottle(40.0, 10.0, 25.0..29.0, 220.0);
        let original = print(&img);
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(&mut buf, 70)
            .encode_image(&image::DynamicImage::ImageLuma8(img.clone()))
            .unwrap();
        let jpeg = image::load_from_memory(&buf).unwrap().to_luma8();
        let brighter = GrayImage::from_fn(32, 32, |x, y| {
            image::Luma([(f64::from(img.get_pixel(x, y)[0]) * 1.3).min(255.0) as u8])
        });
        let copies = [
            image::imageops::flip_horizontal(&img),
            image::imageops::resize(&img, 64, 64, FilterType::CatmullRom),
            jpeg,
            brighter,
        ];
        for (k, copy) in copies.iter().enumerate() {
            let copy = print(copy);
            let prints = [&copy, &original];
            let found = candidates(&prints, 4);
            assert_eq!(found.len(), 1, "copy {k}");
            assert!(confirm_pair(&prints, &found[0], 4).is_some(), "copy {k}");
        }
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

    /// A `w` x `h` window at (`x`, `y`) of a large textured scene: smooth
    /// waves under a grain of 4 x 4 pixel cells, both picked by `seed`.
    fn scene(x: u32, y: u32, w: u32, h: u32, seed: u32) -> GrayImage {
        let s = f64::from(seed);
        GrayImage::from_fn(w, h, |px, py| {
            let (u, v) = (f64::from(px + x), f64::from(py + y));
            let waves = 60.0 * (u / 37.0 + s).sin() * (v / 45.0 - s).cos()
                + 30.0 * ((u + v) / 21.0 + 2.0 * s).sin();
            let cell = ((px + x) / 4).wrapping_mul(73_856_093)
                ^ ((py + y) / 4).wrapping_mul(19_349_663)
                ^ seed.wrapping_mul(83_492_791);
            let grain = f64::from(cell.wrapping_mul(2_654_435_761) >> 27) - 16.0;
            image::Luma([(128.0 + waves + grain).clamp(0.0, 255.0) as u8])
        })
    }

    fn moved(prints: &[Fingerprint], splits: &[&str]) -> Vec<Option<(usize, Moved)>> {
        let refs: Vec<&Fingerprint> = prints.iter().collect();
        let rank = |k: usize| (tier(splits[k]), k);
        moved_copies(
            &refs,
            |late| tier(splits[late]) > 0,
            |early, late| rank(early) < rank(late) && splits[early] != splits[late],
            MIN_MOVED_GREY,
            MIN_MOVED_DETAIL,
            MAX_MOVED_HASH,
            false,
        )
        .into_iter()
        .map(best_moved)
        .collect()
    }

    #[test]
    fn moved_and_zoomed_copies_in_a_later_split_are_found() {
        use image::imageops::{FilterType, flip_horizontal, resize};
        let source = scene(0, 0, 128, 128, 5);
        // Moved by 5% of the image, cut to its middle 84% and enlarged back,
        // and mirrored after moving.
        let shifted = scene(6, 4, 128, 128, 5);
        let zoomed = resize(&scene(10, 10, 108, 108, 5), 128, 128, FilterType::Triangle);
        let mirrored = flip_horizontal(&scene(3, 7, 128, 128, 5));
        let other = scene(0, 0, 128, 128, 9);
        let prints: Vec<Fingerprint> = [&source, &shifted, &zoomed, &mirrored, &other]
            .iter()
            .map(|g| print(g))
            .collect();
        // Hashes and the aligned check miss the shifted copy.
        assert!(pixel_match(&prints[0], &prints[1], Turn::Same).is_none());
        let found = moved(&prints, &["train", "val", "val", "val", "val"]);
        assert_eq!(found[0], None, "the first split is never reported");
        for (k, mirror) in [(1, false), (2, false), (3, true)] {
            let (early, m) = found[k].unwrap_or_else(|| panic!("copy {k} is found"));
            assert_eq!((early, m.mirror), (0, mirror), "{k}: {m:?}");
        }
        let (_, z) = found[2].unwrap();
        assert!((z.zoom - 0.84).abs() < 0.04, "{z:?}");
        assert_eq!(found[4], None, "a different scene is not a copy");
        // Within one split, moved copies are not looked for.
        let found = moved(&prints[..2], &["train", "train"]);
        assert_eq!(found, vec![None, None]);
    }

    #[test]
    fn mirrored_moved_copy_keeps_the_first_tied_candidate_in_split_order() {
        let source = scene(0, 0, 128, 128, 5);
        let mirrored = image::imageops::flip_horizontal(&scene(3, 7, 128, 128, 5));
        let flat = GrayImage::new(128, 128);
        let prints = [
            print(&mirrored),
            print(&flat),
            print(&source),
            print(&source),
        ];
        let found = moved(
            &prints,
            &["images/test", "images/val", "a/train", "b/train"],
        );
        let (early, matched) = found[0].expect("mirrored copy is found");
        assert_eq!((early, matched.mirror), (2, true));
        assert_eq!(found[1..], [None, None, None]);
    }

    /// Bright sky over a darker field with the horizon at 40%: sky and field
    /// carry their own grain, picked by `seed`.
    fn horizon(seed: u32) -> GrayImage {
        GrayImage::from_fn(128, 128, |x, y| {
            let cell = (x / 4).wrapping_mul(73_856_093)
                ^ (y / 4).wrapping_mul(19_349_663)
                ^ seed.wrapping_mul(83_492_791);
            let grain = f64::from(cell.wrapping_mul(2_654_435_761) >> 28) - 8.0;
            let base = if y < 51 {
                210.0 - f64::from(y) * 0.4
            } else {
                90.0
            };
            image::Luma([(base + grain).clamp(0.0, 255.0) as u8])
        })
    }

    #[test]
    fn another_horizon_is_not_a_moved_copy() {
        // The horizon makes the grey levels of any two such pictures
        // correlate; the grain, which differs, must keep them apart.
        let prints = [print(&horizon(1)), print(&horizon(2))];
        assert_eq!(moved(&prints, &["train", "val"]), vec![None, None]);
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
        confirm: impl Fn(&Candidate) -> Option<f64> + Sync,
    ) -> Vec<Option<(usize, u32, bool)>> {
        let all = cands(hashes, max);
        let of = |x: usize| -> Vec<Candidate> {
            let mine = all.iter().filter(|c| c.a == x || c.b == x);
            mine.copied().collect()
        };
        matches(splits, of, |c| confirm(c).map(|r| (*c, r)))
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

    /// A 28 x 28 product-like garment image (neither mostly dark nor mostly
    /// light): a textured torso with configurable sleeve/hem shape.
    fn small_garment(sleeve_width: i32, hem_y: i32) -> GrayImage {
        GrayImage::from_fn(28, 28, |x, y| {
            let (ix, iy) = (x as i32, y as i32);
            let torso = (7..21).contains(&ix) && (5..hem_y).contains(&iy);
            let left_sleeve = (7 - sleeve_width..7).contains(&ix) && (5..14).contains(&iy);
            let right_sleeve = (21..21 + sleeve_width).contains(&ix) && (5..14).contains(&iy);
            let v = if torso || left_sleeve || right_sleeve {
                160 + ((ix * 7 + iy * 11) % 35)
            } else {
                35 + ((ix + iy) % 5)
            };
            image::Luma([v as u8])
        })
    }

    #[test]
    fn look_alike_small_products_are_not_copies() {
        // Two different 28 x 28 garments: their middles are nearly identical,
        // so the general middle check would match them, but the whole-thumbnail
        // check with MIN_SMALL_CORRELATION rejects them.
        let a = print(&small_garment(5, 25));
        let b = print(&small_garment(2, 22));
        assert!(a.small && b.small);
        assert!(a.even.is_none() && b.even.is_none());
        assert!(grey_correlation(&a, &b, Turn::Same) >= MIN_CORRELATION);
        assert!(detail_correlation(&a.detail, &b.detail, Turn::Same) >= MIN_DETAIL);
        for turn in TURNS {
            assert_eq!(pixel_match(&a, &b, turn), None, "{turn:?}");
        }
    }

    #[test]
    fn small_products_of_one_shape_with_other_prints_are_not_copies() {
        // One cut, two prints on the chest: the outlines agree, so the whole
        // thumbnails correlate, and only the middles tell them apart.
        let print_on = |shade: fn(i32, i32) -> i32| {
            let plain = small_garment(5, 25);
            GrayImage::from_fn(28, 28, |x, y| {
                let (ix, iy) = (x as i32, y as i32);
                let on_chest = (10..18).contains(&ix) && (9..17).contains(&iy);
                let v = i32::from(plain.get_pixel(x, y)[0]);
                let v = if on_chest { v + shade(ix, iy) } else { v };
                image::Luma([v.clamp(0, 255) as u8])
            })
        };
        let a = print(&print_on(|x, _| if x < 14 { 22 } else { -22 }));
        let b = print(&print_on(|_, y| if y < 13 { 22 } else { -22 }));
        assert!(a.small && b.small && a.even.is_none() && b.even.is_none());
        let (ta, tb) = (a.thumb.as_deref().unwrap(), b.thumb.as_deref().unwrap());
        let whole = whole_grey_correlation(ta, tb, Turn::Same);
        let middle = grey_correlation(&a, &b, Turn::Same);
        assert!(whole >= MIN_SMALL_CORRELATION, "{whole}");
        assert!(middle < MIN_CORRELATION, "{middle}");
        assert_eq!(pixel_match(&a, &b, Turn::Same), None);
    }

    #[test]
    fn copies_of_small_images_are_found() {
        let orig = small_garment(4, 24);
        let brighter = GrayImage::from_fn(28, 28, |x, y| {
            let p = orig.get_pixel(x, y)[0];
            image::Luma([p.saturating_add(15)])
        });
        let a = print(&orig);
        let b = print(&brighter);
        assert!(a.small && b.small);
        assert!(pixel_match(&a, &b, Turn::Same).is_some());
    }

    #[test]
    fn coarse_dct_basis_is_orthonormal() {
        let basis = coarse_dct_basis();
        for (i, a) in basis.iter().enumerate() {
            for (j, b) in basis.iter().enumerate() {
                let dot: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-5,
                    "dot({i}, {j}) = {dot}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn coarse_index_finds_all_brute_force_candidates_across_many_images() {
        // Generate > 100 images so the k-d tree splits across multiple levels.
        let mut prints = Vec::new();
        let mut splits = Vec::new();
        for seed in 0..80u32 {
            prints.push(print(&scene(0, 0, 128, 128, seed + 1)));
            splits.push("train");
        }
        // Plant shifted, mirrored, and unrelated val images.
        prints.push(print(&scene(4, 3, 128, 128, 1)));
        splits.push("val");
        prints.push(print(&image::imageops::flip_horizontal(&scene(
            3, 5, 128, 128, 42,
        ))));
        splits.push("val");
        for seed in 100..130u32 {
            prints.push(print(&scene(0, 0, 128, 128, seed)));
            splits.push("val");
        }

        let basis = coarse_dct_basis();
        let entries: Vec<CoarseEntry> = prints
            .iter()
            .enumerate()
            .filter_map(|(k, p)| {
                let blocks = coarse(p.thumb.as_deref()?, 1.0)?;
                Some(CoarseEntry {
                    early: k,
                    proj: project_coarse(&basis, &blocks),
                    blocks,
                })
            })
            .collect();
        let index = CoarseIndex::build(entries);
        for (q_idx, q_entry) in index.entries.iter().enumerate() {
            let mut indexed_hits = Vec::new();
            index.query(&q_entry.proj, MAX_COARSE_PROJ_DIST_SQ, |e| {
                let dot: i32 = q_entry
                    .blocks
                    .0
                    .iter()
                    .zip(&e.blocks.0)
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum();
                let r = f64::from(dot) / (q_entry.blocks.1 * e.blocks.1);
                if r >= MIN_COARSE {
                    indexed_hits.push(e.early);
                }
            });
            indexed_hits.sort_unstable();
            let mut brute_hits = Vec::new();
            for e in &index.entries {
                let dot: i32 = q_entry
                    .blocks
                    .0
                    .iter()
                    .zip(&e.blocks.0)
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum();
                let r = f64::from(dot) / (q_entry.blocks.1 * e.blocks.1);
                if r >= MIN_COARSE {
                    brute_hits.push(e.early);
                }
            }
            brute_hits.sort_unstable();
            assert_eq!(indexed_hits, brute_hits, "mismatch for query entry {q_idx}");
        }

        let found = moved(&prints, &splits);
        assert_eq!(found[80].map(|(e, m)| (e, m.mirror)), Some((0, false)));
        assert_eq!(found[81].map(|(e, m)| (e, m.mirror)), Some((41, true)));
    }
}
