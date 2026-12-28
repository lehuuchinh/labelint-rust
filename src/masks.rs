//! The masks of semantic segmentation datasets: for every image a second one,
//! whose pixels are class ids. Ultralytics' semantic task, MMSegmentation and
//! most other trainers read them.
//!
//! Masks are read the way Ultralytics reads them, so that a mask it cannot
//! train on is reported, and one it can train on is not.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::hash::Hash;
use std::io::Cursor;
use std::path::Path;

use image::{ColorType, ImageFormat, ImageReader};
use rayon::prelude::*;
use serde::Serialize;

use crate::model::{Dataset, Format, Item};
use crate::report::group_digits;
use crate::rules::{Issue, Rule, Severity};

/// The value of pixels that trainers leave out.
pub const IGNORED: u16 = 255;

/// Colours are counted up to this many.
const MAX_COLOURS: usize = 1000;
/// JPEG moves values by less than this, away from edges.
const JPEG_NOISE: u16 = 16;
/// Undefined values named in one message.
const MAX_LISTED: usize = 5;

/// What a mask file holds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mask {
    /// Width and height.
    pub size: (u32, u32),
    /// How many pixels have each value. Empty for a colour picture.
    pub pixels: BTreeMap<u16, u64>,
    /// The lossy format it is saved in, if it is: JPEG or WebP.
    pub lossy: Option<&'static str>,
    /// How many colours a colour picture has, up to 1,000. 0 for a mask with
    /// one value per pixel.
    pub colours: usize,
}

impl Mask {
    /// Whether the values can be taken for class ids.
    pub(crate) fn has_ids(&self) -> bool {
        self.colours == 0 && self.lossy.is_none()
    }
}

/// How the values of a dataset's masks become classes.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MaskValues {
    /// The `label_mapping` of data.yaml: the value to use instead of another.
    pub mapping: BTreeMap<u16, u16>,
    /// Whether there is a data.yaml, so that Ultralytics trains on it.
    pub ultralytics: bool,
}

/// What a pixel stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Meaning {
    /// Left out of training.
    Ignored,
    /// What is no object, in a dataset with one class.
    Background,
    /// A class, by its id.
    Class(i64),
    /// No class of the dataset.
    Undefined,
}

/// What the value of a pixel stands for in this dataset. With one class,
/// Ultralytics trains a binary model: 0 is the background and 1 the class.
pub(crate) fn meaning(ds: &Dataset, value: u16) -> Meaning {
    if value > 255 && ds.mask_values.ultralytics {
        return Meaning::Undefined;
    }
    let value = ds.mask_values.mapping.get(&value).copied().unwrap_or(value);
    if value == IGNORED && ds.classes.len() <= usize::from(IGNORED) {
        return Meaning::Ignored;
    }
    let id = i64::from(value);
    match ds.classes.as_slice() {
        _ if !ds.classes_known => Meaning::Class(id),
        [only] => match value {
            0 => Meaning::Background,
            1 => Meaning::Class(only.id),
            _ => Meaning::Undefined,
        },
        classes if classes.iter().any(|c| c.id == id) => Meaning::Class(id),
        _ => Meaning::Undefined,
    }
}

/// Fills [`Item::labels`] with the classes in each mask, in order.
pub(crate) fn find_classes(ds: &mut Dataset) {
    let labels: Vec<Vec<i64>> = ds
        .items
        .iter()
        .map(|item| {
            let masks = item.mask.iter().filter(|m| m.has_ids());
            let found: BTreeSet<i64> = masks
                .flat_map(|m| m.pixels.keys())
                .filter_map(|&value| match meaning(ds, value) {
                    Meaning::Class(id) => Some(id),
                    _ => None,
                })
                .collect();
            found.into_iter().collect()
        })
        .collect();
    for (item, labels) in ds.items.iter_mut().zip(labels) {
        item.labels = labels;
    }
}

/// Whether the mask of an image has a pixel to train on, be it background.
pub(crate) fn is_labelled(ds: &Dataset, item: &Item) -> bool {
    let mut values = item.mask.iter().flat_map(|m| m.pixels.keys());
    values.any(|&v| meaning(ds, v) != Meaning::Ignored)
}

/// Whether the masks say which classes they hold. When some are colour
/// pictures or JPEG files, or none marks an object, a class that seems unused
/// may well be there.
pub(crate) fn classes_are_clear(ds: &Dataset) -> bool {
    let mut masks = ds.items.iter().filter_map(|i| i.mask.as_ref());
    let binary = binary_masks(ds);
    masks.all(Mask::has_ids) && (binary.items.is_empty() || !binary.all)
}

/// The masks that mark an object with 255, by item.
#[derive(Default)]
struct Binary {
    items: Vec<usize>,
    /// Whether no other mask marks an object with a class id.
    all: bool,
}

/// Finds the masks with 0 and 255 only. When 255 is next to a class id above
/// 0 in a good mask, it marks pixels to leave out, as it should, and there
/// are none. JPEG masks count as well when nearly all their pixels are close
/// to one of the two.
fn binary_masks(ds: &Dataset) -> Binary {
    let mut out = Binary {
        items: Vec::new(),
        all: true,
    };
    for (i, item) in ds.items.iter().enumerate() {
        let Some(mask) = item.mask.as_ref().filter(|m| m.colours == 0) else {
            continue;
        };
        let near = mask.lossy.is_some();
        let (mut zero, mut ignored) = (false, false);
        let (mut classes, mut undefined, mut all) = (0, 0, 0);
        for (&value, &n) in &mask.pixels {
            all += n;
            let mapped = ds.mask_values.mapping.get(&value).copied();
            match mapped.unwrap_or(value) {
                // A `label_mapping` to 255 leaves pixels out on purpose.
                IGNORED if value != IGNORED => {}
                IGNORED => ignored = true,
                0 => zero = true,
                v if near && v < JPEG_NOISE => zero = true,
                v if near && v > IGNORED - JPEG_NOISE => ignored = true,
                _ if !near && matches!(meaning(ds, value), Meaning::Class(_)) => classes += n,
                _ => undefined += n,
            }
        }
        // Ids that are not defined say that something else is wrong here,
        // such as smoothed edges, apart from the few that JPEG makes.
        if undefined > 0 && (!near || undefined * 50 > all) {
            out.all = false;
            continue;
        }
        if classes > 0 && ignored {
            return Binary::default();
        }
        out.all &= classes == 0;
        if zero && ignored {
            out.items.push(i);
        }
    }
    out
}

/// Runs the mask checks.
pub(crate) fn check(ds: &Dataset) -> Vec<Issue> {
    if ds.format != Format::Masks {
        return Vec::new();
    }
    let masks: Vec<(usize, &Item, &Mask)> = ds
        .items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| Some((i, item, item.mask.as_ref()?)))
        .collect();
    let mut out = Vec::new();

    let binary = binary_masks(ds);
    if let Some(&i) = binary.items.first() {
        let n = masks.iter().filter(|(_, _, m)| m.colours == 0).count();
        let which = match n {
            1 => String::from("the mask holds"),
            n => format!("all {} masks hold", group_digits(n)),
        };
        let (trainers, or) = if ds.mask_values.ultralytics {
            (
                "Ultralytics ignores",
                ", or add `label_mapping: {255: 1}` to data.yaml",
            )
        } else {
            ("most trainers ignore", "")
        };
        if binary.all {
            let message = format!(
                "{which} only 0 and 255, and {trainers} 255, so the object is never learned; write it as 1{or}"
            );
            let issue = Issue::new(Rule::BinaryMask255, message);
            out.push(issue.file(ds.items[i].label_display()).on(i));
        } else {
            // A JPEG among them is reported as `lossy-mask`, and has to be
            // written again anyway.
            let some = binary.items.iter().filter(|&&i| {
                let mask = ds.items[i].mask.as_ref();
                mask.is_some_and(Mask::has_ids)
            });
            let some = some.map(|&i| {
                let message = format!(
                    "mask holds only 0 and 255, unlike others, and {trainers} 255, so its object is never learned; write it as its class id"
                );
                let mut issue = Issue::new(Rule::BinaryMask255, message);
                issue.severity = Severity::Warning;
                issue.file(ds.items[i].label_display()).on(i)
            });
            out.extend(some);
        }
    }

    let colours = masks.iter().filter(|(_, _, m)| m.colours > 0);
    let colours = colours.map(|&(i, item, mask)| {
        let n = match mask.colours {
            MAX_COLOURS.. => format!("{} or more", group_digits(MAX_COLOURS)),
            n => n.to_string(),
        };
        (i, item, format!("{n} colours"))
    });
    out.extend(one_or_each(
        Rule::ColorMask,
        colours.collect(),
        masks.len(),
        |found| format!("mask is a colour picture ({found}), not one class id per pixel"),
        |n, found| {
            format!(
                "{n} masks are colour pictures, not one class id per pixel; this one has {found}"
            )
        },
    ));

    let lossy = masks.iter().filter_map(|&(i, item, mask)| {
        let format = mask.lossy.filter(|_| mask.colours == 0)?;
        let found = format!("{} different values", mask.pixels.len());
        Some((i, item, format, found))
    });
    let lossy: Vec<_> = lossy.collect();
    let name = lossy.first().map_or("JPEG", |l| l.2);
    out.extend(one_or_each(
        Rule::LossyMask,
        lossy.into_iter().map(|(i, item, _, f)| (i, item, f)).collect(),
        masks.len(),
        |found| format!("mask is a {name} file, which changes class ids near edges: it holds {found}"),
        |n, found| {
            format!("{n} masks are {name} files, which changes class ids near edges: this one holds {found}")
        },
    ));

    if !ds.mask_values.ultralytics {
        // Another trainer may read these masks in its own way.
        for issue in &mut out {
            issue.severity = Severity::Warning;
        }
    }
    let each = masks.par_iter().filter(|(_, _, m)| m.has_ids());
    let each = each.flat_map_iter(|&(i, item, mask)| {
        // When 255 is the object everywhere, other masks show no object either.
        let binary =
            binary.items.binary_search(&i).is_ok() || (binary.all && !binary.items.is_empty());
        check_values(ds, item, mask, binary)
            .into_iter()
            .map(move |issue| issue.on(i))
    });
    out.extend(each.collect::<Vec<_>>());
    out
}

/// One issue for each mask, or a single one when it is how most masks of the
/// dataset are made.
fn one_or_each(
    rule: Rule,
    found: Vec<(usize, &Item, String)>,
    masks: usize,
    each: impl Fn(&str) -> String,
    one: impl Fn(&str, &str) -> String,
) -> Vec<Issue> {
    let n = found.len();
    if n <= 10 || n * 2 <= masks {
        let issues = found.into_iter().map(|(i, item, what)| {
            Issue::new(rule, each(&what))
                .file(item.label_display())
                .on(i)
        });
        return issues.collect();
    }
    let (i, item, what) = &found[0];
    let share = format!("{} of {}", group_digits(n), group_digits(masks));
    let issue = Issue::new(rule, one(&share, what));
    vec![issue.file(item.label_display()).on(*i)]
}

/// Checks the values of a mask. In a `binary` one, 255 is an object.
fn check_values(ds: &Dataset, item: &Item, mask: &Mask, binary: bool) -> Vec<Issue> {
    let mut undefined = Vec::new();
    let mut meanings = BTreeSet::new();
    for (&value, &n) in &mask.pixels {
        let meaning = meaning(ds, value);
        meanings.insert(meaning);
        if meaning == Meaning::Undefined {
            undefined.push((value, n));
        }
    }
    let issue = |rule: Rule, message: String| Issue::new(rule, message).file(item.label_display());
    if !undefined.is_empty() {
        // The ids with the most pixels are the ones to look at.
        undefined.sort_by_key(|&(value, n)| (std::cmp::Reverse(n), value));
        let listed: Vec<String> = undefined
            .iter()
            .take(MAX_LISTED)
            .map(|&(value, n)| {
                let unit = if n == 1 { "pixel" } else { "pixels" };
                format!("{value} ({} {unit})", group_digits(n as usize))
            })
            .collect();
        let more = match undefined.len() {
            0..=MAX_LISTED => String::new(),
            n => format!(" and {} more", n - MAX_LISTED),
        };
        let skipped = if ds.mask_values.ultralytics {
            "; Ultralytics skips the image"
        } else {
            ""
        };
        let ids = if undefined.len() == 1 { "id" } else { "ids" };
        return vec![issue(
            Rule::ClassOutOfRange,
            format!(
                "mask has class {ids} that the dataset does not define: {}{more}; {}{skipped}",
                listed.join(", "),
                valid_values(ds),
            ),
        )];
    }
    let class_is_background = |m: &Meaning| match m {
        Meaning::Ignored | Meaning::Background => true,
        Meaning::Class(id) => is_background(ds, *id),
        Meaning::Undefined => false,
    };
    if binary || meanings.is_empty() {
        Vec::new()
    } else if meanings.iter().all(|m| *m == Meaning::Ignored) {
        vec![issue(
            Rule::EmptyLabel,
            String::from("every pixel of the mask is 255, which trainers ignore"),
        )]
    } else if meanings.iter().all(class_is_background) {
        vec![issue(
            Rule::EmptyLabel,
            String::from("mask holds only background"),
        )]
    } else {
        Vec::new()
    }
}

/// The classes of a mask by their share of its pixels, the largest first.
pub(crate) fn describe(ds: &Dataset, mask: &Mask) -> String {
    if mask.colours > 0 {
        return String::from("mask is a colour picture");
    }
    if let Some(format) = mask.lossy {
        return format!("mask is a {format} file with {} values", mask.pixels.len());
    }
    let mut shares: BTreeMap<Meaning, u64> = BTreeMap::new();
    for (&value, &n) in &mask.pixels {
        *shares.entry(meaning(ds, value)).or_insert(0) += n;
    }
    let all = shares.values().sum::<u64>().max(1) as f64;
    let mut shares: Vec<(Meaning, u64)> = shares.into_iter().collect();
    shares.sort_by_key(|&(m, n)| (std::cmp::Reverse(n), m));
    let more = match shares.len() {
        0..=10 => String::new(),
        n => format!(" and {} more", n - 10),
    };
    let named = shares.iter().take(10).map(|&(m, n)| {
        let name = match m {
            Meaning::Ignored => String::from("ignored"),
            Meaning::Background => String::from("background"),
            Meaning::Undefined => String::from("not defined"),
            Meaning::Class(id) => match ds.classes.iter().find(|c| c.id == id) {
                Some(c) => format!("`{}` ({id})", c.name),
                None => format!("class {id}"),
            },
        };
        format!("{name} {:.1}%", 100.0 * n as f64 / all)
    });
    format!("mask with {}{more}", named.collect::<Vec<_>>().join(", "))
}

/// Whether the class is named as what is no object.
pub(crate) fn is_background(ds: &Dataset, id: i64) -> bool {
    let name = ds.classes.iter().find(|c| c.id == id).map(|c| &c.name);
    name.is_some_and(|n| {
        let n = n.trim_matches('_').to_lowercase();
        ["background", "bg"].contains(&n.as_str())
    })
}

/// The values that a mask of this dataset can hold.
fn valid_values(ds: &Dataset) -> String {
    let ids: Vec<i64> = ds.classes.iter().map(|c| c.id).collect();
    let classes = match (ds.classes.as_slice(), ids.last()) {
        ([], _) | (_, None) => return String::from("the dataset defines no class"),
        ([only], _) => format!("0 is background and 1 `{}`", only.name),
        (_, Some(last)) if ids.iter().copied().eq(0..=*last) => format!("0 to {last} are classes"),
        _ => {
            let ids: Vec<String> = ids.iter().map(i64::to_string).collect();
            format!("{} are classes", ids.join(", "))
        }
    };
    let mapped = if ds.mask_values.mapping.is_empty() {
        ""
    } else {
        ", after `label_mapping`"
    };
    format!("{classes} and 255 is ignored{mapped}")
}

/// The values of a mask, row by row, in as few bytes as they need: masks of
/// satellite images can have a hundred million pixels.
#[derive(Debug, PartialEq)]
pub(crate) enum Values {
    Narrow(Vec<u8>),
    Wide(Vec<u16>),
}

impl Values {
    fn is_empty(&self) -> bool {
        match self {
            Values::Narrow(v) => v.is_empty(),
            Values::Wide(v) => v.is_empty(),
        }
    }

    fn get(&self, i: usize) -> u16 {
        match self {
            Values::Narrow(v) => u16::from(v[i]),
            Values::Wide(v) => v[i],
        }
    }

    /// How many pixels have each value.
    fn counts(&self) -> BTreeMap<u16, u64> {
        fn count<T: Copy + Into<usize>>(values: &[T], room: usize) -> Vec<u64> {
            let mut counts = vec![0; room];
            for &v in values {
                counts[v.into()] += 1;
            }
            counts
        }
        let counts = match self {
            Values::Narrow(v) => count(v, 1 << 8),
            Values::Wide(v) => count(v, 1 << 16),
        };
        (0..=u16::MAX).zip(counts).filter(|(_, n)| *n > 0).collect()
    }
}

/// A mask, decoded.
pub(crate) struct Pixels {
    /// Width and height.
    size: (u32, u32),
    /// Empty for a colour picture.
    values: Values,
    lossy: Option<&'static str>,
    colours: usize,
}

/// Reads a mask and counts its values.
pub(crate) fn read(path: &Path) -> Result<Mask, String> {
    let pixels = decode(path)?;
    Ok(Mask {
        size: pixels.size,
        pixels: pixels.values.counts(),
        lossy: pixels.lossy,
        colours: pixels.colours,
    })
}

/// Reads the values of a mask; an error says why it cannot be read.
pub(crate) fn decode(path: &Path) -> Result<Pixels, String> {
    if crate::lint::is_lfs_pointer(path) {
        return Err(String::from(
            "mask is a Git LFS pointer, not an image; run `git lfs pull`",
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("cannot read file: {e}"))?;
    if bytes.starts_with(b"\x89PNG") {
        return decode_png(&bytes);
    }
    if bytes.starts_with(b"GIF8") {
        return decode_gif(&bytes);
    }
    let bad = |e: &dyn std::fmt::Display| format!("cannot decode mask: {e}");
    let reader = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| bad(&e))?;
    let lossy = match reader.format() {
        Some(ImageFormat::Jpeg) => Some("JPEG"),
        Some(ImageFormat::WebP) if is_lossy_webp(&bytes) => Some("lossy WebP"),
        _ => None,
    };
    let picture = reader.decode().map_err(|e| bad(&e))?;
    let size = (picture.width(), picture.height());
    let (values, colours) = match picture.color() {
        ColorType::L8 | ColorType::La8 => (Values::Narrow(picture.into_luma8().into_raw()), 0),
        ColorType::L16 | ColorType::La16 => (Values::Wide(picture.into_luma16().into_raw()), 0),
        ColorType::Rgb8 | ColorType::Rgba8 => {
            let (values, colours) = grey_or_colours(&picture.into_rgb8(), 3);
            (Values::Narrow(values), colours)
        }
        ColorType::Rgb16 | ColorType::Rgba16 => {
            let (values, colours) = grey_or_colours(&picture.into_rgb16(), 3);
            (Values::Wide(values), colours)
        }
        other => return Err(format!("cannot decode mask: its pixels are {other:?}")),
    };
    Ok(Pixels {
        size,
        values,
        lossy,
        colours,
    })
}

/// Whether a WebP file holds a lossy image (a `VP8 ` chunk; `VP8L` is
/// lossless).
fn is_lossy_webp(bytes: &[u8]) -> bool {
    let mut at = 12;
    while let Some(head) = bytes.get(at..at + 8) {
        if &head[..4] == b"VP8 " {
            return true;
        }
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        at = at.saturating_add(8 + len + len % 2);
    }
    false
}

/// Reads a PNG without turning palette indexes into colours, as the `image`
/// crate does: the indexes are the class ids.
fn decode_png(bytes: &[u8]) -> Result<Pixels, String> {
    let bad = |e: png::DecodingError| format!("cannot decode mask: {e}");
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(bad)?;
    let len = reader.output_buffer_size().ok_or("mask is too large")?;
    let mut buffer = vec![0; len];
    let frame = reader.next_frame(&mut buffer).map_err(bad)?;
    buffer.truncate(frame.buffer_size());
    let kind = frame.color_type;
    let (values, colours) = match frame.bit_depth as usize {
        16 => {
            let pairs = buffer.as_chunks::<2>().0.iter();
            let samples: Vec<u16> = pairs.map(|b| u16::from_be_bytes(*b)).collect();
            let (values, colours) = one_channel(samples, kind);
            (Values::Wide(values), colours)
        }
        8 => {
            let (values, colours) = one_channel(buffer, kind);
            (Values::Narrow(values), colours)
        }
        // Several pixels in a byte, the first in its highest bits. Every
        // reader spreads grey levels of 2 and 4 bits over 0 to 255. One bit
        // is 0 or 1 in Ultralytics.
        bits => {
            let scale = match (kind, bits) {
                (png::ColorType::Grayscale, 2) => 85,
                (png::ColorType::Grayscale, 4) => 17,
                _ => 1,
            };
            let unpack = |row: &[u8], x: usize| {
                let shift = 8 - bits - x * bits % 8;
                (row[x * bits / 8] >> shift & ((1 << bits) - 1)) * scale
            };
            let width = frame.width as usize;
            let rows = buffer.chunks_exact(frame.line_size);
            let values = rows.flat_map(|row| (0..width).map(move |x| unpack(row, x)));
            (Values::Narrow(values.collect()), 0)
        }
    };
    let values = match (kind, values) {
        (png::ColorType::Indexed, Values::Narrow(indexes)) => {
            let palette = reader.info().palette.as_deref().unwrap_or_default();
            Values::Narrow(palette_values(indexes, palette))
        }
        (_, values) => values,
    };
    Ok(Pixels {
        size: (frame.width, frame.height),
        values,
        lossy: None,
        colours,
    })
}

/// The first picture of a GIF, with the palette index of each pixel as its
/// class id.
fn decode_gif(bytes: &[u8]) -> Result<Pixels, String> {
    let bad = |e: gif::DecodingError| format!("cannot decode mask: {e}");
    let mut decoder = gif::DecodeOptions::new()
        .read_info(Cursor::new(bytes))
        .map_err(bad)?;
    let (width, height) = (usize::from(decoder.width()), usize::from(decoder.height()));
    // A file of 76 bytes can claim 65,535 x 65,535 pixels.
    if width * height > 1 << 29 {
        return Err(String::from("mask is too large"));
    }
    let frame = decoder.read_next_frame().map_err(bad)?;
    let frame = frame.ok_or("cannot decode mask: the GIF holds no picture")?;
    // The picture can cover a part of the canvas, and in a broken file it can
    // lie outside.
    let mut values = vec![0; width * height];
    let (left, columns) = (usize::from(frame.left), usize::from(frame.width));
    if left < width && columns > 0 {
        let rows = values.chunks_exact_mut(width).skip(frame.top.into());
        for (row, picture) in rows.zip(frame.buffer.chunks_exact(columns)) {
            let n = columns.min(width - left);
            row[left..left + n].copy_from_slice(&picture[..n]);
        }
    }
    Ok(Pixels {
        size: (width as u32, height as u32),
        values: Values::Narrow(values),
        lossy: None,
        colours: 0,
    })
}

/// The one value of each pixel in the samples of a PNG, or else the number of
/// its colours.
fn one_channel<T: Copy + Eq + Hash>(samples: Vec<T>, kind: png::ColorType) -> (Vec<T>, usize) {
    match kind {
        png::ColorType::Grayscale | png::ColorType::Indexed => (samples, 0),
        png::ColorType::GrayscaleAlpha => (samples.into_iter().step_by(2).collect(), 0),
        png::ColorType::Rgb | png::ColorType::Rgba => grey_or_colours(&samples, kind.samples()),
    }
}

/// The values of a palette image, as Ultralytics takes them: the indexes when
/// the palette has colours, and the grey levels when it has none, unless two
/// indexes in use have the same one.
fn palette_values(indexes: Vec<u8>, palette: &[u8]) -> Vec<u8> {
    let levels: Option<Vec<u8>> = palette
        .as_chunks::<3>()
        .0
        .iter()
        .map(|[r, g, b]| (r == g && g == b).then_some(*r))
        .collect();
    let Some(levels) = levels else {
        return indexes;
    };
    let mut used = [false; 256];
    for &i in &indexes {
        used[usize::from(i)] = true;
    }
    let mut taken = [false; 256];
    for i in (0..used.len()).filter(|&i| used[i]) {
        match levels.get(i) {
            Some(&level) if !taken[usize::from(level)] => taken[usize::from(level)] = true,
            _ => return indexes,
        }
    }
    let grey = indexes.into_iter().map(|i| levels[usize::from(i)]);
    grey.collect()
}

/// The values of a picture whose channels are all the same, or else the
/// number of its colours.
fn grey_or_colours<T: Copy + Eq + Hash>(samples: &[T], channels: usize) -> (Vec<T>, usize) {
    let pixels = || samples.chunks_exact(channels);
    if pixels().all(|p| p[0] == p[1] && p[1] == p[2]) {
        return (pixels().map(|p| p[0]).collect(), 0);
    }
    let mut colours = HashSet::new();
    for p in pixels() {
        if colours.insert([p[0], p[1], p[2]]) && colours.len() == MAX_COLOURS {
            break;
        }
    }
    (Vec::new(), colours.len())
}

/// Colours the pixels of `canvas` by their class, half as strong as the
/// picture. `canvas` shows the part of the image that starts at `origin`,
/// `scale` times as large; the image is `size` large, as its mask should be.
pub(crate) fn overlay(
    ds: &Dataset,
    pixels: &Pixels,
    canvas: &mut image::RgbImage,
    (size, origin, scale): ((u32, u32), (f64, f64), f64),
    colour_of: impl Fn(Meaning) -> Option<image::Rgb<u8>>,
) {
    if pixels.values.is_empty() {
        return;
    }
    let (mw, mh) = pixels.size;
    let mut colours: HashMap<u16, Option<image::Rgb<u8>>> = HashMap::new();
    let at = |c: u32, start: f64, image: u32, mask: u32| {
        let share = (start + (f64::from(c) + 0.5) / scale) / f64::from(image.max(1));
        ((share * f64::from(mask)) as u32).min(mask - 1) as usize
    };
    for (x, y, pixel) in canvas.enumerate_pixels_mut() {
        let (mx, my) = (at(x, origin.0, size.0, mw), at(y, origin.1, size.1, mh));
        let value = pixels.values.get(my * mw as usize + mx);
        let colour = colours.entry(value);
        if let Some(colour) = colour.or_insert_with(|| colour_of(meaning(ds, value))) {
            for (a, b) in pixel.0.iter_mut().zip(colour.0) {
                *a = ((u16::from(*a) + u16::from(b)) / 2) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Class;
    use png::{BitDepth, ColorType as Png};

    /// A PNG file, three pixels wide unless its data says otherwise.
    fn png(
        size: (u32, u32),
        kind: Png,
        depth: BitDepth,
        palette: Option<&[u8]>,
        data: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, size.0, size.1);
        encoder.set_color(kind);
        encoder.set_depth(depth);
        if let Some(p) = palette {
            encoder.set_palette(p.to_vec());
        }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
        out
    }

    fn values(png: &[u8]) -> Vec<u16> {
        let pixels = decode_png(png).unwrap();
        assert_eq!(pixels.colours, 0);
        let n = (pixels.size.0 * pixels.size.1) as usize;
        (0..n).map(|i| pixels.values.get(i)).collect()
    }

    #[test]
    fn png_values_are_those_ultralytics_reads() {
        let grey = |depth, data: &[u8]| values(&png((3, 1), Png::Grayscale, depth, None, data));
        assert_eq!(grey(BitDepth::Eight, &[0, 7, 255]), [0, 7, 255]);
        assert_eq!(
            grey(BitDepth::Sixteen, &[0, 7, 1, 44, 255, 255]),
            [7, 300, 65535]
        );
        assert_eq!(grey(BitDepth::One, &[0b0110_0000]), [0, 1, 1]);
        assert_eq!(grey(BitDepth::Two, &[0b0001_1100]), [0, 85, 255]);
        assert_eq!(grey(BitDepth::Four, &[0x01, 0xf0]), [0, 17, 255]);

        // The indexes of a palette with colours, two in a byte, on two lines.
        let colours = [0, 0, 0, 128, 0, 0, 0, 128, 0, 9, 9, 9];
        let two_lines = png(
            (3, 2),
            Png::Indexed,
            BitDepth::Four,
            Some(&colours),
            &[0x01, 0x20, 0x32, 0x10],
        );
        assert_eq!(values(&two_lines), [0, 1, 2, 3, 2, 1]);
        // The grey levels of one without, unless two are the same.
        let indexed = |palette: &[u8]| {
            let data = [0, 1, 1];
            values(&png(
                (3, 1),
                Png::Indexed,
                BitDepth::Eight,
                Some(palette),
                &data,
            ))
        };
        assert_eq!(indexed(&[0, 0, 0, 255, 255, 255]), [0, 255, 255]);
        assert_eq!(indexed(&[5, 5, 5, 5, 5, 5]), [0, 1, 1]);

        let alpha = png(
            (3, 1),
            Png::GrayscaleAlpha,
            BitDepth::Eight,
            None,
            &[1, 0, 2, 255, 3, 9],
        );
        assert_eq!(values(&alpha), [1, 2, 3]);
        let same = [1, 1, 1, 2, 2, 2, 255, 255, 255];
        let rgb = |data: &[u8]| png((3, 1), Png::Rgb, BitDepth::Eight, None, data);
        assert_eq!(values(&rgb(&same)), [1, 2, 255]);
        let red = decode_png(&rgb(&[0, 0, 0, 128, 0, 0, 128, 0, 0])).unwrap();
        assert_eq!((red.colours, red.size), (2, (3, 1)));
        assert!(red.values.is_empty());
        assert!(decode_png(&rgb(&same)[..40]).is_err());
    }

    #[test]
    fn gif_keeps_palette_indexes_as_class_ids() {
        // A picture of 2 x 2 pixels at (left, top) on a square canvas.
        let decoded = |canvas, left, top| {
            let mut file = Vec::new();
            let palette = [0, 0, 0, 255, 255, 255];
            let mut encoder = gif::Encoder::new(&mut file, canvas, canvas, &palette).unwrap();
            let mut frame = gif::Frame::from_indexed_pixels(2, 2, vec![1, 0, 1, 1], None);
            (frame.left, frame.top) = (left, top);
            encoder.write_frame(&frame).unwrap();
            drop(encoder);
            decode_gif(&file)
        };
        let ids = |left, top| {
            let pixels = decoded(3, left, top).unwrap();
            assert_eq!((pixels.size, pixels.colours), ((3, 3), 0));
            (0..9).map(|i| pixels.values.get(i)).collect::<Vec<u16>>()
        };
        assert_eq!(ids(0, 0), [1, 0, 0, 1, 1, 0, 0, 0, 0]);
        assert_eq!(ids(2, 1), [0, 0, 0, 0, 0, 1, 0, 0, 1]);
        // A broken file must not stop the program.
        assert_eq!(ids(5000, 0), [0; 9]);
        assert_eq!(ids(0, 60000), [0; 9]);
        assert_eq!(decoded(65535, 0, 0).err().unwrap(), "mask is too large");
    }

    #[test]
    fn values_are_counted() {
        let narrow = Values::Narrow(vec![0, 255, 0, 3]);
        assert_eq!(narrow.counts(), BTreeMap::from([(0, 2), (3, 1), (255, 1)]));
        let wide = Values::Wide(vec![0, 65535, 300, 300]);
        assert_eq!(
            wide.counts(),
            BTreeMap::from([(0, 1), (300, 2), (65535, 1)])
        );
    }

    fn mask(pixels: &[(u16, u64)]) -> Mask {
        Mask {
            size: (10, 10),
            pixels: pixels.iter().copied().collect(),
            ..Mask::default()
        }
    }

    fn dataset(names: &[&str], masks: Vec<Mask>) -> Dataset {
        let mut ds = Dataset::new(Format::Masks, "d");
        ds.classes = names
            .iter()
            .zip(0..)
            .map(|(name, id)| Class {
                id,
                name: name.to_string(),
            })
            .collect();
        ds.classes_known = !names.is_empty();
        ds.mask_values.ultralytics = true;
        for (i, mask) in masks.into_iter().enumerate() {
            ds.items.push(Item {
                rel_name: format!("{i}.png"),
                label_path: Some(format!("d/masks/{i}.png").into()),
                mask: Some(mask),
                ..Item::default()
            });
        }
        find_classes(&mut ds);
        ds
    }

    fn found(ds: &Dataset) -> Vec<(Rule, Option<usize>, String)> {
        let issues = check(ds).into_iter();
        issues.map(|i| (i.rule, i.item, i.message)).collect()
    }

    #[test]
    fn values_become_classes() {
        let mut ds = dataset(&["road", "sky"], vec![]);
        let all = |ds: &Dataset, v: &[u16]| v.iter().map(|&v| meaning(ds, v)).collect::<Vec<_>>();
        use Meaning::{Background, Class, Ignored, Undefined};
        assert_eq!(
            all(&ds, &[0, 1, 2, 255, 256]),
            [Class(0), Class(1), Undefined, Ignored, Undefined]
        );
        ds.mask_values.mapping = BTreeMap::from([(7, 0), (0, 255), (255, 1)]);
        assert_eq!(
            all(&ds, &[7, 0, 255, 1]),
            [Class(0), Ignored, Class(1), Class(1)]
        );
        // One class makes a binary model.
        let ds = dataset(&["polyp"], vec![]);
        assert_eq!(all(&ds, &[0, 1, 2]), [Background, Class(0), Undefined]);
        // Without names every value but 255 can be a class.
        let ds = dataset(&[], vec![]);
        assert_eq!(all(&ds, &[0, 9, 255]), [Class(0), Class(9), Ignored]);
    }

    #[test]
    fn undefined_ids_are_listed_with_the_most_pixels_first() {
        let many: Vec<(u16, u64)> = (0..=9).map(|v| (v, u64::from(v) * 1000 + 1)).collect();
        let ds = dataset(
            &["road", "sky"],
            vec![mask(&[(0, 9), (1, 9), (255, 9)]), mask(&many)],
        );
        assert_eq!(
            found(&ds),
            [(
                Rule::ClassOutOfRange,
                Some(1),
                String::from(
                    "mask has class ids that the dataset does not define: 9 (9,001 pixels), 8 (8,001 pixels), 7 (7,001 pixels), 6 (6,001 pixels), 5 (5,001 pixels) and 3 more; 0 to 1 are classes and 255 is ignored; Ultralytics skips the image"
                )
            )]
        );
        assert_eq!(ds.items[0].labels, [0, 1]);
    }

    #[test]
    fn masks_of_0_and_255_teach_nothing() {
        let binary = || mask(&[(0, 80), (255, 20)]);
        let mut ds = dataset(&["polyp"], vec![mask(&[(0, 100)]), binary(), binary()]);
        let rules = |ds: &Dataset| {
            found(ds)
                .into_iter()
                .map(|f| (f.0, f.1))
                .collect::<Vec<_>>()
        };
        // One issue, and none about the background or the unused class.
        assert_eq!(rules(&ds), [(Rule::BinaryMask255, Some(1))]);
        assert!(!classes_are_clear(&ds));
        // With this, 255 is the class.
        ds.mask_values.mapping.insert(255, 1);
        find_classes(&mut ds);
        assert_eq!(rules(&ds), [(Rule::EmptyLabel, Some(0))]);
        assert_eq!(ds.items[1].labels, [0]);
        // 255 next to a class id is meant to be left out.
        let border = mask(&[(0, 90), (1, 9), (255, 1)]);
        let ds = dataset(&["a", "b"], vec![binary(), border]);
        assert_eq!(rules(&ds), []);
        // Masks of two sources: only those with 255 are wrong.
        let good = mask(&[(0, 99), (1, 1)]);
        let ds = dataset(&["a", "b"], vec![good.clone(), binary(), good]);
        assert_eq!(rules(&ds), [(Rule::BinaryMask255, Some(1))]);
        assert_eq!(check(&ds)[0].severity, Severity::Warning);
        assert!(classes_are_clear(&ds));
        // One issue is enough for a JPEG.
        let jpeg = Mask {
            lossy: Some("JPEG"),
            ..binary()
        };
        let good = mask(&[(0, 99), (1, 1)]);
        let ds = dataset(&["polyp"], vec![good, jpeg]);
        assert_eq!(rules(&ds), [(Rule::LossyMask, Some(1))]);
        // 255 in a mask with smoothed edges does not show how it is meant.
        let smoothed = mask(&[(0, 80), (64, 3), (191, 3), (255, 14)]);
        let ds = dataset(&["polyp"], vec![smoothed, binary()]);
        assert_eq!(
            rules(&ds),
            [
                (Rule::BinaryMask255, Some(1)),
                (Rule::ClassOutOfRange, Some(0))
            ]
        );

        // JPEG blurs the two values.
        let blurred = Mask {
            lossy: Some("JPEG"),
            ..mask(&[(0, 700), (3, 9), (130, 1), (250, 40), (255, 250)])
        };
        let mut ds = dataset(&["polyp"], vec![blurred.clone(), blurred]);
        assert_eq!(
            rules(&ds),
            [
                (Rule::BinaryMask255, Some(0)),
                (Rule::LossyMask, Some(0)),
                (Rule::LossyMask, Some(1))
            ]
        );
        assert!(check(&ds).iter().all(|i| i.severity == Severity::Error));
        // Other trainers may turn 255 into 1 themselves.
        ds.mask_values.ultralytics = false;
        assert!(check(&ds).iter().all(|i| i.severity == Severity::Warning));
    }

    #[test]
    fn a_problem_of_most_masks_is_one_issue() {
        let colour = || Mask {
            colours: 3,
            ..Mask::default()
        };
        let some = vec![colour(), mask(&[(0, 1), (1, 1)]), colour()];
        let issues = found(&dataset(&["a", "b"], some));
        assert_eq!(issues.len(), 2);
        assert_eq!(
            issues[0],
            (
                Rule::ColorMask,
                Some(0),
                String::from("mask is a colour picture (3 colours), not one class id per pixel")
            )
        );
        let issues = found(&dataset(&["a", "b"], (0..12).map(|_| colour()).collect()));
        assert_eq!(
            issues,
            [(
                Rule::ColorMask,
                Some(0),
                String::from(
                    "12 of 12 masks are colour pictures, not one class id per pixel; this one has 3 colours"
                )
            )]
        );
    }

    #[test]
    fn masks_without_anything_to_learn_are_noted() {
        let ds = dataset(
            &["background", "cat"],
            vec![
                mask(&[(255, 100)]),
                mask(&[(0, 90), (255, 10)]),
                mask(&[(0, 90), (1, 9), (255, 1)]),
            ],
        );
        let notes: Vec<(Rule, Option<usize>)> =
            found(&ds).into_iter().map(|f| (f.0, f.1)).collect();
        assert_eq!(
            notes,
            [(Rule::EmptyLabel, Some(0)), (Rule::EmptyLabel, Some(1))]
        );
    }

    #[test]
    fn lossy_webp_is_told_from_lossless() {
        let chunk = |name: &[u8; 4], data: &[u8]| {
            let mut c = name.to_vec();
            c.extend((data.len() as u32).to_le_bytes());
            c.extend(data);
            c.resize(c.len() + data.len() % 2, 0);
            c
        };
        let file = |chunks: Vec<Vec<u8>>| [b"RIFF\0\0\0\0WEBP".to_vec(), chunks.concat()].concat();
        assert!(is_lossy_webp(&file(vec![chunk(b"VP8 ", &[1, 2])])));
        assert!(!is_lossy_webp(&file(vec![chunk(b"VP8L", b"VP8 ")])));
        let extended = vec![chunk(b"VP8X", &[0; 9]), chunk(b"VP8 ", &[1])];
        assert!(is_lossy_webp(&file(extended)));
    }
}
