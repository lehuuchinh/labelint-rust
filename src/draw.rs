//! Pictures of an image with its labels drawn on it, for people and agents
//! who need to see what an issue is about.
//!
//! Every object is outlined in a color of its class and numbered with its
//! index in the image, the `annotation` of the JSON report. One object can be
//! highlighted in red, and the picture can be cropped around it. A mask is laid
//! over the image in the colors of its classes, white where it is ignored and
//! red where it is not defined.

use image::imageops::{self, FilterType};
use image::{DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage};

use crate::error::{Error, Result};
use crate::masks::Meaning;
use crate::model::{Annotation, Dataset, Format, Item, Shape, Space, display_path};

/// What to draw.
#[derive(Debug, Clone, Copy)]
pub struct DrawOptions {
    /// The object to highlight: an index into the image's annotations.
    pub highlight: Option<usize>,
    /// Show only the area around the highlighted object, enlarged.
    pub crop: bool,
    /// The longest side of the picture, in pixels.
    pub max_side: u32,
}

impl Default for DrawOptions {
    fn default() -> Self {
        DrawOptions {
            highlight: None,
            crop: false,
            max_side: 1024,
        }
    }
}

/// A drawn image, and a description of what is on it.
#[derive(Debug, Clone)]
pub struct Drawing {
    /// The picture.
    pub image: RgbImage,
    /// One line per object, then notes: which number is which class and where.
    pub legend: String,
}

/// The highlighted object's color.
const HIGHLIGHT: Rgb<u8> = Rgb([255, 32, 32]);

/// Class colors: bright and far from the highlight red.
const COLORS: [Rgb<u8>; 8] = [
    Rgb([255, 214, 0]),
    Rgb([0, 220, 255]),
    Rgb([60, 255, 60]),
    Rgb([255, 120, 255]),
    Rgb([255, 150, 40]),
    Rgb([120, 140, 255]),
    Rgb([255, 255, 255]),
    Rgb([0, 255, 170]),
];

/// Finds the image `name` in `ds`: by its path as labelint shows it (the
/// `image` of a report), by the same file, or by the end of its path when
/// only one image matches.
pub fn find_item(ds: &Dataset, name: &str) -> Option<usize> {
    let wanted = display_path(std::path::Path::new(name));
    if let Some(i) = ds.items.iter().position(|it| it.image_display() == wanted) {
        return Some(i);
    }
    let abs = |p: &std::path::Path| std::path::absolute(p).ok();
    if let Some(target) = abs(std::path::Path::new(name))
        && let Some(i) = ds
            .items
            .iter()
            .position(|it| abs(&it.image_path).as_ref() == Some(&target))
    {
        return Some(i);
    }
    let suffix = format!("/{}", wanted.trim_start_matches('/'));
    let mut matches = ds.items.iter().enumerate().filter(|(_, it)| {
        let shown = it.image_display();
        shown.ends_with(&suffix) || it.rel_name == wanted
    });
    match (matches.next(), matches.next()) {
        (Some((i, _)), None) => Some(i),
        _ => None,
    }
}

/// Decodes the image at `path` and turns it as its EXIF orientation tag says,
/// the way viewers and trainers show it and its labels are drawn for it.
pub(crate) fn open_upright(path: &std::path::Path) -> image::ImageResult<DynamicImage> {
    let mut decoder = ImageReader::open(path)?.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut picture = DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);
    Ok(picture)
}

/// Draws image `index` of `ds` with its labels.
pub fn draw(ds: &Dataset, index: usize, opts: &DrawOptions) -> Result<Drawing> {
    let item = ds
        .items
        .get(index)
        .ok_or_else(|| Error::Invalid(format!("the dataset has no image {index}")))?;
    if let Some(k) = opts.highlight
        && k >= item.annotations.len()
    {
        return Err(Error::Invalid(format!(
            "`{}` has {} objects, so there is no object {k}",
            item.image_display(),
            item.annotations.len()
        )));
    }
    let picture = open_upright(&item.image_path)
        .map_err(|e| Error::Invalid(format!("cannot read `{}`: {e}", item.image_display())))?
        .to_rgb8();
    let (iw, ih) = picture.dimensions();
    let boxes: Vec<Option<[f64; 4]>> = item
        .annotations
        .iter()
        .map(|a| pixel_box(a, iw, ih))
        .collect();

    // The part of the image to show, in image pixels.
    let mut region = [0.0, 0.0, f64::from(iw), f64::from(ih)];
    if opts.crop
        && let Some(b) = opts.highlight.and_then(|k| boxes[k])
    {
        let margin = ((b[2] - b[0]).max(b[3] - b[1]) * 0.5).max(32.0);
        region = [
            (b[0] - margin).max(0.0).floor(),
            (b[1] - margin).max(0.0).floor(),
            (b[2] + margin).min(f64::from(iw)).ceil(),
            (b[3] + margin).min(f64::from(ih)).ceil(),
        ];
    }
    let (rx, ry) = (region[0] as u32, region[1] as u32);
    let rw = ((region[2] - region[0]) as u32).max(1);
    let rh = ((region[3] - region[1]) as u32).max(1);
    let longest = f64::from(rw.max(rh));
    let max_side = f64::from(opts.max_side.max(64));
    // Shrink to fit. Enlarge a small image to 640 pixels and a small crop to
    // 512, at most four times, so that thin outlines and tags stay readable.
    let target: f64 = if opts.crop { 512.0 } else { 640.0 };
    let scale = (max_side.min(target.max(longest)) / longest).min(4.0);
    let (w, h) = (
        ((f64::from(rw) * scale).round() as u32).max(1),
        ((f64::from(rh) * scale).round() as u32).max(1),
    );
    let cropped = imageops::crop_imm(&picture, rx, ry, rw, rh).to_image();
    let mut canvas = if (w, h) == (rw, rh) {
        cropped
    } else {
        imageops::resize(&cropped, w, h, FilterType::Triangle)
    };
    let to_canvas = |x: f64, y: f64| ((x - region[0]) * scale, (y - region[1]) * scale);
    let thickness = (f64::from(w.max(h)) / 400.0).round().max(2.0) as i64;
    let digit_scale = (f64::from(w.max(h)) / 240.0).round().max(2.0) as i64;

    let index_of = ds.class_index();
    if item.mask.as_ref().is_some_and(|m| m.colours == 0)
        && let Some(pixels) = item.label_path.as_deref().map(crate::masks::decode)
    {
        let pixels =
            pixels.map_err(|e| Error::Invalid(format!("`{}`: {e}", item.label_display())))?;
        crate::masks::overlay(
            ds,
            &pixels,
            &mut canvas,
            ((iw, ih), (region[0], region[1]), scale),
            |meaning| match meaning {
                Meaning::Class(id) if crate::masks::is_background(ds, id) => None,
                Meaning::Class(0) if !ds.classes_known => None,
                Meaning::Class(id) => {
                    let c = index_of.get(&id).copied().unwrap_or(0);
                    Some(COLORS[c % COLORS.len()])
                }
                Meaning::Undefined => Some(HIGHLIGHT),
                Meaning::Ignored => Some(Rgb([255, 255, 255])),
                Meaning::Background => None,
            },
        );
    }
    let mut tags = Vec::new();
    let mut order: Vec<usize> = (0..item.annotations.len()).collect();
    // The highlighted object is drawn last, on top.
    order.sort_by_key(|&k| Some(k) == opts.highlight);
    for k in order {
        let ann = &item.annotations[k];
        let lit = Some(k) == opts.highlight;
        // A crop leaves out the objects wholly outside it, tags included.
        if let Some(b) = boxes[k]
            && (b[2] < region[0] || b[0] > region[2] || b[3] < region[1] || b[1] > region[3])
        {
            continue;
        }
        let color = if lit {
            HIGHLIGHT
        } else {
            let c = index_of.get(&ann.class_id).copied().unwrap_or(0);
            COLORS[c % COLORS.len()]
        };
        let t = if lit { thickness + 1 } else { thickness };
        if let Some(rings) = pixel_polygons(ann, iw, ih) {
            for ring in rings {
                let pts: Vec<(f64, f64)> = ring.iter().map(|&(x, y)| to_canvas(x, y)).collect();
                for (i, &a) in pts.iter().enumerate() {
                    line(&mut canvas, a, pts[(i + 1) % pts.len()], t, color);
                }
            }
        }
        let Some(b) = boxes[k] else { continue };
        let (x0, y0) = to_canvas(b[0], b[1]);
        let (x1, y1) = to_canvas(b[2], b[3]);
        if !matches!(ann.shape, Shape::Polygon | Shape::OrientedBox) || lit {
            rect(&mut canvas, (x0, y0), (x1, y1), t, color);
        }
        for (x, y) in pixel_keypoints(ann, iw, ih) {
            let (cx, cy) = to_canvas(x, y);
            let r = t + 1;
            fill(
                &mut canvas,
                cx as i64 - r,
                cy as i64 - r,
                2 * r + 1,
                2 * r + 1,
                color,
            );
        }
        number(&mut canvas, (x0, y0), k, digit_scale, color, &mut tags);
    }

    let legend = legend(
        ds,
        item,
        &boxes,
        opts.highlight,
        (iw, ih),
        opts.crop.then_some(region),
    );
    Ok(Drawing {
        image: canvas,
        legend,
    })
}

/// Puts `second` to the right of `first`, scaled to the height of `first`,
/// with a small gap, to compare two copies. The legends follow one another.
///
/// When that would make `second` wider than `max_side`, both get the lower
/// height at which it fits, so that a wide image next to a tall one does not
/// make a huge picture.
pub fn side_by_side(first: Drawing, second: Drawing, max_side: u32) -> Drawing {
    const GAP: u32 = 8;
    let scale = |size: u32, by: u32, of: u32| {
        (u64::from(size) * u64::from(by) / u64::from(of.max(1))).max(1) as u32
    };
    let (first, second, legend) = (
        first.image,
        second.image,
        format!("{}{}", first.legend, second.legend),
    );
    let fits = scale(second.height(), max_side, second.width());
    let h = first.height().min(fits);
    let at_height = |image: RgbImage| {
        if image.height() == h {
            return image;
        }
        let w = scale(image.width(), h, image.height());
        imageops::resize(&image, w, h, FilterType::Triangle)
    };
    let (first, second) = (at_height(first), at_height(second));
    let x = first.width() + GAP;
    let mut canvas = RgbImage::from_pixel(x + second.width(), h, Rgb([32, 32, 32]));
    imageops::overlay(&mut canvas, &first, 0, 0);
    imageops::overlay(&mut canvas, &second, i64::from(x), 0);
    Drawing {
        image: canvas,
        legend,
    }
}

/// The box of an object in image pixels, or `None` without a known size.
fn pixel_box(a: &Annotation, w: u32, h: u32) -> Option<[f64; 4]> {
    let b = a.pixel_bbox(Some((w, h)))?;
    Some([b.x0, b.y0, b.x1, b.y1])
}

fn to_pixels(a: &Annotation, w: u32, h: u32) -> (f64, f64) {
    match a.space {
        Space::Normalized => (f64::from(w), f64::from(h)),
        Space::Pixel => (1.0, 1.0),
    }
}

fn pixel_polygons(a: &Annotation, w: u32, h: u32) -> Option<Vec<Vec<(f64, f64)>>> {
    let g = a.geometry.as_ref()?;
    if g.polygons.is_empty() {
        return None;
    }
    let (sx, sy) = to_pixels(a, w, h);
    Some(
        g.polygons
            .iter()
            .map(|r| r.chunks(2).map(|p| (p[0] * sx, p[1] * sy)).collect())
            .filter(|r: &Vec<(f64, f64)>| r.len() >= 2)
            .collect(),
    )
}

fn pixel_keypoints(a: &Annotation, w: u32, h: u32) -> Vec<(f64, f64)> {
    let (sx, sy) = to_pixels(a, w, h);
    a.geometry
        .iter()
        .flat_map(|g| &g.keypoints)
        .filter(|p| p[2] > 0.0)
        .map(|p| (p[0] * sx, p[1] * sy))
        .collect()
}

fn fill(img: &mut RgbImage, x: i64, y: i64, w: i64, h: i64, color: Rgb<u8>) {
    let (iw, ih) = (i64::from(img.width()), i64::from(img.height()));
    for py in y.max(0)..(y + h).min(ih) {
        for px in x.max(0)..(x + w).min(iw) {
            img.put_pixel(px as u32, py as u32, color);
        }
    }
}

/// A line `t` pixels thick.
fn line(img: &mut RgbImage, a: (f64, f64), b: (f64, f64), t: i64, color: Rgb<u8>) {
    let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil().max(1.0);
    if !steps.is_finite() || steps > 1e5 {
        return;
    }
    let half = t / 2;
    for i in 0..=steps as i64 {
        let f = i as f64 / steps;
        let x = (a.0 + (b.0 - a.0) * f).round() as i64;
        let y = (a.1 + (b.1 - a.1) * f).round() as i64;
        fill(img, x - half, y - half, t, t, color);
    }
}

fn rect(img: &mut RgbImage, a: (f64, f64), b: (f64, f64), t: i64, color: Rgb<u8>) {
    line(img, a, (b.0, a.1), t, color);
    line(img, (b.0, a.1), b, t, color);
    line(img, b, (a.0, b.1), t, color);
    line(img, (a.0, b.1), a, t, color);
}

/// 3 x 5 pixel digits, one row per byte (bit 2 is the left column).
const DIGITS: [[u8; 5]; 10] = [
    [7, 5, 5, 5, 7],
    [2, 6, 2, 2, 7],
    [7, 1, 7, 4, 7],
    [7, 1, 7, 1, 7],
    [5, 5, 7, 1, 1],
    [7, 4, 7, 1, 7],
    [7, 4, 7, 5, 7],
    [7, 1, 1, 1, 1],
    [7, 5, 7, 5, 7],
    [7, 5, 7, 1, 7],
];

/// Writes `n` on a tag of `color` at the top-left corner of a box. A tag
/// that would cover one in `placed` moves to its right, so that boxes drawn
/// on top of each other (duplicates) show both numbers.
fn number(
    img: &mut RgbImage,
    (x, y): (f64, f64),
    n: usize,
    s: i64,
    color: Rgb<u8>,
    placed: &mut Vec<[i64; 4]>,
) {
    let text = n.to_string();
    let (tw, th) = (text.len() as i64 * 4 * s + s, 7 * s);
    let (iw, ih) = (i64::from(img.width()), i64::from(img.height()));
    // Above the box when there is room, else inside it; always on the image.
    let mut ty = y.round() as i64 - th;
    if ty < 0 {
        ty = y.round() as i64;
    }
    let mut ty = ty.clamp(0, (ih - th).max(0));
    let mut tx = (x.round() as i64).clamp(0, (iw - tw).max(0));
    for _ in 0..placed.len() {
        let Some(other) = placed
            .iter()
            .find(|o| tx < o[2] && o[0] < tx + tw && ty < o[3] && o[1] < ty + th)
        else {
            break;
        };
        tx = other[2] + s;
        if tx + tw > iw {
            (tx, ty) = (0, (other[3] + s).min((ih - th).max(0)));
        }
    }
    placed.push([tx, ty, tx + tw, ty + th]);
    fill(img, tx, ty, tw, th, color);
    let luma =
        0.299 * f64::from(color[0]) + 0.587 * f64::from(color[1]) + 0.114 * f64::from(color[2]);
    let ink = if luma > 140.0 {
        Rgb([0, 0, 0])
    } else {
        Rgb([255, 255, 255])
    };
    for (i, d) in text.bytes().enumerate() {
        let glyph = DIGITS[usize::from(d - b'0')];
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..3 {
                if bits & (4 >> col) != 0 {
                    fill(
                        img,
                        tx + s + (i as i64 * 4 + col) * s,
                        ty + s + row as i64 * s,
                        s,
                        s,
                        ink,
                    );
                }
            }
        }
    }
}

fn legend(
    ds: &Dataset,
    item: &Item,
    boxes: &[Option<[f64; 4]>],
    highlight: Option<usize>,
    (w, h): (u32, u32),
    region: Option<[f64; 4]>,
) -> String {
    let names = ds.class_index();
    let contents = if ds.format.is_classification() {
        let classes: Vec<String> = item
            .labels
            .iter()
            .map(|id| match names.get(id) {
                Some(&i) => format!("`{}` ({id})", ds.classes[i].name),
                None => format!("{id} (not in the class list)"),
            })
            .collect();
        match classes.len() {
            0 => String::from("no class"),
            1 => format!("class {}", classes[0]),
            _ => format!("classes {}", classes.join(", ")),
        }
    } else if ds.format == Format::Masks {
        match &item.mask {
            Some(mask) => crate::masks::describe(ds, mask),
            None => String::from("no mask"),
        }
    } else {
        match item.annotations.len() {
            1 => String::from("1 object"),
            n => format!("{n} objects"),
        }
    };
    let mut out = format!(
        "{} ({w}x{h} px{}): {contents}",
        item.image_display(),
        if item.split.is_empty() {
            String::new()
        } else {
            format!(", split `{}`", item.split)
        },
    );
    if let Some(r) = region {
        out.push_str(&format!(
            "; showing [{}, {}, {}, {}], enlarged where small",
            r[0], r[1], r[2], r[3]
        ));
    }
    out.push('\n');
    for (k, (ann, b)) in item.annotations.iter().zip(boxes).enumerate() {
        let class = match names.get(&ann.class_id) {
            Some(&i) => format!("`{}` ({})", ds.classes[i].name, ann.class_id),
            None => format!("class {} (not in the class list)", ann.class_id),
        };
        let place = match b {
            Some(b) => format!("[{:.0}, {:.0}, {:.0}, {:.0}] px", b[0], b[1], b[2], b[3]),
            None => String::from("(no size)"),
        };
        let shape = match ann.shape {
            Shape::Box => String::new(),
            Shape::Polygon => String::from(", polygon"),
            Shape::OrientedBox => String::from(", oriented box"),
            Shape::Keypoints => String::from(", with keypoints"),
        };
        // The values as a YOLO line writes them, to spot typos.
        let yolo = match (ann.space, ann.shape) {
            (Space::Normalized, Shape::Box | Shape::Keypoints) => {
                let b = ann.bbox;
                format!(
                    " (YOLO {} {} {} {})",
                    short((b.x0 + b.x1) / 2.0),
                    short((b.y0 + b.y1) / 2.0),
                    short(b.width()),
                    short(b.height())
                )
            }
            _ => String::new(),
        };
        let at = match (ann.line, ann.source_id) {
            (Some(l), _) => format!(", line {l}"),
            (None, Some(n)) if ds.format == Format::LabelStudio => format!(", region {n}"),
            (None, Some(id)) => format!(", annotation id {id}"),
            _ => String::new(),
        };
        let lit = if Some(k) == highlight {
            "  <- highlighted in red"
        } else {
            ""
        };
        out.push_str(&format!("{k}: {class} {place}{yolo}{shape}{at}{lit}\n"));
    }
    out
}

/// A value with at most six decimals and no trailing zeros.
fn short(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" || s.is_empty() {
        String::from("0")
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_are_drawn_in_contrasting_ink() {
        let mut img = RgbImage::new(40, 20);
        number(
            &mut img,
            (0.0, 0.0),
            7,
            2,
            Rgb([255, 214, 0]),
            &mut Vec::new(),
        );
        // The tag is yellow, the 7's top bar black.
        assert_eq!(*img.get_pixel(0, 0), Rgb([255, 214, 0]));
        assert_eq!(*img.get_pixel(2, 2), Rgb([0, 0, 0]));
    }

    #[test]
    fn tags_of_boxes_on_top_of_each_other_do_not_cover_each_other() {
        let mut img = RgbImage::new(100, 50);
        let mut placed = Vec::new();
        number(&mut img, (10.0, 20.0), 0, 2, COLORS[0], &mut placed);
        number(&mut img, (10.0, 20.0), 1, 2, HIGHLIGHT, &mut placed);
        assert_eq!(placed.len(), 2);
        assert!(placed[1][0] >= placed[0][2], "{placed:?}");
        // Both tags are on the image.
        assert_eq!(*img.get_pixel(10, 6), COLORS[0]);
        assert_eq!(*img.get_pixel(placed[1][0] as u32, 6), HIGHLIGHT);
    }

    #[test]
    fn lines_stay_on_the_image() {
        let mut img = RgbImage::new(10, 10);
        line(&mut img, (-5.0, 5.0), (20.0, 5.0), 3, HIGHLIGHT);
        assert_eq!(*img.get_pixel(0, 5), HIGHLIGHT);
        assert_eq!(*img.get_pixel(9, 4), HIGHLIGHT);
        assert_eq!(*img.get_pixel(5, 0), Rgb([0, 0, 0]));
    }
}
