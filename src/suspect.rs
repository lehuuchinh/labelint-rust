//! `lint --embed`: labels that the pictures themselves contradict.
//!
//! DINOv2, a vision model that was trained without labels, turns every
//! labelled object into a vector. Objects of one kind get similar vectors, so
//! the labels of a dataset can be checked against each other, without a model
//! trained on it. [`Rule::SuspectClass`] reports an object when both of two
//! tests name the same other class:
//!
//! - its nearest neighbours: the labels of the 20 objects that look most like
//!   it, in other images;
//! - a linear classifier (Fisher's discriminant) made from the objects of four
//!   fifths of the images and applied to the rest.
//!
//! The first one knows about unusual looks, and the second one is not misled by
//! a few wrong labels next to each other.

use std::collections::HashMap;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use image::RgbImage;
use image::imageops::{self, FilterType};
use rayon::prelude::*;

use crate::dinov2::{Model, PATCH, VECTOR};
use crate::error::{Error, Result};
use crate::matrix::{Packed, product};
use crate::model::{Annotation, Dataset, Item, Space};
use crate::predict::inside;
use crate::progress::Progress;
use crate::rules::{Issue, Region, Rule};

/// Objects that vote on the class of another one.
const NEIGHBOURS: usize = 20;
/// Classes with fewer objects are left out: with a wrong label or two, there is
/// nothing to compare with.
const MIN_OBJECTS: usize = 10;
/// Both tests must prefer the other class by this much, from 0 to 1.
const MIN_MARGIN: f64 = 0.7;
/// An object is left alone when one labelled with the class it looks like
/// covers this share of it: a chair in front of a table explains why the table
/// looks like a chair.
const MIN_COVER: f64 = 0.15;
/// Two boxes that overlap by more than this (IoU) are one object labelled
/// twice, so the other one explains nothing.
const SAME_OBJECT: f64 = 0.5;
/// Objects with a shorter side than this, in pixels, are left out.
const MIN_SIDE: f64 = 24.0;
/// Pixels per side of the picture of an object given to the model.
const GRID: usize = 168 / PATCH;
/// Room kept around a box, as a share of its size.
const PADDING: f64 = 0.1;
/// Parts the images are dealt into for the classifier.
const FOLDS: usize = 5;
/// Objects that others are compared with, at most: the time grows with this
/// number times the number of objects.
const MAX_REFERENCES: usize = 50_000;
/// How much the classifier trusts the spread it measures within the classes,
/// from 0 (fully) up.
const SHRINKAGE: f64 = 0.1;

const REPOSITORY: &str = "facebook/dinov2-small";
const FILE: &str = "model.safetensors";

/// The DINOv2-small weights to use: `file` if given, otherwise the copy in the
/// cache of the Hugging Face tools. labelint never downloads anything.
pub fn find_model(file: Option<&Path>) -> Result<PathBuf> {
    if let Some(file) = file {
        return Ok(file.to_path_buf());
    }
    cached_model(&cache_dirs()).ok_or_else(|| {
        Error::Invalid(format!(
            "--embed needs the DINOv2-small model (88 MB, Apache-2.0), which labelint does not download itself. Get it once with

    hf download {REPOSITORY} {FILE}

or download https://huggingface.co/{REPOSITORY}/resolve/main/{FILE} and name the file with `--embed-model {FILE}`"
        ))
    })
}

/// Where the Hugging Face tools keep their downloads, most specific first.
fn cache_dirs() -> Vec<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    let home = || std::env::home_dir().map(|h| h.join(".cache"));
    if let Some(dir) = var("HF_HUB_CACHE") {
        return vec![dir.into()];
    }
    if let Some(dir) = var("HF_HOME") {
        return vec![PathBuf::from(dir).join("hub")];
    }
    var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .into_iter()
        .chain(home())
        .map(|d| d.join("huggingface").join("hub"))
        .collect()
}

/// The weights in one of these caches, from its main revision if that has them.
fn cached_model(caches: &[PathBuf]) -> Option<PathBuf> {
    let folder = format!("models--{}", REPOSITORY.replace('/', "--"));
    caches.iter().find_map(|cache| {
        let repo = cache.join(&folder);
        let at = |revision: &str| repo.join("snapshots").join(revision).join(FILE);
        let main = std::fs::read_to_string(repo.join("refs").join("main"))
            .ok()
            .map(|r| at(r.trim()))
            .filter(|f| f.is_file());
        main.or_else(|| {
            std::fs::read_dir(repo.join("snapshots"))
                .ok()?
                .filter_map(|e| Some(at(e.ok()?.file_name().to_str()?)))
                .filter(|f| f.is_file())
                .max()
        })
    })
}

/// A labelled object, or a labelled image of a classification dataset.
struct Sample {
    item: usize,
    /// The annotation; `None` for a whole image.
    annotation: Option<usize>,
    /// Index of its class in the list of compared classes.
    class: usize,
}

/// Reports the objects of `ds` that look like another class, with the weights
/// in the file `model`. With `progress`, draws a progress line on stderr.
pub fn check(ds: &Dataset, model: &Path, progress: bool) -> Result<Vec<Issue>> {
    check_with_cache(ds, model, progress, true)
}

/// Like [`check`], with control over whether the user vector cache is used.
pub fn check_with_cache(
    ds: &Dataset,
    model: &Path,
    progress: bool,
    use_cache: bool,
) -> Result<Vec<Issue>> {
    let (classes, samples) = samples(ds);
    if classes.len() < 2 {
        return Err(Error::Invalid(format!(
            "--embed compares classes, and this dataset has {} with at least {MIN_OBJECTS} examples",
            match classes.len() {
                0 => "none",
                _ => "only one",
            }
        )));
    }
    let cache_path = use_cache.then(default_cache_path).flatten();
    let (samples, vectors) = embed(ds, samples, model, cache_path.as_deref(), progress)?;
    let labels: Vec<usize> = samples.iter().map(|s| s.class).collect();
    let groups = groups(ds, &samples);
    let found = judge(&vectors, &labels, &groups, classes.len());

    let index = ds.class_index();
    let name = |class: usize| {
        let id = classes[class];
        match index.get(&id) {
            Some(&i) if ds.classes_known => format!("`{}`", ds.classes[i].name),
            _ => id.to_string(),
        }
    };
    let unexplained = found.into_iter().filter(|f| {
        let sample = &samples[f.sample];
        !sample.annotation.is_some_and(|k| {
            let objects = &ds.items[sample.item].annotations;
            is_explained(objects, k, classes[f.class])
        })
    });
    let issues = unexplained.map(|f| {
        let sample = &samples[f.sample];
        let item = &ds.items[sample.item];
        let what = format!(
            "labelled {}, but looks like {}: {} of the {} most similar {} have that label",
            name(sample.class),
            name(f.class),
            f.votes,
            f.voters,
            if sample.annotation.is_some() {
                "objects in other images"
            } else {
                "images"
            },
        );
        let issue = match sample.annotation {
            Some(k) => {
                let at = crate::lint::locate(ds.format, item, &item.annotations[k]);
                Issue::new(Rule::SuspectClass, format!("{}{what}", at.prefix))
                    .at(at.file, at.line)
                    .annotation(k)
            }
            None => Issue::new(Rule::SuspectClass, what).file(item.image_display()),
        };
        let issue = issue.rank((f.margin * 1e6).round() as u32);
        match region(item, sample, classes[f.class], f.margin) {
            Some(r) => issue.region(r),
            None => issue,
        }
        .on(sample.item)
    });
    Ok(issues.collect())
}

/// Whether an object labelled `class_id` covers a part of object `k`.
fn is_explained(objects: &[Annotation], k: usize, class_id: i64) -> bool {
    let this = &objects[k];
    objects.iter().any(|other| {
        other.class_id == class_id
            && other.space == this.space
            && inside(&this.bbox, &other.bbox) >= MIN_COVER
            && this.bbox.iou(&other.bbox) < SAME_OBJECT
    })
}

/// The object of `sample` as the class it looks like.
fn region(item: &Item, sample: &Sample, class_id: i64, confidence: f64) -> Option<Region> {
    let [x0, y0, x1, y1] = match sample.annotation {
        Some(k) => {
            let (w, h) = item.size()?;
            let b = item.annotations[k].pixel_bbox(Some((w, h)))?;
            let (w, h) = (f64::from(w), f64::from(h));
            [b.x0 / w, b.y0 / h, b.x1 / w, b.y1 / h]
        }
        None => [0.0, 0.0, 1.0, 1.0],
    };
    Some(Region {
        class_id,
        x0,
        y0,
        x1,
        y1,
        confidence,
    })
}

/// The ids of the classes with enough objects, and those objects.
fn samples(ds: &Dataset) -> (Vec<i64>, Vec<Sample>) {
    let mut all: Vec<(usize, Option<usize>, i64)> = Vec::new();
    for (i, item) in ds.items.iter().enumerate() {
        if !item.image_exists {
            continue;
        }
        if ds.format.is_classification() {
            if let [id] = item.labels[..] {
                all.push((i, None, id));
            }
            continue;
        }
        let objects = item.annotations.iter().enumerate();
        all.extend(
            objects
                .filter(|(_, a)| !a.crowd)
                .map(|(k, a)| (i, Some(k), a.class_id)),
        );
    }
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for (_, _, id) in &all {
        *counts.entry(*id).or_default() += 1;
    }
    let mut classes: Vec<i64> = counts
        .into_iter()
        .filter(|&(_, n)| n >= MIN_OBJECTS)
        .map(|(id, _)| id)
        .collect();
    classes.sort_unstable();
    let samples = all
        .into_iter()
        .filter_map(|(item, annotation, id)| {
            Some(Sample {
                item,
                annotation,
                class: classes.binary_search(&id).ok()?,
            })
        })
        .collect();
    (classes, samples)
}

/// The samples that can be seen, and their vectors.
fn embed(
    ds: &Dataset,
    samples: Vec<Sample>,
    model_path: &Path,
    cache_path: Option<&Path>,
    progress: bool,
) -> Result<(Vec<Sample>, Vectors)> {
    let model_hash = hash_file(model_path)?;
    let mut cache = cache_path.map(load_cache).unwrap_or_default();

    let bar = Progress::new("looking at objects", samples.len(), progress);
    let images: Vec<&[Sample]> = samples.chunk_by(|a, b| a.item == b.item).collect();

    enum Slot {
        Hit(Vec<f32>),
        Miss(Option<[u8; 32]>),
    }

    let mut slots: Vec<Vec<Slot>> = images
        .par_iter()
        .map(|objects| {
            let item = &ds.items[objects[0].item];
            let img_hash = hash_file(&item.image_path).ok();
            objects
                .iter()
                .map(|s| {
                    let key = img_hash.map(|h| {
                        sample_key(&model_hash, &h, s.annotation.map(|k| &item.annotations[k]))
                    });
                    if let Some(vec) = key.as_ref().and_then(|k| cache.get(k)) {
                        bar.step();
                        Slot::Hit(vec.clone())
                    } else {
                        Slot::Miss(key)
                    }
                })
                .collect()
        })
        .collect();

    let has_misses = slots
        .iter()
        .flatten()
        .any(|slot| matches!(slot, Slot::Miss(_)));

    let mut vectors: Vec<Vec<Option<Vec<f32>>>> = Vec::with_capacity(images.len());
    if has_misses {
        let model = Model::load(model_path, GRID)?;
        let computed: Vec<Vec<_>> = images
            .par_iter()
            .zip(slots.par_iter_mut())
            .map(|(objects, item_slots)| {
                let any_miss = item_slots.iter().any(|s| matches!(s, Slot::Miss(_)));
                if !any_miss {
                    return item_slots
                        .drain(..)
                        .map(|s| match s {
                            Slot::Hit(v) => (None, Some(v)),
                            Slot::Miss(_) => unreachable!(),
                        })
                        .collect();
                }
                let item = &ds.items[objects[0].item];
                let picture = crate::draw::open_upright(&item.image_path)
                    .ok()
                    .map(|p| p.to_rgb8());
                objects
                    .iter()
                    .zip(item_slots.drain(..))
                    .map(|(s, slot)| match slot {
                        Slot::Hit(v) => (None, Some(v)),
                        Slot::Miss(key) => {
                            let vec = picture
                                .as_ref()
                                .and_then(|pic| cut_out(pic, item, s, model.side()))
                                .map(|square| model.embed(&square));
                            bar.step();
                            (key, vec)
                        }
                    })
                    .collect()
            })
            .collect();

        let mut added = false;
        for group in computed {
            let mut row = Vec::with_capacity(group.len());
            for (key, vec) in group {
                if let (Some(k), Some(v)) = (key, &vec) {
                    cache.insert(k, v.clone());
                    added = true;
                }
                row.push(vec);
            }
            vectors.push(row);
        }
        if added && let Some(path) = cache_path {
            save_cache(path, &cache);
        }
    } else {
        for group in slots {
            vectors.push(
                group
                    .into_iter()
                    .map(|s| match s {
                        Slot::Hit(v) => Some(v),
                        Slot::Miss(_) => unreachable!(),
                    })
                    .collect(),
            );
        }
    }

    bar.finish();
    let mut kept = Vec::with_capacity(samples.len());
    let mut numbers = Vec::with_capacity(samples.len() * VECTOR);
    for (sample, vector) in samples.into_iter().zip(vectors.into_iter().flatten()) {
        if let Some(v) = vector {
            kept.push(sample);
            numbers.extend(v);
        }
    }
    let vectors = Vectors {
        size: VECTOR,
        numbers,
    };
    Ok((kept, vectors))
}

/// Magic header for the embed vector cache (`LBLEMB01`).
const CACHE_MAGIC: &[u8; 8] = b"LBLEMB01";

fn default_cache_path() -> Option<PathBuf> {
    crate::fsutil::cache_dir().map(|d| d.join("embed-v1.bin"))
}

fn load_cache(path: &Path) -> HashMap<[u8; 32], Vec<f32>> {
    let Ok(file) = std::fs::File::open(path) else {
        return HashMap::new();
    };
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 16];
    if reader.read_exact(&mut header).is_err() {
        return HashMap::new();
    }
    if &header[..8] != CACHE_MAGIC {
        return HashMap::new();
    }
    let vec_len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if vec_len != VECTOR {
        return HashMap::new();
    }

    let mut map = HashMap::new();
    let mut key = [0u8; 32];
    let mut raw = vec![0u8; VECTOR * 4];
    loop {
        if reader.read_exact(&mut key).is_err() {
            break;
        }
        if reader.read_exact(&mut raw).is_err() {
            break;
        }
        let vec: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if vec.iter().all(|v| v.is_finite()) {
            map.insert(key, vec);
        }
    }
    map
}

fn save_cache(path: &Path, map: &HashMap<[u8; 32], Vec<f32>>) {
    let mut buf = Vec::with_capacity(16 + map.len() * (32 + VECTOR * 4));
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&(VECTOR as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for (key, vec) in map {
        if vec.len() != VECTOR {
            continue;
        }
        buf.extend_from_slice(key);
        for &v in vec {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let _ = crate::fsutil::write_atomic(path, &buf);
}

fn sample_key(model_hash: &[u8; 32], img_hash: &[u8; 32], ann: Option<&Annotation>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(model_hash);
    hasher.update(img_hash);
    match ann {
        None => hasher.update(&[0u8]),
        Some(ann) => {
            hasher.update(&[1u8]);
            hasher.update(&[match ann.space {
                Space::Normalized => 0u8,
                Space::Pixel => 1u8,
            }]);
            for v in [ann.bbox.x0, ann.bbox.y0, ann.bbox.x1, ann.bbox.y1] {
                let norm = if v == 0.0 { 0.0 } else { v };
                hasher.update(&norm.to_bits().to_le_bytes());
            }
        }
    }
    hasher.finalize()
}

fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let file = std::fs::File::open(path).map_err(|e| Error::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| Error::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

struct Sha256 {
    state: [u32; 8],
    len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            self.compress(data[..64].try_into().unwrap());
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&[0u8; 64][..pad]);
        }
        let pad = 56 - self.buf_len;
        self.buf[self.buf_len..self.buf_len + pad].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for (s, v) in self.state.iter_mut().zip(add) {
            *s = s.wrapping_add(v);
        }
    }
}

/// The object with some room around it, stretched to a square of `side` pixels.
fn cut_out(picture: &RgbImage, item: &Item, sample: &Sample, side: u32) -> Option<RgbImage> {
    let (w, h) = picture.dimensions();
    let [x0, y0, x1, y1] = match sample.annotation {
        None => [0, 0, w, h],
        Some(k) => {
            let b = item.annotations[k].pixel_bbox(Some((w, h)))?;
            let (bw, bh) = (b.width(), b.height());
            if bw.min(bh) < MIN_SIDE {
                return None;
            }
            let low = |v: f64, size: f64| (v - PADDING * size).max(0.0) as u32;
            let high = |v: f64, size: f64, end: u32| {
                (v + PADDING * size).ceil().clamp(0.0, f64::from(end)) as u32
            };
            [
                low(b.x0, bw),
                low(b.y0, bh),
                high(b.x1, bw, w),
                high(b.y1, bh, h),
            ]
        }
    };
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let part = imageops::crop_imm(picture, x0, y0, x1 - x0, y1 - y0);
    Some(imageops::resize(&*part, side, side, FilterType::CatmullRom))
}

/// One number per sample, the same for samples that must not vote on each
/// other: those in one image, and in the copies Roboflow makes of one photo.
fn groups(ds: &Dataset, samples: &[Sample]) -> Vec<usize> {
    let mut ids: HashMap<&Path, usize> = HashMap::new();
    samples
        .iter()
        .map(|s| {
            let path = &ds.items[s.item].image_path;
            let name = path.file_name().and_then(|n| n.to_str());
            let source = name.and_then(crate::phash::roboflow_source);
            let next = ids.len();
            *ids.entry(source.map_or(path.as_path(), Path::new))
                .or_insert(next)
        })
        .collect()
}

/// A sample that looks like another class.
#[derive(Debug, PartialEq)]
struct Finding {
    sample: usize,
    class: usize,
    /// Neighbours with that class, of `voters`.
    votes: usize,
    voters: usize,
    /// How clearly the weaker of the two tests prefers the class, from 0 to 1.
    margin: f64,
}

/// Vectors of length 1, each with `size` numbers.
struct Vectors {
    size: usize,
    numbers: Vec<f32>,
}

impl std::ops::Index<usize> for Vectors {
    type Output = [f32];

    fn index(&self, i: usize) -> &[f32] {
        &self.numbers[i * self.size..][..self.size]
    }
}

/// Compares the samples with each other.
fn judge(vectors: &Vectors, labels: &[usize], groups: &[usize], classes: usize) -> Vec<Finding> {
    let n = labels.len();
    // Evenly spaced, so that every class keeps its share.
    let step = n.div_ceil(MAX_REFERENCES).max(1);
    let references: Vec<usize> = (0..n).step_by(step).collect();
    let neighbours = nearest(vectors, groups, &references);
    let classifiers = Classifiers::fit(vectors, labels, groups, &references, classes);
    (0..n)
        .into_par_iter()
        .filter_map(|i| {
            let own = labels[i];
            let voters = &neighbours[i];
            let mut votes = vec![0usize; classes];
            for &r in voters {
                votes[labels[r]] += 1;
            }
            // Ties go to the first class, and to the label.
            let class = (0..classes).rev().max_by_key(|&c| (votes[c], c == own))?;
            if class == own || voters.len() < MIN_OBJECTS {
                return None;
            }
            let near = (votes[class] - votes[own]) as f64 / voters.len() as f64;
            if near < MIN_MARGIN {
                return None;
            }
            let p = classifiers.classify(&vectors[i], groups[i]);
            if (0..classes).any(|c| p[c] > p[class]) {
                return None;
            }
            let margin = near.min(p[class] - p[own]);
            (margin >= MIN_MARGIN).then_some(Finding {
                sample: i,
                class,
                votes: votes[class],
                voters: voters.len(),
                margin,
            })
        })
        .collect()
}

/// For every sample, the [`NEIGHBOURS`] references of other groups that are most
/// similar to it.
fn nearest(vectors: &Vectors, groups: &[usize], references: &[usize]) -> Vec<Vec<usize>> {
    const ROWS: usize = 64;
    const COLUMNS: usize = 512;
    let blocks: Vec<(&[usize], Packed)> = references
        .par_chunks(COLUMNS)
        .map(|block| {
            let mut packed = Packed::default();
            packed.fill(block.len(), vectors.size, |o, i| vectors[block[o]][i]);
            (block, packed)
        })
        .collect();
    vectors
        .numbers
        .par_chunks(ROWS * vectors.size)
        .enumerate()
        .flat_map_iter(|(chunk, rows)| {
            let count = rows.len() / vectors.size;
            let first = chunk * ROWS;
            let mut best: Vec<Vec<(f32, usize)>> = vec![Vec::with_capacity(NEIGHBOURS + 1); count];
            let mut similar = vec![0.0; ROWS * COLUMNS];
            for (block, packed) in &blocks {
                let similar = &mut similar[..count * block.len()];
                product(rows, packed, similar);
                for (q, (row, best)) in similar.chunks_exact(block.len()).zip(&mut best).enumerate()
                {
                    for (&s, &r) in row.iter().zip(*block) {
                        let full = best.len() == NEIGHBOURS;
                        if full && s <= best[NEIGHBOURS - 1].0 || groups[r] == groups[first + q] {
                            continue;
                        }
                        let at = best.partition_point(|b| b.0 >= s);
                        best.insert(at, (s, r));
                        best.truncate(NEIGHBOURS);
                    }
                }
            }
            best.into_iter()
                .map(|b| b.into_iter().map(|(_, r)| r).collect())
        })
        .collect()
}

/// Fisher's linear discriminant, once for each fold of the groups, made without
/// the samples of that fold.
struct Classifiers {
    folds: Vec<Classifier>,
}

struct Classifier {
    weights: Packed,
    bias: Vec<f64>,
}

/// What a classifier is made from: sums over samples.
struct Sums {
    /// Number of samples of each class.
    counts: Vec<f64>,
    /// Sum of the vectors of each class.
    vectors: Vec<f64>,
    /// Sum of the products of each two numbers of a vector; only the part below
    /// the diagonal is filled.
    products: Vec<f64>,
}

impl Classifiers {
    fn fit(
        vectors: &Vectors,
        labels: &[usize],
        groups: &[usize],
        references: &[usize],
        classes: usize,
    ) -> Self {
        let size = vectors.size;
        let sums: Vec<Sums> = (0..FOLDS)
            .into_par_iter()
            .map(|fold| {
                let mut sums = Sums {
                    counts: vec![0.0; classes],
                    vectors: vec![0.0; classes * size],
                    products: vec![0.0; size * size],
                };
                for &r in references.iter().filter(|&&r| groups[r] % FOLDS == fold) {
                    let x: Vec<f64> = vectors[r].iter().map(|&v| f64::from(v)).collect();
                    sums.counts[labels[r]] += 1.0;
                    add_scaled(&mut sums.vectors[labels[r] * size..], &x, 1.0);
                    for (i, row) in sums.products.chunks_exact_mut(size).enumerate() {
                        add_scaled(row, &x[..=i], x[i]);
                    }
                }
                sums
            })
            .collect();
        let folds = (0..FOLDS)
            .into_par_iter()
            .map(|fold| {
                let others = || {
                    sums.iter()
                        .enumerate()
                        .filter(move |(f, _)| *f != fold)
                        .map(|(_, s)| s)
                };
                let total = |part: fn(&Sums) -> &Vec<f64>, len: usize| {
                    others().fold(vec![0.0; len], |mut sum, s| {
                        add_scaled(&mut sum, part(s), 1.0);
                        sum
                    })
                };
                Classifier::fit(Sums {
                    counts: total(|s| &s.counts, classes),
                    vectors: total(|s| &s.vectors, classes * size),
                    products: total(|s| &s.products, size * size),
                })
            })
            .collect();
        Classifiers { folds }
    }

    /// The probability of each class for a sample of `group`.
    fn classify(&self, vector: &[f32], group: usize) -> Vec<f64> {
        let c = &self.folds[group % FOLDS];
        let mut scores = vec![0.0; c.bias.len()];
        product(vector, &c.weights, &mut scores);
        let scores: Vec<f64> = scores
            .iter()
            .zip(&c.bias)
            .map(|(s, b)| f64::from(*s) + b)
            .collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let shares: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f64 = shares.iter().sum();
        shares.iter().map(|s| s / sum).collect()
    }
}

impl Classifier {
    fn fit(sums: Sums) -> Self {
        let n: f64 = sums.counts.iter().sum();
        let classes = sums.counts.len();
        let size = sums.vectors.len() / classes;
        let mut means = sums.vectors;
        // The spread of the samples around the mean of their class.
        let mut spread = sums.products;
        for (mean, &count) in means.chunks_exact_mut(size).zip(&sums.counts) {
            if count == 0.0 {
                continue;
            }
            mean.iter_mut().for_each(|m| *m /= count);
            for (i, row) in spread.chunks_exact_mut(size).enumerate() {
                add_scaled(row, &mean[..=i], -count * mean[i]);
            }
        }
        spread.iter_mut().for_each(|v| *v /= n.max(1.0));
        let average = (0..size).map(|i| spread[i * (size + 1)]).sum::<f64>() / size as f64;
        for i in 0..size {
            spread[i * (size + 1)] += SHRINKAGE * average + 1e-9;
        }
        cholesky(&mut spread, size);
        let mut bias = Vec::with_capacity(classes);
        let mut weights = means.clone();
        for ((w, mean), count) in weights
            .chunks_exact_mut(size)
            .zip(means.chunks_exact(size))
            .zip(&sums.counts)
        {
            solve(&spread, w);
            let length: f64 = w.iter().zip(mean).map(|(a, b)| a * b).sum();
            bias.push(((count + 1.0) / (n + classes as f64)).ln() - length / 2.0);
        }
        let mut packed = Packed::default();
        packed.fill(classes, size, |c, i| weights[c * size + i] as f32);
        Classifier {
            weights: packed,
            bias,
        }
    }
}

/// Adds `scale` times `x` to the start of `sum`.
fn add_scaled(sum: &mut [f64], x: &[f64], scale: f64) {
    for (s, x) in sum.iter_mut().zip(x) {
        *s += scale * x;
    }
}

/// Replaces a symmetric positive matrix, given by its part below the diagonal,
/// by the triangle `L` with `L * L^T` equal to it.
fn cholesky(a: &mut [f64], size: usize) {
    for i in 0..size {
        let (done, rest) = a.split_at_mut(i * size);
        let row = &mut rest[..=i];
        for j in 0..i {
            let above = &done[j * size..][..=j];
            row[j] = (row[j] - dot(&row[..j], &above[..j])) / above[j];
        }
        row[i] = (row[i] - dot(&row[..i], &row[..i])).max(1e-12).sqrt();
    }
}

/// Solves `L * L^T * x = b` in place, for the triangle of [`cholesky`].
fn solve(l: &[f64], b: &mut [f64]) {
    let size = b.len();
    for i in 0..size {
        let row = &l[i * size..][..=i];
        b[i] = (b[i] - dot(&row[..i], &b[..i])) / row[i];
    }
    for i in (0..size).rev() {
        let row = &l[i * size..][..=i];
        b[i] /= row[i];
        let v = b[i];
        add_scaled(&mut b[..i], &row[..i], -v);
    }
}

/// The sum of products, in eight lanes so that it compiles to vector
/// instructions.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for (s, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *s += a * b;
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BBox, Shape, Space};

    const SIZE: usize = 40;

    /// Vectors of length 1 around one direction per class, with noise that is
    /// the same in every run.
    fn vectors(labels: &[usize]) -> Vectors {
        let mut state = 1u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as f32 / 65_536.0 - 0.5
        };
        let mut numbers = Vec::new();
        for &class in labels {
            let mut v: Vec<f32> = (0..SIZE).map(|_| 0.2 * noise()).collect();
            v[class * 10] += 1.0;
            let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            numbers.extend(v.iter().map(|x| x / length));
        }
        Vectors {
            size: SIZE,
            numbers,
        }
    }

    #[test]
    fn wrong_labels_stand_out() {
        let truth: Vec<usize> = (0..90).map(|i| i % 3).collect();
        let vectors = vectors(&truth);
        let groups: Vec<usize> = (0..90).collect();
        assert_eq!(judge(&vectors, &truth, &groups, 3), []);

        let mut labels = truth.clone();
        labels[7] = 0;
        labels[33] = 2;
        let found = judge(&vectors, &labels, &groups, 3);
        let what: Vec<_> = found.iter().map(|f| (f.sample, f.class)).collect();
        assert_eq!(what, [(7, 1), (33, 0)]);
        assert!(found.iter().all(|f| f.voters == 20 && f.votes >= 19));
        assert!(found.iter().all(|f| f.margin > 0.9 && f.margin <= 1.0));
    }

    #[test]
    fn objects_of_one_image_do_not_vote_on_each_other() {
        // Twenty-five copies of one wrong label in one image.
        let mut truth: Vec<usize> = (0..80).map(|i| i % 2).collect();
        truth.extend([0; 25]);
        let mut labels = truth.clone();
        labels[80..].fill(1);
        let mut groups: Vec<usize> = (0..80).collect();
        groups.extend([80; 25]);
        let vectors = vectors(&truth);
        let found = judge(&vectors, &labels, &groups, 2);
        assert_eq!(
            found.iter().map(|f| f.sample).collect::<Vec<_>>(),
            (80..105).collect::<Vec<_>>()
        );
        // All objects in one image: nobody can vote.
        assert_eq!(judge(&vectors, &labels, &[0; 105], 2), []);
    }

    #[test]
    fn an_overlapping_object_explains_the_looks() {
        let object = |class_id, x, y, w, h| Annotation {
            class_id,
            bbox: BBox::from_xywh(x, y, w, h),
            space: Space::Pixel,
            crowd: false,
            shape: Shape::Box,
            geometry: None,
            degenerate_polygon: false,
            line: None,
            source_id: None,
            track: None,
        };
        let table = object(0, 0.0, 0.0, 100.0, 100.0);
        let chair = object(1, 50.0, 50.0, 60.0, 60.0);
        let corner = object(1, 90.0, 90.0, 60.0, 60.0);
        let twice = object(1, 5.0, 0.0, 100.0, 100.0);
        let explained = |other: &Annotation| is_explained(&[table.clone(), other.clone()], 0, 1);
        assert!(explained(&chair));
        assert!(!explained(&corner) && !explained(&twice));
        assert!(!is_explained(&[table.clone(), chair.clone()], 0, 2));
    }

    #[test]
    fn triangles_solve_equations() {
        // A symmetric matrix with a strong diagonal, and a known solution.
        let at = |i: usize, j: usize| {
            let base = 1.0 / (1.0 + i.abs_diff(j) as f64);
            if i == j { base + 3.0 } else { base }
        };
        let mut a: Vec<f64> = (0..SIZE * SIZE).map(|k| at(k / SIZE, k % SIZE)).collect();
        let x: Vec<f64> = (0..SIZE).map(|i| (i % 5) as f64 - 2.0).collect();
        let mut b: Vec<f64> = (0..SIZE)
            .map(|i| (0..SIZE).map(|j| at(i, j) * x[j]).sum())
            .collect();
        cholesky(&mut a, SIZE);
        solve(&a, &mut b);
        assert!(b.iter().zip(&x).all(|(b, x)| (b - x).abs() < 1e-9));
    }

    #[test]
    fn the_model_is_found_in_the_hugging_face_cache() {
        let cache = std::env::temp_dir().join(format!("labelint-hf-{}", std::process::id()));
        let repo = cache.join("models--facebook--dinov2-small");
        assert_eq!(cached_model(std::slice::from_ref(&cache)), None);
        for revision in ["aaa", "bbb", "ccc"] {
            std::fs::create_dir_all(repo.join("snapshots").join(revision)).unwrap();
        }
        let weights = |revision: &str| repo.join("snapshots").join(revision).join(FILE);
        std::fs::write(weights("aaa"), "").unwrap();
        std::fs::write(weights("bbb"), "").unwrap();
        let find = || cached_model(&[PathBuf::from("nowhere"), cache.clone()]);
        assert_eq!(find(), Some(weights("bbb")));
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "aaa\n").unwrap();
        assert_eq!(find(), Some(weights("aaa")));
        // The revision `main` points to lacks the file.
        std::fs::write(repo.join("refs/main"), "ccc").unwrap();
        assert_eq!(find(), Some(weights("bbb")));
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn sha256_matches_test_vectors() {
        let hex = |bytes: [u8; 32]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex(h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(Sha256::new().finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn cache_roundtrip_and_damaged_files_are_ignored() {
        let dir = std::env::temp_dir().join(format!("labelint-embed-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("embed-v1.bin");

        let mut map = HashMap::new();
        let key = [7u8; 32];
        let vec: Vec<f32> = (0..VECTOR).map(|i| i as f32 * 0.25).collect();
        map.insert(key, vec.clone());
        save_cache(&path, &map);

        let loaded = load_cache(&path);
        assert_eq!(loaded.get(&key), Some(&vec));

        // Damaged magic is ignored without error.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] = b'X';
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_cache(&path).is_empty());

        // Truncated record at the end keeps earlier valid records, ignores partial one.
        save_cache(&path, &map);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&[1u8; 50]);
        std::fs::write(&path, &bytes).unwrap();
        let partial = load_cache(&path);
        assert_eq!(partial.len(), 1);
        assert_eq!(partial.get(&key), Some(&vec));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sample_key_ignores_class_and_tracks_image_box_model() {
        use crate::model::{BBox, Shape};
        let make_ann = |class_id: i64, x0: f64| Annotation {
            class_id,
            bbox: BBox {
                x0,
                y0: 0.2,
                x1: 0.8,
                y1: 0.9,
            },
            space: Space::Normalized,
            crowd: false,
            shape: Shape::Box,
            geometry: None,
            line: None,
            source_id: None,
        };
        let m1 = [1u8; 32];
        let m2 = [2u8; 32];
        let i1 = [3u8; 32];
        let i2 = [4u8; 32];

        let k_base = sample_key(&m1, &i1, Some(&make_ann(0, 0.1)));
        // Changing class_id keeps the same key.
        assert_eq!(k_base, sample_key(&m1, &i1, Some(&make_ann(5, 0.1))));
        // Changing image, box, or model produces a new key.
        assert_ne!(k_base, sample_key(&m1, &i2, Some(&make_ann(0, 0.1))));
        assert_ne!(k_base, sample_key(&m1, &i1, Some(&make_ann(0, 0.15))));
        assert_ne!(k_base, sample_key(&m2, &i1, Some(&make_ann(0, 0.1))));
    }
}
