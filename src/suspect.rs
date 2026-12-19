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
use std::path::{Path, PathBuf};

use image::RgbImage;
use image::imageops::{self, FilterType};
use rayon::prelude::*;

use crate::dinov2::{Model, PATCH, VECTOR};
use crate::error::{Error, Result};
use crate::matrix::{Packed, product};
use crate::model::{Annotation, Dataset, Item};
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
    let model = Model::load(model, GRID)?;
    let (samples, vectors) = embed(ds, samples, &model, progress);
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
    model: &Model,
    progress: bool,
) -> (Vec<Sample>, Vectors) {
    let bar = Progress::new("looking at objects", samples.len(), progress);
    let images: Vec<&[Sample]> = samples.chunk_by(|a, b| a.item == b.item).collect();
    let vectors: Vec<Vec<Option<Vec<f32>>>> = images
        .into_par_iter()
        .map(|objects| {
            let item = &ds.items[objects[0].item];
            let picture = crate::draw::open_upright(&item.image_path)
                .ok()
                .map(|p| p.to_rgb8());
            let look = |s: &Sample| {
                let vector = cut_out(picture.as_ref()?, item, s, model.side())
                    .map(|square| model.embed(&square));
                bar.step();
                vector
            };
            objects.iter().map(look).collect()
        })
        .collect();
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
    (kept, vectors)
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
}
