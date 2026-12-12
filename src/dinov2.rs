//! DINOv2-small on the CPU: turns a picture into a vector, so that pictures of
//! the same kind of thing get vectors that point the same way.
//!
//! DINOv2 (Oquab et al., 2023) is a vision transformer that was trained
//! without labels. Its small version has one layout and 22 million weights, so
//! it is written out here instead of using an inference library, which would
//! need native code on every platform.

use std::path::Path;

use image::RgbImage;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::matrix::{Packed, add, add_product};

/// Width of the model: numbers per token.
const DIM: usize = 384;
const HEADS: usize = 6;
const LAYERS: usize = 12;
const HIDDEN: usize = 4 * DIM;
/// A token covers this many pixels in each direction.
pub(crate) const PATCH: usize = 14;
/// Patches per side of the pictures the model was trained on.
const TRAINED_GRID: usize = 37;
/// Numbers in the vector of a picture.
pub(crate) const VECTOR: usize = 2 * DIM;

/// The weights of the model, ready to use for square pictures of one size.
pub(crate) struct Model {
    grid: usize,
    patches: Linear,
    class_token: Vec<f32>,
    /// One row per token, the class token first.
    positions: Vec<f32>,
    layers: Vec<Layer>,
    norm: Norm,
}

struct Layer {
    norm1: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    scale1: Vec<f32>,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
    scale2: Vec<f32>,
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Linear {
    weight: Packed,
    bias: Vec<f32>,
}

impl Model {
    /// Reads the `model.safetensors` of `facebook/dinov2-small` for pictures of
    /// `grid` x `grid` patches.
    pub(crate) fn load(path: &Path, grid: usize) -> Result<Model> {
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        let bad = |what: &str| {
            Error::Invalid(format!(
                "`{}` is not the model.safetensors of facebook/dinov2-small: {what}",
                path.display()
            ))
        };
        let weights = Weights::parse(&bytes).ok_or_else(|| bad("the header cannot be read"))?;
        Model::build(&weights, grid).map_err(|name| bad(&format!("no usable `{name}`")))
    }

    fn build(w: &Weights<'_>, grid: usize) -> std::result::Result<Model, String> {
        let linear = |name: &str, inputs: usize, outputs: usize| {
            let weight = w.get(&format!("{name}.weight"), outputs * inputs)?;
            let mut packed = Packed::default();
            packed.fill(outputs, inputs, |o, i| weight[o * inputs + i]);
            Ok::<_, String>(Linear {
                weight: packed,
                bias: w.get(&format!("{name}.bias"), outputs)?,
            })
        };
        let norm = |name: &str| {
            Ok::<_, String>(Norm {
                weight: w.get(&format!("{name}.weight"), DIM)?,
                bias: w.get(&format!("{name}.bias"), DIM)?,
            })
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let l = |part: &str| format!("encoder.layer.{i}.{part}");
            layers.push(Layer {
                norm1: norm(&l("norm1"))?,
                query: linear(&l("attention.attention.query"), DIM, DIM)?,
                key: linear(&l("attention.attention.key"), DIM, DIM)?,
                value: linear(&l("attention.attention.value"), DIM, DIM)?,
                out: linear(&l("attention.output.dense"), DIM, DIM)?,
                scale1: w.get(&l("layer_scale1.lambda1"), DIM)?,
                norm2: norm(&l("norm2"))?,
                fc1: linear(&l("mlp.fc1"), DIM, HIDDEN)?,
                fc2: linear(&l("mlp.fc2"), HIDDEN, DIM)?,
                scale2: w.get(&l("layer_scale2.lambda1"), DIM)?,
            });
        }
        let trained = TRAINED_GRID * TRAINED_GRID;
        let positions = w.get("embeddings.position_embeddings", (trained + 1) * DIM)?;
        Ok(Model {
            grid,
            patches: linear(
                "embeddings.patch_embeddings.projection",
                3 * PATCH * PATCH,
                DIM,
            )?,
            class_token: w.get("embeddings.cls_token", DIM)?,
            positions: resize_positions(&positions, grid),
            layers,
            norm: norm("layernorm")?,
        })
    }

    /// Pixels per side of the pictures [`Model::embed`] takes.
    pub(crate) fn side(&self) -> u32 {
        (self.grid * PATCH) as u32
    }

    /// The vector of a square picture of [`Model::side`] pixels: the class
    /// token and the mean of the patch tokens, scaled to length 1.
    pub(crate) fn embed(&self, picture: &RgbImage) -> Vec<f32> {
        assert_eq!(picture.dimensions(), (self.side(), self.side()));
        #[cfg(target_arch = "x86_64")]
        {
            if crate::matrix::has_avx2() {
                // SAFETY: the processor has the two features.
                return unsafe { self.embed_avx2(picture) };
            }
            self.forward::<false>(picture)
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.forward::<{ cfg!(target_arch = "aarch64") }>(picture)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn embed_avx2(&self, picture: &RgbImage) -> Vec<f32> {
        self.forward::<true>(picture)
    }

    /// Runs the model. Everything is inlined here, so that it is compiled for
    /// the features of the caller. `FMA`: multiply and add in one instruction,
    /// which is a slow function call on processors without it.
    #[inline(always)]
    fn forward<const FMA: bool>(&self, picture: &RgbImage) -> Vec<f32> {
        let tokens = self.grid * self.grid + 1;
        let pixels = self.cut_patches(picture);
        let mut x = vec![0.0; tokens * DIM];
        x[..DIM].copy_from_slice(&self.class_token);
        self.patches.apply(&pixels, &mut x[DIM..]);
        add(&mut x, &self.positions);

        let mut y = vec![0.0; tokens * DIM];
        let [mut q, mut k, mut v] = [(); 3].map(|()| vec![0.0; tokens * DIM]);
        let mut hidden = vec![0.0; tokens * HIDDEN];
        let mut attention = Attention::new(tokens);
        for layer in &self.layers {
            layer.norm1.apply(&x, &mut y);
            layer.query.apply(&y, &mut q);
            layer.key.apply(&y, &mut k);
            layer.value.apply(&y, &mut v);
            attention.run::<FMA>(&q, &k, &v, &mut y);
            layer.out.apply(&y, &mut q);
            add_scaled(&mut x, &q, &layer.scale1);

            layer.norm2.apply(&x, &mut y);
            layer.fc1.apply(&y, &mut hidden);
            gelu::<FMA>(&mut hidden);
            layer.fc2.apply(&hidden, &mut y);
            add_scaled(&mut x, &y, &layer.scale2);
        }
        self.norm.apply(&x, &mut y);

        let mut out = vec![0.0; VECTOR];
        let (class, mean) = out.split_at_mut(DIM);
        class.copy_from_slice(&y[..DIM]);
        for token in y[DIM..].as_chunks::<DIM>().0 {
            add(mean, token);
        }
        let n = (tokens - 1) as f32;
        mean.iter_mut().for_each(|v| *v /= n);
        let length = out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        out.iter_mut().for_each(|v| *v /= length);
        out
    }

    /// The pixels of each patch, red first, with the mean and the spread of
    /// ImageNet taken out.
    fn cut_patches(&self, picture: &RgbImage) -> Vec<f32> {
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
        let side = self.side() as usize;
        let raw = picture.as_raw();
        let mut out = Vec::with_capacity(3 * side * side);
        for patch in 0..self.grid * self.grid {
            let (py, px) = (patch / self.grid * PATCH, patch % self.grid * PATCH);
            for c in 0..3 {
                for y in py..py + PATCH {
                    let row = &raw[3 * (y * side + px)..][..3 * PATCH];
                    out.extend(
                        row.as_chunks::<3>()
                            .0
                            .iter()
                            .map(|p| (f32::from(p[c]) / 255.0 - MEAN[c]) / SPREAD[c]),
                    );
                }
            }
        }
        out
    }
}

impl Linear {
    #[inline(always)]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        for row in out.chunks_exact_mut(self.bias.len()) {
            row.copy_from_slice(&self.bias);
        }
        add_product(x, self.weight.inputs, &self.weight, out, self.bias.len());
    }
}

/// Room for the attention of one layer.
struct Attention {
    tokens: usize,
    packed: Packed,
    scores: Vec<f32>,
}

impl Attention {
    fn new(tokens: usize) -> Self {
        Attention {
            tokens,
            packed: Packed::default(),
            scores: vec![0.0; tokens * tokens],
        }
    }

    /// Each head mixes the values of all tokens by how well their keys match
    /// the query of a token.
    #[inline(always)]
    fn run<const FMA: bool>(&mut self, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32]) {
        const SIZE: usize = DIM / HEADS;
        let n = self.tokens;
        let root = (SIZE as f32).sqrt();
        out.fill(0.0);
        for head in 0..HEADS {
            let at = head * SIZE;
            self.packed.fill(n, SIZE, |o, i| k[o * DIM + at + i]);
            self.scores.fill(0.0);
            add_product(&q[at..], DIM, &self.packed, &mut self.scores, n);
            for row in self.scores.chunks_exact_mut(n) {
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in row.iter_mut() {
                    *s = exp::<FMA>((*s - top) / root);
                }
                for s in row.iter() {
                    sum += s;
                }
                row.iter_mut().for_each(|s| *s /= sum);
            }
            self.packed.fill(SIZE, n, |o, i| v[i * DIM + at + o]);
            // The rows of one head end before the end of the last row.
            let end = (n - 1) * DIM + at + SIZE;
            add_product(&self.scores, n, &self.packed, &mut out[at..end], DIM);
        }
    }
}

impl Norm {
    #[inline(always)]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let out = out.as_chunks_mut::<DIM>().0;
        for (x, out) in x.as_chunks::<DIM>().0.iter().zip(out) {
            let mean = x.iter().sum::<f32>() / DIM as f32;
            let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / DIM as f32;
            let scale = 1.0 / (variance + 1e-6).sqrt();
            for (((o, v), w), b) in out.iter_mut().zip(x).zip(&self.weight).zip(&self.bias) {
                *o = (v - mean) * scale * w + b;
            }
        }
    }
}

#[inline(always)]
fn add_scaled(x: &mut [f32], y: &[f32], scale: &[f32]) {
    let x = x.as_chunks_mut::<DIM>().0;
    for (x, y) in x.iter_mut().zip(y.as_chunks::<DIM>().0) {
        for ((x, y), s) in x.iter_mut().zip(y).zip(scale) {
            *x += y * s;
        }
    }
}

/// `e^x` for `x <= 0`, to about seven digits, in a form that compiles to
/// vector instructions.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    let x = x.max(-87.0);
    // Adding and subtracting 1.5 * 2^23 rounds to a whole number.
    const ROUND: f32 = 12_582_912.0;
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    // ln 2 in two parts, so that nothing is lost.
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let mut p = 1.0 / 720.0;
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = if FMA { r.mul_add(p, c) } else { p * r + c };
    }
    // The whole number is in the low bits of `shifted`; move it to the
    // exponent.
    p * f32::from_bits((shifted.to_bits() << 23).wrapping_add(1.0f32.to_bits()))
}

/// `x * Phi(x)`, with the normal distribution by formula 7.1.26 of Abramowitz
/// and Stegun (error below 1.5e-7).
#[inline(always)]
fn gelu<const FMA: bool>(values: &mut [f32]) {
    for v in values {
        let x = *v;
        let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let mut p = 1.061_405_4;
        for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
            p = if FMA { t.mul_add(p, c) } else { p * t + c };
        }
        let tail = 0.5 * p * t * exp::<FMA>(-z * z);
        *v = x * if x > 0.0 { 1.0 - tail } else { tail };
    }
}

/// The position vectors for another grid than the model was trained with, by
/// bicubic interpolation as in PyTorch.
fn resize_positions(positions: &[f32], grid: usize) -> Vec<f32> {
    let mut out = positions[..DIM].to_vec();
    let trained = &positions[DIM..];
    let scale = TRAINED_GRID as f32 / grid as f32;
    let weights: Vec<[(usize, f32); 4]> = (0..grid)
        .map(|i| {
            let at = (i as f32 + 0.5) * scale - 0.5;
            let from = at.floor();
            std::array::from_fn(|k| {
                let place = from + k as f32 - 1.0;
                let index = place.clamp(0.0, (TRAINED_GRID - 1) as f32) as usize;
                (index, cubic((at - place).abs()))
            })
        })
        .collect();
    for rows in &weights {
        for columns in &weights {
            let start = out.len();
            out.resize(start + DIM, 0.0);
            for (y, wy) in rows {
                for (x, wx) in columns {
                    let from = &trained[(y * TRAINED_GRID + x) * DIM..][..DIM];
                    for (o, v) in out[start..].iter_mut().zip(from) {
                        *o += wy * wx * v;
                    }
                }
            }
        }
    }
    out
}

/// The weight of a point at distance `d` in bicubic interpolation.
fn cubic(d: f32) -> f32 {
    const A: f32 = -0.75;
    if d <= 1.0 {
        ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0
    } else if d < 2.0 {
        (((d - 5.0) * d + 8.0) * d - 4.0) * A
    } else {
        0.0
    }
}

/// A safetensors file: the length of a JSON header, the header with the place
/// of every tensor, and the numbers.
struct Weights<'a> {
    header: Value,
    data: &'a [u8],
}

impl<'a> Weights<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        let (length, rest) = bytes.split_first_chunk::<8>()?;
        let length = usize::try_from(u64::from_le_bytes(*length)).ok()?;
        let (header, data) = rest.split_at_checked(length)?;
        Some(Weights {
            header: serde_json::from_slice(header).ok()?,
            data,
        })
    }

    /// The tensor `name`, which must have `len` numbers; otherwise its name.
    fn get(&self, name: &str, len: usize) -> std::result::Result<Vec<f32>, String> {
        let bytes = || {
            let tensor = self.header.get(name)?;
            let offsets = tensor.get("data_offsets")?;
            let at = |i: usize| usize::try_from(offsets.get(i)?.as_u64()?).ok();
            (tensor.get("dtype")?.as_str()? == "F32").then_some(())?;
            self.data.get(at(0)?..at(1)?).filter(|b| b.len() == 4 * len)
        };
        let bytes = bytes().ok_or_else(|| name.to_string())?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_functions_are_exact_enough() {
        for i in 0..=2000 {
            let x = -f64::from(i) * 0.04;
            for got in [exp::<true>(x as f32), exp::<false>(x as f32)] {
                let want = f64::from(x as f32).exp();
                assert!((f64::from(got) - want).abs() <= 4e-7 * want, "{x}: {got}");
            }
        }
        // x * Phi(x)
        let cases = [
            (0.0, 0.0),
            (1.0, 0.841_344_8),
            (-1.0, -0.158_655_25),
            (3.0, 2.995_950_3),
            (-3.0, -0.004_049_7),
        ];
        for (x, want) in cases {
            let mut v = [x];
            gelu::<false>(&mut v);
            assert!((v[0] - want).abs() < 1e-6, "{x}: {} != {want}", v[0]);
        }
    }

    #[test]
    fn positions_keep_their_place() {
        // A plane stays nearly a plane under bicubic interpolation, away from
        // the border.
        let mut positions = vec![0.0; (TRAINED_GRID * TRAINED_GRID + 1) * DIM];
        for i in 0..TRAINED_GRID * TRAINED_GRID {
            positions[(i + 1) * DIM] = (i % TRAINED_GRID) as f32;
            positions[(i + 1) * DIM + 1] = (i / TRAINED_GRID) as f32;
        }
        let out = resize_positions(&positions, 16);
        assert_eq!(out.len(), (16 * 16 + 1) * DIM);
        let token = &out[(1 + 5 * 16 + 9) * DIM..];
        let at = |i: f32| (i + 0.5) * 37.0 / 16.0 - 0.5;
        assert!((token[0] - at(9.0)).abs() < 0.1 && (token[1] - at(5.0)).abs() < 0.1);
    }

    #[test]
    fn bad_model_files_are_named() {
        let dir = std::env::temp_dir().join(format!("labelint-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.safetensors");
        let load = |bytes: &[u8]| {
            std::fs::write(&file, bytes).unwrap();
            match Model::load(&file, 16) {
                Ok(_) => String::from("loaded"),
                Err(e) => e.to_string(),
            }
        };
        assert!(load(b"<html>").contains("header"));
        let header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        assert!(load(&bytes).contains("encoder.layer.0.norm1.weight"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "needs the model: LABELINT_DINOV2=model.safetensors cargo test --release -- --ignored"]
    fn vectors_match_pytorch() {
        let file = std::env::var_os("LABELINT_DINOV2").expect("LABELINT_DINOV2 is not set");
        let model = Model::load(Path::new(&file), 12).unwrap();
        let picture = RgbImage::from_fn(168, 168, |x, y| {
            let (dx, dy) = (x.abs_diff(84), y.abs_diff(60));
            image::Rgb([
                ((x * 3 + y) % 256) as u8,
                ((x * y / 7) % 256) as u8,
                (((dx * dx + dy * dy) / 90) % 256) as u8,
            ])
        });
        // Every 96th number, from `transformers` with the same pixels.
        let want = [
            0.002_273, 0.010_881, 0.004_79, -0.119_175, 0.008_533, -0.002_44, 0.013_972, -0.029_717,
        ];
        let fast = model.embed(&picture);
        let plain = model.forward::<false>(&picture);
        for got in [fast, plain] {
            for (got, want) in got.iter().step_by(96).zip(want) {
                assert!((got - want).abs() < 2e-6, "{got} instead of {want}");
            }
        }
    }
}
