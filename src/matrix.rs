//! Matrix products on the CPU, fast enough to run a small neural network.

/// Columns computed at once: two AVX2 registers of eight numbers.
const NR: usize = 16;
/// Rows computed at once, so that all sums stay in registers.
const MR: usize = 6;
/// Inputs summed before moving on, so that a panel stays in the L1 cache.
const DEPTH: usize = 384;

/// A matrix of `outputs` x `inputs`, in panels of `NR` outputs.
#[derive(Default)]
pub(crate) struct Packed {
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    panels: Vec<[f32; NR]>,
}

impl Packed {
    #[inline(always)]
    pub(crate) fn fill(
        &mut self,
        outputs: usize,
        inputs: usize,
        get: impl Fn(usize, usize) -> f32,
    ) {
        self.inputs = inputs;
        self.outputs = outputs;
        self.panels.clear();
        self.panels.resize(outputs.div_ceil(NR) * inputs, [0.0; NR]);
        for (p, panel) in self.panels.chunks_exact_mut(inputs).enumerate() {
            for (i, row) in panel.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate().take(outputs - p * NR) {
                    *v = get(p * NR + j, i);
                }
            }
        }
    }
}

/// Whether this processor multiplies and adds vectors of eight numbers in one
/// instruction.
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// The product of `x`, with rows of `weight.inputs` numbers, and the transpose
/// of `weight`.
pub(crate) fn product(x: &[f32], weight: &Packed, out: &mut [f32]) {
    out.fill(0.0);
    add_product(x, weight.inputs, weight, out, weight.outputs);
}

/// Adds `x` times the transpose of `weight` to `out`. The rows of `x` and
/// `out` start `x_step` and `out_step` numbers apart.
pub(crate) fn add_product(
    x: &[f32],
    x_step: usize,
    weight: &Packed,
    out: &mut [f32],
    out_step: usize,
) {
    let rows = out.len().div_ceil(out_step);
    for from in (0..weight.inputs).step_by(DEPTH) {
        let depth = DEPTH.min(weight.inputs - from);
        for (p, panel) in weight.panels.chunks_exact(weight.inputs).enumerate() {
            let panel = &panel[from..from + depth];
            let width = NR.min(weight.outputs - p * NR);
            for r in (0..rows).step_by(MR) {
                let x = &x[r * x_step + from..];
                let out = &mut out[r * out_step + p * NR..];
                macro_rules! rows {
                    ($n:expr) => {
                        for (r, sums) in block::<$n>(x, x_step, panel).iter().enumerate() {
                            add(&mut out[r * out_step..][..width], &sums[..width]);
                        }
                    };
                }
                match rows - r {
                    1 => rows!(1),
                    2 => rows!(2),
                    3 => rows!(3),
                    4 => rows!(4),
                    5 => rows!(5),
                    _ => rows!(MR),
                }
            }
        }
    }
}

/// `M` rows by `NR` columns of a product. Written out for the two common
/// families of processors, because compilers vectorize this loop only by luck,
/// and it is where nearly all the time goes.
fn block<const M: usize>(x: &[f32], x_step: usize, panel: &[[f32; NR]]) -> [[f32; NR]; M] {
    let rows: [&[f32]; M] = std::array::from_fn(|r| &x[r * x_step..][..panel.len()]);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the processor has the two features.
        return unsafe { block_avx2(rows, panel) };
    }
    // SAFETY: every processor of this family has NEON.
    #[cfg(target_arch = "aarch64")]
    return unsafe { block_neon(rows, panel) };
    #[cfg(not(target_arch = "aarch64"))]
    block_plain(rows, panel)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn block_avx2<const M: usize>(rows: [&[f32]; M], panel: &[[f32; NR]]) -> [[f32; NR]; M] {
    use std::arch::x86_64::*;
    let mut sums = [[_mm256_setzero_ps(); 2]; M];
    for (i, w) in panel.iter().enumerate() {
        let (w, _) = w.as_chunks::<8>();
        // SAFETY: both point to eight numbers.
        let w = unsafe {
            [
                _mm256_loadu_ps(w[0].as_ptr()),
                _mm256_loadu_ps(w[1].as_ptr()),
            ]
        };
        for (sum, row) in sums.iter_mut().zip(rows) {
            let v = _mm256_set1_ps(row[i]);
            sum[0] = _mm256_fmadd_ps(v, w[0], sum[0]);
            sum[1] = _mm256_fmadd_ps(v, w[1], sum[1]);
        }
    }
    let mut out = [[0.0; NR]; M];
    for (out, sum) in out.iter_mut().zip(sums) {
        for (out, sum) in out.as_chunks_mut::<8>().0.iter_mut().zip(sum) {
            // SAFETY: `out` has room for eight numbers.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sum) };
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn block_neon<const M: usize>(rows: [&[f32]; M], panel: &[[f32; NR]]) -> [[f32; NR]; M] {
    use std::arch::aarch64::*;
    let mut sums = [[vdupq_n_f32(0.0); 4]; M];
    for (i, w) in panel.iter().enumerate() {
        let (w, _) = w.as_chunks::<4>();
        // SAFETY: all point to four numbers.
        let w: [float32x4_t; 4] = std::array::from_fn(|k| unsafe { vld1q_f32(w[k].as_ptr()) });
        for (sum, row) in sums.iter_mut().zip(rows) {
            let v = vdupq_n_f32(row[i]);
            sum[0] = vfmaq_f32(sum[0], v, w[0]);
            sum[1] = vfmaq_f32(sum[1], v, w[1]);
            sum[2] = vfmaq_f32(sum[2], v, w[2]);
            sum[3] = vfmaq_f32(sum[3], v, w[3]);
        }
    }
    let mut out = [[0.0; NR]; M];
    for (out, sum) in out.iter_mut().zip(sums) {
        for (out, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(sum) {
            // SAFETY: `out` has room for four numbers.
            unsafe { vst1q_f32(out.as_mut_ptr(), sum) };
        }
    }
    out
}

/// For processors without the instructions above.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn block_plain<const M: usize>(rows: [&[f32]; M], panel: &[[f32; NR]]) -> [[f32; NR]; M] {
    let mut sums = [[0.0; NR]; M];
    for (sum, row) in sums.iter_mut().zip(rows) {
        for (v, w) in row.iter().zip(panel) {
            for (s, w) in sum.iter_mut().zip(w) {
                *s += v * w;
            }
        }
    }
    sums
}

#[inline(always)]
pub(crate) fn add(a: &mut [f32], b: &[f32]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_the_definition() {
        // Sizes around the block sizes: 17 outputs, 400 inputs, 7 rows.
        for (rows, inputs, outputs) in [(1, 3, 1), (7, 400, 17), (6, 384, 16), (13, 5, 33)] {
            let x: Vec<f32> = (0..rows * inputs).map(|i| (i % 7) as f32 - 3.0).collect();
            let w: Vec<f32> = (0..outputs * inputs)
                .map(|i| (i % 5) as f32 - 2.0)
                .collect();
            let mut packed = Packed::default();
            packed.fill(outputs, inputs, |o, i| w[o * inputs + i]);
            let mut out = vec![7.0; rows * outputs];
            product(&x, &packed, &mut out);
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 = (0..inputs)
                        .map(|i| x[r * inputs + i] * w[o * inputs + i])
                        .sum();
                    assert_eq!(out[r * outputs + o], want);
                }
            }
        }
    }

    #[test]
    fn every_processor_gets_the_same_product() {
        let x: Vec<f32> = (0..6 * 50).map(|i| (i % 11) as f32 - 5.0).collect();
        let panel: Vec<[f32; NR]> = (0..50)
            .map(|i| std::array::from_fn(|j| ((i * j) % 7) as f32 - 3.0))
            .collect();
        let rows = std::array::from_fn(|r| &x[r * 50..][..50]);
        assert_eq!(block::<6>(&x, 50, &panel), block_plain::<6>(rows, &panel));
    }
}
