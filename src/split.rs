//! Stratified train/val/test splitting.
//!
//! Images usually contain several classes, so a plain random split can leave a
//! rare class out of the validation set. This module uses iterative
//! stratification (Sechidis et al., 2011): the rarest class is placed first,
//! each of its images going to the split that still needs that class most.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::model::Dataset;

/// A small deterministic PRNG (SplitMix64), so splits are reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// Parses `train=0.8,val=0.2` or `0.8,0.1,0.1` (named train, val, test).
pub fn parse_ratios(spec: &str) -> std::result::Result<Vec<(String, f64)>, String> {
    const DEFAULT_NAMES: [&str; 3] = ["train", "val", "test"];
    let parts: Vec<&str> = spec
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return Err(String::from("no ratios given"));
    }
    let mut out = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let (name, value) = match part.split_once('=') {
            Some((n, v)) => (n.trim().to_string(), v.trim()),
            None => match DEFAULT_NAMES.get(i) {
                Some(n) => (n.to_string(), *part),
                None => return Err(format!("name the split for `{part}`, e.g. extra={part}")),
            },
        };
        let r: f64 = value
            .parse()
            .map_err(|_| format!("ratio `{value}` is not a number"))?;
        if !(r.is_finite() && r >= 0.0) {
            return Err(format!("ratio `{value}` must be zero or positive"));
        }
        if name.is_empty() || out.iter().any(|(n, _)| *n == name) {
            return Err(format!("split name `{name}` is empty or repeated"));
        }
        out.push((name, r));
    }
    if out.iter().map(|(_, r)| r).sum::<f64>() <= 0.0 {
        return Err(String::from("ratios must not all be zero"));
    }
    Ok(out)
}

/// Assigns every existing image of `ds` to a split. Returns, per split name,
/// the indices into `ds.items`. The same file is assigned only once.
pub fn stratified_split(
    ds: &Dataset,
    ratios: &[(String, f64)],
    seed: u64,
) -> Vec<(String, Vec<usize>)> {
    let total: f64 = ratios.iter().map(|(_, r)| r).sum();
    let k = ratios.len();
    let mut rng = SplitMix64(seed);

    let mut seen = HashSet::new();
    let mut order: Vec<usize> = (0..ds.items.len())
        .filter(|&i| ds.items[i].image_exists && seen.insert(&ds.items[i].image_path))
        .collect();
    rng.shuffle(&mut order);
    let n = order.len() as f64;

    let labels: Vec<Vec<i64>> = ds
        .items
        .iter()
        .map(|item| {
            let mut ids: Vec<i64> = item.annotations.iter().map(|a| a.class_id).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        })
        .collect();

    // Images per class, in shuffled order.
    let mut by_class: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for &i in &order {
        for &c in &labels[i] {
            by_class.entry(c).or_default().push(i);
        }
    }
    let mut remaining: BTreeMap<i64, usize> = by_class.iter().map(|(c, v)| (*c, v.len())).collect();
    let mut wanted: Vec<f64> = ratios.iter().map(|(_, r)| r / total * n).collect();
    let mut wanted_c: BTreeMap<i64, Vec<f64>> = by_class
        .iter()
        .map(|(c, v)| {
            (
                *c,
                ratios
                    .iter()
                    .map(|(_, r)| r / total * v.len() as f64)
                    .collect(),
            )
        })
        .collect();

    let mut assigned: Vec<Option<usize>> = vec![None; ds.items.len()];
    let argmax = |primary: &[f64], secondary: &[f64]| {
        (0..k)
            .max_by(|&a, &b| {
                primary[a]
                    .total_cmp(&primary[b])
                    .then(secondary[a].total_cmp(&secondary[b]))
                    .then(b.cmp(&a))
            })
            .unwrap_or(0)
    };

    while let Some((&class, _)) = remaining
        .iter()
        .filter(|(_, n)| **n > 0)
        .min_by_key(|(c, n)| (**n, **c))
    {
        for &i in &by_class[&class] {
            if assigned[i].is_some() {
                continue;
            }
            let j = argmax(&wanted_c[&class], &wanted);
            assigned[i] = Some(j);
            wanted[j] -= 1.0;
            for c in &labels[i] {
                if let Some(w) = wanted_c.get_mut(c) {
                    w[j] -= 1.0;
                }
                if let Some(r) = remaining.get_mut(c) {
                    *r -= 1;
                }
            }
        }
    }
    for &i in &order {
        if assigned[i].is_none() {
            let j = argmax(&wanted, &wanted);
            assigned[i] = Some(j);
            wanted[j] -= 1.0;
        }
    }

    let mut out: Vec<(String, Vec<usize>)> = ratios
        .iter()
        .map(|(name, _)| (name.clone(), Vec::new()))
        .collect();
    for &i in &order {
        if let Some(j) = assigned[i] {
            out[j].1.push(i);
        }
    }
    for (_, list) in &mut out {
        list.sort_unstable();
    }
    out
}

/// Writes one Ultralytics image list per split (`<out>/<name>.txt`).
///
/// Images under `out` are written as `./relative/path`, which Ultralytics
/// resolves against the list's directory; others are written as absolute paths.
pub fn write_lists(
    ds: &Dataset,
    plan: &[(String, Vec<usize>)],
    out: &Path,
    force: bool,
) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(out).map_err(|e| Error::io(out, e))?;
    let out_abs = std::path::absolute(out).map_err(|e| Error::io(out, e))?;
    let mut written = Vec::new();
    for (name, _) in plan {
        let path = out.join(format!("{name}.txt"));
        if path.exists() && !force {
            return Err(Error::Invalid(format!(
                "`{}` already exists; use --force to overwrite",
                path.display()
            )));
        }
    }
    for (name, items) in plan {
        let mut text = String::new();
        for &i in items {
            let abs = std::path::absolute(&ds.items[i].image_path)
                .map_err(|e| Error::io(&ds.items[i].image_path, e))?;
            let line = match abs.strip_prefix(&out_abs) {
                Ok(rel) => format!("./{}", rel.to_string_lossy().replace('\\', "/")),
                Err(_) => abs.to_string_lossy().replace('\\', "/"),
            };
            text.push_str(&line);
            text.push('\n');
        }
        let path = out.join(format!("{name}.txt"));
        fs::write(&path, text).map_err(|e| Error::io(&path, e))?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Annotation, BBox, Format, Item, Space};

    fn item(i: usize, classes: &[i64]) -> Item {
        Item {
            image_path: PathBuf::from(format!("img{i}.jpg")),
            image_exists: true,
            annotations: classes
                .iter()
                .map(|&c| Annotation {
                    class_id: c,
                    bbox: BBox::from_cxcywh(0.5, 0.5, 0.1, 0.1),
                    space: Space::Normalized,
                    crowd: false,
                    shape: crate::model::Shape::Box,
                    line: None,
                    source_id: None,
                })
                .collect(),
            ..Item::default()
        }
    }

    #[test]
    fn ratio_parsing() {
        assert_eq!(
            parse_ratios("0.8,0.2").unwrap(),
            vec![("train".into(), 0.8), ("val".into(), 0.2)]
        );
        assert_eq!(parse_ratios("a=1, b=3").unwrap()[1], ("b".into(), 3.0));
        assert!(parse_ratios("0.5,0.2,0.2,0.1").is_err());
        assert!(parse_ratios("train=x").is_err());
        assert!(parse_ratios("0,0").is_err());
    }

    #[test]
    fn rare_class_reaches_every_split() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        for i in 0..100 {
            // Class 1 appears in only 10 images.
            let classes: &[i64] = if i % 10 == 0 { &[0, 1] } else { &[0] };
            ds.items.push(item(i, classes));
        }
        let plan = stratified_split(&ds, &parse_ratios("0.8,0.2").unwrap(), 7);
        assert_eq!(plan[0].1.len() + plan[1].1.len(), 100);
        assert_eq!(plan[0].1.len(), 80);
        let rare_in_val = plan[1].1.iter().filter(|&&i| i % 10 == 0).count();
        assert_eq!(rare_in_val, 2);
    }

    #[test]
    fn split_is_deterministic() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        for i in 0..50 {
            ds.items.push(item(i, &[(i % 3) as i64]));
        }
        let r = parse_ratios("0.7,0.2,0.1").unwrap();
        assert_eq!(stratified_split(&ds, &r, 1), stratified_split(&ds, &r, 1));
        assert_ne!(stratified_split(&ds, &r, 1), stratified_split(&ds, &r, 2));
    }
}
