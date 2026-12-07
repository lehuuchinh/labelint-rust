//! Stratified train/val/test splitting.
//!
//! Images usually contain several classes, so a plain random split can leave a
//! rare class out of the validation set. This module uses iterative
//! stratification (Sechidis et al., 2011): the rarest class is placed first,
//! each of its images going to the split that still needs that class most.
//!
//! Related images, such as the frames of one clip or the slices of one scan,
//! must stay on one side, or validation measures memory instead of
//! generalization. [`grouped_split`] places whole groups the same way.

use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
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
        if !(r.is_finite() && r > 0.0) {
            return Err(format!(
                "ratio `{value}` of split `{name}` must be positive; leave the split out instead"
            ));
        }
        if name.is_empty() || out.iter().any(|(n, _)| *n == name) {
            return Err(format!("split name `{name}` is empty or repeated"));
        }
        out.push((name, r));
    }
    Ok(out)
}

/// Assigns every existing image of `ds` to a split, image by image. Returns,
/// per split name, the indices into `ds.items`. The same file is assigned only
/// once.
pub fn stratified_split(
    ds: &Dataset,
    ratios: &[(String, f64)],
    seed: u64,
) -> Vec<(String, Vec<usize>)> {
    let groups: Vec<usize> = (0..ds.items.len()).collect();
    grouped_split(ds, ratios, seed, &groups)
}

/// Like [`stratified_split`], but never splits a group: items with the same
/// number in `group_of` (one entry per item of `ds`) go to the same split.
/// Large groups make the requested ratios approximate. With one group per
/// item, the result equals [`stratified_split`]'s.
pub fn grouped_split(
    ds: &Dataset,
    ratios: &[(String, f64)],
    seed: u64,
    group_of: &[usize],
) -> Vec<(String, Vec<usize>)> {
    debug_assert_eq!(group_of.len(), ds.items.len());
    let total: f64 = ratios.iter().map(|(_, r)| r).sum();
    let k = ratios.len();
    let mut rng = SplitMix64(seed);

    let mut seen = HashSet::new();
    let mut order: Vec<usize> = (0..ds.items.len())
        .filter(|&i| ds.items[i].image_exists && seen.insert(&ds.items[i].image_path))
        .collect();
    rng.shuffle(&mut order);
    let n = order.len() as f64;

    // The groups, in the order their first image comes up.
    let mut unit_of: HashMap<usize, usize> = HashMap::new();
    let mut units: Vec<Vec<usize>> = Vec::new();
    for &i in &order {
        let u = *unit_of.entry(group_of[i]).or_insert_with(|| {
            units.push(Vec::new());
            units.len() - 1
        });
        units[u].push(i);
    }
    // Per group: how many of its images contain each class.
    let counts: Vec<BTreeMap<i64, usize>> = units
        .iter()
        .map(|members| {
            let mut c = BTreeMap::new();
            for &i in members {
                let mut ids: Vec<i64> =
                    ds.items[i].annotations.iter().map(|a| a.class_id).collect();
                ids.sort_unstable();
                ids.dedup();
                for id in ids {
                    *c.entry(id).or_insert(0) += 1;
                }
            }
            c
        })
        .collect();

    // Groups per class, largest first: big groups are hardest to place.
    let mut by_class: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (u, c) in counts.iter().enumerate() {
        for &class in c.keys() {
            by_class.entry(class).or_default().push(u);
        }
    }
    for list in by_class.values_mut() {
        list.sort_by_key(|&u| Reverse(units[u].len()));
    }
    let mut remaining: BTreeMap<i64, usize> = BTreeMap::new();
    for c in &counts {
        for (&class, &m) in c {
            *remaining.entry(class).or_insert(0) += m;
        }
    }
    let mut wanted: Vec<f64> = ratios.iter().map(|(_, r)| r / total * n).collect();
    let mut wanted_c: BTreeMap<i64, Vec<f64>> = remaining
        .iter()
        .map(|(c, &m)| {
            (
                *c,
                ratios.iter().map(|(_, r)| r / total * m as f64).collect(),
            )
        })
        .collect();

    let mut assigned: Vec<Option<usize>> = vec![None; units.len()];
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
        for &u in &by_class[&class] {
            if assigned[u].is_some() {
                continue;
            }
            let j = argmax(&wanted_c[&class], &wanted);
            assigned[u] = Some(j);
            wanted[j] -= units[u].len() as f64;
            for (c, &m) in &counts[u] {
                if let Some(w) = wanted_c.get_mut(c) {
                    w[j] -= m as f64;
                }
                if let Some(r) = remaining.get_mut(c) {
                    *r -= m;
                }
            }
        }
    }
    for (u, members) in units.iter().enumerate() {
        if assigned[u].is_none() {
            let j = argmax(&wanted, &wanted);
            assigned[u] = Some(j);
            wanted[j] -= members.len() as f64;
        }
    }

    let mut out: Vec<(String, Vec<usize>)> = ratios
        .iter()
        .map(|(name, _)| (name.clone(), Vec::new()))
        .collect();
    for (u, members) in units.iter().enumerate() {
        if let Some(j) = assigned[u] {
            out[j].1.extend(members);
        }
    }
    for (_, list) in &mut out {
        list.sort_unstable();
    }
    out
}

/// Turns pairs of items that belong together into a group number per item.
/// Pairs chain: when a~b and b~c, all three share a group.
pub fn groups_from_links(n: usize, links: &[(usize, usize)]) -> Vec<usize> {
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b) in links {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    (0..n).map(|i| root(&mut parent, i)).collect()
}

/// Pairs of items whose image paths give the same match of the regex
/// `pattern`: its first capture group if it has one, otherwise the whole
/// match. Paths are relative to the image directory, with `/` separators
/// (`clip_07/frame_0001.jpg`). Also returns how many images it does not match.
pub fn name_links(ds: &Dataset, pattern: &str) -> Result<(Vec<(usize, usize)>, usize)> {
    let re = regex::Regex::new(pattern)
        .map_err(|e| Error::Invalid(format!("--group-by: invalid regex: {e}")))?;
    let mut first: HashMap<String, usize> = HashMap::new();
    let mut links = Vec::new();
    let mut unmatched = 0;
    for (i, item) in ds
        .items
        .iter()
        .enumerate()
        .filter(|(_, it)| it.image_exists)
    {
        let name = item.rel_name.replace('\\', "/");
        let Some(caps) = re.captures(&name) else {
            unmatched += 1;
            continue;
        };
        let key = caps
            .get(1)
            .or_else(|| caps.get(0))
            .map_or("", |m| m.as_str());
        match first.entry(key.to_string()) {
            Entry::Occupied(e) => links.push((*e.get(), i)),
            Entry::Vacant(e) => {
                e.insert(i);
            }
        }
    }
    Ok((links, unmatched))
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
                crate::model::display_path(&path)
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
                    geometry: None,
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
        assert!(parse_ratios("1,0").is_err());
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
    fn groups_are_never_split() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        for i in 0..100 {
            ds.items.push(item(i, &[(i % 2) as i64]));
        }
        // Ten groups of ten consecutive images.
        let groups: Vec<usize> = (0..100).map(|i| i / 10).collect();
        let plan = grouped_split(&ds, &parse_ratios("0.8,0.2").unwrap(), 3, &groups);
        assert_eq!(plan[1].1.len(), 20);
        for (_, list) in &plan {
            for &i in list {
                let same_group = (0..100).filter(|&j| groups[j] == groups[i]);
                assert!(same_group.into_iter().all(|j| list.contains(&j)));
            }
        }
    }

    #[test]
    fn single_image_groups_split_as_before() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        for i in 0..60 {
            ds.items.push(item(i, &[(i % 4) as i64, (i % 7) as i64]));
        }
        let r = parse_ratios("0.7,0.2,0.1").unwrap();
        let alone = groups_from_links(ds.items.len(), &[]);
        assert_eq!(
            grouped_split(&ds, &r, 5, &alone),
            stratified_split(&ds, &r, 5)
        );
    }

    #[test]
    fn links_chain_into_groups() {
        assert_eq!(
            groups_from_links(6, &[(0, 1), (2, 1), (4, 5)]),
            vec![0, 0, 0, 3, 4, 4]
        );
    }

    #[test]
    fn names_group_by_the_first_capture() {
        let mut ds = Dataset::new(Format::Yolo, ".");
        for (i, name) in [
            "clipA_001.jpg",
            "clipA_002.jpg",
            "clipB_001.jpg",
            "notes.png",
        ]
        .iter()
        .enumerate()
        {
            let mut it = item(i, &[0]);
            it.rel_name = name.to_string();
            ds.items.push(it);
        }
        let (links, unmatched) = name_links(&ds, r"^(.+)_\d+\.jpg$").unwrap();
        assert_eq!((links, unmatched), (vec![(0, 1)], 1));
        assert!(name_links(&ds, "(").is_err());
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
