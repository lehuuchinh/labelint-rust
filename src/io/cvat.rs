//! CVAT's own XML ("CVAT for images 1.1" and "CVAT for video 1.1"): one
//! `annotations.xml` for a whole task or project.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use roxmltree::{Document, Node};

use super::{
    LoadOptions, Unchecked, files_with_extension, find_image_dir, parent_dir, read_class_names,
    turned_box,
};
use crate::error::{Error, Result};
use crate::model::{
    Annotation, BBox, Class, Dataset, Format, Frame, Geometry, Item, Shape, Space, display_path,
};
use crate::rules::{Issue, Rule};

/// Whether the root element of the XML file is `<annotations>`. Pascal VOC
/// files have `<annotation>`.
pub(crate) fn is_cvat(path: &Path) -> bool {
    super::file_start(path).is_some_and(|s| s.contains("<annotations>"))
}

/// The CVAT files directly in `dir`.
pub(crate) fn find_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = files_with_extension(dir, "xml")
        .filter(|p| is_cvat(p))
        .collect();
    files.sort();
    files
}

pub(crate) fn load(path: &Path, opts: &LoadOptions) -> Result<Dataset> {
    let file = if path.is_file() {
        path.to_path_buf()
    } else {
        super::only_file(path, find_files(path), "CVAT .xml")?
    };
    let text = fs::read_to_string(&file).map_err(|e| Error::io(&file, e))?;
    let doc = Document::parse(&text)
        .map_err(|e| Error::Invalid(format!("{}: invalid XML: {e}", file.display())))?;
    let root = doc.root_element();
    if !root.has_tag_name("annotations") {
        return Err(Error::Invalid(format!(
            "{}: the root element is <{}>, and a CVAT file has <annotations>; for Pascal VOC, give the dataset directory",
            file.display(),
            root.tag_name().name()
        )));
    }

    let mut ds = Dataset::new(Format::Cvat, parent_dir(&file));
    let mut lines = LineCounter::new(&text);
    let mut unchecked = Unchecked::default();
    let skeletons = skeleton_points(root);
    let mut skeletons_used: BTreeSet<String> = BTreeSet::new();
    // Class names per annotation, resolved to ids once all names are known.
    let mut names: Vec<Vec<String>> = Vec::new();
    let mut shape = |node: Node<'_, '_>,
                     label: Option<&str>,
                     item: &mut Item,
                     names: &mut Vec<String>,
                     issues: &mut Vec<Issue>| {
        let tag = node.tag_name().name();
        let line = lines.at(node.range().start);
        let label = label.unwrap_or_default();
        if let Some(what) = unchecked_shape(tag) {
            unchecked.add(what, label);
            return;
        }
        let problem = if label.is_empty() {
            Some(String::from("has no label"))
        } else {
            let drawn = if tag == "skeleton" {
                skeletons_used.insert(label.to_string());
                let points = skeletons.get(label).map_or(&[][..], Vec::as_slice);
                read_skeleton(node, points)
            } else {
                read_shape(node, opts.geometry)
            };
            match drawn {
                None => return,
                Some(Ok((shape, bbox, geometry, degenerate_polygon))) => {
                    names.push(label.to_string());
                    item.annotations.push(Annotation {
                        class_id: -1,
                        bbox,
                        space: Space::Pixel,
                        crowd: false,
                        shape,
                        geometry: geometry.map(Box::new),
                        degenerate_polygon,
                        line: Some(line),
                        source_id: None,
                        track: None,
                    });
                    None
                }
                Some(Err(missing)) => Some(format!("needs {missing}")),
            }
        };
        if let Some(problem) = problem {
            issues.push(
                Issue::new(Rule::ParseError, format!("<{tag}> {problem}"))
                    .at(display_path(&file), Some(line)),
            );
        }
    };

    // Images, then the frames of videos, by task and frame.
    let mut frames: HashMap<(String, u64), usize> = HashMap::new();
    let sizes = video_sizes(root);
    ds.video_lengths = video_lengths(root);
    for node in root.children().filter(Node::is_element) {
        if node.has_tag_name("image") {
            let name = node.attribute("name").unwrap_or_default();
            let mut item = new_item(&file, node.attribute("subset"), name);
            item.source_id = node.attribute("id").map(str::to_string);
            item.declared_size = size_of(node.attribute("width"), node.attribute("height"));
            let mut item_names = Vec::new();
            for child in node.children().filter(Node::is_element) {
                let label = child.attribute("label");
                shape(child, label, &mut item, &mut item_names, &mut ds.issues);
            }
            ds.items.push(item);
            names.push(item_names);
        } else if node.has_tag_name("track") {
            let task = node.attribute("task_id").unwrap_or_default();
            let track = node.attribute("id").and_then(|id| id.trim().parse().ok());
            for child in node.children().filter(Node::is_element) {
                let Some(frame) = child.attribute("frame").and_then(|f| f.parse().ok()) else {
                    continue;
                };
                // Where an object has left the picture.
                if child.attribute("outside") == Some("1") {
                    if let Some(track_id) = track {
                        let seq = if task.is_empty() {
                            String::new()
                        } else {
                            format!("task {task}")
                        };
                        ds.track_outside.insert((seq, track_id, frame));
                    }
                    continue;
                }
                let i = *frames.entry((task.to_string(), frame)).or_insert_with(|| {
                    let name = format!("frame_{frame:06}");
                    let mut item = new_item(&file, node.attribute("subset"), &name);
                    item.source_id = Some(frame.to_string());
                    item.declared_size = sizes.get(task).copied();
                    item.frame = Some(Frame {
                        sequence: if task.is_empty() {
                            String::new()
                        } else {
                            format!("task {task}")
                        },
                        number: frame,
                    });
                    ds.items.push(item);
                    names.push(Vec::new());
                    ds.items.len() - 1
                });
                let label = node.attribute("label");
                let before = ds.items[i].annotations.len();
                shape(
                    child,
                    label,
                    &mut ds.items[i],
                    &mut names[i],
                    &mut ds.issues,
                );
                if ds.items[i].annotations.len() > before {
                    ds.items[i].annotations[before].track = track;
                }
            }
        }
    }
    if ds.items.is_empty() {
        return Err(Error::Invalid(format!(
            "{} has no <image> or <track>; is it a CVAT annotation file?",
            file.display()
        )));
    }

    set_keypoint_names(&mut ds, root, &skeletons, &skeletons_used);
    find_images(&mut ds, &file, opts);
    set_classes(&mut ds, root, &names, &unchecked, opts)?;
    ds.issues.extend(unchecked.issue(&file));
    Ok(ds)
}

/// What labelint does not check, in the plural.
fn unchecked_shape(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "polyline" => "polylines",
        "points" => "points",
        "cuboid" => "cuboids",
        "tag" => "image tags",
        _ => return None,
    })
}

type Drawn = (Shape, BBox, Option<Geometry>, bool);

/// Reads a `<box>`, `<polygon>`, `<ellipse>` or `<mask>`; an error says which
/// attributes it needs. `None` for an element that is not a shape.
fn read_shape(
    node: Node<'_, '_>,
    geometry: bool,
) -> Option<std::result::Result<Drawn, &'static str>> {
    let num = |name: &str| {
        node.attribute(name)
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
    };
    let rotation = num("rotation").unwrap_or(0.0);
    let polygon = |ring: Vec<f64>, bbox: BBox| {
        let degenerate = super::polygon_is_degenerate(std::slice::from_ref(&ring), bbox);
        let geometry = geometry.then(|| Geometry {
            polygons: vec![ring],
            keypoints: Vec::new(),
        });
        (Shape::Polygon, bbox, geometry, degenerate)
    };
    Some(match node.tag_name().name() {
        "box" => (|| {
            let b = BBox {
                x0: num("xtl")?,
                y0: num("ytl")?,
                x1: num("xbr")?,
                y1: num("ybr")?,
            };
            if rotation % 360.0 == 0.0 {
                return Some((Shape::Box, b, None, false));
            }
            // CVAT turns a box around its centre.
            let centre = [(b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0];
            let (bbox, ring) = turned_box(&b, centre, rotation);
            let geometry = Geometry {
                polygons: vec![ring],
                keypoints: Vec::new(),
            };
            Some((Shape::OrientedBox, bbox, Some(geometry), false))
        })()
        .ok_or("the numbers xtl, ytl, xbr and ybr"),
        "polygon" => (|| {
            let mut ring = Vec::new();
            for p in node.attribute("points")?.split(';') {
                let (x, y) = p.split_once(',')?;
                for v in [x, y] {
                    let v: f64 = v.trim().parse().ok()?;
                    ring.push(Some(v).filter(|v| v.is_finite())?);
                }
            }
            let bbox = super::ring_bbox(&ring);
            (ring.len() >= 6).then(|| polygon(ring, bbox))
        })()
        .ok_or("at least three `points` as `x,y;x,y;x,y`"),
        "ellipse" => (|| {
            let (cx, cy) = (num("cx")?, num("cy")?);
            let (rx, ry) = (num("rx")?, num("ry")?);
            let (bbox, ring) = super::ellipse([cx, cy], [rx, ry], rotation);
            Some(polygon(ring, bbox))
        })()
        .ok_or("the numbers cx, cy, rx and ry"),
        "mask" => (|| {
            let (x, y) = (num("left")?, num("top")?);
            let bbox = BBox::from_xywh(x, y, num("width")?, num("height")?);
            Some((Shape::Polygon, bbox, None, false))
        })()
        .ok_or("the numbers left, top, width and height"),
        _ => return None,
    })
}

/// Reads a `<skeleton>`: one `<points>` per keypoint, put in the order of
/// `names`, the skeleton's sub-labels. As CVAT reads its files back, a point
/// that is `outside` is missing (visibility 0, written as `0, 0, 0` like
/// COCO), an `occluded` one is hidden (1), and any other is visible (2). A
/// skeleton has no box of its own, so it gets the one around its labelled
/// points. `None` when no point is labelled: in a video, that is a skeleton
/// that has left the picture.
fn read_skeleton(
    node: Node<'_, '_>,
    names: &[String],
) -> Option<std::result::Result<Drawn, &'static str>> {
    let mut points = vec![[0.0f64; 3]; names.len()];
    for p in node.children().filter(|n| n.has_tag_name("points")) {
        let Some(i) = p
            .attribute("label")
            .and_then(|l| names.iter().position(|n| n == l))
        else {
            continue;
        };
        let xy = (|| {
            let (x, y) = p.attribute("points")?.split(';').next()?.split_once(',')?;
            let (x, y): (f64, f64) = (x.trim().parse().ok()?, y.trim().parse().ok()?);
            (x.is_finite() && y.is_finite()).then_some((x, y))
        })();
        let Some((x, y)) = xy else {
            return Some(Err("`points=\"x,y\"` on each of its <points>"));
        };
        let flag = |name: &str| p.attribute(name) == Some("1");
        points[i] = if flag("outside") {
            [0.0; 3]
        } else if flag("occluded") {
            [x, y, 1.0]
        } else {
            [x, y, 2.0]
        };
    }
    let mut labelled = points.iter().filter(|p| p[2] > 0.0);
    let first = labelled.next()?;
    let mut bbox = BBox {
        x0: first[0],
        y0: first[1],
        x1: first[0],
        y1: first[1],
    };
    for p in labelled {
        bbox.x0 = bbox.x0.min(p[0]);
        bbox.y0 = bbox.y0.min(p[1]);
        bbox.x1 = bbox.x1.max(p[0]);
        bbox.y1 = bbox.y1.max(p[1]);
    }
    let geometry = Geometry {
        polygons: Vec::new(),
        keypoints: points,
    };
    Some(Ok((Shape::Keypoints, bbox, Some(geometry), false)))
}

/// The keypoint names of each skeleton label: its sub-labels in `<meta>`
/// (labels whose `<parent>` it is), in their order, then any other label
/// that its `<points>` use, in the order they come.
fn skeleton_points(root: Node<'_, '_>) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut add = |skeleton: &str, point: &str| {
        let list = out.entry(skeleton.to_string()).or_default();
        if !list.iter().any(|n| n == point) {
            list.push(point.to_string());
        }
    };
    let labels = root
        .children()
        .find(|n| n.has_tag_name("meta"))
        .into_iter()
        .flat_map(|meta| meta.descendants())
        .filter(|n| n.has_tag_name("label"));
    for label in labels {
        if let (Some(name), Some(parent)) = (child_text(label, "name"), child_text(label, "parent"))
        {
            add(parent, name);
        }
    }
    for skeleton in root.descendants().filter(|n| n.has_tag_name("skeleton")) {
        // In a video, the label is on the <track>.
        let Some(label) = skeleton
            .attribute("label")
            .or_else(|| skeleton.parent().and_then(|t| t.attribute("label")))
        else {
            continue;
        };
        for p in skeleton.children().filter(|n| n.has_tag_name("points")) {
            if let Some(point) = p.attribute("label") {
                add(label, point);
            }
        }
    }
    out
}

/// Names the keypoints, and keeps the skeleton's edges for COCO, when every
/// skeleton in the file has the same keypoints; YOLO pose has one list for
/// all classes.
fn set_keypoint_names(
    ds: &mut Dataset,
    root: Node<'_, '_>,
    skeletons: &BTreeMap<String, Vec<String>>,
    used: &BTreeSet<String>,
) {
    let lists: BTreeSet<&Vec<String>> = used.iter().filter_map(|l| skeletons.get(l)).collect();
    let (Some(&names), 1, Some(label)) = (lists.first(), lists.len(), used.first()) else {
        return;
    };
    ds.kpt_names = names.clone();
    let svg = root
        .children()
        .find(|n| n.has_tag_name("meta"))
        .into_iter()
        .flat_map(|meta| meta.descendants())
        .filter(|n| n.has_tag_name("label") && child_text(*n, "name") == Some(label.as_str()))
        .find_map(|n| child_text(n, "svg"));
    if let Some(svg) = svg {
        ds.kpt_skeleton = skeleton_edges(svg, names);
    }
}

/// The edges of a skeleton's drawing, as 1-based keypoint numbers like COCO's
/// `skeleton`. CVAT draws each keypoint as a `<circle>` with `data-node-id`
/// and `data-label-name`, and each edge as a `<line>` with `data-node-from`
/// and `data-node-to`. Empty when a node cannot be matched to a keypoint.
fn skeleton_edges(svg: &str, names: &[String]) -> Vec<[i64; 2]> {
    let tags = |name: &'static str| {
        svg.split('<')
            .filter(move |t| t.starts_with(name))
            .map(|t| t.split('>').next().unwrap_or(t))
    };
    let attr = |tag: &str, name: &str| -> Option<String> {
        let start = tag.find(&format!(" {name}=\""))? + name.len() + 3;
        let end = tag[start..].find('"')? + start;
        Some(tag[start..end].to_string())
    };
    let mut number: HashMap<String, i64> = HashMap::new();
    for circle in tags("circle") {
        let (Some(node), Some(label)) = (
            attr(circle, "data-node-id"),
            attr(circle, "data-label-name"),
        ) else {
            continue;
        };
        if let Some(i) = names.iter().position(|n| *n == label) {
            number.insert(node, i as i64 + 1);
        }
    }
    let mut edges = Vec::new();
    for line in tags("line") {
        let ends = (attr(line, "data-node-from"), attr(line, "data-node-to"));
        let (Some(a), Some(b)) = ends else {
            continue;
        };
        match (number.get(&a), number.get(&b)) {
            (Some(&a), Some(&b)) => edges.push([a, b]),
            _ => return Vec::new(),
        }
    }
    edges
}

fn new_item(file: &Path, subset: Option<&str>, name: &str) -> Item {
    Item {
        // CVAT's name for "no subset".
        split: subset
            .filter(|s| *s != "default")
            .unwrap_or_default()
            .to_string(),
        rel_name: name.replace('\\', "/"),
        label_path: Some(file.to_path_buf()),
        ..Item::default()
    }
}

fn size_of(w: Option<&str>, h: Option<&str>) -> Option<(u32, u32)> {
    let dim = |v: Option<&str>| v?.trim().parse::<u32>().ok().filter(|v| *v > 0);
    Some((dim(w)?, dim(h)?))
}

fn child_text<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.children()
        .find(|n| n.has_tag_name(name))?
        .text()
        .map(str::trim)
        .filter(|t| !t.is_empty())
}

/// The `<original_size>` of each video task by its id, and of the only or
/// first one under an empty id, which is what the tracks of a task export have.
fn video_sizes(root: Node<'_, '_>) -> HashMap<String, (u32, u32)> {
    let mut sizes = HashMap::new();
    for node in root
        .descendants()
        .filter(|n| n.has_tag_name("original_size"))
    {
        let Some(size) = size_of(child_text(node, "width"), child_text(node, "height")) else {
            continue;
        };
        let id = node.parent().and_then(|task| child_text(task, "id"));
        sizes.insert(id.unwrap_or_default().to_string(), size);
        sizes.entry(String::new()).or_insert(size);
    }
    sizes
}

/// The length of each video (`<stop_frame> + 1`) by its sequence name, and of
/// the first one under an empty name, which is what the tracks use in the
/// export of a single task or job.
fn video_lengths(root: Node<'_, '_>) -> HashMap<String, u64> {
    let mut lengths = HashMap::new();
    for stop in root.descendants().filter(|n| n.has_tag_name("stop_frame")) {
        let Some(len) = stop
            .text()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| n.saturating_add(1))
        else {
            continue;
        };
        if let Some(id) = stop.parent().and_then(|task| child_text(task, "id")) {
            lengths.insert(format!("task {id}"), len);
        }
        lengths.entry(String::new()).or_insert(len);
    }
    lengths
}

/// Finds the images: `images/<name>`, or `images/<subset>/<name>` in a project
/// export. The frames of a video have no extension in the XML.
fn find_images(ds: &mut Dataset, file: &Path, opts: &LoadOptions) {
    let dir = find_image_dir(file, opts.images_dir.as_deref(), |dir| {
        ds.items
            .iter()
            .take(25)
            .filter(|i| image_in(dir, i).is_some())
            .count()
    });
    for item in &mut ds.items {
        let found = dir.as_ref().and_then(|d| image_in(d, item));
        item.image_exists = found.is_some();
        item.image_unresolved = dir.is_none();
        item.image_path = match (found, &dir) {
            (Some(path), _) => path,
            (None, Some(dir)) => dir.join(&item.rel_name),
            (None, None) => PathBuf::from(&item.rel_name),
        };
    }
    if dir.is_none() {
        ds.issues.push(
            Issue::new(
                Rule::ImagesNotFound,
                "could not find the images of this file; export with \"Save images\", or pass --images DIR",
            )
            .file(display_path(file)),
        );
    }
}

fn image_in(dir: &Path, item: &Item) -> Option<PathBuf> {
    let names = if item.rel_name.starts_with("frame_") && !item.rel_name.contains('.') {
        ["png", "jpg", "jpeg", "PNG", "JPEG"]
            .iter()
            .map(|e| format!("{}.{e}", item.rel_name))
            .collect()
    } else {
        vec![item.rel_name.clone()]
    };
    let dirs = [dir.join(&item.split), dir.to_path_buf()];
    dirs.iter()
        .flat_map(|d| names.iter().map(|n| d.join(n)))
        .find(|p| p.is_file())
}

/// The classes are the labels defined in `<meta>`, in their order, which is
/// the order of the ids in CVAT's own YOLO and COCO exports. Labels that only
/// unchecked shapes use are left out, as they would look unused.
fn set_classes(
    ds: &mut Dataset,
    root: Node<'_, '_>,
    names: &[Vec<String>],
    unchecked: &Unchecked,
    opts: &LoadOptions,
) -> Result<()> {
    let used: BTreeSet<&str> = names.iter().flatten().map(String::as_str).collect();
    let mut classes: Vec<String> = Vec::new();
    if let Some(file) = &opts.classes_file {
        classes = read_class_names(file)?;
    } else {
        let defined = root
            .children()
            .find(|n| n.has_tag_name("meta"))
            .into_iter()
            .flat_map(|meta| meta.descendants())
            .filter(|n| n.has_tag_name("label"));
        for label in defined {
            let Some(name) = child_text(label, "name") else {
                continue;
            };
            let kind = child_text(label, "type").unwrap_or("any");
            let checked = child_text(label, "parent").is_none()
                && unchecked_shape(kind).is_none()
                && !unchecked.labels.contains(name);
            // The tasks of a project repeat its labels.
            if (checked || used.contains(name)) && !classes.iter().any(|c| c == name) {
                classes.push(name.to_string());
            }
        }
        if classes.is_empty() {
            classes = used.iter().map(|n| n.to_string()).collect();
        }
    }
    let ids: BTreeMap<&str, i64> = classes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as i64))
        .collect();
    super::resolve_classes(ds, names, &ids);
    ds.classes = classes
        .into_iter()
        .enumerate()
        .map(|(i, name)| Class { id: i as i64, name })
        .collect();
    ds.classes_known = true;
    Ok(())
}

/// Line numbers for positions asked in increasing order. `Document::text_pos_at`
/// counts from the start of the file every time, which is slow for a file
/// with a million boxes.
struct LineCounter<'a> {
    text: &'a str,
    pos: usize,
    line: usize,
}

impl<'a> LineCounter<'a> {
    fn new(text: &'a str) -> Self {
        LineCounter {
            text,
            pos: 0,
            line: 1,
        }
    }

    fn at(&mut self, pos: usize) -> usize {
        if pos < self.pos {
            *self = LineCounter::new(self.text);
        }
        let newlines = self.text.as_bytes()[self.pos..pos]
            .iter()
            .filter(|b| **b == b'\n')
            .count();
        self.line += newlines;
        self.pos = pos;
        self.line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(xml: &str) -> std::result::Result<Drawn, &'static str> {
        let doc = Document::parse(xml).unwrap();
        read_shape(doc.root_element(), true).unwrap()
    }

    #[test]
    fn boxes_turn_around_their_centre() {
        let xml = |r: &str| {
            format!(r#"<box label="a" xtl="40" ytl="45" xbr="60" ybr="55" rotation="{r}"/>"#)
        };
        let (s, b, g, _) = shape(&xml("0.00")).unwrap();
        assert_eq!((s, g), (Shape::Box, None));
        assert_eq!((b.x0, b.y1), (40.0, 55.0));
        let (s, b, g, _) = shape(&xml("90")).unwrap();
        assert_eq!(s, Shape::OrientedBox);
        for (v, want) in [(b.x0, 45.0), (b.y0, 40.0), (b.x1, 55.0), (b.y1, 60.0)] {
            assert!((v - want).abs() < 1e-9, "{b:?}");
        }
        // The top left corner is now at the top right.
        let ring = &g.unwrap().polygons[0];
        assert!((ring[0] - 55.0).abs() < 1e-9 && (ring[1] - 40.0).abs() < 1e-9);
    }

    #[test]
    fn other_shapes_and_bad_values() {
        let (s, b, g, _) = shape(r#"<polygon points="1.0,2.0;5,2;5,9.5"/>"#).unwrap();
        assert_eq!(
            (s, b),
            (Shape::Polygon, BBox::from_xywh(1.0, 2.0, 4.0, 7.5))
        );
        assert_eq!(g.unwrap().polygons[0], [1.0, 2.0, 5.0, 2.0, 5.0, 9.5]);
        let mask = r#"<mask rle="3, 5" left="7" top="8" width="13" height="15"/>"#;
        let (s, b, _, _) = shape(mask).unwrap();
        assert_eq!(
            (s, b),
            (Shape::Polygon, BBox::from_xywh(7.0, 8.0, 13.0, 15.0))
        );
        assert!(shape(r#"<polygon points="1,2;3,4"/>"#).is_err());
        assert!(shape(r#"<polygon points="1,2;3,4;5"/>"#).is_err());
        assert!(shape(r#"<box xtl="1" ytl="2" xbr="x" ybr="4"/>"#).is_err());
    }

    #[test]
    fn tasks_and_jobs_give_the_length_of_their_videos() {
        let lengths = |meta: &str| {
            let xml = format!("<annotations><meta>{meta}</meta></annotations>");
            let doc = Document::parse(&xml).unwrap();
            let mut found: Vec<_> = video_lengths(doc.root_element()).into_iter().collect();
            found.sort();
            found
        };
        let named = |name: &str, n| (name.to_string(), n);
        // The export of a single job has `<job>` where a task has `<task>`.
        assert_eq!(
            lengths("<job><id>7</id><size>2</size><stop_frame>9</stop_frame></job>"),
            [named("", 10), named("task 7", 10)]
        );
        assert_eq!(
            lengths(
                "<project><tasks><task><id>5</id><stop_frame>9</stop_frame></task>\
                 <task><id>6</id><stop_frame> 49 </stop_frame></task></tasks></project>"
            ),
            [named("", 10), named("task 5", 10), named("task 6", 50)]
        );
        assert_eq!(lengths("<task><id>5</id><size>10</size></task>"), []);
    }

    #[test]
    fn counts_lines() {
        let mut lines = LineCounter::new("a\nb\n\nc");
        assert_eq!([0, 2, 3, 5].map(|p| lines.at(p)), [1, 2, 2, 4]);
        assert_eq!(lines.at(2), 2);
    }
}
