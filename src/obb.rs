//! The geometry of oriented boxes: four corners in any order.
//!
//! Trainers replace the corners with the smallest rectangle around them
//! (`cv2.minAreaRect`), so the order of the corners does not matter here
//! either. All functions work on the convex hull of the points.

/// A point, `[x, y]`.
pub(crate) type Point = [f64; 2];

/// The points of a flat `x y x y ...` list, multiplied by `sx` and `sy`.
pub(crate) fn points(ring: &[f64], sx: f64, sy: f64) -> Vec<Point> {
    ring.as_chunks::<2>()
        .0
        .iter()
        .map(|&[x, y]| [x * sx, y * sy])
        .collect()
}

/// Twice the signed area of the triangle `o a b`: positive when it turns left.
fn cross(o: Point, a: Point, b: Point) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// The convex hull, counterclockwise in a y-up system, without repeated or
/// collinear points. Two points or fewer remain when there is no area.
pub(crate) fn hull(mut pts: Vec<Point>) -> Vec<Point> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let half = |points: &mut dyn Iterator<Item = &Point>| {
        let mut chain: Vec<Point> = Vec::new();
        for &p in points {
            while chain.len() >= 2
                && cross(chain[chain.len() - 2], chain[chain.len() - 1], p) <= 0.0
            {
                chain.pop();
            }
            chain.push(p);
        }
        chain.pop();
        chain
    };
    let mut out = half(&mut pts.iter());
    out.extend(half(&mut pts.iter().rev()));
    out
}

/// The area of a convex polygon.
pub(crate) fn area(poly: &[Point]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    (1..poly.len() - 1)
        .map(|i| cross(poly[0], poly[i], poly[i + 1]))
        .sum::<f64>()
        .abs()
        / 2.0
}

/// The long and the short side of the smallest rectangle around a hull. One
/// side of that rectangle always lies on a side of the hull.
pub(crate) fn sides(hull: &[Point]) -> (f64, f64) {
    let mut best: Option<(f64, f64)> = None;
    for (i, &a) in hull.iter().enumerate() {
        let b = hull[(i + 1) % hull.len()];
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        if len == 0.0 {
            continue;
        }
        let (ux, uy) = (dx / len, dy / len);
        let extent = |x: f64, y: f64| {
            let along = hull.iter().map(|p| p[0] * x + p[1] * y);
            let (lo, hi) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
            hi - lo
        };
        let (w, h) = (extent(ux, uy), extent(-uy, ux));
        if best.is_none_or(|(p, q)| w * h < p * q) {
            best = Some((w, h));
        }
    }
    let (w, h) = best.unwrap_or_default();
    (w.max(h), w.min(h))
}

/// The area two convex polygons share (Sutherland-Hodgman clipping). Both
/// must turn the same way, as [`hull`] makes them.
pub(crate) fn intersection(a: &[Point], b: &[Point]) -> f64 {
    if a.len() < 3 || b.len() < 3 {
        return 0.0;
    }
    let mut poly = a.to_vec();
    for (i, &p) in b.iter().enumerate() {
        let q = b[(i + 1) % b.len()];
        let mut next = Vec::with_capacity(poly.len() + 1);
        for (j, &s) in poly.iter().enumerate() {
            let t = poly[(j + 1) % poly.len()];
            let (ds, dt) = (cross(p, q, s), cross(p, q, t));
            if ds >= 0.0 {
                next.push(s);
            }
            if (ds > 0.0 && dt < 0.0) || (ds < 0.0 && dt > 0.0) {
                let f = ds / (ds - dt);
                next.push([s[0] + f * (t[0] - s[0]), s[1] + f * (t[1] - s[1])]);
            }
        }
        if next.len() < 3 {
            return 0.0;
        }
        poly = next;
    }
    area(&poly)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w` x `h` rectangle around `(cx, cy)`, turned by `deg` degrees.
    fn rect(cx: f64, cy: f64, w: f64, h: f64, deg: f64) -> Vec<Point> {
        let (s, c) = deg.to_radians().sin_cos();
        [(-w, -h), (w, -h), (w, h), (-w, h)]
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (x / 2.0, y / 2.0);
                [cx + x * c - y * s, cy + x * s + y * c]
            })
            .collect()
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6 * (1.0 + b.abs())
    }

    #[test]
    fn corner_order_does_not_matter() {
        let r = rect(5.0, 5.0, 8.0, 2.0, 30.0);
        let crossed = vec![r[0], r[2], r[1], r[3]];
        for pts in [r.clone(), crossed, r.into_iter().rev().collect()] {
            let h = hull(pts);
            assert_eq!(h.len(), 4);
            assert!(near(area(&h), 16.0));
            let (long, short) = sides(&h);
            assert!(near(long, 8.0) && near(short, 2.0), "{long} {short}");
        }
    }

    #[test]
    fn corners_on_one_line_have_no_area() {
        let h = hull(vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.5, 0.5]]);
        assert_eq!(h.len(), 2);
        assert_eq!(area(&h), 0.0);
        let (long, short) = sides(&h);
        assert!(near(long, 8f64.sqrt()) && short.abs() < 1e-12);
        assert_eq!(sides(&hull(vec![[3.0, 3.0]; 4])), (0.0, 0.0));
    }

    #[test]
    fn intersections_of_turned_rectangles() {
        let square = hull(rect(0.0, 0.0, 2.0, 2.0, 0.0));
        assert!(near(intersection(&square, &square), 4.0));
        // A square and the same one turned by 45 degrees share an octagon.
        let turned = hull(rect(0.0, 0.0, 2.0, 2.0, 45.0));
        let octagon = 8.0 * (2f64.sqrt() - 1.0);
        assert!(near(intersection(&square, &turned), octagon));
        assert!(near(intersection(&turned, &square), octagon));
        // An X of two bars shares only its middle.
        let (a, b) = (
            hull(rect(0.0, 0.0, 10.0, 1.0, 45.0)),
            hull(rect(0.0, 0.0, 10.0, 1.0, -45.0)),
        );
        assert!(near(intersection(&a, &b), 1.0));
        let far = hull(rect(50.0, 0.0, 2.0, 2.0, 10.0));
        assert_eq!(intersection(&square, &far), 0.0);
    }
}
