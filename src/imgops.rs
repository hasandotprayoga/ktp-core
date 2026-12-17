//! Small image toolkit with OpenCV's conventions (pixel-centre mapping for resize, inverse mapping for
//! warps), so results follow the Python proof of concept that used OpenCV.

use image::{GrayImage, Luma};
use imageproc::contours::{BorderType, find_contours};
use imageproc::point::Point;

/// 8-bit RGB image, row-major.
#[derive(Clone)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn from_image(img: image::RgbImage) -> Self {
        let (w, h) = img.dimensions();
        Self {
            w: w as usize,
            h: h as usize,
            data: img.into_raw(),
        }
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Rgb {
        let (x1, y1) = (x1.min(self.w), y1.min(self.h));
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut data = Vec::with_capacity(w * h * 3);
        for y in y0..y0 + h {
            let s = (y * self.w + x0) * 3;
            data.extend_from_slice(&self.data[s..s + w * 3]);
        }
        Rgb { w, h, data }
    }

    pub fn rotate180(&self) -> Rgb {
        let mut data = Vec::with_capacity(self.data.len());
        for p in self.data.as_chunks::<3>().0.iter().rev() {
            data.extend_from_slice(p);
        }
        Rgb {
            w: self.w,
            h: self.h,
            data,
        }
    }

    /// `np.rot90`: 90° counter-clockwise.
    pub fn rotate90_ccw(&self) -> Rgb {
        let (w, h) = (self.h, self.w);
        let mut data = vec![0; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = self.px(self.w - 1 - y, x);
                data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&p);
            }
        }
        Rgb { w, h, data }
    }

    /// `cv2.cvtColor(BGR2GRAY)` weights.
    pub fn gray(&self) -> GrayImage {
        let mut g = GrayImage::new(self.w as u32, self.h as u32);
        for (o, p) in g.as_mut().iter_mut().zip(self.data.as_chunks::<3>().0) {
            *o = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8;
        }
        g
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Interp {
    Linear,
    Cubic,
}

#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75; // OpenCV's bicubic constant
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let w2 = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

/// Sample at a real coordinate. `None` border = constant black, otherwise replicate the edge.
#[inline]
fn sample(img: &Rgb, fx: f32, fy: f32, interp: Interp, replicate: bool) -> [u8; 3] {
    let (w, h) = (img.w as isize, img.h as isize);
    let fetch = |x: isize, y: isize| -> Option<[u8; 3]> {
        if replicate {
            Some(img.px(x.clamp(0, w - 1) as usize, y.clamp(0, h - 1) as usize))
        } else if x < 0 || y < 0 || x >= w || y >= h {
            None
        } else {
            Some(img.px(x as usize, y as usize))
        }
    };
    let (x0, y0) = (fx.floor() as isize, fy.floor() as isize);
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let mut acc = [0f32; 3];
    match interp {
        Interp::Linear => {
            let wx = [1.0 - tx, tx];
            let wy = [1.0 - ty, ty];
            for (j, wyj) in wy.iter().enumerate() {
                for (i, wxi) in wx.iter().enumerate() {
                    if let Some(p) = fetch(x0 + i as isize, y0 + j as isize) {
                        for c in 0..3 {
                            acc[c] += wxi * wyj * p[c] as f32;
                        }
                    }
                }
            }
        }
        Interp::Cubic => {
            let wx = cubic_weights(tx);
            let wy = cubic_weights(ty);
            for (j, wyj) in wy.iter().enumerate() {
                for (i, wxi) in wx.iter().enumerate() {
                    if let Some(p) = fetch(x0 + i as isize - 1, y0 + j as isize - 1) {
                        for c in 0..3 {
                            acc[c] += wxi * wyj * p[c] as f32;
                        }
                    }
                }
            }
        }
    }
    acc.map(|v| v.round().clamp(0.0, 255.0) as u8)
}

/// `cv2.resize` to an exact size.
pub fn resize(img: &Rgb, nw: usize, nh: usize, interp: Interp) -> Rgb {
    let (sx, sy) = (img.w as f32 / nw as f32, img.h as f32 / nh as f32);
    let mut data = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        let mut fy = (y as f32 + 0.5) * sy - 0.5;
        if interp == Interp::Linear {
            fy = fy.clamp(0.0, (img.h - 1) as f32);
        }
        for x in 0..nw {
            let mut fx = (x as f32 + 0.5) * sx - 0.5;
            if interp == Interp::Linear {
                fx = fx.clamp(0.0, (img.w - 1) as f32);
            }
            let p = sample(img, fx, fy, interp, true);
            data[(y * nw + x) * 3..(y * nw + x) * 3 + 3].copy_from_slice(&p);
        }
    }
    Rgb { w: nw, h: nh, data }
}

pub type Mat3 = [[f64; 3]; 3];

/// `cv2.getPerspectiveTransform`: the homography sending `src[i]` to `dst[i]`.
pub fn perspective_transform(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Mat3 {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i][0] as f64, src[i][1] as f64);
        let (u, v) = (dst[i][0] as f64, dst[i][1] as f64);
        a[i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[i + 4] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    // Gaussian elimination with partial pivoting.
    for c in 0..8 {
        let p = (c..8)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, p);
        let d = a[c][c];
        if d.abs() < 1e-12 {
            continue;
        }
        for v in &mut a[c][c..] {
            *v /= d;
        }
        for r in 0..8 {
            if r != c {
                let f = a[r][c];
                for k in c..9 {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
    }
    [
        [a[0][8], a[1][8], a[2][8]],
        [a[3][8], a[4][8], a[5][8]],
        [a[6][8], a[7][8], 1.0],
    ]
}

fn invert(m: &Mat3) -> Mat3 {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = if det.abs() < 1e-18 { 1e-18 } else { det };
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d,
        ],
    ]
}

/// `cv2.warpPerspective(img, m, (w, h))`.
pub fn warp_perspective(
    img: &Rgb,
    m: &Mat3,
    w: usize,
    h: usize,
    interp: Interp,
    replicate: bool,
) -> Rgb {
    let inv = invert(m);
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f64, y as f64);
            let z = inv[2][0] * xf + inv[2][1] * yf + inv[2][2];
            let z = if z.abs() < 1e-12 { 1e-12 } else { z };
            let sx = (inv[0][0] * xf + inv[0][1] * yf + inv[0][2]) / z;
            let sy = (inv[1][0] * xf + inv[1][1] * yf + inv[1][2]) / z;
            let p = sample(img, sx as f32, sy as f32, interp, replicate);
            data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&p);
        }
    }
    Rgb { w, h, data }
}

/// Outer and hole borders of a binary mask (`cv2.findContours`); `external` keeps outermost borders only.
pub fn contours(mask: &GrayImage, external: bool) -> Vec<Vec<[f32; 2]>> {
    find_contours::<i32>(mask)
        .into_iter()
        .filter(|c| !external || (c.border_type == BorderType::Outer && c.parent.is_none()))
        .map(|c| c.points.iter().map(|p| [p.x as f32, p.y as f32]).collect())
        .collect()
}

/// Shoelace area (`cv2.contourArea`, unsigned).
pub fn polygon_area(pts: &[[f32; 2]]) -> f32 {
    let n = pts.len();
    let mut s = 0f64;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        s += a[0] as f64 * b[1] as f64 - b[0] as f64 * a[1] as f64;
    }
    (s.abs() / 2.0) as f32
}

/// Closed perimeter (`cv2.arcLength(c, True)`).
pub fn perimeter(pts: &[[f32; 2]]) -> f32 {
    let n = pts.len();
    (0..n).map(|i| dist(pts[i], pts[(i + 1) % n])).sum()
}

#[inline]
pub fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Douglas-Peucker on a closed contour (`cv2.approxPolyDP(c, eps, True)`).
pub fn approx_poly(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    let ip: Vec<Point<f64>> = pts
        .iter()
        .map(|p| Point::new(p[0] as f64, p[1] as f64))
        .collect();
    imageproc::geometry::approximate_polygon_dp(&ip, eps as f64, true)
        .into_iter()
        .map(|p| [p.x as f32, p.y as f32])
        .collect()
}

fn convex_hull(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p: Vec<[f32; 2]> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    // Andrew's monotone chain: lower hull, then upper hull without popping into the lower one.
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(p.len() * 2);
    for &q in &p {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0 {
            hull.pop();
        }
        hull.push(q);
    }
    let lower = hull.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0 {
            hull.pop();
        }
        hull.push(q);
    }
    hull.pop();
    hull
}

/// Minimum-area rotated rectangle (`cv2.minAreaRect` + `cv2.boxPoints`): 4 corners and (w, h).
pub fn min_area_rect(pts: &[[f32; 2]]) -> ([[f32; 2]; 4], f32, f32) {
    let hull = convex_hull(pts);
    if hull.len() == 1 {
        return ([hull[0]; 4], 0.0, 0.0);
    }
    let mut best = (f32::MAX, [[0f32; 2]; 4], 0f32, 0f32);
    let n = hull.len();
    for i in 0..n {
        let (a, b) = (hull[i], hull[(i + 1) % n]);
        let len = dist(a, b);
        if len == 0.0 {
            continue;
        }
        let (ux, uy) = ((b[0] - a[0]) / len, (b[1] - a[1]) / len);
        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &hull {
            let u = p[0] * ux + p[1] * uy;
            let v = -p[0] * uy + p[1] * ux;
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let area = (hi_u - lo_u) * (hi_v - lo_v);
        if area < best.0 {
            let corner = |u: f32, v: f32| [u * ux - v * uy, u * uy + v * ux];
            best = (
                area,
                [
                    corner(lo_u, lo_v),
                    corner(hi_u, lo_v),
                    corner(hi_u, hi_v),
                    corner(lo_u, hi_v),
                ],
                hi_u - lo_u,
                hi_v - lo_v,
            );
        }
    }
    (best.1, best.2, best.3)
}

/// Mean of `map` over the polygon (`cv2.fillPoly` mask + `cv2.mean`), restricted to its bounding box.
pub fn mean_in_polygon(map: &[f32], w: usize, h: usize, poly: &[[f32; 2]; 4]) -> f32 {
    let xmin = (poly.iter().map(|p| p[0]).fold(f32::MAX, f32::min).floor() as isize)
        .clamp(0, w as isize - 1);
    let xmax = (poly.iter().map(|p| p[0]).fold(f32::MIN, f32::max).ceil() as isize)
        .clamp(0, w as isize - 1);
    let ymin = (poly.iter().map(|p| p[1]).fold(f32::MAX, f32::min).floor() as isize)
        .clamp(0, h as isize - 1);
    let ymax = (poly.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as isize)
        .clamp(0, h as isize - 1);
    // Like the original, vertices are truncated to integers relative to the box origin.
    let q: Vec<[f32; 2]> = poly
        .iter()
        .map(|p| [(p[0] - xmin as f32).trunc(), (p[1] - ymin as f32).trunc()])
        .collect();
    let mut img = GrayImage::new((xmax - xmin + 1) as u32, (ymax - ymin + 1) as u32);
    let ipts: Vec<Point<i32>> = q
        .iter()
        .map(|p| Point::new(p[0] as i32, p[1] as i32))
        .collect();
    // draw_polygon_mut needs >= 3 distinct, non-closing vertices and fills only the interior; the outline
    // is drawn separately so edge pixels count as they do with cv2.fillPoly (also covers degenerate boxes).
    let distinct = dedup(&ipts);
    if distinct.len() >= 3 {
        imageproc::drawing::draw_polygon_mut(&mut img, &distinct, Luma([1]));
    }
    for i in 0..ipts.len() {
        let (a, b) = (ipts[i], ipts[(i + 1) % ipts.len()]);
        imageproc::drawing::draw_line_segment_mut(
            &mut img,
            (a.x as f32, a.y as f32),
            (b.x as f32, b.y as f32),
            Luma([1]),
        );
    }
    let (mut sum, mut n) = (0f64, 0usize);
    for (x, y, v) in img.enumerate_pixels() {
        if v[0] == 1 {
            sum += map[(ymin as usize + y as usize) * w + xmin as usize + x as usize] as f64;
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

/// Drop repeated vertices (consecutive or equal to the first).
fn dedup(p: &[Point<i32>]) -> Vec<Point<i32>> {
    let mut out: Vec<Point<i32>> = Vec::new();
    for &q in p {
        if out.last() != Some(&q) && out.first() != Some(&q) {
            out.push(q);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_area_rect_of_axis_aligned_rectangle() {
        let r = [
            [28.07, 186.07],
            [119.93, 186.07],
            [119.93, 220.93],
            [28.07, 220.93],
        ];
        let (_, w, h) = min_area_rect(&r);
        assert!((w * h - 91.86 * 34.86).abs() < 1.0, "{w} x {h}");
    }

    #[test]
    fn hull_drops_interior_points() {
        let pts = [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 3.0],
            [0.0, 3.0],
            [2.0, 1.0],
            [1.0, 2.0],
        ];
        assert_eq!(convex_hull(&pts).len(), 4);
    }
}
