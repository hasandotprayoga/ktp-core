//! Text detection (DBNet) and recognition (SVTR, CTC) with PaddleOCR PP-OCRv6 models on tract.
//! Pre- and post-processing follow RapidOCR 3.10 with its default settings.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use image::{GrayImage, Luma};
use rayon::prelude::*;
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_onnx::prelude::*;

use crate::error::KtpError;
use crate::imgops::{self, Interp, Rgb, dist};

pub const DET_MODEL: &str = "PP-OCRv6_det_small.onnx";
pub const REC_MODEL: &str = "PP-OCRv6_rec_small.onnx";

const DET_LIMIT_SIDE: usize = 736; // limit_type "min": the short side is scaled up to at least this
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.5;
const DET_UNCLIP: f32 = 1.6;
const DET_MIN_SIZE: f32 = 3.0;
const REC_H: usize = 48;
const REC_W: usize = 320;
const TEXT_SCORE: f32 = 0.5;
const MIN_SIDE: usize = 30;
const MAX_SIDE: usize = 2000;

type Plan = Arc<TypedRunnableModel>;

/// A recognized text line with its axis-aligned bounding box in input-image pixels.
#[derive(Clone, Debug)]
pub struct TextBox {
    pub text: String,
    pub score: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl TextBox {
    pub fn cy(&self) -> f32 {
        (self.y0 + self.y1) / 2.0
    }
    pub fn h(&self) -> f32 {
        self.y1 - self.y0
    }
}

pub struct Ocr {
    det: InferenceModel,
    /// tract cannot optimize this detector for symbolic H/W, so one plan per input size is cached.
    /// Sizes are multiples of 32 and a rectified card always gives the same one.
    det_plans: Mutex<HashMap<(usize, usize), Plan>>,
    rec: Plan,
    chars: Vec<String>,
}

fn onnx() -> tract_onnx::Onnx {
    // The exported graphs carry intermediate shapes tract cannot unify with concrete inputs.
    tract_onnx::onnx()
        .with_ignore_output_shapes(true)
        .with_ignore_value_info(true)
}

impl Ocr {
    pub fn from_dir(dir: &Path) -> Result<Self, KtpError> {
        let det_bytes = read_model(&dir.join(DET_MODEL))?;
        let rec_bytes = read_model(&dir.join(REC_MODEL))?;
        Self::from_bytes(&det_bytes, &rec_bytes)
    }

    pub fn from_bytes(det: &[u8], rec: &[u8]) -> Result<Self, KtpError> {
        let m = |e: anyhow::Error| KtpError::Model(format!("{e:#}"));
        let det = onnx().model_for_read(&mut &det[..]).map_err(m)?;

        let proto = onnx().proto_model_for_read(&mut &rec[..]).map_err(m)?;
        let dict = proto
            .metadata_props
            .iter()
            .find(|p| p.key == "character")
            .ok_or_else(|| {
                KtpError::Model("recognition model has no 'character' metadata".into())
            })?;
        // CTC classes: blank, the model's dictionary, then a space.
        let mut chars = vec![String::new()];
        chars.extend(dict.value.lines().map(str::to_string));
        chars.push(" ".into());

        let mut rec = onnx().model_for_proto_model(&proto).map_err(m)?;
        let s = rec.symbols.clone();
        rec.set_input_fact(
            0,
            f32::fact([1.to_dim(), 3.to_dim(), REC_H.to_dim(), s.sym("W").to_dim()]).into(),
        )
        .map_err(m)?;
        let rec = rec
            .into_optimized()
            .map_err(m)?
            .into_runnable()
            .map_err(m)?;
        Ok(Self {
            det,
            det_plans: Mutex::new(HashMap::new()),
            rec,
            chars,
        })
    }

    fn det_plan(&self, h: usize, w: usize) -> Result<Plan, KtpError> {
        if let Some(p) = self.det_plans.lock().unwrap().get(&(h, w)) {
            return Ok(p.clone());
        }
        let m = |e: anyhow::Error| KtpError::Model(format!("{e:#}"));
        let plan: Plan = self
            .det
            .clone()
            .with_input_fact(0, f32::fact([1, 3, h, w]).into())
            .map_err(m)?
            .into_optimized()
            .map_err(m)?
            .into_runnable()
            .map_err(m)?;
        let mut cache = self.det_plans.lock().unwrap();
        if cache.len() >= 8 {
            cache.clear();
        }
        cache.insert((h, w), plan.clone());
        Ok(plan)
    }

    /// Detect and recognize all text lines (RapidOCR with `use_cls=False`).
    pub fn read(&self, img: &Rgb) -> Result<Vec<TextBox>, KtpError> {
        let base = within_bounds(img);
        let (rx, ry) = (img.w as f32 / base.w as f32, img.h as f32 / base.h as f32);
        let quads = self.detect(&base)?;
        let crops: Vec<Rgb> = quads.iter().map(|q| rotate_crop(&base, q)).collect();
        let texts = self.recognize(&crops)?;
        let mut out = Vec::new();
        for (q, (text, score)) in quads.iter().zip(texts) {
            if score < TEXT_SCORE {
                continue;
            }
            let xs = q.iter().map(|p| (p[0] * rx).clamp(0.0, img.w as f32));
            let ys = q.iter().map(|p| (p[1] * ry).clamp(0.0, img.h as f32));
            out.push(TextBox {
                text: text.trim().to_string(),
                score,
                x0: xs.clone().fold(f32::MAX, f32::min),
                x1: xs.fold(f32::MIN, f32::max),
                y0: ys.clone().fold(f32::MAX, f32::min),
                y1: ys.fold(f32::MIN, f32::max),
            });
        }
        Ok(out)
    }

    /// Recognize one image as a single text line (RapidOCR with `use_det=False`).
    pub fn read_line(&self, img: &Rgb) -> Result<(String, f32), KtpError> {
        let base = within_bounds(img);
        Ok(self
            .recognize(std::slice::from_ref(&base))?
            .pop()
            .unwrap_or_default())
    }

    fn detect(&self, img: &Rgb) -> Result<Vec<[[f32; 2]; 4]>, KtpError> {
        let (h, w) = (img.h, img.w);
        let ratio = if h.min(w) < DET_LIMIT_SIDE {
            DET_LIMIT_SIDE as f64 / h.min(w) as f64
        } else {
            1.0
        };
        let rh = round32((h as f64 * ratio) as usize);
        let rw = round32((w as f64 * ratio) as usize);
        let resized = imgops::resize(img, rw, rh, Interp::Linear);
        let input = to_tensor(&[&resized], rw)?;
        let plan = self.det_plan(rh, rw)?;
        // The detector is one large network: let tract split its matrix products over rayon's pool.
        let out = multithread_tract_scope(Executor::RayonGlobal, || plan.run(tvec!(input.into())))
            .map_err(|e| KtpError::Model(format!("{e:#}")))?;
        let pred = out[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| KtpError::Model(format!("{e:#}")))?;
        let pred: Vec<f32> = pred.iter().copied().collect();
        Ok(db_postprocess(&pred, rw, rh, w, h))
    }

    /// Lines run one per rayon task. RapidOCR batches six lines padded to the widest; tract gains
    /// nothing from batching, and one line per task balances the load best (same results on the tests).
    fn recognize(&self, crops: &[Rgb]) -> Result<Vec<(String, f32)>, KtpError> {
        crops.par_iter().map(|c| self.recognize_line(c)).collect()
    }

    fn recognize_line(&self, crop: &Rgb) -> Result<(String, f32), KtpError> {
        // Width as in RapidOCR's batch of one: at least the 320 px base, else the crop's own aspect.
        let width = (REC_H as f32 * ratio_of(crop).max(REC_W as f32 / REC_H as f32)) as usize;
        let rw = ((REC_H as f32 * ratio_of(crop)).ceil() as usize).clamp(1, width);
        let resized = imgops::resize(crop, rw, REC_H, Interp::Linear);
        let input = to_tensor(&[&resized], width)?;
        let m = |e: anyhow::Error| KtpError::Model(format!("{e:#}"));
        let out = self.rec.run(tvec!(input.into())).map_err(m)?;
        let probs = out[0].to_plain_array_view::<f32>().map_err(m)?;
        let (steps, classes) = (probs.shape()[1], probs.shape()[2]);
        let flat = probs
            .as_slice()
            .ok_or_else(|| KtpError::Model("non-contiguous output".into()))?;
        Ok(self.ctc_decode(flat, steps, classes))
    }

    /// Greedy CTC: argmax per step, merge repeats, drop blanks; score = mean max probability.
    fn ctc_decode(&self, seq: &[f32], steps: usize, classes: usize) -> (String, f32) {
        let mut text = String::new();
        let mut confs = Vec::new();
        let mut prev = usize::MAX;
        for t in 0..steps {
            let row = &seq[t * classes..(t + 1) * classes];
            let (k, p) = row
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (k, &v)| if v > b.1 { (k, v) } else { b });
            if k != 0 && k != prev {
                text.push_str(self.chars.get(k).map(String::as_str).unwrap_or(""));
                confs.push(p);
            }
            prev = k;
        }
        let score = if confs.is_empty() {
            0.0
        } else {
            confs.iter().sum::<f32>() / confs.len() as f32
        };
        (text, score)
    }
}

fn read_model(path: &Path) -> Result<Vec<u8>, KtpError> {
    std::fs::read(path).map_err(|e| {
        KtpError::Model(format!(
            "cannot read {}: {e}. Download the models with scripts/download_models.sh",
            path.display()
        ))
    })
}

fn ratio_of(img: &Rgb) -> f32 {
    img.w as f32 / img.h.max(1) as f32
}

fn round32(v: usize) -> usize {
    (((v as f64) / 32.0).round() as usize * 32).max(32)
}

/// RapidOCR `preprocess_img`: shrink if the long side exceeds 2000 px, grow if the short side is under 30 px.
fn within_bounds(img: &Rgb) -> Rgb {
    let (h, w) = (img.h, img.w);
    let mut cur = img.clone();
    if h.max(w) > MAX_SIDE {
        let r = MAX_SIDE as f64 / h.max(w) as f64;
        cur = imgops::resize(
            &cur,
            round32((w as f64 * r) as usize),
            round32((h as f64 * r) as usize),
            Interp::Linear,
        );
    }
    let (h, w) = (cur.h, cur.w);
    if h.min(w) < MIN_SIDE {
        let r = MIN_SIDE as f64 / h.min(w) as f64;
        cur = imgops::resize(
            &cur,
            round32((w as f64 * r) as usize),
            round32((h as f64 * r) as usize),
            Interp::Linear,
        );
    }
    cur
}

/// NCHW float tensor in BGR order normalized to [-1, 1], zero-padded on the right up to `width`.
fn to_tensor(imgs: &[&Rgb], width: usize) -> Result<Tensor, KtpError> {
    let h = imgs[0].h;
    let mut arr = tract_ndarray::Array4::<f32>::zeros((imgs.len(), 3, h, width));
    for (n, img) in imgs.iter().enumerate() {
        for y in 0..h {
            for x in 0..img.w.min(width) {
                let p = img.px(x, y);
                for c in 0..3 {
                    arr[[n, c, y, x]] = (p[2 - c] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
        }
    }
    Ok(arr.into())
}

/// DBNet post-processing (RapidOCR `DBPostProcess`, score_mode "fast", 2x2 dilation).
fn db_postprocess(
    pred: &[f32],
    w: usize,
    h: usize,
    dest_w: usize,
    dest_h: usize,
) -> Vec<[[f32; 2]; 4]> {
    // Binarize and dilate with a 2x2 kernel anchored at (1, 1): max over (x-1..=x, y-1..=y).
    let mut mask = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let on = (y.saturating_sub(1)..=y)
                .any(|yy| (x.saturating_sub(1)..=x).any(|xx| pred[yy * w + xx] > DET_THRESH));
            if on {
                mask.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
    }
    let mut boxes = Vec::new();
    for contour in imgops::contours(&mask, false).into_iter().take(1000) {
        let (pts, sside) = mini_box(&contour);
        if sside < DET_MIN_SIZE {
            continue;
        }
        let score = imgops::mean_in_polygon(pred, w, h, &pts);
        if score < DET_BOX_THRESH {
            continue;
        }
        let (pts, sside) = mini_box(&unclip(&pts));
        if sside < DET_MIN_SIZE + 2.0 {
            continue;
        }
        let scaled = pts.map(|p| {
            [
                (p[0] / w as f32 * dest_w as f32)
                    .round()
                    .clamp(0.0, dest_w as f32),
                (p[1] / h as f32 * dest_h as f32)
                    .round()
                    .clamp(0.0, dest_h as f32),
            ]
        });
        // filter_det_res: order clockwise, clip to the image, drop boxes 3 px or thinner.
        let b = order_clockwise(scaled).map(|p| {
            [
                p[0].clamp(0.0, dest_w as f32 - 1.0).trunc(),
                p[1].clamp(0.0, dest_h as f32 - 1.0).trunc(),
            ]
        });
        if dist(b[0], b[1]) as i32 <= 3 || dist(b[0], b[3]) as i32 <= 3 {
            continue;
        }
        boxes.push(b);
    }
    boxes
}

/// `get_mini_boxes`: min-area rectangle with corners ordered tl, tr, br, bl (by x then y), and its short side.
fn mini_box(pts: &[[f32; 2]]) -> ([[f32; 2]; 4], f32) {
    let (corners, rw, rh) = imgops::min_area_rect(pts);
    let mut p = corners.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (i1, i4) = if p[1][1] > p[0][1] { (0, 1) } else { (1, 0) };
    let (i2, i3) = if p[3][1] > p[2][1] { (2, 3) } else { (3, 2) };
    ([p[i1], p[i2], p[i3], p[i4]], rw.min(rh))
}

/// Expand a rectangle by `area * ratio / perimeter` on every side. pyclipper's round offset of a
/// rectangle has the same minimum-area rectangle.
fn unclip(b: &[[f32; 2]; 4]) -> Vec<[f32; 2]> {
    let area = imgops::polygon_area(b);
    let d = area * DET_UNCLIP / imgops::perimeter(b);
    let cx = b.iter().map(|p| p[0]).sum::<f32>() / 4.0;
    let cy = b.iter().map(|p| p[1]).sum::<f32>() / 4.0;
    let (e1, e2) = (
        [b[1][0] - b[0][0], b[1][1] - b[0][1]],
        [b[3][0] - b[0][0], b[3][1] - b[0][1]],
    );
    let (l1, l2) = (dist(b[0], b[1]).max(1e-6), dist(b[0], b[3]).max(1e-6));
    let (u, v) = ([e1[0] / l1, e1[1] / l1], [e2[0] / l2, e2[1] / l2]);
    let (hu, hv) = (l1 / 2.0 + d, l2 / 2.0 + d);
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|(su, sv)| {
            [
                cx + su * hu * u[0] + sv * hv * v[0],
                cy + su * hu * u[1] + sv * hv * v[1],
            ]
        })
        .collect()
}

fn order_clockwise(pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (mut left, mut right) = (vec![p[0], p[1]], vec![p[2], p[3]]);
    left.sort_by(|a, b| a[1].total_cmp(&b[1]));
    right.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [left[0], right[0], right[1], left[1]]
}

/// `get_rotate_crop_image`: warp the quad upright (bicubic, replicated border); tall crops are rotated.
fn rotate_crop(img: &Rgb, q: &[[f32; 2]; 4]) -> Rgb {
    let cw = dist(q[0], q[1]).max(dist(q[2], q[3])) as usize;
    let ch = dist(q[0], q[3]).max(dist(q[1], q[2])) as usize;
    let (cw, ch) = (cw.max(1), ch.max(1));
    let dst = [
        [0.0, 0.0],
        [cw as f32, 0.0],
        [cw as f32, ch as f32],
        [0.0, ch as f32],
    ];
    let m = imgops::perspective_transform(q, &dst);
    let out = imgops::warp_perspective(img, &m, cw, ch, Interp::Cubic, true);
    if ch as f32 / cw as f32 >= 1.5 {
        out.rotate90_ccw()
    } else {
        out
    }
}
