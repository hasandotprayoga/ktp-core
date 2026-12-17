//! Read Indonesian ID cards (KTP) offline: rectify the card, OCR it with PaddleOCR models on tract
//! (pure Rust, no ONNX Runtime or OpenCV), map the text to fields and cross-check them with the NIK.
//!
//! ```no_run
//! let reader = ktpcore::Reader::from_dir("models")?;
//! let ktp = reader.read_path("ktp.jpg")?;
//! println!("{} {}", ktp.fields["nik"], ktp.issues.len());
//! # Ok::<(), ktpcore::KtpError>(())
//! ```

mod difflib;
mod error;
mod fields;
mod imgops;
mod ocr;
mod wilayah;

use std::path::Path;
use std::time::Instant;

use image::GrayImage;
use indexmap::IndexMap;
use serde::Serialize;

pub use error::KtpError;
pub use fields::Fields;
use imgops::{Interp, Rgb};
use ocr::Ocr;
pub use ocr::{DET_MODEL, REC_MODEL, TextBox};

/// Card size after rectification (ID-1 aspect ratio, 85.60 x 53.98 mm).
const CARD_W: usize = 1280;
const CARD_H: usize = 807;

/// Extraction result. `fields` keeps the card's order; `issues` lists failed cross-checks and warnings.
#[derive(Debug, Clone, Serialize)]
pub struct Ktp {
    /// Field name (`nik`, `nama`, `tanggal_lahir`, ...) to value; empty or missing when not found.
    pub fields: Fields,
    /// Mean OCR confidence (0..1) of the text each field was read from.
    pub confidence: IndexMap<String, f64>,
    /// Failed NIK cross-checks and other warnings. Ask for a new photo when this is not empty.
    pub issues: Vec<String>,
    /// Whether the card's corners were found and the card was warped flat.
    pub rectified: bool,
    pub timing_ms: IndexMap<String, f64>,
}

/// Loads the OCR models once; `read_*` can then be called from many threads at the same time.
pub struct Reader {
    ocr: Ocr,
}

impl Reader {
    /// Load `PP-OCRv6_det_small.onnx` and `PP-OCRv6_rec_small.onnx` from `dir`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, KtpError> {
        Ok(Self {
            ocr: Ocr::from_dir(dir.as_ref())?,
        })
    }

    /// Load the detection and recognition models from memory (e.g. `include_bytes!`).
    pub fn from_bytes(det: &[u8], rec: &[u8]) -> Result<Self, KtpError> {
        Ok(Self {
            ocr: Ocr::from_bytes(det, rec)?,
        })
    }

    /// Raw OCR lines of the card, after rectification, in rectified-card pixels. Useful to debug a
    /// card whose fields come out wrong, or to read other documents.
    pub fn lines(&self, bytes: &[u8]) -> Result<Vec<TextBox>, KtpError> {
        let (card, _) = rectify(&decode(bytes)?);
        self.ocr.read(&card)
    }

    pub fn read_path(&self, path: impl AsRef<Path>) -> Result<Ktp, KtpError> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| KtpError::Image(format!("{}: {e}", path.as_ref().display())))?;
        self.read_bytes(&bytes)
    }

    /// Decode an encoded image (JPEG, PNG, WebP), honouring the EXIF orientation of phone photos.
    pub fn read_bytes(&self, bytes: &[u8]) -> Result<Ktp, KtpError> {
        let t0 = Instant::now();
        let img = decode(bytes)?;
        self.read_image(img, t0)
    }

    /// Read an already decoded image (no EXIF rotation is applied).
    pub fn read_rgb(&self, img: image::RgbImage) -> Result<Ktp, KtpError> {
        self.read_image(Rgb::from_image(img), Instant::now())
    }

    fn read_image(&self, img: Rgb, t0: Instant) -> Result<Ktp, KtpError> {
        let mut issues = Vec::new();
        let (mut card, rectified) = rectify(&img);
        let t1 = Instant::now();
        let mut boxes = self.ocr.read(&card)?;
        if fields::label_count(&boxes) < 3 {
            // Upside-down photo: rotate the whole card and try again.
            let flipped = card.rotate180();
            let boxes2 = self.ocr.read(&flipped)?;
            if fields::label_count(&boxes2) > fields::label_count(&boxes) {
                (card, boxes) = (flipped, boxes2);
            }
        }
        if !rectified && let Some(zoomed) = zoom_small_card(&card, &boxes) {
            let zboxes = self.ocr.read(&zoomed)?;
            if fields::label_count(&zboxes) >= fields::label_count(&boxes) {
                (card, boxes) = (zoomed, zboxes);
                issues.push("card is very small in the photo: names and addresses may be misread, retake closer".into());
            }
        }
        let t2 = Instant::now();

        let px = fields::photo_column_x(&boxes, card.w as f32);
        // Drop the photo column before grouping: its tall boxes would merge neighbouring rows. The place
        // of issue under the photo repeats the header's city name; drop it even if it reaches left of px.
        let mut by_top: Vec<&TextBox> = boxes.iter().collect();
        by_top.sort_by(|a, b| a.y0.total_cmp(&b.y0));
        let top: Vec<&TextBox> = by_top.into_iter().take(3).collect();
        let top_y1 = top.last().map(|b| b.y1).unwrap_or(0.0);
        let is_issue_place = |b: &TextBox| {
            !top.iter().any(|t| std::ptr::eq(*t, b))
                && b.y0 > top_y1
                && top.iter().any(|t| {
                    let nt = fields::norm(&t.text);
                    difflib::ratio(&fields::norm(&b.text), &nt) > 0.85
                        && nt.chars().count() > 4
                        && !nt.starts_with("PROVINSI")
                })
        };
        let keep: Vec<TextBox> = boxes
            .iter()
            .filter(|b| b.x0 < px && !is_issue_place(b))
            .cloned()
            .collect();
        let ex = fields::extract_fields(&fields::group_rows(&keep), px);
        let mut raw = ex.fields;
        if raw
            .get("gol_darah")
            .is_none_or(|g| g.is_empty() || g == "-" || g == ":")
        {
            let g = self
                .read_blood_type(&card, &boxes)?
                .or_else(|| raw.get("gol_darah").filter(|g| !g.is_empty()).cloned());
            raw.insert("gol_darah".into(), g.unwrap_or_else(|| "-".into()));
        }
        let mut fields = ex.header.clone();
        for (k, v) in fields::normalize(&raw) {
            fields.insert(k, v);
        }
        issues.extend(fields::check_nik(&fields, &ex.header));
        issues.extend(fields::fill_from_nik(&mut fields));
        fields::fix_area_names(&mut fields);
        for k in ["nik", "nama", "ttl", "jenis_kelamin", "alamat"] {
            if fields.get(k).is_none_or(|v| v.is_empty()) {
                issues.push(format!("field not found: {k}"));
            }
        }
        let confidence = ex
            .confidence
            .into_iter()
            .map(|(k, v)| (k, (f64::from(v) * 1000.0).round() / 1000.0))
            .collect();
        let ms = |a: Instant, b: Instant| ((b - a).as_secs_f64() * 1e4).round() / 10.0;
        let t3 = Instant::now();
        let timing_ms = IndexMap::from([
            ("rectify".to_string(), ms(t0, t1)),
            ("ocr".to_string(), ms(t1, t2)),
            ("total".to_string(), ms(t0, t3)),
        ]);
        Ok(Ktp {
            fields,
            confidence,
            issues,
            rectified,
            timing_ms,
        })
    }

    /// A lone 'O'/'A'/'B' is often missed by the text detector: recognize the area right of the label.
    fn read_blood_type(&self, card: &Rgb, boxes: &[TextBox]) -> Result<Option<String>, KtpError> {
        let Some(label) = boxes
            .iter()
            .find(|b| b.text.to_uppercase().contains("DARAH"))
        else {
            return Ok(None);
        };
        let pad = 0.15 * label.h();
        let y0 = (label.y0 - pad).max(0.0) as usize;
        let y1 = ((label.y1 + pad).min(card.h as f32)) as usize;
        for width in [2.0, 3.0] {
            // Wider crops pull in noise and lower recognition confidence.
            let x0 = label.x1 as usize;
            let x1 = (label.x1 + width * label.h()).min(card.w as f32) as usize;
            if x1 <= x0 || y1 <= y0 {
                return Ok(None);
            }
            let (txt, _) = self.ocr.read_line(&card.crop(x0, y0, x1, y1))?;
            let txt: String = txt
                .to_uppercase()
                .chars()
                .filter(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '+' || *c == '-')
                .map(|c| if c == '0' { 'O' } else { c })
                .collect();
            if fields::GOL_DARAH.contains(&txt.as_str()) {
                return Ok(Some(txt));
            }
        }
        Ok(None)
    }
}

fn decode(bytes: &[u8]) -> Result<Rgb, KtpError> {
    use image::ImageDecoder;
    let e = |e: image::ImageError| KtpError::Image(e.to_string());
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| KtpError::Image(e.to_string()))?
        .into_decoder()
        .map_err(e)?;
    let orientation = decoder.orientation().map_err(e)?;
    let mut img = image::DynamicImage::from_decoder(decoder).map_err(e)?;
    img.apply_orientation(orientation);
    Ok(Rgb::from_image(img.into_rgb8()))
}

fn order_corners(pts: &[[f32; 2]]) -> [[f32; 2]; 4] {
    let s = |p: &[f32; 2]| p[0] + p[1];
    let d = |p: &[f32; 2]| p[1] - p[0];
    let by = |f: &dyn Fn(&[f32; 2]) -> f32, max: bool| {
        *pts.iter()
            .max_by(|a, b| {
                if max {
                    f(a).total_cmp(&f(b))
                } else {
                    f(b).total_cmp(&f(a))
                }
            })
            .unwrap()
    };
    [by(&s, false), by(&d, false), by(&s, true), by(&d, true)]
}

/// Find the card's 4 corners and warp it flat. Returns the input unchanged if no card-shaped quad is found.
fn rectify(img: &Rgb) -> (Rgb, bool) {
    let scale = 800.0 / img.h.max(img.w) as f32;
    let small = if scale < 1.0 {
        imgops::resize(
            img,
            (img.w as f32 * scale).round() as usize,
            (img.h as f32 * scale).round() as usize,
            Interp::Linear,
        )
    } else {
        img.clone()
    };
    let scale = scale.min(1.0);
    let gray = imageproc::filter::gaussian_blur_f32(&small.gray(), 1.1);
    let edges: GrayImage = imageproc::edges::canny(&gray, 40.0, 120.0);
    let edges = imageproc::morphology::dilate(&edges, imageproc::distance_transform::Norm::LInf, 1);
    let area = (small.w * small.h) as f32;
    let mut cs = imgops::contours(&edges, true);
    cs.sort_by(|a, b| imgops::polygon_area(b).total_cmp(&imgops::polygon_area(a)));
    for c in cs.iter().take(5) {
        if imgops::polygon_area(c) < 0.2 * area {
            break;
        }
        let approx = imgops::approx_poly(c, 0.02 * imgops::perimeter(c));
        if approx.len() != 4 {
            continue;
        }
        let scaled: Vec<[f32; 2]> = approx
            .iter()
            .map(|p| [p[0] / scale, p[1] / scale])
            .collect();
        let mut q = order_corners(&scaled);
        let wq = (imgops::dist(q[1], q[0]) + imgops::dist(q[2], q[3])) / 2.0;
        let hq = (imgops::dist(q[3], q[0]) + imgops::dist(q[2], q[1])) / 2.0;
        let ratio = wq.max(hq) / wq.min(hq).max(1.0);
        if !(1.35..1.85).contains(&ratio) || ratio == 1.35 {
            continue;
        }
        if hq > wq {
            q.rotate_left(1); // portrait photo of a landscape card
        }
        let dst = [
            [0.0, 0.0],
            [CARD_W as f32, 0.0],
            [CARD_W as f32, CARD_H as f32],
            [0.0, CARD_H as f32],
        ];
        let m = imgops::perspective_transform(&q, &dst);
        return (
            imgops::warp_perspective(img, &m, CARD_W, CARD_H, Interp::Linear, false),
            true,
        );
    }
    (img.clone(), false)
}

/// Low-resolution photos (card only a few hundred px wide) have text ~6 px tall, below what the detector
/// reads well. Crop around the text that was found and upscale so lines are ~40 px tall.
fn zoom_small_card(img: &Rgb, boxes: &[TextBox]) -> Option<Rgb> {
    if boxes.len() < 3 {
        return None;
    }
    let mut hs: Vec<f32> = boxes.iter().map(TextBox::h).collect();
    hs.sort_by(f32::total_cmp);
    let med = hs[hs.len() / 2];
    if med >= 20.0 {
        return None;
    }
    let x0 = boxes.iter().map(|b| b.x0).fold(f32::MAX, f32::min);
    let y0 = boxes.iter().map(|b| b.y0).fold(f32::MAX, f32::min);
    let x1 = boxes.iter().map(|b| b.x1).fold(f32::MIN, f32::max);
    let y1 = boxes.iter().map(|b| b.y1).fold(f32::MIN, f32::max);
    let (mx, my) = (0.15 * (x1 - x0), 0.25 * (y1 - y0));
    let crop = img.crop(
        (x0 - mx).max(0.0) as usize,
        (y0 - my).max(0.0) as usize,
        (x1 + mx).min(img.w as f32) as usize,
        (y1 + my).min(img.h as f32) as usize,
    );
    let f = (40.0 / med.max(1.0)).min(4.0);
    // cv2.resize(fx, fy) rounds the output size.
    Some(imgops::resize(
        &crop,
        (crop.w as f32 * f).round() as usize,
        (crop.h as f32 * f).round() as usize,
        Interp::Cubic,
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn reader_is_shareable_across_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::Reader>();
    }
}
