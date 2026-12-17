//! From OCR lines to KTP fields: row grouping, label matching, value normalization and NIK checks.

use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::Regex;

use crate::difflib::{closest, ratio};
use crate::ocr::TextBox;
use crate::wilayah;

pub type Fields = IndexMap<String, String>;

/// Label variants as printed on the card, keyed by output field (order matters for ties).
const LABELS: &[(&str, &[&str])] = &[
    ("nik", &["NIK"]),
    ("nama", &["Nama"]),
    (
        "ttl",
        &["Tempat/Tgl Lahir", "Tempat/TglLahir", "Tempat Tgl Lahir"],
    ),
    ("jenis_kelamin", &["Jenis Kelamin", "Jenis kelamin"]),
    ("gol_darah", &["Gol. Darah", "Gol Darah", "Gol.Darah"]),
    ("alamat", &["Alamat"]),
    ("rt_rw", &["RT/RW", "RTRW"]),
    ("kel_desa", &["Kel/Desa", "KelDesa", "Kel Desa"]),
    ("kecamatan", &["Kecamatan"]),
    ("agama", &["Agama"]),
    ("status_perkawinan", &["Status Perkawinan"]),
    ("pekerjaan", &["Pekerjaan"]),
    ("kewarganegaraan", &["Kewarganegaraan"]),
    ("berlaku_hingga", &["Berlaku Hingga"]),
];

/// Fixed order of the labels on the card, used to place a label too blurred to read.
const ORDER: &[&str] = &[
    "nik",
    "nama",
    "ttl",
    "jenis_kelamin",
    "alamat",
    "rt_rw",
    "kel_desa",
    "kecamatan",
    "agama",
    "status_perkawinan",
    "pekerjaan",
    "kewarganegaraan",
    "berlaku_hingga",
];

pub const GOL_DARAH: &[&str] = &[
    "A", "B", "AB", "O", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-", "-",
];

const ENUMS: &[(&str, &[&str])] = &[
    ("jenis_kelamin", &["LAKI-LAKI", "PEREMPUAN"]),
    ("gol_darah", GOL_DARAH),
    (
        "agama",
        &[
            "ISLAM",
            "KRISTEN",
            "KATOLIK",
            "KATHOLIK",
            "HINDU",
            "BUDDHA",
            "BUDHA",
            "KONGHUCU",
            "KEPERCAYAAN TERHADAP TUHAN YME",
        ],
    ),
    (
        "status_perkawinan",
        &["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"],
    ),
    ("kewarganegaraan", &["WNI", "WNA"]),
];

/// Common Dukcapil occupation values. Free text also occurs, so only near-exact OCR misreads are snapped.
const PEKERJAAN: &[&str] = &[
    "BELUM/TIDAK BEKERJA",
    "MENGURUS RUMAH TANGGA",
    "PELAJAR/MAHASISWA",
    "PENSIUNAN",
    "PEGAWAI NEGERI SIPIL",
    "TENTARA NASIONAL INDONESIA",
    "KEPOLISIAN RI",
    "PERDAGANGAN",
    "PETANI/PEKEBUN",
    "PETERNAK",
    "NELAYAN/PERIKANAN",
    "INDUSTRI",
    "KONSTRUKSI",
    "TRANSPORTASI",
    "KARYAWAN SWASTA",
    "KARYAWAN BUMN",
    "KARYAWAN BUMD",
    "KARYAWAN HONORER",
    "BURUH HARIAN LEPAS",
    "BURUH TANI/PERKEBUNAN",
    "BURUH NELAYAN/PERIKANAN",
    "BURUH PETERNAKAN",
    "PEMBANTU RUMAH TANGGA",
    "WIRASWASTA",
    "GURU",
    "DOSEN",
    "DOKTER",
    "BIDAN",
    "PERAWAT",
    "APOTEKER",
    "SOPIR",
    "PEDAGANG",
    "PERANGKAT DESA",
    "KEPALA DESA",
    "PENDETA",
    "USTADZ/MUBALIGH",
    "WARTAWAN",
    "SENIMAN",
    "TUKANG BATU",
    "TUKANG KAYU",
    "TUKANG JAHIT",
    "MEKANIK",
    "PENATA RAMBUT",
    "PELAUT",
    "PILOT",
    "ARSITEK",
    "AKUNTAN",
    "KONSULTAN",
    "NOTARIS",
    "PENGACARA",
    "PENELITI",
    "LAINNYA",
];

/// Province codes (first 2 NIK digits), Kemendagri.
pub const PROVINCES: &[(&str, &str)] = &[
    ("11", "ACEH"),
    ("12", "SUMATERA UTARA"),
    ("13", "SUMATERA BARAT"),
    ("14", "RIAU"),
    ("15", "JAMBI"),
    ("16", "SUMATERA SELATAN"),
    ("17", "BENGKULU"),
    ("18", "LAMPUNG"),
    ("19", "KEPULAUAN BANGKA BELITUNG"),
    ("21", "KEPULAUAN RIAU"),
    ("31", "DKI JAKARTA"),
    ("32", "JAWA BARAT"),
    ("33", "JAWA TENGAH"),
    ("34", "DAERAH ISTIMEWA YOGYAKARTA"),
    ("35", "JAWA TIMUR"),
    ("36", "BANTEN"),
    ("51", "BALI"),
    ("52", "NUSA TENGGARA BARAT"),
    ("53", "NUSA TENGGARA TIMUR"),
    ("61", "KALIMANTAN BARAT"),
    ("62", "KALIMANTAN TENGAH"),
    ("63", "KALIMANTAN SELATAN"),
    ("64", "KALIMANTAN TIMUR"),
    ("65", "KALIMANTAN UTARA"),
    ("71", "SULAWESI UTARA"),
    ("72", "SULAWESI TENGAH"),
    ("73", "SULAWESI SELATAN"),
    ("74", "SULAWESI TENGGARA"),
    ("75", "GORONTALO"),
    ("76", "SULAWESI BARAT"),
    ("81", "MALUKU"),
    ("82", "MALUKU UTARA"),
    ("91", "PAPUA"),
    ("92", "PAPUA BARAT"),
    ("93", "PAPUA SELATAN"),
    ("94", "PAPUA TENGAH"),
    ("95", "PAPUA PEGUNUNGAN"),
    ("96", "PAPUA BARAT DAYA"),
];

fn province(code: &str) -> Option<&'static str> {
    PROVINCES.iter().find(|(c, _)| *c == code).map(|(_, n)| *n)
}

/// Characters OCR commonly confuses with digits.
fn digit_fix(c: char) -> char {
    match c {
        'O' | 'o' | 'D' | 'Q' => '0',
        'I' | 'l' | 'i' | '|' | 'L' => '1',
        'Z' | 'z' => '2',
        'S' | 's' => '5',
        'G' | 'b' => '6',
        'T' => '7',
        'B' => '8',
        'g' | 'q' => '9',
        _ => c,
    }
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
re!(RE_NON_NORM, r"[^A-Z0-9/]");
re!(RE_COLON, r"^[\s:;.,=\-：]+");
re!(RE_KAB_HEADER, r"^(KABUPATEN|KOTA|JAKARTA)");
re!(RE_RTRW_VALUE, r"\d{3}\s*/\s*\d{3}");
re!(RE_GOL, r"(?i)\bgo[lk]\.?\s*d\S*\s*[:;]?\s*(\S*)");
re!(RE_TTL, r"^(.*?)[,.]?\s*(\S{2})\W?(\S{2})\W?(\S{4})\s*$");
re!(RE_DATE, r"(\S{2})-(\S{2})-(\S{4})");
re!(RE_FULL_DATE, r"^\d{2}-\d{2}-\d{4}$");
re!(RE_BIRTH_DATE, r"^\d{2}-\d{2}-(19|20)\d{2}$");
re!(RE_19XX, r"-1\d*$");
re!(RE_WS, r"\s+");
re!(
    RE_KAB_PREFIX,
    r"^(KABUPATEN|KAB\.?|KOTA ADMINISTRASI|KOTA ADM\.?|KOTA)\s+"
);

pub fn norm(s: &str) -> String {
    RE_NON_NORM.replace_all(&s.to_uppercase(), "").into_owned()
}

fn strip_colon(s: &str) -> String {
    RE_COLON.replace(s, "").trim().to_string()
}

fn snap(value: &str, choices: &[&str], cutoff: f64) -> String {
    let v = value.trim().to_uppercase();
    closest(&v, choices, cutoff)
        .map(str::to_string)
        .unwrap_or(v)
}

pub fn fix_nik(raw: &str) -> String {
    raw.chars()
        .filter(|c| *c != ' ')
        .map(digit_fix)
        .filter(|c| c.is_ascii_digit())
        .collect()
}

/// Which label `text` starts with: (field, chars consumed, similarity), similarity ≥ 0.8.
pub fn label_match(text: &str) -> Option<(&'static str, usize, f64)> {
    let t: Vec<char> = text.to_uppercase().chars().collect();
    let mut best: (Option<&'static str>, usize, f64) = (None, 0, 0.0);
    for (key, variants) in LABELS {
        for v in *variants {
            let n = v.chars().count();
            let nv = norm(v);
            for cut in [n.wrapping_sub(1), n, n + 1] {
                if cut == 0 || cut == usize::MAX || cut > t.len() {
                    continue;
                }
                let prefix: String = t[..cut].iter().collect();
                let sim = ratio(&norm(&prefix), &nv);
                if sim > best.2 {
                    best = (Some(key), cut, sim);
                }
            }
        }
    }
    match best {
        (Some(k), cut, sim) if sim >= 0.8 => Some((k, cut, sim)),
        _ => None,
    }
}

pub fn label_count(boxes: &[TextBox]) -> usize {
    boxes
        .iter()
        .filter(|b| label_match(&b.text).is_some())
        .count()
}

/// x where the photo column starts. The header is centred on the card and labels start near its left
/// edge, so the column (at ~72% of the card) can be found even when the card was not rectified.
pub fn photo_column_x(boxes: &[TextBox], width: f32) -> f32 {
    static HEADER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^(PROVINSI|KABUPATEN|KOTA)").unwrap());
    let header: Vec<&TextBox> = boxes.iter().filter(|b| HEADER.is_match(&b.text)).collect();
    let labels: Vec<&TextBox> = boxes
        .iter()
        .filter(|b| label_match(&b.text).is_some())
        .collect();
    if header.is_empty() || labels.is_empty() {
        return 0.70 * width;
    }
    let centre = header.iter().map(|b| (b.x0 + b.x1) / 2.0).sum::<f32>() / header.len() as f32;
    let left = labels.iter().map(|b| b.x0).fold(f32::MAX, f32::min);
    left + 1.45 * (centre - left)
}

pub fn group_rows(boxes: &[TextBox]) -> Vec<Vec<TextBox>> {
    let mut sorted: Vec<TextBox> = boxes.to_vec();
    sorted.sort_by(|a, b| a.cy().total_cmp(&b.cy()));
    let mut rows: Vec<Vec<TextBox>> = Vec::new();
    for b in sorted {
        let found = rows.iter().position(|row| {
            let n = row.len() as f32;
            let r = row.iter().map(|x| x.cy()).sum::<f32>() / n;
            let hh = row.iter().map(|x| x.h()).sum::<f32>() / n;
            (b.cy() - r).abs() < 0.5 * hh.max(b.h())
        });
        match found {
            Some(i) => rows[i].push(b),
            None => rows.push(vec![b]),
        }
    }
    for r in &mut rows {
        r.sort_by(|a, b| a.x0.total_cmp(&b.x0));
    }
    rows
}

/// (left edge of the label column, x where values start). Values sit after the colon at a fixed x.
fn columns(rows: &[Vec<TextBox>], photo_x: f32) -> (f32, f32) {
    let left = rows
        .iter()
        .filter(|r| r[0].x0 < photo_x)
        .map(|r| r[0].x0)
        .fold(f32::MAX, f32::min);
    let left = if left == f32::MAX { 0.0 } else { left };
    let mut vals: Vec<f32> = rows
        .iter()
        .flat_map(|r| r[1..].iter())
        .filter(|b| b.x0 < photo_x)
        .map(|b| b.x0)
        .collect();
    vals.sort_by(f32::total_cmp);
    let value_x = if vals.is_empty() {
        photo_x
    } else {
        vals[vals.len() / 2]
    };
    (left, value_x)
}

/// Text left / right of x. A box spanning x (label and value merged) is split by estimated char position.
fn split_at(row: &[TextBox], x: f32, left_x: f32) -> (String, String) {
    let (mut lab, mut val) = (Vec::new(), Vec::new());
    for b in row {
        if b.x1 <= x {
            lab.push(b.text.clone());
        } else if b.x0 >= x - 0.15 * (x - left_x) {
            val.push(b.text.clone()); // value box that starts at the colon
        } else {
            let chars: Vec<char> = b.text.chars().collect();
            let cut = ((chars.len() as f32 * (x - b.x0) / (b.x1 - b.x0).max(1.0)).round() as usize)
                .min(chars.len());
            lab.push(chars[..cut].iter().collect());
            val.push(chars[cut..].iter().collect());
        }
    }
    (
        lab.join(" ").trim().to_string(),
        val.join(" ").trim().to_string(),
    )
}

pub struct Extracted {
    pub fields: Fields,
    pub confidence: IndexMap<String, f32>,
    pub header: Fields,
}

pub fn extract_fields(rows: &[Vec<TextBox>], photo_x: f32) -> Extracted {
    let mut fields = Fields::new();
    let mut conf: IndexMap<String, f32> = IndexMap::new();
    let mut header = Fields::new();
    let mut pending: Option<&str> = None; // label with no value on its row (value wrapped to the next row)
    let mut last: Option<&str> = None; // last label seen, for placing unreadable labels by their order
    let rows: Vec<Vec<TextBox>> = rows
        .iter()
        .map(|r| {
            r.iter()
                .filter(|b| b.x0 < photo_x)
                .cloned()
                .collect::<Vec<_>>()
        })
        .filter(|r| !r.is_empty())
        .collect();
    let (left_x, value_x) = columns(&rows, photo_x);
    let indent = 0.4 * (value_x - left_x); // RT/RW, Kel/Desa, Kecamatan are indented but well left of values
    for row in &rows {
        let text = row
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let score = row.iter().map(|b| b.score).fold(f32::MAX, f32::min);
        let up = text.to_uppercase();
        if let Some(rest) = up.strip_prefix("PROVINSI") {
            header.insert("provinsi".into(), rest.trim().to_string());
            continue;
        }
        if RE_KAB_HEADER.is_match(&up) && last.is_none() {
            header.insert("kabupaten_kota".into(), up.trim().to_string());
            continue;
        }
        let (key, rest, sim) = if let Some((k, used, sim)) = label_match(&text) {
            let tail: String = text.chars().skip(used).collect();
            (k, strip_colon(&tail), sim)
        } else if let Some(l) =
            last.filter(|l| *l != ORDER[ORDER.len() - 1] && row[0].x0 < left_x + indent)
        {
            // Label too blurred to read, but in the label column: it must be the next one in order.
            let next = ORDER[ORDER.iter().position(|o| *o == l).unwrap() + 1];
            (next, strip_colon(&split_at(row, value_x, left_x).1), 0.5)
        } else {
            if let Some(p) = pending.filter(|_| !text.trim().is_empty()) {
                fields.insert(p.into(), strip_colon(&text));
                conf.insert(p.into(), score);
                pending = None;
            } else if fields.get("alamat").is_some_and(|a| !a.is_empty())
                && !fields.contains_key("rt_rw")
                && !RE_RTRW_VALUE.is_match(&text)
            {
                let a = fields.get_mut("alamat").unwrap();
                a.push(' ');
                a.push_str(text.trim()); // multi-line address
            }
            continue;
        };
        if ORDER.contains(&key) {
            last = Some(key);
        }
        let mut rest = rest;
        // "Jenis Kelamin : PEREMPUAN Gol. Darah : O" sits on one row
        if key == "jenis_kelamin"
            && let Some(m) = RE_GOL.captures(&rest)
        {
            let g = m
                .get(1)
                .map(|g| g.as_str())
                .filter(|g| !g.is_empty())
                .unwrap_or("-")
                .to_string();
            fields.insert("gol_darah".into(), g);
            conf.insert("gol_darah".into(), score);
            rest = rest[..m.get(0).unwrap().start()].trim().to_string();
        }
        if !rest.is_empty() {
            fields.insert(key.into(), rest);
            conf.insert(key.into(), score * sim as f32);
            pending = None;
        } else {
            pending = Some(key);
        }
    }
    Extracted {
        fields,
        confidence: conf,
        header,
    }
}

pub fn normalize(fields: &Fields) -> Fields {
    let mut f = fields.clone();
    if let Some(v) = f.get_mut("nik") {
        *v = fix_nik(v);
    }
    // A leaked label tail ("N WN") must not hide the value: citizenship is a single word.
    if let Some(v) = f.get_mut("kewarganegaraan") {
        *v = v.split_whitespace().last().unwrap_or("").to_string();
    }
    for (key, choices) in ENUMS {
        if let Some(v) = f.get_mut(*key).filter(|v| !v.is_empty()) {
            *v = snap(v, choices, 0.6);
        }
    }
    if let Some(v) = f.get_mut("pekerjaan").filter(|v| !v.is_empty()) {
        *v = snap(v, PEKERJAAN, 0.85);
    }
    if let Some(v) = f.get_mut("rt_rw").filter(|v| !v.is_empty()) {
        let d: String = v
            .chars()
            .map(digit_fix)
            .filter(|c| c.is_ascii_digit())
            .collect();
        if d.len() >= 6 {
            *v = format!("{}/{}", &d[..3], &d[3..6]);
        }
    }
    if let Some(ttl) = f.get("ttl").filter(|v| !v.is_empty()).cloned()
        && let Some(m) = RE_TTL.captures(&ttl)
    {
        let place = m[1]
            .trim_matches(|c| c == ' ' || c == ',' || c == '.')
            .to_uppercase();
        f.insert("tempat_lahir".into(), place);
        f.insert(
            "tanggal_lahir".into(),
            format!("{}-{}-{}", fix_nik(&m[2]), fix_nik(&m[3]), fix_nik(&m[4])),
        );
    }
    if let Some(v) = f.get_mut("berlaku_hingga").filter(|v| !v.is_empty()) {
        // Only a date or SEUMUR HIDUP is valid; drops stray signature strokes.
        *v = match RE_DATE.captures(v) {
            Some(m) => format!("{}-{}-{}", fix_nik(&m[1]), fix_nik(&m[2]), fix_nik(&m[3])),
            None => snap(v, &["SEUMUR HIDUP"], 0.5),
        };
    }
    for k in [
        "nama",
        "alamat",
        "kel_desa",
        "kecamatan",
        "pekerjaan",
        "berlaku_hingga",
    ] {
        if let Some(v) = f.get_mut(k).filter(|v| !v.is_empty()) {
            *v = RE_WS.replace_all(v, " ").to_uppercase().trim().to_string();
        }
    }
    f
}

/// Structural NIK checks against the card: digits, province, birth date and gender.
pub fn check_nik(f: &Fields, header: &Fields) -> Vec<String> {
    let mut issues = Vec::new();
    let nik = f.get("nik").map(String::as_str).unwrap_or("");
    if nik.chars().count() != 16 {
        return vec![format!(
            "NIK has {} digits, expected 16",
            nik.chars().count()
        )];
    }
    match province(&nik[..2]) {
        None => issues.push(format!("NIK province code {} does not exist", &nik[..2])),
        Some(prov) => {
            if let Some(h) = header.get("provinsi").filter(|h| !h.is_empty()) {
                // NIKs issued before a province split keep their old code (e.g. Papua 2022).
                if ratio(prov, h) < 0.7 {
                    issues.push(format!(
                        "NIK province {} ({prov}) differs from card header '{h}'",
                        &nik[..2]
                    ));
                }
            }
        }
    }
    let dd: u32 = nik[6..8].parse().unwrap_or(0);
    let mm: u32 = nik[8..10].parse().unwrap_or(0);
    let yy = &nik[10..12];
    let female = dd > 40;
    let day = if female { dd - 40 } else { dd };
    if !((1..=31).contains(&day) && (1..=12).contains(&mm)) {
        issues.push(format!(
            "NIK birth date segment {} is not a valid date",
            &nik[6..12]
        ));
    }
    if &nik[12..] == "0000" {
        issues.push("NIK sequence number is 0000".into());
    }
    if let Some(tgl) = f.get("tanggal_lahir").filter(|t| RE_FULL_DATE.is_match(t)) {
        let p: Vec<&str> = tgl.split('-').collect();
        let (d2, m2): (u32, u32) = (p[0].parse().unwrap_or(0), p[1].parse().unwrap_or(0));
        if (d2, m2, &p[2][2..]) != (day, mm, yy) {
            issues.push(format!(
                "birth date {tgl} does not match NIK ({day:02}-{mm:02}-..{yy})"
            ));
        }
    }
    if let Some(jk) = f
        .get("jenis_kelamin")
        .filter(|j| *j == "LAKI-LAKI" || *j == "PEREMPUAN")
        && (jk == "PEREMPUAN") != female
    {
        let sex = if female { "female" } else { "male" };
        issues.push(format!(
            "gender {jk} does not match NIK (day {dd} means {sex})"
        ));
    }
    issues
}

/// When a printed value is unreadable but the NIK passes its checks, the NIK itself encodes it.
pub fn fill_from_nik(f: &mut Fields) -> Vec<String> {
    let nik = f.get("nik").cloned().unwrap_or_default();
    if nik.len() != 16 {
        return vec![];
    }
    let Some(prov) = province(&nik[..2]) else {
        return vec![];
    };
    let mut notes = Vec::new();
    let dd: u32 = nik[6..8].parse().unwrap_or(0);
    let mm = &nik[8..10];
    let yy = &nik[10..12];
    let day = if dd > 40 { dd - 40 } else { dd };
    let mmv: u32 = mm.parse().unwrap_or(0);
    if !((1..=31).contains(&day) && (1..=12).contains(&mmv)) {
        return vec![];
    }
    let tgl = f.get("tanggal_lahir").cloned().unwrap_or_default();
    if !RE_BIRTH_DATE.is_match(&tgl) {
        let century = if tgl.is_empty() || RE_19XX.is_match(&tgl) {
            "19"
        } else {
            "20"
        };
        f.insert(
            "tanggal_lahir".into(),
            format!("{day:02}-{mm}-{century}{yy}"),
        );
        notes.push("tanggal_lahir unreadable, taken from NIK".into());
    }
    if let Some(p) = f.get_mut("provinsi").filter(|p| !p.is_empty())
        && norm(p) == norm(prov)
    {
        *p = prov.to_string(); // restore spaces lost by OCR ("DKIJAKARTA")
    }
    notes
}

fn kab_core(name: &str) -> String {
    RE_KAB_PREFIX
        .replace(&name.to_uppercase(), "")
        .trim()
        .to_string()
}

/// Correct OCR misspellings of kecamatan, kel/desa and place of birth against the official names.
///
/// NIK digits 1-4 give the kabupaten/kota and 5-6 the kecamatan where the NIK was first issued. People
/// move and areas get split or renamed, so a printed name is only snapped when it is already close (an
/// OCR misread), never replaced by whatever the code means today.
pub fn fix_area_names(f: &mut Fields) {
    let w = wilayah::get();
    let nik = f.get("nik").cloned().unwrap_or_default();
    let mut kabs: Vec<String> = Vec::new();
    if nik.len() == 16 && w.kabupaten.contains_key(&nik[..4]) {
        kabs.push(nik[..4].to_string());
    }
    if let Some(head) = f.get("kabupaten_kota").filter(|h| !h.is_empty()) {
        // The header names the current kabupaten/kota, which may differ from the NIK's.
        let head = norm(&kab_core(head));
        let prefix = nik.get(..2).unwrap_or("");
        for (c, n) in &w.kabupaten {
            if &c[..2] == prefix && ratio(&norm(&kab_core(n)), &head) >= 0.85 && !kabs.contains(c) {
                kabs.push(c.clone());
            }
        }
    }
    if kabs.is_empty() {
        return;
    }
    let kecs: Vec<(&String, &String)> = w
        .kecamatan
        .iter()
        .filter(|(c, _)| kabs.iter().any(|k| c.starts_with(k.as_str())))
        .collect();
    if let Some(v) = f.get("kecamatan").filter(|v| !v.is_empty()).cloned() {
        let mut names: Vec<&str> = kecs.iter().map(|(_, n)| n.as_str()).collect();
        names.sort();
        names.dedup();
        f.insert("kecamatan".into(), snap(&v, &names, 0.8));
    }
    if let Some(v) = f.get("tempat_lahir").filter(|v| !v.is_empty()).cloned() {
        // Usually a city/regency name; villages are left as printed.
        let mut cities: Vec<String> = w.kabupaten.values().map(|n| kab_core(n)).collect();
        cities.push("JAKARTA".into());
        cities.sort();
        cities.dedup();
        let refs: Vec<&str> = cities.iter().map(String::as_str).collect();
        f.insert("tempat_lahir".into(), snap(&v, &refs, 0.85));
    }
    if let Some(v) = f.get("kel_desa").filter(|v| !v.is_empty()).cloned() {
        let kec = f.get("kecamatan").cloned().unwrap_or_default();
        let mut codes: Vec<&String> = kecs
            .iter()
            .filter(|(_, n)| **n == kec)
            .map(|(c, _)| *c)
            .collect();
        if codes.is_empty() {
            codes = kecs.iter().map(|(c, _)| *c).collect();
        }
        let mut names: Vec<&str> = codes
            .iter()
            .flat_map(|c| w.kelurahan.get(*c).into_iter().flatten())
            .map(String::as_str)
            .collect();
        names.sort();
        names.dedup();
        f.insert("kel_desa".into(), snap(&v, &names, 0.8));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(pairs: &[(&str, &str)]) -> Fields {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn labels() {
        assert_eq!(
            label_match("Tempat/Tgl Lahir : JAKARTA").map(|m| m.0),
            Some("ttl")
        );
        assert_eq!(label_match("NIK").map(|m| m.0), Some("nik"));
        assert_eq!(label_match("SITICONTOHLESTARI"), None);
    }

    #[test]
    fn nik_checks() {
        let ok = fields(&[
            ("nik", "3174095107950002"),
            ("tanggal_lahir", "11-07-1995"),
            ("jenis_kelamin", "PEREMPUAN"),
        ]);
        let head = fields(&[("provinsi", "DKI JAKARTA")]);
        assert!(check_nik(&ok, &head).is_empty());
        let mut bad = ok.clone();
        bad.insert("jenis_kelamin".into(), "LAKI-LAKI".into());
        assert_eq!(check_nik(&bad, &head).len(), 1);
        bad.insert("nik".into(), "9974095107950002".into());
        assert!(check_nik(&bad, &head)[0].contains("does not exist"));
        bad.insert("nik".into(), "317409510795000".into());
        assert!(check_nik(&bad, &head)[0].contains("15 digits"));
    }

    #[test]
    fn area_names_only_fix_misreads() {
        let mut f = fields(&[
            ("nik", "2105041003990001"),
            ("kabupaten_kota", "KABUPATEN KEPULAUAN ANAMBAS"),
            ("kecamatan", "SIANTAN"),
            ("tempat_lahir", "PALMATAK"),
        ]);
        fix_area_names(&mut f);
        assert_eq!(f["kecamatan"], "SIANTAN"); // code 21.05.04 is SIANTAN SELATAN today; the card wins
        assert_eq!(f["tempat_lahir"], "PALMATAK");
        let mut f = fields(&[
            ("nik", "3174031501880001"),
            ("kabupaten_kota", "JAKARTA SELATAN"),
            ("kecamatan", "MANPANG PRAPATAN"),
            ("kel_desa", "SENAYN"),
            ("tempat_lahir", "JAARTA"),
        ]);
        fix_area_names(&mut f);
        assert_eq!(f["kecamatan"], "MAMPANG PRAPATAN");
        assert_eq!(f["tempat_lahir"], "JAKARTA");
    }

    #[test]
    fn normalize_fixes_ocr_noise() {
        let f = normalize(&fields(&[
            ("nik", "317406I2O385OO11"),
            ("ttl", "JAKARTA, 12-O3-1985"),
            ("rt_rw", "O11 / OO2"),
            ("jenis_kelamin", "LAKI-LAK1"),
            ("agama", "ISLAN"),
            ("status_perkawinan", "BELUM KAWN"),
            ("pekerjaan", "OARYAWAN SWASTA"),
            ("kewarganegaraan", "N WN"),
            ("berlaku_hingga", "SEUMUR HOUP"),
            ("alamat", "jl.  contoh   no. 12"),
        ]));
        assert_eq!(f["nik"], "3174061203850011");
        assert_eq!(f["tempat_lahir"], "JAKARTA");
        assert_eq!(f["tanggal_lahir"], "12-03-1985");
        assert_eq!(f["rt_rw"], "011/002");
        assert_eq!(f["jenis_kelamin"], "LAKI-LAKI");
        assert_eq!(f["agama"], "ISLAM");
        assert_eq!(f["status_perkawinan"], "BELUM KAWIN");
        assert_eq!(f["pekerjaan"], "KARYAWAN SWASTA");
        assert_eq!(f["kewarganegaraan"], "WNI");
        assert_eq!(f["berlaku_hingga"], "SEUMUR HIDUP");
        assert_eq!(f["alamat"], "JL. CONTOH NO. 12");
    }

    #[test]
    fn normalize_keeps_free_text_and_dates() {
        let f = normalize(&fields(&[
            ("pekerjaan", "PENULIS LEPAS"),
            ("agama", "CAM"),
            ("berlaku_hingga", "21-12-2O16"),
        ]));
        assert_eq!(f["pekerjaan"], "PENULIS LEPAS"); // not a known value: left as read
        assert_eq!(f["agama"], "CAM"); // too far from any religion to guess
        assert_eq!(f["berlaku_hingga"], "21-12-2016");
    }

    #[test]
    fn birth_date_is_filled_from_nik() {
        // Women: day + 40. 51-07-95 -> 11-07-1995.
        let mut f = fields(&[
            ("nik", "3174095107950002"),
            ("tanggal_lahir", ""),
            ("provinsi", "DKIJAKARTA"),
        ]);
        let notes = fill_from_nik(&mut f);
        assert_eq!(f["tanggal_lahir"], "11-07-1995");
        assert_eq!(f["provinsi"], "DKI JAKARTA");
        assert_eq!(notes.len(), 1);

        // A readable date is never replaced, even when it disagrees (check_nik reports that).
        let mut f = fields(&[("nik", "3174095107950002"), ("tanggal_lahir", "12-07-1995")]);
        assert!(fill_from_nik(&mut f).is_empty());
        assert_eq!(f["tanggal_lahir"], "12-07-1995");

        // A misread year that still starts with 20 keeps the 2000s.
        let mut f = fields(&[("nik", "3174091203050001"), ("tanggal_lahir", "12-03-20O")]);
        fill_from_nik(&mut f);
        assert_eq!(f["tanggal_lahir"], "12-03-2005");
    }

    fn tb(text: &str, x0: f32, y0: f32, x1: f32) -> TextBox {
        TextBox {
            text: text.into(),
            score: 0.95,
            x0,
            y0,
            x1,
            y1: y0 + 30.0,
        }
    }

    #[test]
    fn rows_map_to_fields_and_unreadable_labels_go_by_order() {
        let boxes = vec![
            tb("PROVINSI JAWA BARAT", 400.0, 20.0, 880.0),
            tb("KOTA TASIKMALAYA", 450.0, 65.0, 830.0),
            tb("NIK", 50.0, 140.0, 110.0),
            tb(": 3278014507920003", 330.0, 140.0, 760.0),
            tb("Nama", 50.0, 190.0, 140.0),
            tb(":SITI CONTOH LESTARI", 330.0, 190.0, 700.0),
            tb("T#mp@?/Tg1 L#h1r", 50.0, 230.0, 300.0), // label too blurred to match
            tb(": TASIKMALAYA, 05-07-1992", 330.0, 230.0, 760.0),
            tb("Jenis Kelamin", 50.0, 270.0, 260.0),
            tb(": PEREMPUAN", 330.0, 270.0, 520.0),
        ];
        let px = photo_column_x(&boxes, 1280.0);
        assert!(px > 900.0 && px < 1000.0, "{px}");
        let ex = extract_fields(&group_rows(&boxes), px);
        assert_eq!(ex.header["provinsi"], "JAWA BARAT");
        assert_eq!(ex.fields["nik"], "3278014507920003");
        assert_eq!(ex.fields["nama"], "SITI CONTOH LESTARI");
        assert_eq!(ex.fields["ttl"], "TASIKMALAYA, 05-07-1992");
        assert_eq!(ex.fields["jenis_kelamin"], "PEREMPUAN");
    }
}
