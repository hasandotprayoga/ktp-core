//! Official area codes and names (Kepmendagri No 300.2.2-2138 Tahun 2025), embedded from `data/`.

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

use serde::Deserialize;

static GZ: &[u8] = include_bytes!("../data/wilayah.json.gz");

#[derive(Deserialize)]
pub struct Wilayah {
    /// `"3174"` → `"KOTA ADMINISTRASI JAKARTA SELATAN"`
    pub kabupaten: HashMap<String, String>,
    /// `"317403"` → `"MAMPANG PRAPATAN"`
    pub kecamatan: HashMap<String, String>,
    /// `"317403"` → kelurahan/desa names in that kecamatan
    pub kelurahan: HashMap<String, Vec<String>>,
}

pub fn get() -> &'static Wilayah {
    static W: OnceLock<Wilayah> = OnceLock::new();
    W.get_or_init(|| {
        let mut json = String::new();
        flate2::read::GzDecoder::new(GZ)
            .read_to_string(&mut json)
            .expect("embedded wilayah data is valid gzip");
        serde_json::from_str(&json).expect("embedded wilayah data is valid JSON")
    })
}
