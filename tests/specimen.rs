//! End-to-end: read the synthetic SPECIMEN cards in `tests/fixtures/` (fake data, rendered by
//! `poc/make_specimen.py`) and compare every field with the label next to each image.
//!
//! Needs the models (`sh scripts/download_models.sh`). Without them the test is skipped, unless
//! `KTPCORE_REQUIRE_MODELS` is set (CI), in which case it fails.

use std::path::{Path, PathBuf};

use ktpcore::Reader;

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("KTPCORE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("models"));
    let present = dir.join(ktpcore::DET_MODEL).is_file() && dir.join(ktpcore::REC_MODEL).is_file();
    if !present && std::env::var_os("KTPCORE_REQUIRE_MODELS").is_some() {
        panic!("models not found in {}", dir.display());
    }
    present.then_some(dir)
}

/// Uppercase letters, digits and `/+-` only, as `ktpcore eval` compares.
fn canon(s: &str) -> String {
    s.to_uppercase()
        .chars()
        .filter(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || "/+-".contains(*c))
        .collect()
}

#[test]
fn specimen_cards_read_exactly() {
    let Some(models) = models_dir() else {
        eprintln!("skipped: models not downloaded");
        return;
    };
    let reader = Reader::from_dir(models).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut images: Vec<PathBuf> = std::fs::read_dir(&fixtures)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    images.sort();
    assert_eq!(images.len(), 4);

    let mut wrong = Vec::new();
    for img in &images {
        let label: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(img.with_extension("json")).unwrap())
                .unwrap();
        let ktp = reader.read_path(img).unwrap();
        for (key, want) in &label {
            let want = want.as_str().unwrap();
            let got = ktp.fields.get(key).map(String::as_str).unwrap_or("");
            if canon(got) != canon(want) {
                wrong.push(format!(
                    "{}: {key}: got {got:?}, want {want:?}",
                    img.display()
                ));
            }
        }
        assert!(
            ktp.issues.is_empty(),
            "{}: unexpected issues {:?}",
            img.display(),
            ktp.issues
        );
    }
    assert!(wrong.is_empty(), "wrong fields:\n{}", wrong.join("\n"));
}

#[test]
fn lines_of_a_card_include_the_nik() {
    let Some(models) = models_dir() else {
        return;
    };
    let reader = Reader::from_dir(models).unwrap();
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/specimen2-flat.jpg"),
    )
    .unwrap();
    let lines = reader.lines(&bytes).unwrap();
    assert!(
        lines.iter().any(|l| l.text.contains("3174061203850011")),
        "{lines:?}"
    );
}

#[test]
fn unreadable_image_is_an_error() {
    let Some(models) = models_dir() else {
        return;
    };
    let reader = Reader::from_dir(models).unwrap();
    assert!(matches!(
        reader.read_bytes(b"not an image"),
        Err(ktpcore::KtpError::Image(_))
    ));
}
