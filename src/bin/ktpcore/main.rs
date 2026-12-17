//! `ktpcore [--models DIR] photo.jpg...` prints one JSON object per image.
//! `ktpcore eval [--models DIR] FOLDER` compares against `<image>.json` labels and prints accuracy per field.
//! `ktpcore serve [--addr HOST:PORT]` runs an HTTP server (feature "server").

#[cfg(feature = "server")]
mod serve;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ktpcore::Reader;

const FIELDS: &[&str] = &[
    "nik",
    "nama",
    "tempat_lahir",
    "tanggal_lahir",
    "jenis_kelamin",
    "gol_darah",
    "alamat",
    "rt_rw",
    "kel_desa",
    "kecamatan",
    "agama",
    "status_perkawinan",
    "pekerjaan",
    "kewarganegaraan",
    "berlaku_hingga",
    "provinsi",
    "kabupaten_kota",
];

const USAGE: &str = "usage: ktpcore [--models DIR] IMAGE...         JSON per image on stdout
       ktpcore [--models DIR] eval FOLDER     accuracy against <image>.json labels
       ktpcore [--models DIR] boxes IMAGE...  raw OCR lines of the rectified card
       ktpcore [--models DIR] serve [--addr HOST:PORT] [--max-upload-bytes N] [--concurrency N]
                                              HTTP server (POST /ktp/read, GET /health)
models: sh scripts/download_models.sh (default dir ./models, or $KTPCORE_MODEL_DIR)
serve env: KTPCORE_ADDR (127.0.0.1:8080), KTPCORE_MAX_UPLOAD_BYTES (10485760), KTPCORE_CONCURRENCY";

/// Remove `--name VALUE` from `args`; else the environment variable; else `None`.
fn take_opt(args: &mut Vec<String>, name: &str, env: &str) -> Result<Option<String>, String> {
    if let Some(i) = args.iter().position(|a| a == name) {
        if i + 1 >= args.len() {
            return Err(format!("{name} needs a value"));
        }
        let v = args.remove(i + 1);
        args.remove(i);
        return Ok(Some(v));
    }
    Ok(std::env::var(env).ok().filter(|v| !v.is_empty()))
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let models = match take_opt(&mut args, "--models", "KTPCORE_MODEL_DIR") {
        Ok(m) => m.unwrap_or_else(|| "models".into()),
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    #[cfg(feature = "server")]
    let serve_opts = if args[0] == "serve" {
        match serve_options(&mut args) {
            Ok(o) => Some(o),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };
    #[cfg(not(feature = "server"))]
    if args[0] == "serve" {
        eprintln!(
            "this build has no server: install with `cargo install ktpcore --features server`"
        );
        return ExitCode::from(2);
    }
    let reader = match Reader::from_dir(&models) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "server")]
    if let Some(opts) = serve_opts {
        return serve::run(reader, opts);
    }
    if args[0] == "boxes" {
        // Raw OCR lines of the (rectified) card, for debugging.
        for p in &args[1..] {
            let lines = std::fs::read(p)
                .map_err(|e| ktpcore::KtpError::Image(e.to_string()))
                .and_then(|b| reader.lines(&b));
            let lines = match lines {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("{p}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            for b in lines {
                println!(
                    "{:.0} {:.0} {:.0} {:.0} {:.2} {}",
                    b.x0, b.y0, b.x1, b.y1, b.score, b.text
                );
            }
        }
        return ExitCode::SUCCESS;
    }
    if args[0] == "eval" {
        return match args.get(1) {
            Some(dir) => eval(&reader, Path::new(dir)),
            None => {
                eprintln!("eval needs a folder");
                ExitCode::from(2)
            }
        };
    }
    let mut status = ExitCode::SUCCESS;
    for p in &args {
        match reader.read_path(p) {
            Ok(k) => {
                let mut v = serde_json::to_value(&k).unwrap();
                v.as_object_mut()
                    .unwrap()
                    .shift_insert(0, "file".into(), p.clone().into());
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Err(e) => {
                eprintln!("{p}: {e}");
                status = ExitCode::FAILURE;
            }
        }
    }
    status
}

fn canon(v: Option<&serde_json::Value>) -> String {
    let s = v.and_then(|v| v.as_str()).unwrap_or("").to_uppercase();
    s.chars()
        .filter(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || "/+-".contains(*c))
        .collect()
}

fn eval(reader: &Reader, dir: &Path) -> ExitCode {
    let mut images: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    ["jpg", "jpeg", "png", "webp"].contains(&e.to_lowercase().as_str())
                })
            })
            .filter(|p| p.with_extension("json").exists())
            .collect(),
        Err(e) => {
            eprintln!("{}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    images.sort();
    let mut ok = vec![0usize; FIELDS.len()];
    let (mut flagged, mut times) = (0, Vec::new());
    for p in &images {
        let gt: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(p.with_extension("json")).unwrap())
                .unwrap();
        let k = match reader.read_path(p) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("{}: {e}", p.display());
                continue;
            }
        };
        let got = serde_json::to_value(&k.fields).unwrap();
        let mut errs = Vec::new();
        for (i, f) in FIELDS.iter().enumerate() {
            if canon(got.get(f)) == canon(gt.get(f)) {
                ok[i] += 1;
            } else {
                errs.push(format!(
                    "      {f}: got {:?}, want {:?}",
                    got.get(f).and_then(|v| v.as_str()).unwrap_or(""),
                    gt.get(f).and_then(|v| v.as_str()).unwrap_or("")
                ));
            }
        }
        flagged += usize::from(!k.issues.is_empty());
        times.push(k.timing_ms["total"]);
        let name = p.file_name().unwrap().to_string_lossy();
        println!(
            "{} {name}  rectified={}  {:.0} ms",
            if errs.is_empty() { "OK " } else { "ERR" },
            k.rectified,
            k.timing_ms["total"]
        );
        for e in &errs {
            println!("{e}");
        }
        for i in &k.issues {
            println!("      ! {i}");
        }
    }
    let n = images.len();
    println!("\n{:<21} accuracy", "field");
    for (f, c) in FIELDS.iter().zip(&ok) {
        println!(
            "{f:<21} {c}/{n}  {:5.1}%",
            100.0 * *c as f64 / n.max(1) as f64
        );
    }
    let total: usize = ok.iter().sum();
    println!(
        "{:<21} {total}/{}  {:5.1}%",
        "ALL FIELDS",
        n * FIELDS.len(),
        100.0 * total as f64 / (n * FIELDS.len()).max(1) as f64
    );
    times.sort_by(f64::total_cmp);
    let med = times.get(times.len() / 2).copied().unwrap_or(0.0);
    println!("cards flagged with issues: {flagged}/{n} · median time {med:.0} ms");
    ExitCode::SUCCESS
}

#[cfg(feature = "server")]
fn serve_options(args: &mut Vec<String>) -> Result<serve::Options, String> {
    let addr = take_opt(args, "--addr", "KTPCORE_ADDR")?.unwrap_or_else(|| "127.0.0.1:8080".into());
    let max = take_opt(args, "--max-upload-bytes", "KTPCORE_MAX_UPLOAD_BYTES")?;
    let conc = take_opt(args, "--concurrency", "KTPCORE_CONCURRENCY")?;
    if args.len() > 1 {
        return Err(format!("unexpected argument: {}", args[1]));
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    Ok(serve::Options {
        addr: addr
            .parse()
            .map_err(|_| format!("bad address: {addr} (want HOST:PORT)"))?,
        max_upload_bytes: match max {
            Some(v) => v
                .parse()
                .map_err(|_| format!("bad --max-upload-bytes: {v}"))?,
            None => 10 * 1024 * 1024,
        },
        concurrency: match conc {
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| format!("bad --concurrency: {v}"))?
                .max(1),
            // Each read already keeps several cores busy.
            None => (cpus / 4).max(1),
        },
    })
}
