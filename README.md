# ktp-core

[![CI](https://github.com/hasandotprayoga/ktp-core/actions/workflows/ci.yml/badge.svg)](https://github.com/hasandotprayoga/ktp-core/actions/workflows/ci.yml)

Read Indonesian ID cards (KTP / e-KTP) from a photo, offline, in **pure Rust**: NIK, name, place/date of birth, gender, blood type, address, RT/RW, village, district, religion, marital status, occupation, citizenship, validity, province and regency/city. PaddleOCR models run on [`tract`](https://github.com/sonos/tract): no ONNX Runtime, no OpenCV, no Python, no cloud API. The image never leaves the machine.

> **Status: early (0.x).** Tested on synthetic cards and a handful of real ones (see [Results](#results)). The API may still change.

## 1. Get the models

ktp-core needs two ONNX files (~31 MB) that it does not ship: PaddleOCR PP-OCRv6 det/rec small, Apache-2.0. See [MODELS.md](MODELS.md).

```sh
sh scripts/download_models.sh            # into ./models, SHA-256 checked against scripts/models.lock
```

## 2. Use it

| Use it from | How |
|---|---|
| **Any language, web apps** | `ktpcore serve`: HTTP server, models loaded once ([below](#http-server-ktpcore-serve)) |
| **Go** | package [`go/ktpcore`](go/ktpcore), in-process through the C library |
| **C, Python, and anything with a C FFI** | [`ffi/`](ffi): static/shared library + [`ktp_core.h`](ffi/include/ktp_core.h) |
| **Rust** | the `ktpcore` crate |
| **Shell, scripts** | the `ktpcore` command (JSON on stdout) |

### Command line

```sh
cargo build --release --features server
./target/release/ktpcore photo.jpg       # JSON on stdout; --models DIR or KTPCORE_MODEL_DIR (default ./models)
./target/release/ktpcore eval samples/   # accuracy per field against <photo>.json labels
```

```json
{
  "fields": {
    "provinsi": "JAWA BARAT",
    "kabupaten_kota": "KOTA TASIKMALAYA",
    "nik": "3278014507920003",
    "nama": "SITI CONTOH LESTARI",
    "tempat_lahir": "TASIKMALAYA",
    "tanggal_lahir": "05-07-1992",
    "jenis_kelamin": "PEREMPUAN",
    "kecamatan": "CIHIDEUNG",
    "...": "..."
  },
  "confidence": { "nik": 0.978, "nama": 0.977, "...": 0.0 },
  "issues": [],
  "rectified": true,
  "timing_ms": { "rectify": 55.2, "ocr": 493.7, "total": 564.5 }
}
```

`issues` lists failed NIK cross-checks and warnings such as "card is very small in the photo". When it is not empty, ask the user to retake the photo or check the fields by hand.

Any program can run the command and parse its JSON (`subprocess` in Python, `child_process` in Node, `os/exec` in Go, `shell_exec` in PHP). Each run loads the models again (~0.5-1 s), so for many photos use the server or a library binding.

### HTTP server (`ktpcore serve`)

```sh
./target/release/ktpcore serve                                     # http://127.0.0.1:8080 (--addr 0.0.0.0:8080 to expose it)
curl -F file=@ktp.jpg http://127.0.0.1:8080/ktp/read               # multipart field `file`...
curl --data-binary @ktp.jpg http://127.0.0.1:8080/ktp/read         # ...or the image as the body
```

| Endpoint | Returns |
|---|---|
| `GET /health` | version, models, limits |
| `POST /ktp/read` | the same JSON as the command |

Errors are `{"error": {"code", "message"}}`: `INVALID_IMAGE` / `INVALID_REQUEST` (400), `FILE_TOO_LARGE` (413), `MODEL_ERROR` (500). Options: `--addr` / `KTPCORE_ADDR`, `--max-upload-bytes` / `KTPCORE_MAX_UPLOAD_BYTES` (10 MB), `--concurrency` / `KTPCORE_CONCURRENCY` (reads at once, default CPUs/4: each read already uses several cores; on an Apple M2 that serves ~3 cards per second). Photos stay in memory; the log has method, path, status and latency only. The server is behind the `server` feature so that library users do not compile tokio: `cargo install ktpcore --features server`.

### Go

```go
r, err := ktpcore.New(ktpcore.Config{ModelDir: "./models"}) // load once, share it
defer r.Close()
ktp, err := r.Read(photo)                                   // ktp.Fields.NIK, ktp.Fields.Nama, ktp.Issues
```

In-process through the C library, no separate service. See [`go/ktpcore`](go/ktpcore). Inside this repository: `make models go-test`. A prebuilt module (no Rust needed) is built by `.github/workflows/release.yml` for Linux (glibc and musl, amd64 and arm64) and macOS.

### C, Python and other languages (C API)

```sh
cargo build --release -p ktp-core-ffi      # target/release/libktp_core_ffi.{a,so,dylib}
```

[`ktp_core.h`](ffi/include/ktp_core.h) has four calls: `ktpcore_reader_new(model_dir)`, `ktpcore_read(reader, bytes, len, &json)`, `ktpcore_string_free`, `ktpcore_reader_free`. Results are the same JSON as the command. Examples: [C](ffi/examples/read.c) and [Python with ctypes](ffi/examples/read.py) (standard library only). The reader is safe to use from many threads.

### Rust

```rust
let reader = ktpcore::Reader::from_dir("models")?;   // load once; Reader is Send + Sync
let ktp = reader.read_path("ktp.jpg")?;              // or read_bytes(&jpeg) / read_rgb(img)
println!("{} {:?}", ktp.fields["nik"], ktp.issues);
```

## Pipeline

1. **Rectify** (`rectify`): find the card's four corners and warp it flat to the ID-1 aspect ratio.
2. **OCR**: PaddleOCR detection (DBNet) and recognition (SVTR) with the same pre- and post-processing as [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0). A low-resolution card (text under 20 px tall) is cropped around the detected text and upscaled before a second pass. No per-line angle classifier (it rotated the NIK row 180° and swapped 6/9); an upside-down card is retried rotated as a whole.
3. **Fields**: group text boxes into rows, fuzzy-match the printed labels (`NIK`, `Nama`, `Tempat/Tgl Lahir`, …), ignore the photo column, fix common OCR digit confusions (O→0, I→1, B→8, …) and snap enumerations (gender, religion, marital status, blood type) to valid values. A single-letter blood type that the detector misses is read again from a crop next to its label. The photo column is located from the header centre and label column, so it is excluded even when the card could not be rectified. A label too blurred to read is assigned by its fixed position in the label order. Occupation is snapped to the common Dukcapil values only for near-exact misreads.
4. **NIK cross-checks**: 16 digits; province code exists and matches the card header; the birth-date segment (day + 40 for women) matches the printed date of birth and gender. An unreadable date of birth is filled from the NIK and reported in `issues`.
5. **Area names**: kecamatan and kel/desa are matched against the official Kepmendagri names (`data/`) of the NIK's kabupaten/kota and the one in the card header; place of birth against kabupaten/kota names. A value is only corrected when it is already close (`MANPANG` → `MAMPANG`). NIK codes reflect where the NIK was first issued and areas get split or renamed (code 21.05.04 is now `SIANTAN SELATAN`, the 2017 card says `SIANTAN`), so printed names are never replaced by what a code means today.

## Privacy

A KTP holds personal data (Indonesia's UU PDP, Law No. 27/2022). ktp-core is built so that data stays where you put it:

- The library makes no network calls, writes no files and logs nothing: the image and the fields only live in memory, in your process. The models are downloaded once, by the script, never at run time.
- No real card is in this repository. Tests and examples use synthetic cards printed `SPECIMEN` with made-up names and NIKs (`tests/fixtures/`, made by `poc/make_specimen.py`).
- Photos of real cards used to measure accuracy are kept out of git (`samples/` is ignored) and are not published.

What happens to the result is up to your application: ask for consent, keep only the fields you need, and do not log full NIKs.

## Tests

```sh
cargo test --release --workspace --features server   # unit tests; plus the end-to-end SPECIMEN test when ./models exists
make go-test                                          # Go package, with the race detector
```

CI downloads the models and runs everything on Linux and macOS: Rust tests, the HTTP server, the Go package, the C and Python examples, `cargo fmt` and `clippy -D warnings`.

## Python proof of concept

`poc/` is the Python version (RapidOCR on ONNX Runtime + OpenCV) the Rust crate was ported from. **It is frozen**: new work goes into the Rust crate, and the PoC is not kept in sync beyond what it has now. It stays as a reference and to make synthetic test cards (fonts from macOS):

```sh
uv sync
uv run poc/ktp.py photo.jpg                 # same JSON as the CLI
uv run poc/make_specimen.py                 # synthetic SPECIMEN cards -> out/specimen/
uv run poc/evaluate.py out/specimen/        # accuracy per field
```

## Measuring accuracy on real cards

Real KTP photos are personal data. Only use cards whose owners agreed, keep them in `samples/` (git-ignored, never committed) and delete them when done.

1. Put photos in `samples/` (vary angle, lighting, glare, blur).
2. `uv run poc/label.py samples/` writes a draft `samples/<name>.json` per photo from the extractor's output.
3. Open each JSON and **correct every field by hand against the card**. This is the ground truth.
4. `ktpcore eval samples/` (or `uv run poc/evaluate.py samples/`) prints accuracy per field and the cards flagged by the NIK checks.

## Results

| Set | Cards | Rust | Python PoC |
|---|---|---|---|
| Synthetic SPECIMEN (flat + simulated phone photo) | 4 | 68/68 (100%) | 68/68 (100%) |
| Real cards | 4 | 65/68 (96%) | 65/68 (96%) |
| · photo filling the frame, ~1500 px, grayscale, strong guilloche | 1 | 17/17 | 17/17 |
| · flat scan, ~1000 px wide | 1 | 17/17 | 17/17 |
| · hand-held, corners occluded, card ~560 px wide | 1 | 17/17 | 17/17 |
| · hand-held, card only ~280 px wide in a 750 px JPEG | 1 | 14/17 | 14/17 |

Speed and size on an Apple M2 laptop (CPU only, model loaded once, median of repeated reads of a ~1000 px card):

| | Rust (`ktpcore`) | Python PoC |
|---|---|---|
| Time per card | ~0.37 s | ~0.57 s |
| Peak memory | ~440 MB | ~790 MB |
| Install size | 36 MB binary (area data included) + 31 MB models | 232 MB virtualenv + models |

The first card of a new image size costs ~80 ms more: tract compiles the detector for each input shape (cached, up to 8 shapes).

On the 280 px card the letters are about 6 px tall: NIK, dates, RT/RW and enumerations are read, but names and addresses come out garbled. That is the resolution limit of the photo, not something to tune for; an app should ask the user to retake the photo when the card is that small.

Synthetic cards are far easier than real ones (no guilloche background, hologram, glare or wear). Four real cards say little: more real cards are needed before these numbers mean anything.

## Out of scope

Validation against Dukcapil data requires an official partnership. Liveness detection and document-tampering detection are not covered.

## License

ktp-core is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. The area names in `data/` come from [cahyadsn/wilayah](https://github.com/cahyadsn/wilayah) (MIT, see [data/README.md](data/README.md)). The OCR models are not included and have their own license ([MODELS.md](MODELS.md)).
