# ktp-core (PoC)

Self-hosted extraction of Indonesian KTP (e-KTP) data from a photo: NIK, name, place/date of birth, gender, blood type, address, RT/RW, village, district, religion, marital status, occupation, citizenship, validity, province and regency/city. No cloud API: the image never leaves the machine.

**Status: Python proof of concept.** The goal is to measure field accuracy on real cards before porting to Rust in the style of [face-core](https://github.com/hasandotprayoga/face-core).

## Pipeline

1. **Rectify** (`rectify`): find the card's four corners and warp it flat to the ID-1 aspect ratio.
2. **OCR**: no per-line angle classifier (it rotated the NIK row 180° and swapped 6/9); an upside-down card is retried rotated as a whole. [RapidOCR](https://github.com/RapidAI/RapidOCR), which runs PaddleOCR detection (DBNet) and recognition models in ONNX Runtime (Apache-2.0).
3. **Fields**: group text boxes into rows, fuzzy-match the printed labels (`NIK`, `Nama`, `Tempat/Tgl Lahir`, …), ignore the photo column, fix common OCR digit confusions (O→0, I→1, B→8, …) and snap enumerations (gender, religion, marital status, blood type) to valid values. A single-letter blood type that the detector misses is read again from a crop next to its label. The photo column is located from the header centre and label column, so it is excluded even when the card could not be rectified.
4. **NIK cross-checks**: 16 digits; province code exists and matches the card header; the birth-date segment (day + 40 for women) matches the printed date of birth and gender.

## Usage

```sh
uv sync
uv run poc/ktp.py photo.jpg                 # JSON: fields, confidence, issues, timing
uv run poc/make_specimen.py                 # synthetic SPECIMEN cards -> out/specimen/
uv run poc/evaluate.py out/specimen/        # accuracy per field
```

## Measuring accuracy on real cards

Real KTP photos are personal data. Only use cards whose owners agreed, keep them in `samples/` (git-ignored, never committed) and delete them when done.

1. Put photos in `samples/` (vary angle, lighting, glare, blur).
2. `uv run poc/label.py samples/` writes a draft `samples/<name>.json` per photo from the extractor's output.
3. Open each JSON and **correct every field by hand against the card**. This is the ground truth.
4. `uv run poc/evaluate.py samples/` prints accuracy per field and the cards flagged by the NIK checks.

## Results so far

| Set | Cards | Field accuracy | Median time |
|---|---|---|---|
| Synthetic SPECIMEN (flat + simulated phone photo) | 4 | 68/68 (100%) | ~0.58 s (Apple M2, CPU) |
| Real card, hand-held photo with occluded corners (published news photo) | 1 | 17/17 (100%) | ~0.67 s |

Synthetic cards are far easier than real ones (no guilloche background, hologram, glare or wear). One real card says little: more real cards are needed before these numbers mean anything.

## Out of scope

Validation against Dukcapil data requires an official partnership. Liveness detection and document-tampering detection are not covered.
