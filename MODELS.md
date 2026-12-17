# Models

ktp-core runs two OCR models that it does **not** ship:

| File | What | Size |
|---|---|---|
| `PP-OCRv6_det_small.onnx` | text detection (DBNet) | ~10 MB |
| `PP-OCRv6_rec_small.onnx` | text recognition (SVTR, CTC); the character set is read from the model metadata | ~21 MB |

Both are [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) PP-OCRv6 models by the PaddlePaddle authors, converted to ONNX by [RapidOCR](https://github.com/RapidAI/RapidOCR), and released under the **Apache License 2.0**. When you redistribute them, keep their license and notices.

`scripts/download_models.sh [dir]` downloads the exact versions in [`scripts/models.lock`](scripts/models.lock) and refuses files whose SHA-256 does not match. Other PaddleOCR versions have different weights and character sets and were not tested.
