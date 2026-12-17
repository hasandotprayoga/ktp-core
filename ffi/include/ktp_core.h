/*
 * ktp-core C API: read Indonesian ID cards (KTP) from a photo, offline.
 *
 * Status codes: every call returns KTPCORE_OK (0), KTPCORE_IMAGE_ERROR (1: the image is empty
 * or cannot be decoded; show the user) or KTPCORE_INTERNAL_ERROR (2: invalid argument, model
 * or internal error).
 *
 * Results and errors are UTF-8 JSON strings written to *out_json (may be NULL if you do not
 * need them). Free them with ktpcore_string_free. Error shape:
 *   {"error": {"code": "INVALID_IMAGE", "message": "..."}}
 *
 * A reader is immutable after creation and may be used from many threads at once. Each read
 * already uses several cores, so run only a few at the same time.
 * Link: -lktp_core_ffi plus, on Linux, -lm -ldl -lpthread.
 */
#ifndef KTP_CORE_H
#define KTP_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTPCORE_OK 0
#define KTPCORE_IMAGE_ERROR 1
#define KTPCORE_INTERNAL_ERROR 2

typedef struct KtpCoreReader KtpCoreReader;

/* Library version, static string (do not free). */
const char *ktpcore_version(void);

/*
 * Load PP-OCRv6_det_small.onnx and PP-OCRv6_rec_small.onnx from model_dir.
 * out_json: {"version": "...", "models": [...]}.
 */
int32_t ktpcore_reader_new(const char *model_dir, KtpCoreReader **out_reader, char **out_json);

/* Free a reader (NULL is ignored). No call may still be running on it. */
void ktpcore_reader_free(KtpCoreReader *reader);

/* Free a string returned through out_json (NULL is ignored). */
void ktpcore_string_free(char *s);

/*
 * Read a KTP from an encoded image (JPEG, PNG or WebP bytes).
 * out_json: {"fields": {"nik": ..., "nama": ..., ...}, "confidence": {...}, "issues": [...],
 *            "rectified": bool, "timing_ms": {...}}
 * A non-empty "issues" means a NIK cross-check failed or the photo is poor: ask for a new one.
 */
int32_t ktpcore_read(const KtpCoreReader *reader, const uint8_t *data, size_t len, char **out_json);

#ifdef __cplusplus
}
#endif

#endif /* KTP_CORE_H */
