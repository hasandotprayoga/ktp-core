//! C ABI for ktp-core. See `include/ktp_core.h` for the contract.
//!
//! Conventions:
//! - Every function returns a status: 0 = ok, 1 = the image could not be read (expected, show the
//!   user), 2 = invalid argument, model or internal error. Panics never cross the boundary.
//! - Results and errors are UTF-8 JSON strings written to `*out_json`; the caller frees them with
//!   `ktpcore_string_free`. Errors are `{"error": {"code", "message"}}`.
//! - A reader is immutable after creation and safe to use from many threads at once.

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use ktpcore::{KtpError, Reader};
use serde_json::{Value, json};

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub const KTPCORE_OK: i32 = 0;
pub const KTPCORE_IMAGE_ERROR: i32 = 1;
pub const KTPCORE_INTERNAL_ERROR: i32 = 2;

/// Opaque reader handle.
pub struct KtpCoreReader(Reader);

type Outcome = Result<Value, (i32, Value)>;

fn error(status: i32, code: &str, message: impl std::fmt::Display) -> (i32, Value) {
    (
        status,
        json!({"error": {"code": code, "message": message.to_string()}}),
    )
}

fn from_ktp_error(e: KtpError) -> (i32, Value) {
    match e {
        KtpError::Image(m) => error(KTPCORE_IMAGE_ERROR, "INVALID_IMAGE", m),
        other => error(KTPCORE_INTERNAL_ERROR, "MODEL_ERROR", other),
    }
}

unsafe fn write_json(out: *mut *mut c_char, v: &Value) {
    if out.is_null() {
        return;
    }
    // serde_json never emits interior NULs.
    let s = CString::new(v.to_string()).unwrap_or_default();
    unsafe { *out = s.into_raw() };
}

/// Run `f`, turn panics into status 2, write the JSON result or error to `out`.
unsafe fn guard(out: *mut *mut c_char, f: impl FnOnce() -> Outcome) -> i32 {
    if !out.is_null() {
        unsafe { *out = ptr::null_mut() };
    }
    let r = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned());
        Err(error(
            KTPCORE_INTERNAL_ERROR,
            "INTERNAL",
            msg.unwrap_or_else(|| "panic".into()),
        ))
    });
    let (status, v) = match r {
        Ok(v) => (KTPCORE_OK, v),
        Err(e) => e,
    };
    unsafe { write_json(out, &v) };
    status
}

/// Library version, static string (do not free).
#[unsafe(no_mangle)]
pub extern "C" fn ktpcore_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Load the two models from `model_dir`. On success `*out_reader` is set and `*out_json` is
/// `{"version": ..., "models": [...]}`.
///
/// # Safety
/// `model_dir` is a NUL-terminated string; `out_reader` is a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ktpcore_reader_new(
    model_dir: *const c_char,
    out_reader: *mut *mut KtpCoreReader,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            if out_reader.is_null() {
                return Err(error(
                    KTPCORE_INTERNAL_ERROR,
                    "INVALID_ARGUMENT",
                    "out_reader is NULL",
                ));
            }
            *out_reader = ptr::null_mut();
            if model_dir.is_null() {
                return Err(error(
                    KTPCORE_INTERNAL_ERROR,
                    "INVALID_ARGUMENT",
                    "model_dir is NULL",
                ));
            }
            let dir = CStr::from_ptr(model_dir)
                .to_str()
                .map_err(|e| error(KTPCORE_INTERNAL_ERROR, "INVALID_ARGUMENT", e))?;
            let reader = Reader::from_dir(dir).map_err(from_ktp_error)?;
            *out_reader = Box::into_raw(Box::new(KtpCoreReader(reader)));
            Ok(
                json!({"version": env!("CARGO_PKG_VERSION"), "models": [ktpcore::DET_MODEL, ktpcore::REC_MODEL]}),
            )
        })
    }
}

/// Free a reader (NULL is ignored). No call may still be running on it.
///
/// # Safety
/// `reader` comes from `ktpcore_reader_new` and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ktpcore_reader_free(reader: *mut KtpCoreReader) {
    if !reader.is_null() {
        drop(unsafe { Box::from_raw(reader) });
    }
}

/// Free a string returned through `out_json` (NULL is ignored).
///
/// # Safety
/// `s` comes from this library and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ktpcore_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Read a KTP from an encoded image (JPEG, PNG or WebP). `*out_json`: fields, confidence,
/// issues, rectified, timing_ms (the same JSON as the `ktpcore` command).
///
/// # Safety
/// `reader` comes from `ktpcore_reader_new`; `data` points to `len` readable bytes (or is NULL with len 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ktpcore_read(
    reader: *const KtpCoreReader,
    data: *const u8,
    len: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe {
        guard(out_json, || {
            if reader.is_null() {
                return Err(error(
                    KTPCORE_INTERNAL_ERROR,
                    "INVALID_ARGUMENT",
                    "reader is NULL",
                ));
            }
            if data.is_null() || len == 0 {
                return Err(error(KTPCORE_IMAGE_ERROR, "EMPTY_FILE", "no image data"));
            }
            let bytes = std::slice::from_raw_parts(data, len);
            let ktp = (*reader).0.read_bytes(bytes).map_err(from_ktp_error)?;
            serde_json::to_value(&ktp).map_err(|e| error(KTPCORE_INTERNAL_ERROR, "INTERNAL", e))
        })
    }
}
