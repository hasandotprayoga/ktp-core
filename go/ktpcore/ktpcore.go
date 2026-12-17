// Package ktpcore reads Indonesian ID cards (KTP) from a photo for Go, backed by the ktp-core
// Rust library through its C ABI. It runs in-process and offline: no Python, no OpenCV, no
// cloud OCR service, and the photo never leaves your machine.
//
//	r, err := ktpcore.New(ktpcore.Config{ModelDir: "/opt/ktp-models"})
//	if err != nil { ... }
//	defer r.Close()
//	ktp, err := r.Read(jpegBytes)
//	fmt.Println(ktp.Fields.NIK, ktp.Fields.Nama, ktp.Issues)
//
// A Reader is safe for concurrent use by multiple goroutines. Each read already uses several
// cores, so run only a few at the same time (for example with a semaphore of 2).
package ktpcore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/hasandotprayoga/ktp-core-go/ktpcore/models"
)

// #include <stdlib.h>
// #include <string.h>
// #include "ktp_core.h"
import "C"

// Config configures a Reader.
type Config struct {
	// Directory with PP-OCRv6_det_small.onnx and PP-OCRv6_rec_small.onnx. Empty:
	// $KTPCORE_MODEL_DIR, else the user cache directory (see the models package).
	ModelDir string
	// Download missing models (~31 MB, SHA-256 verified) into ModelDir. Off by default, so the
	// library never touches the network unless you ask it to. For production, put the models in
	// your image instead (cmd/ktpcore-models).
	DownloadModels bool
}

// Fields are the values printed on the card, as read. A field that was not found is "".
type Fields struct {
	Provinsi         string `json:"provinsi"`
	KabupatenKota    string `json:"kabupaten_kota"`
	NIK              string `json:"nik"`
	Nama             string `json:"nama"`
	TempatLahir      string `json:"tempat_lahir"`
	TanggalLahir     string `json:"tanggal_lahir"` // DD-MM-YYYY
	JenisKelamin     string `json:"jenis_kelamin"` // LAKI-LAKI or PEREMPUAN
	GolDarah         string `json:"gol_darah"`
	Alamat           string `json:"alamat"`
	RTRW             string `json:"rt_rw"` // 001/002
	KelDesa          string `json:"kel_desa"`
	Kecamatan        string `json:"kecamatan"`
	Agama            string `json:"agama"`
	StatusPerkawinan string `json:"status_perkawinan"`
	Pekerjaan        string `json:"pekerjaan"`
	Kewarganegaraan  string `json:"kewarganegaraan"`
	BerlakuHingga    string `json:"berlaku_hingga"` // DD-MM-YYYY or SEUMUR HIDUP
}

// Ktp is what was read from one card.
type Ktp struct {
	Fields Fields `json:"fields"`
	// OCR confidence (0..1) of the text each field was read from, keyed by the JSON field name.
	Confidence map[string]float64 `json:"confidence"`
	// Failed NIK cross-checks and other warnings. When not empty, ask for a new photo or let a
	// person check the fields.
	Issues []string `json:"issues"`
	// Whether the card's corners were found and the card was warped flat.
	Rectified bool               `json:"rectified"`
	TimingMs  map[string]float64 `json:"timing_ms"`
}

// Error is an image error (Code INVALID_IMAGE or EMPTY_FILE: show the user) or, with Internal
// set, a model or internal failure.
type Error struct {
	Code     string `json:"code"`
	Message  string `json:"message"`
	Internal bool   `json:"-"`
}

func (e *Error) Error() string { return e.Code + ": " + e.Message }

// IsCode reports whether err is a *Error with the given code.
func IsCode(err error, code string) bool {
	var ke *Error
	return errors.As(err, &ke) && ke.Code == code
}

// Reader holds the loaded models. Create it once and share it.
type Reader struct {
	mu  sync.RWMutex // Close waits for running reads
	ptr *C.KtpCoreReader
}

// Version returns the ktp-core library version.
func Version() string { return C.GoString(C.ktpcore_version()) }

// New loads the models (about 0.2 s) and returns a Reader.
func New(cfg Config) (*Reader, error) {
	dir := cfg.ModelDir
	if dir == "" {
		dir = os.Getenv("KTPCORE_MODEL_DIR")
	}
	if dir == "" {
		d, err := models.CacheDir()
		if err != nil {
			return nil, fmt.Errorf("ktpcore: no ModelDir and no cache dir: %w", err)
		}
		dir = d
	}
	if !models.Present(dir) {
		if !cfg.DownloadModels {
			return nil, &Error{Code: "MODEL_ERROR", Internal: true, Message: "models not found in " + dir +
				": run `go run github.com/hasandotprayoga/ktp-core-go/ktpcore/cmd/ktpcore-models -dir " + dir +
				"` or set Config.DownloadModels"}
		}
		if err := models.Ensure(context.Background(), dir); err != nil {
			return nil, &Error{Code: "MODEL_ERROR", Message: err.Error(), Internal: true}
		}
	}
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	var ptr *C.KtpCoreReader
	var out *C.char
	status := C.ktpcore_reader_new(cdir, &ptr, &out)
	body := take(out)
	if status != C.KTPCORE_OK {
		return nil, decodeError(status, body)
	}
	r := &Reader{ptr: ptr}
	runtime.SetFinalizer(r, (*Reader).Close)
	return r, nil
}

// Close frees the models. It waits for running reads; later reads return an error.
func (r *Reader) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.ptr != nil {
		C.ktpcore_reader_free(r.ptr)
		r.ptr = nil
		runtime.SetFinalizer(r, nil)
	}
	return nil
}

var errClosed = &Error{Code: "READER_CLOSED", Message: "reader is closed", Internal: true}

// Read reads a KTP from an encoded image (JPEG, PNG or WebP bytes). Phone photos are rotated
// according to their EXIF orientation.
func (r *Reader) Read(img []byte) (*Ktp, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.ptr == nil {
		return nil, errClosed
	}
	var data *C.uint8_t
	if len(img) > 0 {
		data = (*C.uint8_t)(unsafe.Pointer(&img[0]))
	}
	var out *C.char
	status := C.ktpcore_read(r.ptr, data, C.size_t(len(img)), &out)
	runtime.KeepAlive(img)
	body := take(out)
	if status != C.KTPCORE_OK {
		return nil, decodeError(status, body)
	}
	var k Ktp
	if err := json.Unmarshal(body, &k); err != nil {
		return nil, fmt.Errorf("ktpcore: %w", err)
	}
	return &k, nil
}

// ReadFile is Read on the contents of a file.
func (r *Reader) ReadFile(path string) (*Ktp, error) {
	img, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return r.Read(img)
}

// take copies a library-owned string into Go memory and frees it.
func take(s *C.char) []byte {
	if s == nil {
		return nil
	}
	defer C.ktpcore_string_free(s)
	return C.GoBytes(unsafe.Pointer(s), C.int(C.strlen(s)))
}

func decodeError(status C.int32_t, body []byte) error {
	var wrap struct {
		Error *Error `json:"error"`
	}
	if err := json.Unmarshal(body, &wrap); err != nil || wrap.Error == nil {
		return &Error{Code: "INTERNAL", Message: fmt.Sprintf("status %d: %s", int(status), body), Internal: true}
	}
	wrap.Error.Internal = status != C.KTPCORE_IMAGE_ERROR
	return wrap.Error
}
