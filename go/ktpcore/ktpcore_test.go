package ktpcore

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// Models: KTPCORE_MODEL_DIR, else ../../models (scripts/download_models.sh).
func modelDir() string {
	if dir := os.Getenv("KTPCORE_MODEL_DIR"); dir != "" {
		return dir
	}
	dir, _ := filepath.Abs("../../models")
	return dir
}

func newReader(t testing.TB) *Reader {
	t.Helper()
	r, err := New(Config{ModelDir: modelDir()})
	if IsCode(err, "MODEL_ERROR") && os.Getenv("KTPCORE_REQUIRE_MODELS") == "" {
		t.Skip("no models: run scripts/download_models.sh or set KTPCORE_MODEL_DIR")
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

// Synthetic SPECIMEN cards with made-up data (tests/fixtures in the ktp-core repository).
func fixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", "tests", "fixtures", name))
	if err != nil {
		t.Skip("fixtures are only in the ktp-core repository")
	}
	return b
}

func TestReadSpecimen(t *testing.T) {
	r := newReader(t)
	k, err := r.Read(fixture(t, "specimen1-photo.jpg"))
	if err != nil {
		t.Fatal(err)
	}
	f := k.Fields
	want := Fields{
		Provinsi: "JAWA BARAT", KabupatenKota: "KOTA TASIKMALAYA", NIK: "3278014507920003",
		Nama: "SITI CONTOH LESTARI", TempatLahir: "TASIKMALAYA", TanggalLahir: "05-07-1992",
		JenisKelamin: "PEREMPUAN", GolDarah: "O", Alamat: "JL. CONTOH NO. 12", RTRW: "003/007",
		KelDesa: "CONTOHSARI", Kecamatan: "CIHIDEUNG", Agama: "ISLAM", StatusPerkawinan: "KAWIN",
		Pekerjaan: "KARYAWAN SWASTA", Kewarganegaraan: "WNI", BerlakuHingga: "SEUMUR HIDUP",
	}
	if f != want {
		t.Errorf("fields:\n got %+v\nwant %+v", f, want)
	}
	if len(k.Issues) != 0 || !k.Rectified || k.Confidence["nik"] < 0.5 {
		t.Errorf("issues %v rectified %v confidence %v", k.Issues, k.Rectified, k.Confidence)
	}
}

func TestImageErrors(t *testing.T) {
	r := newReader(t)
	if _, err := r.Read(nil); !IsCode(err, "EMPTY_FILE") || err.(*Error).Internal {
		t.Errorf("empty: %v", err)
	}
	if _, err := r.Read([]byte("not an image")); !IsCode(err, "INVALID_IMAGE") {
		t.Errorf("garbage: %v", err)
	}
}

func TestMissingModels(t *testing.T) {
	_, err := New(Config{ModelDir: t.TempDir()})
	if !IsCode(err, "MODEL_ERROR") || !strings.Contains(err.Error(), "ktpcore-models") {
		t.Errorf("got %v", err)
	}
}

func TestConcurrentReadsAndClose(t *testing.T) {
	r := newReader(t)
	img := fixture(t, "specimen2-flat.jpg")
	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			k, err := r.Read(img)
			if err == nil && k.Fields.NIK != "3174061203850011" {
				err = &Error{Code: "WRONG", Message: k.Fields.NIK}
			}
			errs <- err
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Error(err)
		}
	}
	r.Close()
	if _, err := r.Read(img); !IsCode(err, "READER_CLOSED") {
		t.Errorf("after Close: %v", err)
	}
}

func TestVersion(t *testing.T) {
	if Version() == "" {
		t.Error("empty version")
	}
}
