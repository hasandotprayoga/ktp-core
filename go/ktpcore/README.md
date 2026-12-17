# ktpcore

Go package that reads Indonesian ID cards (KTP) from a photo, in-process and offline, on a prebuilt native library. Installation, platforms and models: see the [repository README](../README.md).

```go
r, err := ktpcore.New(ktpcore.Config{ModelDir: "./models"}) // or DownloadModels: true
defer r.Close()
ktp, err := r.Read(photo)                                   // ktp.Fields.NIK, ktp.Fields.Nama, ktp.Issues
```

| | |
|---|---|
| `New(Config) (*Reader, error)` | load the models (~0.2 s) |
| `(*Reader).Read(img)` / `ReadFile(path)` | `Ktp`: `Fields`, `Confidence`, `Issues`, `Rectified` |
| `(*Reader).Close()` | free the models (waits for running reads) |
| `IsCode(err, code)`, `*Error` | `EMPTY_FILE`, `INVALID_IMAGE` (show the user), `MODEL_ERROR` |
| package `models`, `cmd/ktpcore-models` | download and verify the models (pure Go) |

## Developing inside ktp-core

In the source repository this package links the library built by `make go-lib`, using the build tag `ktpcore_local`:

```bash
make models go-test    # from the ktp-core root
```
