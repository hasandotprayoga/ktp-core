# Build the static C library for the Go package on this machine.
#   make go-lib        # go/ktpcore/lib/<GOOS>_<GOARCH>/libktp_core_ffi.a
#   make go-test       # go test with race detector (-tags ktpcore_local)
#   make models        # download the OCR models into ./models
GOOS   := $(shell go env GOOS)
GOARCH := $(shell go env GOARCH)
LIBDIR := go/ktpcore/lib/$(GOOS)_$(GOARCH)

.PHONY: models go-lib go-test header-check

models:
	sh scripts/download_models.sh

go-lib:
	cargo build --release -p ktp-core-ffi --features mimalloc
	mkdir -p $(LIBDIR)
	cp target/release/libktp_core_ffi.a $(LIBDIR)/
	@echo "built $(LIBDIR)/libktp_core_ffi.a"

go-test: go-lib
	cd go/ktpcore && go vet -tags ktpcore_local ./... && go test -tags ktpcore_local -race -count=1 ./...

# The Go package carries its own copy of the header and lock file (modules only see their own directory).
header-check:
	cmp ffi/include/ktp_core.h go/ktpcore/ktp_core.h
	cmp scripts/models.lock go/ktpcore/models/models.lock
