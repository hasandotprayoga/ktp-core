//go:build ktpcore_local

package ktpcore

// Development inside the ktp-core repository: link the library built by `make go-lib`
// (go/ktpcore/lib/<GOOS>_<GOARCH>/libktp_core_ffi.a). Build and test with -tags ktpcore_local.

/*
#cgo darwin,arm64 LDFLAGS: -L${SRCDIR}/lib/darwin_arm64 -lktp_core_ffi
#cgo darwin,amd64 LDFLAGS: -L${SRCDIR}/lib/darwin_amd64 -lktp_core_ffi
#cgo linux,amd64 LDFLAGS: -L${SRCDIR}/lib/linux_amd64 -lktp_core_ffi -lm -ldl -lpthread
#cgo linux,arm64 LDFLAGS: -L${SRCDIR}/lib/linux_arm64 -lktp_core_ffi -lm -ldl -lpthread
*/
import "C"
