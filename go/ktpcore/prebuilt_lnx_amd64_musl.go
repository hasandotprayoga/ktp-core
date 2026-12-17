//go:build linux && amd64 && musl && !ktpcore_local

package ktpcore

// Prebuilt static library for Linux amd64 (musl, e.g. Alpine). Build with -tags musl.
import _ "github.com/hasandotprayoga/ktp-core-go/linux-amd64-musl"
