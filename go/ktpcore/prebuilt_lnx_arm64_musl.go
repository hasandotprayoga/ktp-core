//go:build linux && arm64 && musl && !ktpcore_local

package ktpcore

// Prebuilt static library for Linux arm64 (musl, e.g. Alpine). Build with -tags musl.
import _ "github.com/hasandotprayoga/ktp-core-go/linux-arm64-musl"
