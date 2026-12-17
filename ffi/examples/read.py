"""Read a KTP photo with the ktp-core C API from Python (ctypes, standard library only).

    cargo build --release -p ktp-core-ffi
    python3 ffi/examples/read.py target/release/libktp_core_ffi.dylib ./models ktp.jpg
    (Linux: libktp_core_ffi.so, Windows is not supported yet)
"""
import ctypes as C
import json
import sys


def load(lib_path):
    lib = C.CDLL(lib_path)
    lib.ktpcore_version.restype = C.c_char_p
    lib.ktpcore_reader_new.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)]
    lib.ktpcore_reader_new.restype = C.c_int32
    lib.ktpcore_reader_free.argtypes = [C.c_void_p]
    lib.ktpcore_string_free.argtypes = [C.c_void_p]
    lib.ktpcore_read.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_void_p)]
    lib.ktpcore_read.restype = C.c_int32
    return lib


def take_json(lib, ptr):
    """Copy a JSON string returned by the library, then free it."""
    if not ptr.value:
        return None
    try:
        return json.loads(C.string_at(ptr.value).decode("utf-8"))
    finally:
        lib.ktpcore_string_free(ptr)


class Reader:
    def __init__(self, lib, model_dir):
        self.lib, self.ptr = lib, C.c_void_p()
        out = C.c_void_p()
        rc = lib.ktpcore_reader_new(model_dir.encode(), C.byref(self.ptr), C.byref(out))
        info = take_json(lib, out)
        if rc != 0:
            raise RuntimeError(info)

    def read(self, image: bytes):
        """Returns (rc, json). rc 0 = read, 1 = image error, 2 = internal error."""
        out = C.c_void_p()
        rc = self.lib.ktpcore_read(self.ptr, image, len(image), C.byref(out))
        return rc, take_json(self.lib, out)

    def close(self):
        if self.ptr:
            self.lib.ktpcore_reader_free(self.ptr)
            self.ptr = C.c_void_p()


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: read.py <libktp_core_ffi> <model_dir> <image>")
    lib = load(sys.argv[1])
    reader = Reader(lib, sys.argv[2])  # one reader, reuse it for every photo
    try:
        rc, result = reader.read(open(sys.argv[3], "rb").read())
        if rc == 0:
            f = result["fields"]
            print(f.get("nik"), f.get("nama"), "issues:", result["issues"])
        else:
            print("error:", result["error"]["code"], "-", result["error"]["message"])
    finally:
        reader.close()


if __name__ == "__main__":
    main()
