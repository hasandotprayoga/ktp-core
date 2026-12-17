/*
 * Read a KTP photo with the ktp-core C API.
 *
 *   cargo build --release -p ktp-core-ffi
 *   cc ffi/examples/read.c -Iffi/include -Ltarget/release -lktp_core_ffi -o read
 *       (Linux: add -lm -ldl -lpthread; run with LD_LIBRARY_PATH / DYLD_LIBRARY_PATH=target/release)
 *   ./read ./models ktp.jpg
 */
#include <stdio.h>
#include <stdlib.h>

#include "ktp_core.h"

static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n > 0 ? (size_t)n : 1);
    *len = buf ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <model_dir> <image>\n", argv[0]);
        return 2;
    }

    /* Load the models once and reuse the reader for every photo. */
    KtpCoreReader *reader = NULL;
    char *json = NULL;
    if (ktpcore_reader_new(argv[1], &reader, &json) != KTPCORE_OK) {
        fprintf(stderr, "reader: %s\n", json ? json : "(no details)");
        ktpcore_string_free(json);
        return 2;
    }
    ktpcore_string_free(json);

    size_t len = 0;
    unsigned char *img = read_file(argv[2], &len);
    if (!img) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        ktpcore_reader_free(reader);
        return 2;
    }

    int rc = ktpcore_read(reader, img, len, &json);
    if (rc == KTPCORE_OK) {
        printf("%s\n", json); /* {"fields": {"nik": ..., "nama": ...}, "issues": [...], ...} */
    } else {
        /* rc 1: the image is empty or cannot be decoded; rc 2: internal error. */
        fprintf(stderr, "read failed (%d): %s\n", rc, json);
    }

    ktpcore_string_free(json);
    free(img);
    ktpcore_reader_free(reader);
    return rc == KTPCORE_OK ? 0 : 1;
}
