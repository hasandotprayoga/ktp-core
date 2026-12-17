"""Field-level accuracy: compares read_ktp() output with <image>.json ground truth next to each image.

Usage: uv run poc/evaluate.py samples/          (real cards, kept out of git)
       uv run poc/evaluate.py out/specimen/     (synthetic smoke test)
"""
import json
import pathlib
import re
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ktp import read_ktp  # noqa: E402

FIELDS = ["nik", "nama", "tempat_lahir", "tanggal_lahir", "jenis_kelamin", "gol_darah", "alamat", "rt_rw",
          "kel_desa", "kecamatan", "agama", "status_perkawinan", "pekerjaan", "kewarganegaraan", "berlaku_hingga",
          "provinsi", "kabupaten_kota"]


def canon(v) -> str:
    return re.sub(r"[^A-Z0-9/+-]", "", str(v or "").upper())


def main(folder: str) -> None:
    imgs = sorted(p for p in pathlib.Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    hits = {f: [0, 0] for f in FIELDS}
    times, flagged = [], 0
    for img in imgs:
        gt_path = img.with_suffix(".json")
        if not gt_path.exists():
            print(f"skip {img.name}: no {gt_path.name}")
            continue
        gt = json.loads(gt_path.read_text())
        r = read_ktp(str(img))
        times.append(r.timing_ms["total"])
        flagged += bool(r.issues)
        wrong = []
        for f in FIELDS:
            if f not in gt:
                continue
            ok = canon(r.fields.get(f)) == canon(gt[f])
            hits[f][0] += ok
            hits[f][1] += 1
            if not ok:
                wrong.append(f"{f}: got {r.fields.get(f)!r}, want {gt[f]!r}")
        status = "OK " if not wrong else "ERR"
        print(f"{status} {img.name}  rectified={r.rectified}  {r.timing_ms['total']:.0f} ms")
        for w in wrong:
            print(f"      {w}")
        for i in r.issues:
            print(f"      ! {i}")
    if not times:
        return
    print("\nfield                 accuracy")
    tot = [0, 0]
    for f, (ok, n) in hits.items():
        if n:
            print(f"{f:<21} {ok}/{n}  {100 * ok / n:5.1f}%")
            tot[0] += ok
            tot[1] += n
    print(f"{'ALL FIELDS':<21} {tot[0]}/{tot[1]}  {100 * tot[0] / tot[1]:5.1f}%")
    print(f"cards flagged with issues: {flagged}/{len(times)} · median time {statistics.median(times):.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples")
