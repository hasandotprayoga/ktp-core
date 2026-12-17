"""Build data/wilayah.json.gz from cahyadsn/wilayah db/wilayah.sql (MIT, Kepmendagri area codes).

    curl -sLO https://raw.githubusercontent.com/cahyadsn/wilayah/master/db/wilayah.sql
    uv run poc/build_wilayah.py wilayah.sql
"""
import gzip
import json
import re
import sys
from pathlib import Path

ROW = re.compile(r"\('([\d.]+)','((?:[^'\\]|\\.|'')*)'\)")


def main(sql_path: str) -> None:
    text = Path(sql_path).read_text(encoding="utf-8")
    kab, kec, kel = {}, {}, {}
    for code, name in ROW.findall(text):
        name = re.sub(r"\s+", " ", name.replace("\\'", "'").replace("''", "'")).strip().upper()
        parts = code.split(".")
        digits = "".join(parts)
        if len(parts) == 2:
            kab[digits] = name
        elif len(parts) == 3:
            kec[digits] = name
        elif len(parts) == 4:
            kel.setdefault("".join(parts[:3]), []).append(name)
    out = Path(__file__).resolve().parent.parent / "data" / "wilayah.json.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump({"source": "cahyadsn/wilayah (MIT), Kepmendagri No 300.2.2-2138 Tahun 2025",
                   "kabupaten": kab, "kecamatan": kec, "kelurahan": kel}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(kab)} kab/kota, {len(kec)} kecamatan, {sum(map(len, kel.values()))} kel/desa -> {out} "
          f"({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1])
