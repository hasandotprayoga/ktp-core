"""KTP (Indonesian ID card) extraction PoC: rectify -> OCR (RapidOCR / PaddleOCR ONNX) -> fields -> NIK checks."""
from __future__ import annotations

import difflib
import re
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from rapidocr import RapidOCR

CARD_W, CARD_H = 1280, 807  # ID-1 aspect ratio 85.60 x 53.98 mm

# Label variants as printed on the card, keyed by output field.
LABELS = {
    "nik": ["NIK"],
    "nama": ["Nama"],
    "ttl": ["Tempat/Tgl Lahir", "Tempat/TglLahir", "Tempat Tgl Lahir"],
    "jenis_kelamin": ["Jenis Kelamin", "Jenis kelamin"],
    "gol_darah": ["Gol. Darah", "Gol Darah", "Gol.Darah"],
    "alamat": ["Alamat"],
    "rt_rw": ["RT/RW", "RTRW"],
    "kel_desa": ["Kel/Desa", "KelDesa", "Kel Desa"],
    "kecamatan": ["Kecamatan"],
    "agama": ["Agama"],
    "status_perkawinan": ["Status Perkawinan"],
    "pekerjaan": ["Pekerjaan"],
    "kewarganegaraan": ["Kewarganegaraan"],
    "berlaku_hingga": ["Berlaku Hingga"],
}

ENUMS = {
    "jenis_kelamin": ["LAKI-LAKI", "PEREMPUAN"],
    "gol_darah": ["A", "B", "AB", "O", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-", "-"],
    "agama": ["ISLAM", "KRISTEN", "KATOLIK", "KATHOLIK", "HINDU", "BUDDHA", "BUDHA", "KONGHUCU",
              "KEPERCAYAAN TERHADAP TUHAN YME"],
    "status_perkawinan": ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"],
    "kewarganegaraan": ["WNI", "WNA"],
}

# Common Dukcapil occupation values. Free text also occurs, so only near-exact OCR misreads are snapped.
PEKERJAAN = ["BELUM/TIDAK BEKERJA", "MENGURUS RUMAH TANGGA", "PELAJAR/MAHASISWA", "PENSIUNAN",
             "PEGAWAI NEGERI SIPIL", "TENTARA NASIONAL INDONESIA", "KEPOLISIAN RI", "PERDAGANGAN",
             "PETANI/PEKEBUN", "PETERNAK", "NELAYAN/PERIKANAN", "INDUSTRI", "KONSTRUKSI", "TRANSPORTASI",
             "KARYAWAN SWASTA", "KARYAWAN BUMN", "KARYAWAN BUMD", "KARYAWAN HONORER", "BURUH HARIAN LEPAS",
             "BURUH TANI/PERKEBUNAN", "BURUH NELAYAN/PERIKANAN", "BURUH PETERNAKAN", "PEMBANTU RUMAH TANGGA",
             "WIRASWASTA", "GURU", "DOSEN", "DOKTER", "BIDAN", "PERAWAT", "APOTEKER", "SOPIR", "PEDAGANG",
             "PERANGKAT DESA", "KEPALA DESA", "PENDETA", "USTADZ/MUBALIGH", "WARTAWAN", "SENIMAN",
             "TUKANG BATU", "TUKANG KAYU", "TUKANG JAHIT", "MEKANIK", "PENATA RAMBUT", "PELAUT", "PILOT",
             "ARSITEK", "AKUNTAN", "KONSULTAN", "NOTARIS", "PENGACARA", "PENELITI", "LAINNYA"]

# Province codes (first 2 NIK digits), Kemendagri.
PROVINCES = {
    "11": "ACEH", "12": "SUMATERA UTARA", "13": "SUMATERA BARAT", "14": "RIAU", "15": "JAMBI",
    "16": "SUMATERA SELATAN", "17": "BENGKULU", "18": "LAMPUNG", "19": "KEPULAUAN BANGKA BELITUNG",
    "21": "KEPULAUAN RIAU", "31": "DKI JAKARTA", "32": "JAWA BARAT", "33": "JAWA TENGAH",
    "34": "DAERAH ISTIMEWA YOGYAKARTA", "35": "JAWA TIMUR", "36": "BANTEN", "51": "BALI",
    "52": "NUSA TENGGARA BARAT", "53": "NUSA TENGGARA TIMUR", "61": "KALIMANTAN BARAT",
    "62": "KALIMANTAN TENGAH", "63": "KALIMANTAN SELATAN", "64": "KALIMANTAN TIMUR",
    "65": "KALIMANTAN UTARA", "71": "SULAWESI UTARA", "72": "SULAWESI TENGAH", "73": "SULAWESI SELATAN",
    "74": "SULAWESI TENGGARA", "75": "GORONTALO", "76": "SULAWESI BARAT", "81": "MALUKU",
    "82": "MALUKU UTARA", "91": "PAPUA", "92": "PAPUA BARAT", "93": "PAPUA SELATAN",
    "94": "PAPUA TENGAH", "95": "PAPUA PEGUNUNGAN", "96": "PAPUA BARAT DAYA",
}

# Characters OCR commonly confuses with digits.
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "i": "1", "|": "1",
                           "L": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "G": "6", "b": "6", "T": "7",
                           "B": "8", "g": "9", "q": "9"})


@dataclass
class Result:
    fields: dict[str, str | None] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    rectified: bool = False
    timing_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- image

def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def rectify(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Find the card's 4 corners and warp it flat. Returns the input unchanged if no card-shaped quad is found."""
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img.copy()
    scale = min(scale, 1.0)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < 0.2 * area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        q = _order(approx.reshape(4, 2).astype(np.float32) / scale)
        wq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        hq = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        ratio = max(wq, hq) / max(min(wq, hq), 1)
        if not 1.35 < ratio < 1.85:
            continue
        if hq > wq:  # portrait photo of a landscape card: rotate corner order
            q = np.roll(q, -1, axis=0)
        dst = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], dtype=np.float32)
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (CARD_W, CARD_H)), True
    return img, False


# ---------------------------------------------------------------- OCR -> rows

@dataclass
class Box:
    text: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


def ocr_boxes(engine: RapidOCR, img: np.ndarray) -> list[Box]:
    out = engine(img, use_det=True, use_cls=False, use_rec=True)  # per-line angle cls flips the NIK row 180°
    boxes = []
    if out.boxes is None:
        return boxes
    for poly, text, score in zip(out.boxes, out.txts, out.scores):
        p = np.asarray(poly)
        boxes.append(Box(text.strip(), float(score), p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    return boxes


def _label_count(boxes: list[Box]) -> int:
    return sum(_label_match(b.text)[0] is not None for b in boxes)


def photo_column_x(boxes: list[Box], width: float) -> float:
    """x where the photo column starts. The header is centred on the card and labels start near its left edge,
    so the column (at ~72% of the card) can be found even when the card was not rectified."""
    header = [b for b in boxes if re.match(r"(?i)^(PROVINSI|KABUPATEN|KOTA)", b.text)]
    labels = [b for b in boxes if _label_match(b.text)[0] is not None]
    if not header or not labels:
        return 0.70 * width
    centre = sum((b.x0 + b.x1) / 2 for b in header) / len(header)
    left = min(b.x0 for b in labels)
    return left + 1.45 * (centre - left)


def group_rows(boxes: list[Box]) -> list[list[Box]]:
    rows: list[list[Box]] = []
    for b in sorted(boxes, key=lambda b: b.cy):
        for row in rows:
            ref = sum(x.cy for x in row) / len(row)
            hh = sum(x.h for x in row) / len(row)
            if abs(b.cy - ref) < 0.5 * max(hh, b.h):
                row.append(b)
                break
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b.x0) for r in rows]


# ---------------------------------------------------------------- fields

def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9/]", "", s.upper())


def _label_match(text: str) -> tuple[str | None, int, float]:
    """Find which label `text` starts with. Returns (field, chars consumed, similarity)."""
    best = (None, 0, 0.0)
    t = text.upper()
    for key, variants in LABELS.items():
        for v in variants:
            n = len(v)
            for cut in (n - 1, n, n + 1):
                if cut <= 0 or cut > len(t):
                    continue
                sim = difflib.SequenceMatcher(None, _norm(t[:cut]), _norm(v)).ratio()
                if sim > best[2]:
                    best = (key, cut, sim)
    return best if best[2] >= 0.8 else (None, 0, best[2])


def _strip_colon(s: str) -> str:
    return re.sub(r"^[\s:;.,=\-：]+", "", s).strip()


def snap(value: str, choices: list[str], cutoff: float = 0.6) -> str:
    m = difflib.get_close_matches(value.upper().strip(), choices, n=1, cutoff=cutoff)
    return m[0] if m else value.upper().strip()


def fix_nik(raw: str) -> str:
    return re.sub(r"\D", "", raw.replace(" ", "").translate(DIGIT_FIX))


ORDER = ["nik", "nama", "ttl", "jenis_kelamin", "alamat", "rt_rw", "kel_desa", "kecamatan", "agama",
         "status_perkawinan", "pekerjaan", "kewarganegaraan", "berlaku_hingga"]


def _columns(rows: list[list[Box]], photo_x: float) -> tuple[float, float]:
    """(left edge of the label column, x where values start). Values sit after the colon at a fixed x."""
    starts = [r[0].x0 for r in rows if r and r[0].x0 < photo_x]
    left = min(starts) if starts else 0.0
    vals = sorted(b.x0 for r in rows for b in r[1:] if b.x0 < photo_x)
    value_x = vals[len(vals) // 2] if vals else photo_x
    return left, value_x


def _split_at(row: list[Box], x: float, left_x: float) -> tuple[str, str]:
    """Text left / right of x. A box spanning x (label and value merged) is split by estimated char position."""
    lab, val = [], []
    for b in row:
        if b.x1 <= x:
            lab.append(b.text)
        elif b.x0 >= x - 0.15 * (x - left_x):  # value box that starts at the colon
            val.append(b.text)
        else:
            cut = round(len(b.text) * (x - b.x0) / max(b.x1 - b.x0, 1))
            lab.append(b.text[:cut])
            val.append(b.text[cut:])
    return " ".join(lab).strip(), " ".join(val).strip()


def extract_fields(rows: list[list[Box]], photo_x: float) -> tuple[dict, dict, dict]:
    fields: dict[str, str] = {}
    conf: dict[str, float] = {}
    header: dict[str, str] = {}
    pending: str | None = None  # label found with no value on the same row (value wrapped to next row)
    last: str | None = None  # last label seen, for assigning unreadable labels by their fixed order
    rows = [[b for b in row if b.x0 < photo_x] for row in rows]  # ignore photo, place/date of issue
    rows = [r for r in rows if r]
    left_x, value_x = _columns(rows, photo_x)
    indent = 0.4 * (value_x - left_x)  # RT/RW, Kel/Desa, Kecamatan are indented but still well left of values
    for row in rows:
        text = " ".join(b.text for b in row)
        score = min(b.score for b in row)
        up = text.upper()
        if up.startswith("PROVINSI"):
            header["provinsi"] = up.removeprefix("PROVINSI").strip()
            continue
        if re.match(r"^(KABUPATEN|KOTA|JAKARTA)", up) and last is None:
            header["kabupaten_kota"] = up.strip()
            continue
        key, used, sim = _label_match(text)
        if key is not None:
            rest = _strip_colon(text[used:])
        elif last is not None and row[0].x0 < left_x + indent and last != ORDER[-1]:
            # Label too blurred to read, but it is in the label column: it must be the next one in order.
            key, sim = ORDER[ORDER.index(last) + 1], 0.5
            rest = _strip_colon(_split_at(row, value_x, left_x)[1])
        else:
            if pending and text.strip():
                fields[pending], conf[pending] = _strip_colon(text), score
                pending = None
            elif fields.get("alamat") and "rt_rw" not in fields and not re.search(r"\d{3}\s*/\s*\d{3}", text):
                fields["alamat"] += " " + text.strip()  # multi-line address
            continue
        if key in ORDER:
            last = key
        # "Jenis Kelamin : PEREMPUAN Gol. Darah : O" sits on one row
        if key == "jenis_kelamin":
            m = re.search(r"(?i)\bgo[lk]\.?\s*d\S*\s*[:;]?\s*(\S*)", rest)
            if m:
                fields["gol_darah"], conf["gol_darah"] = m.group(1) or "-", score
                rest = rest[:m.start()].strip()
        if rest:
            fields[key], conf[key] = rest, score * sim
            pending = None
        else:
            pending = key
    return fields, conf, header


def normalize(fields: dict) -> dict:
    f = dict(fields)
    if "nik" in f:
        f["nik"] = fix_nik(f["nik"])
    if f.get("kewarganegaraan"):  # a leaked label tail ("N WN") must not hide the value: it is one word
        f["kewarganegaraan"] = f["kewarganegaraan"].split()[-1]
    for key, choices in ENUMS.items():
        if f.get(key):
            f[key] = snap(f[key], choices)
    if f.get("pekerjaan"):
        f["pekerjaan"] = snap(f["pekerjaan"], PEKERJAAN, 0.85)
    if f.get("rt_rw"):
        d = re.sub(r"\D", "", f["rt_rw"].translate(DIGIT_FIX))
        f["rt_rw"] = f"{d[:3]}/{d[3:6]}" if len(d) >= 6 else f["rt_rw"]
    if f.get("ttl"):
        m = re.match(r"(.*?)[,.]?\s*(\S{2})\W?(\S{2})\W?(\S{4})\s*$", f["ttl"])
        if m:
            dd, mm, yyyy = (fix_nik(x) for x in m.group(2, 3, 4))
            f["tempat_lahir"] = m.group(1).strip(" ,.").upper()
            f["tanggal_lahir"] = f"{dd}-{mm}-{yyyy}"
    if f.get("berlaku_hingga"):  # only a date or SEUMUR HIDUP is valid; drops stray signature strokes
        m = re.search(r"(\S{2})-(\S{2})-(\S{4})", f["berlaku_hingga"])
        f["berlaku_hingga"] = "-".join(fix_nik(x) for x in m.groups()) if m else snap(f["berlaku_hingga"], ["SEUMUR HIDUP"], 0.5)
    for k in ("nama", "alamat", "kel_desa", "kecamatan", "pekerjaan", "berlaku_hingga"):
        if f.get(k):
            f[k] = re.sub(r"\s+", " ", f[k]).upper().strip()
    return f


# ---------------------------------------------------------------- area names (Kepmendagri codes)

_WILAYAH: dict | None = None


def wilayah() -> dict:
    global _WILAYAH
    if _WILAYAH is None:
        import gzip
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parent.parent / "data" / "wilayah.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            _WILAYAH = json.load(fh)
    return _WILAYAH


def _kab_core(name: str) -> str:
    return re.sub(r"^(KABUPATEN|KAB\.?|KOTA ADMINISTRASI|KOTA ADM\.?|KOTA)\s+", "", name.upper()).strip()


def fix_area_names(f: dict) -> None:
    """Correct OCR misspellings of kecamatan and kel/desa against the official names.

    NIK digits 1-4 give the kabupaten/kota and 5-6 the kecamatan where the NIK was first issued. People move and
    areas get split or renamed, so the printed name is only snapped when it is already close (OCR misreads),
    never replaced by whatever the code says today."""
    w = wilayah()
    nik = f.get("nik") or ""
    kabs = {nik[:4]} if len(nik) == 16 and nik[:4] in w["kabupaten"] else set()
    if f.get("kabupaten_kota"):  # the header names the current kabupaten/kota, which may differ from the NIK
        head = _norm(_kab_core(f["kabupaten_kota"]))
        kabs |= {c for c, n in w["kabupaten"].items()
                 if c[:2] == nik[:2] and difflib.SequenceMatcher(None, _norm(_kab_core(n)), head).ratio() >= 0.85}
    if not kabs:
        return
    kecs = {c: n for c, n in w["kecamatan"].items() if c[:4] in kabs}
    if f.get("kecamatan"):
        f["kecamatan"] = snap(f["kecamatan"], sorted(set(kecs.values())), 0.8)
    if f.get("tempat_lahir"):  # usually a city/regency name; villages are left as printed
        cities = {_kab_core(n) for n in w["kabupaten"].values()} | {"JAKARTA"}
        f["tempat_lahir"] = snap(f["tempat_lahir"], sorted(cities), 0.85)
    if f.get("kel_desa"):
        codes = [c for c, n in kecs.items() if n == f.get("kecamatan")] or list(kecs)
        names = sorted({k for c in codes for k in w["kelurahan"].get(c, [])})
        f["kel_desa"] = snap(f["kel_desa"], names, 0.8)


# ---------------------------------------------------------------- NIK checks

def fill_from_nik(f: dict) -> list[str]:
    """When a printed value is unreadable but the NIK passes its checks, the NIK itself encodes it."""
    nik = f.get("nik") or ""
    if len(nik) != 16 or nik[:2] not in PROVINCES:
        return []
    notes = []
    dd, mm, yy = int(nik[6:8]), nik[8:10], nik[10:12]
    day = dd - 40 if dd > 40 else dd
    if not (1 <= day <= 31 and 1 <= int(mm) <= 12):
        return []
    tgl = f.get("tanggal_lahir") or ""
    if not re.fullmatch(r"\d{2}-\d{2}-(19|20)\d{2}", tgl):
        century = "19" if re.search(r"-1\d*$", tgl) or not tgl else "20"
        f["tanggal_lahir"] = f"{day:02d}-{mm}-{century}{yy}"
        notes.append("tanggal_lahir unreadable, taken from NIK")
    prov = PROVINCES[nik[:2]]
    if f.get("provinsi") and _norm(f["provinsi"]) == _norm(prov):
        f["provinsi"] = prov  # restore spaces lost by OCR ("DKIJAKARTA")
    return notes


def check_nik(f: dict, header: dict) -> list[str]:
    issues = []
    nik = f.get("nik") or ""
    if len(nik) != 16:
        return [f"NIK has {len(nik)} digits, expected 16"]
    prov = PROVINCES.get(nik[:2])
    if prov is None:
        issues.append(f"NIK province code {nik[:2]} does not exist")
    elif header.get("provinsi") and difflib.SequenceMatcher(None, prov, header["provinsi"]).ratio() < 0.7:
        # NIKs issued before a province split keep their old code (e.g. Papua 2022).
        issues.append(f"NIK province {nik[:2]} ({prov}) differs from card header '{header['provinsi']}'")
    dd, mm, yy = int(nik[6:8]), int(nik[8:10]), nik[10:12]
    female = dd > 40
    day = dd - 40 if female else dd
    if not (1 <= day <= 31 and 1 <= mm <= 12):
        issues.append(f"NIK birth date segment {nik[6:12]} is not a valid date")
    if nik[12:] == "0000":
        issues.append("NIK sequence number is 0000")
    tgl = f.get("tanggal_lahir")
    if tgl and re.fullmatch(r"\d{2}-\d{2}-\d{4}", tgl):
        d2, m2, y2 = tgl.split("-")
        if (int(d2), int(m2), y2[2:]) != (day, mm, yy):
            issues.append(f"birth date {tgl} does not match NIK ({day:02d}-{mm:02d}-..{yy})")
    jk = f.get("jenis_kelamin")
    if jk in ("LAKI-LAKI", "PEREMPUAN") and (jk == "PEREMPUAN") != female:
        issues.append(f"gender {jk} does not match NIK (day {dd} means {'female' if female else 'male'})")
    return issues


def read_blood_type(card: np.ndarray, boxes: list[Box]) -> str | None:
    """A lone 'O'/'A'/'B' is often missed by the text detector: recognize the area right of the label directly."""
    label = next((b for b in boxes if "DARAH" in b.text.upper()), None)
    if label is None:
        return None
    pad = 0.15 * label.h
    y0, y1 = int(max(0, label.y0 - pad)), int(min(card.shape[0], label.y1 + pad))
    for width in (2.0, 3.0):  # wider crops pull in noise and lower recognition confidence
        x0, x1 = int(label.x1), int(min(card.shape[1], label.x1 + width * label.h))
        crop = card[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        out = engine()(crop, use_det=False, use_cls=False, use_rec=True)
        txt = re.sub(r"[^A-Z0-9+\-]", "", "".join(out.txts or ()).upper()).replace("0", "O")
        if txt in ENUMS["gol_darah"]:
            return txt
    return None


# ---------------------------------------------------------------- entry point

_ENGINE: RapidOCR | None = None


def engine() -> RapidOCR:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = RapidOCR(params={"Global.log_level": "error"})
    return _ENGINE


def zoom_small_card(img: np.ndarray, boxes: list[Box]) -> np.ndarray | None:
    """Low-resolution photos (card only a few hundred px wide) have text ~6 px tall, below what the detector
    reads well. Crop around the text that was found and upscale so lines are ~30 px tall."""
    if len(boxes) < 3:
        return None
    hs = sorted(b.h for b in boxes)
    med = hs[len(hs) // 2]
    if med >= 20:
        return None
    x0, y0 = min(b.x0 for b in boxes), min(b.y0 for b in boxes)
    x1, y1 = max(b.x1 for b in boxes), max(b.y1 for b in boxes)
    mx, my = 0.15 * (x1 - x0), 0.25 * (y1 - y0)
    H, W = img.shape[:2]
    crop = img[int(max(0, y0 - my)):int(min(H, y1 + my)), int(max(0, x0 - mx)):int(min(W, x1 + mx))]
    f = min(4.0, 40 / max(med, 1))
    return cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)


def read_ktp(path: str) -> Result:
    r = Result()
    t0 = time.perf_counter()
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    card, r.rectified = rectify(img)
    t1 = time.perf_counter()
    boxes = ocr_boxes(engine(), card)
    if _label_count(boxes) < 3:  # upside-down photo: rotate the whole card and try again
        flipped = cv2.rotate(card, cv2.ROTATE_180)
        boxes2 = ocr_boxes(engine(), flipped)
        if _label_count(boxes2) > _label_count(boxes):
            card, boxes = flipped, boxes2
    if not r.rectified:
        zoomed = zoom_small_card(card, boxes)
        if zoomed is not None:
            zboxes = ocr_boxes(engine(), zoomed)
            if _label_count(zboxes) >= _label_count(boxes):  # text is tiny: prefer the zoomed read on ties
                card, boxes = zoomed, zboxes
                r.issues.append("card is very small in the photo: names and addresses may be misread, retake closer")
    t2 = time.perf_counter()
    px = photo_column_x(boxes, card.shape[1])
    # Drop the photo column before grouping: its tall boxes would merge neighbouring rows.
    # The place of issue under the photo repeats the header's city name; drop it even if it reaches left of px.
    top = sorted(boxes, key=lambda b: b.y0)[:3]
    issue_place = [b for b in boxes if b not in top and b.y0 > top[-1].y1 and any(
        difflib.SequenceMatcher(None, _norm(b.text), _norm(t.text)).ratio() > 0.85 and len(_norm(t.text)) > 4
        and not _norm(t.text).startswith("PROVINSI") for t in top)]
    keep = [b for b in boxes if b.x0 < px and b not in issue_place]
    raw, conf, header = extract_fields(group_rows(keep), px)
    if not raw.get("gol_darah") or raw["gol_darah"] in ("-", ":"):
        raw["gol_darah"] = read_blood_type(card, boxes) or raw.get("gol_darah") or "-"
    r.fields = {**header, **normalize(raw)}
    r.confidence = {k: round(v, 3) for k, v in conf.items()}
    r.issues += check_nik(r.fields, header)
    r.issues += fill_from_nik(r.fields)
    fix_area_names(r.fields)
    missing = [k for k in ("nik", "nama", "ttl", "jenis_kelamin", "alamat") if not r.fields.get(k)]
    r.issues += [f"field not found: {k}" for k in missing]
    r.timing_ms = {"rectify": round((t1 - t0) * 1e3, 1), "ocr": round((t2 - t1) * 1e3, 1),
                   "total": round((time.perf_counter() - t0) * 1e3, 1)}
    return r


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        res = read_ktp(p)
        print(json.dumps({"file": p, **res.__dict__}, indent=2, ensure_ascii=False))
