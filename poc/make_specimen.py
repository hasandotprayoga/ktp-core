"""Render plain, clearly-marked SPECIMEN cards with fake data, for smoke tests only.

They copy the text layout of a KTP (labels, field order, colon column) but not its design, emblem or
security features, and carry a large SPECIMEN watermark. Output goes to out/specimen/.
"""
import json
import pathlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path(__file__).resolve().parent.parent / "out" / "specimen"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

PEOPLE = [
    dict(nik="3278014507920003", nama="SITI CONTOH LESTARI", tempat_lahir="TASIKMALAYA", tanggal_lahir="05-07-1992",
         jenis_kelamin="PEREMPUAN", gol_darah="O", alamat="JL. CONTOH NO. 12", rt_rw="003/007",
         kel_desa="CONTOHSARI", kecamatan="CIHIDEUNG", agama="ISLAM", status_perkawinan="KAWIN",
         pekerjaan="KARYAWAN SWASTA", kewarganegaraan="WNI", berlaku_hingga="SEUMUR HIDUP",
         provinsi="JAWA BARAT", kabupaten_kota="KOTA TASIKMALAYA"),
    dict(nik="3174061203850011", nama="BUDI SPESIMEN", tempat_lahir="JAKARTA", tanggal_lahir="12-03-1985",
         jenis_kelamin="LAKI-LAKI", gol_darah="AB", alamat="JL. UJI COBA RAYA BLOK C2", rt_rw="011/002",
         kel_desa="CONTOH BARU", kecamatan="PASAR MINGGU", agama="KRISTEN", status_perkawinan="BELUM KAWIN",
         pekerjaan="PELAJAR/MAHASISWA", kewarganegaraan="WNI", berlaku_hingga="SEUMUR HIDUP",
         provinsi="DKI JAKARTA", kabupaten_kota="JAKARTA SELATAN"),
]

ROWS = [("NIK", "nik"), ("Nama", "nama"), ("Tempat/Tgl Lahir", None), ("Jenis Kelamin", "jenis_kelamin"),
        ("Alamat", "alamat"), ("RT/RW", "rt_rw"), ("Kel/Desa", "kel_desa"), ("Kecamatan", "kecamatan"),
        ("Agama", "agama"), ("Status Perkawinan", "status_perkawinan"), ("Pekerjaan", "pekerjaan"),
        ("Kewarganegaraan", "kewarganegaraan"), ("Berlaku Hingga", "berlaku_hingga")]


def card(p: dict) -> Image.Image:
    W, H = 1280, 807
    im = Image.new("RGB", (W, H), (176, 214, 236))
    d = ImageDraw.Draw(im)
    f, fb, fh = ImageFont.truetype(FONT, 30), ImageFont.truetype(BOLD, 36), ImageFont.truetype(BOLD, 34)
    d.text((W // 2, 40), f"PROVINSI {p['provinsi']}", font=fh, fill="black", anchor="mt")
    d.text((W // 2, 84), p["kabupaten_kota"], font=fh, fill="black", anchor="mt")
    y = 150
    for label, key in ROWS:
        value = f"{p['tempat_lahir']}, {p['tanggal_lahir']}" if key is None else p[key]
        font = fb if key == "nik" else f
        d.text((50, y), label, font=font, fill="black")
        d.text((330, y), ":", font=font, fill="black")
        d.text((355, y), value, font=font, fill="black")
        if key == "jenis_kelamin":
            d.text((640, y), f"Gol. Darah : {p['gol_darah']}", font=f, fill="black")
        y += 46 if key != "nik" else 56
    d.rectangle((960, 170, 1220, 520), fill=(205, 205, 205), outline="black")
    d.text((1090, 345), "FOTO", font=fb, fill=(120, 120, 120), anchor="mm")
    d.text((1090, 560), p["kabupaten_kota"].replace("KOTA ", ""), font=f, fill="black", anchor="mt")
    d.text((1090, 600), "01-01-2020", font=f, fill="black", anchor="mt")
    mark = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(mark).text((W // 2, H // 2), "SPECIMEN", font=ImageFont.truetype(BOLD, 220),
                              fill=(220, 30, 30, 70), anchor="mm")
    return Image.alpha_composite(im.convert("RGBA"), mark.rotate(18, center=(W // 2, H // 2))).convert("RGB")


def photographed(im: Image.Image, seed: int) -> np.ndarray:
    """Simulate a phone photo: card on a table, perspective tilt, soft lighting, blur and JPEG noise."""
    rng = np.random.default_rng(seed)
    src = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    h, w = src.shape[:2]
    bg = np.full((1500, 2000, 3), (60, 70, 85), np.uint8)
    bg = cv2.add(bg, rng.integers(0, 25, bg.shape, dtype=np.uint8))
    j = lambda: rng.uniform(-60, 60)
    dst = np.float32([[360 + j(), 330 + j()], [1640 + j(), 300 + j()], [1700 + j(), 1150 + j()], [300 + j(), 1180 + j()]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    warped = cv2.warpPerspective(src, M, (2000, 1500))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (2000, 1500))
    out = np.where(mask[..., None] > 0, warped, bg)
    grad = np.linspace(0.85, 1.1, 2000)[None, :, None]
    out = np.clip(out * grad, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(PEOPLE, 1):
        flat = card(p)
        flat.save(OUT / f"specimen{i}-flat.jpg", quality=92)
        cv2.imwrite(str(OUT / f"specimen{i}-photo.jpg"), photographed(flat, i))
        label = {k: v for k, v in p.items()}
        for name in ("flat", "photo"):
            (OUT / f"specimen{i}-{name}.json").write_text(json.dumps(label, indent=1))
    print(OUT)
