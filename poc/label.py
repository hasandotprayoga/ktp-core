"""Draft ground truth: run the extractor on each image without a .json and save its output for you to correct.

Usage: uv run poc/label.py samples/
Then open each samples/<name>.json, fix every wrong value BY HAND against the card, and run evaluate.py.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from evaluate import FIELDS  # noqa: E402
from ktp import read_ktp  # noqa: E402

for img in sorted(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "samples").iterdir()):
    if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or img.with_suffix(".json").exists():
        continue
    r = read_ktp(str(img))
    draft = {f: r.fields.get(f) or "" for f in FIELDS}
    img.with_suffix(".json").write_text(json.dumps(draft, indent=1, ensure_ascii=False) + "\n")
    print(f"draft written: {img.with_suffix('.json').name} (verify every field by hand!)")
