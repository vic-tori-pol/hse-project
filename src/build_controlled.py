"""Артефакт-контролируемая версия данных: единый формат, качество и размер."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

SIZE = 448
QUALITY = 90


def convert(src: Path, dst: Path, size: int = SIZE, quality: int = QUALITY) -> int:
    with Image.open(src) as im:
        im = im.convert("RGB").resize((size, size), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=quality)
    return dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--clips", default="data/clips_subset/manifest.csv")
    ap.add_argument("--out", default="data/controlled")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--quality", type=int, default=QUALITY)
    args = ap.parse_args()

    out = Path(args.out)

    # --- шаблоны ---
    with open(args.index, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"Пустой индекс: {args.index}")
    man_rows = []
    for r in rows:
        src = Path(r["path"])
        dst = out / "templates" / r["label_name"] / src.name
        convert(src, dst, args.size, args.quality)
        man_rows.append({
            "path": str(dst), "label": r["label"], "label_name": r["label_name"],
            "country": r["country"], "doctype": r.get("doctype", ""), "ctype": r["ctype"],
            "src": r["src"], "second_src": r["second_src"], "field": r.get("field", ""),
            "doc_id": r["doc_id"], "group_id": r["group_id"], "domain": "templates",
        })
    with (out / "manifest_templates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(man_rows[0].keys()))
        w.writeheader()
        w.writerows(man_rows)
    print(f"[templates] {len(man_rows)} -> {out/'templates'}")

    # --- кадры камеры ---
    if Path(args.clips).exists():
        with open(args.clips, newline="", encoding="utf-8") as f:
            crows = list(csv.DictReader(f))
        if not crows:
            raise SystemExit(f"Пустой манифест: {args.clips}")
        cm = []
        for r in crows:
            src = Path(r["path"])
            dst = out / "clips" / r["label_name"] / src.name
            convert(src, dst, args.size, args.quality)
            cm.append({
                "path": str(dst), "label": r["label"], "label_name": r["label_name"],
                "country": r["country"], "doc_id": r["doc_id"], "domain": "camera",
                "group_id": r.get("group_id") or r["doc_id"],
                "src": r.get("src", ""), "second_src": r.get("second_src", ""),
            })
        with (out / "manifest_clips.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cm[0].keys()))
            w.writeheader()
            w.writerows(cm)
        print(f"[clips] {len(cm)} -> {out/'clips'}")


if __name__ == "__main__":
    main()
