"""Выравнивание домена камеры: подлинные кадры обрезаются по полигону документа."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

SIZE = 448
QUALITY = 90


def crop_quad(img: Image.Image, quad: dict, margin: float = 0.02) -> Image.Image:
    xs = quad["shape_attributes"]["all_points_x"]
    ys = quad["shape_attributes"]["all_points_y"]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    box = (max(0, int(x0 - dx)), max(0, int(y0 - dy)),
           min(img.width, int(x1 + dx)), min(img.height, int(y1 + dy)))
    return img.crop(box)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="данные/clips_subset")
    ap.add_argument("--out", default="данные/aligned_camera")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--quality", type=int, default=QUALITY)
    args = ap.parse_args()

    root = Path(args.clips)
    out = Path(args.out)
    rows = []

    for label_name in ("reals", "fakes"):
        img_dir = root / "clips" / "Images" / label_name
        ann_dir = root / "clips" / "annotations" / label_name
        if not img_dir.is_dir():
            continue
        for src in sorted(img_dir.glob("*.jpg")):
            stem = src.stem.replace("_extracted", "")
            ann = ann_dir / f"{stem}_info.json"
            dst = out / label_name / src.name
            with Image.open(src) as im:
                im = im.convert("RGB")
                if ann.exists():
                    try:
                        d = json.loads(ann.read_text(encoding="utf-8"))
                        regions = d.get("regions") or []
                        quad = next((r for r in regions
                                     if r.get("region_attributes", {}).get("field_name") == "doc_quad"), None)
                        if quad:
                            im = crop_quad(im, quad)
                    except Exception:  # noqa: BLE001
                        pass
                im = im.resize((args.size, args.size), Image.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, format="JPEG", quality=args.quality)
            rows.append({"path": str(dst), "label": 0 if label_name == "reals" else 1,
                         "label_name": label_name,
                         "doc_id": stem, "country": stem.split("_")[0], "domain": "camera_aligned"})

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_real = sum(r["label"] == 0 for r in rows)
    print(f"[ok] {len(rows)} кадров ({n_real} подлинных, {len(rows)-n_real} поддельных) -> {out}")


if __name__ == "__main__":
    main()
