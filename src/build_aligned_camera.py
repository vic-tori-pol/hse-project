"""Выравнивание домена камеры: подлинные кадры обрезаются по полигону документа."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from PIL import Image

from build_index import DSU, doc_key

SIZE = 448
QUALITY = 90

FRAME_RE = re.compile(r"_frame_\d+$")


def video_id(stem: str) -> str:
    """'alb_id_09_frame_000001' -> 'alb_id_09'.

    Один кадр — не документ: в одном видео их десятки, и если держать
    группой кадр, то «разбиение по документу» вырождается в случайное
    разбиение по кадрам, а соседние кадры одного видео попадают
    и в обучение, и в тест.
    """
    return FRAME_RE.sub("", stem)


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
    ap.add_argument("--clips", default="data/clips_subset")
    ap.add_argument("--out", default="data/aligned_camera")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--quality", type=int, default=QUALITY)
    args = ap.parse_args()

    root = Path(args.clips)
    out = Path(args.out)
    rows = []
    lineage = DSU()
    skipped = 0

    for label_name in ("reals", "fakes"):
        img_dir = root / "clips" / "Images" / label_name
        ann_dir = root / "clips" / "annotations" / label_name
        if not img_dir.is_dir():
            continue
        for src in sorted(img_dir.glob("*.jpg")):
            stem = src.stem.replace("_extracted", "")
            ann = ann_dir / f"{stem}_info.json"
            if not ann.is_file():
                skipped += 1
                continue
            metadata = json.loads(ann.read_text(encoding="utf-8"))
            quad = next((region for region in metadata.get("regions", [])
                         if region.get("region_attributes", {}).get("field_name") == "doc_quad"), None)
            if quad is None:
                skipped += 1
                continue
            video = video_id(stem)
            primary = metadata.get("src") if label_name == "fakes" else f"{video}.jpg"
            secondary = metadata.get("second_src")
            primary_key = doc_key(primary or "")
            secondary_key = doc_key(secondary or "")
            if not primary_key or (secondary not in (None, "", "None") and not secondary_key):
                raise ValueError(f"Некорректный исходник в {ann}")
            lineage.union(video, primary_key)
            if secondary_key:
                lineage.union(video, secondary_key)
            dst = out / label_name / src.name
            with Image.open(src) as im:
                im = crop_quad(im.convert("RGB"), quad)
                im = im.resize((args.size, args.size), Image.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, format="JPEG", quality=args.quality)
            rows.append({"path": str(dst), "label": 0 if label_name == "reals" else 1,
                         "label_name": label_name,
                         "frame_id": stem,
                         "doc_id": video,
                         "src": primary, "second_src": secondary if secondary_key else "",
                         "country": stem.split("_")[0], "domain": "camera_aligned"})

    if not rows:
        raise SystemExit(f"Нет кадров с аннотацией doc_quad в {root}.")
    if skipped:
        print(f"[skip] кадров без doc_quad: {skipped}")
    canonical = {}
    for key in sorted(lineage.parent):
        canonical.setdefault(lineage.find(key), key)
    for row in rows:
        row["group_id"] = canonical[lineage.find(row["doc_id"])]
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_real = sum(r["label"] == 0 for r in rows)
    n_vid = len({r["doc_id"] for r in rows})
    n_grp = len({r["group_id"] for r in rows})
    print(f"[ok] {len(rows)} кадров ({n_real} подлинных, {len(rows)-n_real} поддельных), "
          f"{n_vid} видео, {n_grp} компонент связности -> {out}")


if __name__ == "__main__":
    main()
