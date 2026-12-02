"""Компактная демо-выборка для проверки репозитория без полного датасета."""
from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


def copy_small(src: Path, dst: Path, max_side: int = 800, quality: int = 80) -> None:
    """Копия с пережатием: демо-выборка должна весить десятки мегабайт, а не гигабайты."""
    from PIL import Image
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            k = max_side / max(w, h)
            im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=quality)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="data/templates/templates")
    ap.add_argument("--clips", default="data/clips_subset")
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--zip", default="data/demo_sample.zip")
    ap.add_argument("--n-templates", type=int, default=300)
    ap.add_argument("--n-clips", type=int, default=120)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "templates" / "Images" / "reals").mkdir(parents=True, exist_ok=True)
    (out / "templates" / "Images" / "fakes").mkdir(parents=True, exist_ok=True)
    (out / "clips" / "reals").mkdir(parents=True, exist_ok=True)
    (out / "clips" / "fakes").mkdir(parents=True, exist_ok=True)

    # --- шаблоны: поровну по странам ---
    rows = list(csv.DictReader(Path(args.index).open(encoding="utf-8")))
    per_country = defaultdict(lambda: {"reals": [], "fakes": []})
    for r in rows:
        per_country[r["country"]][r["label_name"]].append(r)
    quota = max(1, args.n_templates // 2 // max(1, len(per_country)))
    man = []
    for country, groups in sorted(per_country.items()):
        for label_name, items in groups.items():
            for r in items[:quota]:
                src = Path(r["path"])
                dst = out / "templates" / "Images" / label_name / src.name
                copy_small(src, dst)
                man.append({"path": str(dst), "label": r["label"], "label_name": label_name,
                            "country": country, "ctype": r["ctype"], "doc_id": r["doc_id"]})

    # --- кадры камеры ---
    cm = list(csv.DictReader((Path(args.clips) / "manifest.csv").open(encoding="utf-8")))
    quota_c = max(1, args.n_clips // 2 // max(1, len({r["country"] for r in cm})))
    per_country_clips = defaultdict(lambda: {"reals": [], "fakes": []})
    for r in cm:
        per_country_clips[r["country"]][r["label_name"]].append(r)
    cman = []
    for country, groups in sorted(per_country_clips.items()):
        for label_name, items in groups.items():
            for r in items[:quota_c]:
                src = Path(r["path"])
                dst = out / "clips" / label_name / src.name
                copy_small(src, dst)
                cman.append({"path": str(dst), "label": r["label"], "label_name": label_name,
                              "country": country, "doc_id": r["doc_id"]})

    # аннотации подделок: без них не построить индекс с картой утечек
    ann_src = Path(args.templates) / "Annotations" / "fakes"
    ann_dst = out / "templates" / "Annotations" / "fakes"
    n_ann = 0
    for r in man:
        if r["label_name"] != "fakes":
            continue
        src_ann = ann_src / f"{Path(r['path']).stem}.json"
        if src_ann.exists():
            ann_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_ann, ann_dst / src_ann.name)
            n_ann += 1
    print(f"[demo] аннотаций подделок скопировано: {n_ann}")

    with (out / "manifest_templates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    with (out / "manifest_clips.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cman[0].keys()))
        w.writeheader()
        w.writerows(cman)

    zp = Path(args.zip)
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out.parent))
    print(f"[ok] демо-выборка: {len(man)} шаблонов, {len(cman)} кадров; "
          f"архив {zp} — {zp.stat().st_size/1e6:.1f} МБ")


if __name__ == "__main__":
    main()
