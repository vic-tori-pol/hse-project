"""Индекс объектов SIDTD и карта утечек: подделка -> её исходники."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

FAKE_NAME_RE = re.compile(r"^(?P<country>[a-z]{3})_(?P<doctype>[a-z_]+?)_(?P<doc>\d+)_fake_(?P<tag>\d+)_(?P<idx>\d+)$")
REAL_NAME_RE = re.compile(r"^(?P<country>[a-z]{3})_(?P<doctype>[a-z_]+?)_(?P<doc>\d+)$")


class DSU:
    """Система непересекающихся множеств (компоненты связности)."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def doc_key(filename: str) -> str:
    """'alb_id_00.jpg' -> 'alb_id_00'; None, если это не имя исходного документа."""
    m = REAL_NAME_RE.match(Path(filename).stem)
    return f"{m.group('country')}_{m.group('doctype')}_{m.group('doc')}" if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/templates", help="папка с Images/ и Annotations/")
    ap.add_argument("--out", default="data/index.csv")
    ap.add_argument("--stats", default="data/index_stats.txt")
    args = ap.parse_args()

    root = Path(args.root)
    # архив templates.zip в разных версиях распаковывается то в data/templates/,
    # то в data/templates/templates/ — ищем Images/ на обоих уровнях, иначе пути
    # в index.csv зависят от того, как именно распаковали данные
    if not (root / "Images").is_dir() and (root / "templates" / "Images").is_dir():
        root = root / "templates"
    images, annots = root / "Images", root / "Annotations"

    rows: list[dict] = []
    dsu = DSU()

    # --- подлинные документы ---
    for p in sorted((images / "reals").glob("*.jpg")):
        m = REAL_NAME_RE.match(p.stem)
        if not m:
            continue
        key = f"{m.group('country')}_{m.group('doctype')}_{m.group('doc')}"
        dsu.find(key)
        rows.append({
            "path": str(p),
            "label": 0,
            "label_name": "reals",
            "country": m.group("country"),
            "doctype": m.group("doctype"),
            "ctype": "genuine",
            "src": f"{key}.jpg",
            "second_src": "",
            "field": "",
            "doc_id": key,
        })

    # --- подделки (метаданные из JSON) ---
    for p in sorted((images / "fakes").glob("*.jpg")):
        meta_path = annots / "fakes" / f"{p.stem}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = meta.get("src", "")
        second = meta.get("second_src", "")
        src_key = doc_key(src)
        second_key = doc_key(second) if second not in ("None", "", None) else ""
        fake_key = p.stem
        dsu.find(fake_key)
        if src_key:
            dsu.union(fake_key, src_key)
        if second_key:
            dsu.union(fake_key, second_key)
        country = src_key.split("_")[0] if src_key else p.stem.split("_")[0]
        doctype = "_".join(src_key.split("_")[1:-1]) if src_key else ""
        rows.append({
            "path": str(p),
            "label": 1,
            "label_name": "fakes",
            "country": country,
            "doctype": doctype,
            "ctype": meta.get("ctype", "unknown"),
            "src": src,
            "second_src": second if second not in ("None", "") else "",
            "field": meta.get("field", ""),
            "doc_id": fake_key,
        })

    # компонента связности для каждого объекта
    for r in rows:
        r["group_id"] = dsu.find(r["doc_id"])

    if not rows:
        raise SystemExit(f"Не найдено ни одного объекта в {root}. "
                         "Проверьте путь и наличие аннотаций Annotations/.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_real = sum(r["label"] == 0 for r in rows)
    n_fake = len(rows) - n_real
    groups = Counter(r["group_id"] for r in rows)
    multi = {g: c for g, c in groups.items() if c > 1}

    lines = [
        "E0. Инвентаризация шаблонов SIDTD",
        f"Подлинных шаблонов: {n_real}",
        f"Поддельных шаблонов: {n_fake}",
        f"Всего объектов: {len(rows)}",
        f"Баланс подделок: {n_fake / len(rows):.3f}",
        "",
        "Распределение по типу подделки:",
    ]
    for ctype, c in Counter(r["ctype"] for r in rows).most_common():
        lines.append(f"  {ctype}: {c}")
    lines += ["", "Распределение по странам (подлинные / поддельные):"]
    for country in sorted({r["country"] for r in rows}):
        cr = sum(r["country"] == country and r["label"] == 0 for r in rows)
        cf = sum(r["country"] == country and r["label"] == 1 for r in rows)
        lines.append(f"  {country}: {cr} / {cf}")
    lines += ["", "Чаще всего подменяемые поля (топ-10):"]
    for fld, c in Counter(r["field"] for r in rows if r["field"]).most_common(10):
        lines.append(f"  {fld}: {c}")
    lines += [
        "",
        f"Компонент связности (антиутечка): всего {len(groups)}, из них с >1 объектом: {len(multi)}",
        "  -> в любом разбиении все объекты одной компоненты должны быть в одной части",
    ]
    lines += ["", "Топ-10 самых крупных компонент (сколько объектов в одной «семье»):"]
    for g, c in sorted(multi.items(), key=lambda kv: -kv[1])[:10]:
        labels = Counter(r["label"] for r in rows if r["group_id"] == g)
        lines.append(f"  {g}: {c} объектов (реальных {labels.get(0, 0)}, подделок {labels.get(1, 0)})")

    stats = "\n".join(lines)
    Path(args.stats).write_text(stats, encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
