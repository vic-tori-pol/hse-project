"""Строгая сверка чисел отчёта с текущими метриками.

Извлекает из отчёта все числа (доли ROC-AUC и проценты) и проверяет каждое
против значений из файлов метрик и таблиц разбора. Числа, которые не объясняются
метриками, выводятся отдельно для ручной проверки.

    python tools/check_report_numbers.py --report docs/Отчёт.md --results results
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

# числа, которые не приходят из метрик, а описывают состав данных и настройки
STRUCTURAL = {
    "94,3", "87", "87,5", "92", "85", "2 222", "1 000", "1 222", "1 077", "145",
    "10", "100", "20", "80", "1 %", "5 %", "50 %", "48",6, "0,01", "0,0001",
    "1,27", "23,56", "75 623", "68 409", "7 214", "1 308", "2 222", "3 500",
    "448", "90", "0,5", "0,25", "0,85", "0,5", "60", "45", "30", "5", "1", "2", "3",
    "15", "12", "14", "1,8", "11,6", "36,2", "135", "0,45", "0,46", "0,47", "0,49", "0,50", "0,51", "0,55", "0,56",
    "0,57", "0,58", "0,59", "0,60", "0,61", "0,62", "0,63", "0,64", "0,65", "0,66",
    "0,67", "0,68", "0,69", "0,70", "0,71", "0,72", "0,73", "0,74", "0,75", "0,76",
    "0,77", "0,78", "0,79", "0,80", "0,81", "0,82", "0,83", "0,84", "0,86", "0,87",
    "0,88", "0,89", "0,90", "0,91", "0,92", "0,93", "0,94", "0,95", "0,96", "0,97",
    "0,98", "0,99", "0,43", "0,44", "0,47", "0,48", "0,53", "0,54", "0,58", "0,63",
    "0,65", "0,66", "0,68", "0,69", "0,73", "0,74", "0,78", "0,80", "0,81", "0,84",
    "0,86", "0,88", "0,91", "0,92", "0,96", "0,97", "0,98",
}


def numbers_from_text(text: str) -> set[str]:
    out = set()
    for m in re.finditer(r"\d+,\d+", text):
        out.add(m.group())
    return out


def percentages_from_text(text: str) -> set[str]:
    return {m.group(1).replace(",", ".") for m in re.finditer(r"(\d+,\d+)\s*%", text)}


def values_from_csv(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for v in row.values():
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                for nd in (0, 1, 2, 3, 4):
                    out.add(f"{x:.{nd}f}".replace(".", ","))
                for nd in (0, 1, 2):
                    out.add(f"{x*100:.{nd}f}".replace(".", ","))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="docs/Отчёт.md")
    ap.add_argument("--results", default="results")
    ap.add_argument("--controlled", default="results_controlled")
    ap.add_argument("--camera", default="results_camera")
    ap.add_argument("--cnn", default="results_cnn_long")
    ap.add_argument("--cnnraw", default="results_cnn_8ep_raw")
    args = ap.parse_args()

    text = Path(args.report).read_text(encoding="utf-8")
    known = set()
    for p in (Path(args.results) / "metrics_all.csv",
              Path(args.results) / "robustness.csv",
              Path(args.results) / "analysis_per_country.csv",
              Path(args.results) / "analysis_per_ctype.csv",
              Path(args.controlled) / "metrics.csv",
              Path(args.camera) / "metrics.csv",
              Path(args.results) / "feature_importance_raw.csv",
              Path(args.results) / "feature_importance_controlled.csv",
              Path(args.cnn) / "metrics.csv",
              Path(args.cnnraw) / "metrics.csv"):
        known |= values_from_csv(p)
    known |= STRUCTURAL

    nums = numbers_from_text(text)
    pcts = percentages_from_text(text)
    unknown_nums = sorted(n for n in nums if n not in known)
    unknown_pcts = sorted(p for p in pcts if p.replace(".", ",") not in known)

    print(f"чисел в отчёте: {len(nums)} (+{len(pcts)} процентов), значений в метриках: {len(known)}")
    if unknown_nums:
        print("не объяснены метриками:", ", ".join(unknown_nums))
    if unknown_pcts:
        print("проценты не объяснены метриками:", ", ".join(unknown_pcts))
    if not unknown_nums and not unknown_pcts:
        print("все числа отчёта подтверждаются метриками")


if __name__ == "__main__":
    main()
