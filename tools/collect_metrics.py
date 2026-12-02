"""Сборка единого файла метрик по всем прогонам: results/metrics_all.csv.

Запуск:
    python tools/collect_metrics.py --out results/metrics_all.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RUNS = [
    ("baseline_raw", "results/metrics.csv"),
    ("baseline_controlled", "results_controlled/metrics.csv"),
    ("baseline_camera", "results_camera/metrics.csv"),
    ("cnn_8ep_controlled", "results_cnn_long/metrics.csv"),
    ("cnn_3ep_controlled", "results_cnn_3ep_controlled/metrics.csv"),
    ("cnn_3ep_raw", "results_cnn_3ep_raw/metrics.csv"),
    ("cnn_8ep_raw", "results_cnn_8ep_raw/metrics.csv"),
    ("robustness", "results/metrics_robustness.csv"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/metrics_all.csv")
    args = ap.parse_args()

    rows = []
    for run, path in RUNS:
        p = Path(path)
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["run"] = run
                rows.append(r)

    fields = ["run", "experiment", "model", "protocol", "seed", "threshold",
              "n_test", "balance", "roc_auc", "pr_auc", "f1", "eer",
              "fnr_at_fpr_1pct", "fpr_at_fnr_10pct", "accuracy", "note"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"[ok] {out}: {len(rows)} строк, прогонов {len({r['run'] for r in rows})}")


if __name__ == "__main__":
    main()
