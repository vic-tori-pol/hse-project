"""
Дополнительный разбор результатов: качество по странам и по типам подделок.

Используются сохранённые вероятности моделей (results/probs_*.npy) и пороги,
выбранные на валидации.

Запуск:
    python src/analysis_extra.py --index data/index.csv --results results \
        --cnn-results results_cnn_long --out results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import splits  # noqa: E402

HSE_BLUE = "#0F2D69"
HSE_RED = "#D2270B"


def thresholds_from_csv(path: Path) -> dict[str, float]:
    out = {}
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            thr = r.get("threshold", "")
            if not thr:
                continue
            if r["experiment"].startswith("E2") and r["protocol"] == "P2_group_doc":
                out["baseline"] = float(thr)
            if r["experiment"].startswith("E3") and r["protocol"] == "P2_group_doc":
                out["cnn"] = float(thr)
    return out


def per_country(rows, test_idx, prob, thr, label):
    res = []
    countries = sorted({rows[i]["country"] for i in test_idx})
    for c in countries:
        idx = [i for i in test_idx if rows[i]["country"] == c]
        y = np.array([rows[i]["label"] for i in idx])
        p = prob[[test_idx.index(i) for i in idx]]
        if len(set(y.tolist())) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y, p))
        pred = (p >= thr).astype(int)
        tpr = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
        fpr = float((pred[y == 0] == 1).mean()) if (y == 0).any() else float("nan")
        res.append({"model": label, "country": c, "n": len(idx), "roc_auc": round(auc, 4),
                    "recall_fakes": round(tpr, 4), "fpr_reals": round(fpr, 4)})
    return res


def per_ctype(rows, test_idx, prob, thr, label):
    res = []
    ctypes = sorted({rows[i].get("ctype", "") for i in test_idx if rows[i]["label"] == 1})
    for c in ctypes:
        idx = [i for i in test_idx if rows[i]["label"] == 1 and rows[i].get("ctype", "") == c]
        p = prob[[test_idx.index(i) for i in idx]]
        pred = (p >= thr).astype(int)
        res.append({"model": label, "ctype": c, "n": len(idx),
                    "recall": round(float(pred.mean()), 4),
                    "missed_share": round(float(1 - pred.mean()), 4)})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--cnn-results", default="results_cnn_long")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows = splits.load_index(args.index)
    for r in rows:
        r["label"] = int(r["label"])
    _, _, te = splits.group_split(rows, seed=args.seed)
    test_idx = list(te)

    pc_rows, ct_rows = [], []
    models = [
        ("baseline", Path(args.results) / "probs_P2_group_doc.npy"),
        ("cnn", Path(args.cnn_results) / "probs_cnn_P2_group_doc.npy"),
    ]
    for label, pfile in models:
        if not pfile.exists():
            print(f"[skip] нет файла {pfile}")
            continue
        prob = np.load(pfile)
        expected = np.array([rows[i]["label"] for i in test_idx])
        labels_file = pfile.with_name(pfile.name.replace("probs_", "ytest_", 1))
        if prob.shape != expected.shape or not np.array_equal(np.load(labels_file), expected):
            raise ValueError(f"Предсказания {pfile} не соответствуют разбиению индекса")
        t = thresholds_from_csv(pfile.parent / "metrics.csv").get(label)
        if t is None:
            raise ValueError(f"Нет порога P2 для {label} в {pfile.parent / 'metrics.csv'}")
        pc_rows += per_country(rows, test_idx, prob, t, label)
        ct_rows += per_ctype(rows, test_idx, prob, t, label)

    with (out / "analysis_per_country.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "country", "n", "roc_auc",
                                          "recall_fakes", "fpr_reals"])
        w.writeheader()
        w.writerows(pc_rows)
    with (out / "analysis_per_ctype.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "ctype", "n", "recall", "missed_share"])
        w.writeheader()
        w.writerows(ct_rows)

    print("=== качество по странам (P2, честное разбиение) ===")
    for r in pc_rows:
        print(f"  {r['model']:<9}{r['country']:<5} n={r['n']:<4} AUC={r['roc_auc']:.4f} "
              f"recall={r['recall_fakes']:.3f}")
    print("=== доля пропущенных подделок по типу ===")
    for r in ct_rows:
        print(f"  {r['model']:<9}{r['ctype']:<20} n={r['n']:<4} "
              f"пропущено {r['missed_share']:.1%}")

    # графики
    countries = [r["country"] for r in pc_rows if r["model"] == "baseline"]
    if countries:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, metric, title in ((axes[0], "roc_auc", "ROC-AUC по странам"),
                                   (axes[1], "recall_fakes", "Доля обнаруженных подделок")):
            labels = countries
            base = [r[metric] for r in pc_rows if r["model"] == "baseline"]
            cnn = [r[metric] for r in pc_rows if r["model"] == "cnn"]
            x = np.arange(len(labels))
            ax.bar(x - 0.2, base, 0.4, label="baseline", color=HSE_BLUE)
            if cnn:
                ax.bar(x + 0.2, cnn, 0.4, label="CNN", color=HSE_RED)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_title(title, fontsize=10)
            if metric == "roc_auc":
                ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "figures" / "fig_per_country.png")
        plt.close(fig)

    ctypes = [r["ctype"] for r in ct_rows if r["model"] == "baseline"]
    if ctypes:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        base = [r["missed_share"] for r in ct_rows if r["model"] == "baseline"]
        cnn = [r["missed_share"] for r in ct_rows if r["model"] == "cnn"]
        x = np.arange(len(ctypes))
        ax.bar(x - 0.2, base, 0.4, label="baseline", color=HSE_BLUE)
        if cnn:
            ax.bar(x + 0.2, cnn, 0.4, label="CNN", color=HSE_RED)
        ax.set_xticks(x)
        ax.set_xticklabels(["вклейка", "перерисовка"], fontsize=9)
        ax.set_ylabel("доля пропущенных подделок")
        ax.set_title("Пропуски по типу подделки (порог с валидации)", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "figures" / "fig_per_ctype.png")
        plt.close(fig)
    print(f"[ok] -> {out/'analysis_per_country.csv'}, {out/'analysis_per_ctype.csv'}")


if __name__ == "__main__":
    main()
