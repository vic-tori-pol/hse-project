"""Метрики качества и подбор порога классификации."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

METRICS_HEADER = [
    "experiment", "model", "protocol", "seed", "threshold",
    "n_test", "balance",
    "roc_auc", "pr_auc", "f1", "eer", "fnr_at_fpr_1pct", "fpr_at_fnr_10pct",
    "accuracy", "note",
]


def pick_threshold(y_val: np.ndarray, prob_val: np.ndarray,
                   target_fpr: float = 0.01) -> float:
    """Порог по максимуму F1 среди порогов, дающих FPR не выше target_fpr.

    Пороги, где FPR выше ограничения, отбрасываются: это требование
    экспертного режима. При этом перебираются все более «мягкие» пороги
    (с меньшим FPR), а не только самый правый допустимый, иначе на данных
    с идеальным разделением выбирался бы крайний порог и полнота падала
    до нуля.
    """
    fpr, tpr, thr = roc_curve(y_val, prob_val)
    feasible = np.where(fpr <= target_fpr)[0]
    if len(feasible) == 0:
        best = np.argmax([f1_score(y_val, (prob_val >= t).astype(int), zero_division=0)
                          for t in thr])
        return float(thr[best])
    last = int(feasible[-1])
    candidates = thr[:last + 1]
    scores = [f1_score(y_val, (prob_val >= t).astype(int), zero_division=0) for t in candidates]
    best_f1 = max(scores)
    # среди равных по F1 берём самый мягкий порог (полнота важнее при том же FPR);
    # массив порогов убывает, поэтому это последнее вхождение максимума
    idx = len(scores) - 1 - scores[::-1].index(best_f1)
    return float(candidates[idx])


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    pred = (prob >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true, prob)
    fnr = 1 - tpr
    eer_idx = int(np.argmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

    fnr_at_1 = float(fnr[np.where(fpr <= 0.01)[0][-1]]) if np.any(fpr <= 0.01) else float("nan")
    fpr_at_10 = float(fpr[np.where(fnr <= 0.10)[0][-1]]) if np.any(fnr <= 0.10) else float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n_test": int(len(y_true)),
        "balance": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "eer": eer,
        "fnr_at_fpr_1pct": fnr_at_1,
        "fpr_at_fnr_10pct": fpr_at_10,
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "_confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }


def append_metrics(path: str | Path, row: dict) -> None:
    """Дописывает строку метрик в единый CSV (источник истины для отчёта)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in METRICS_HEADER})


def reset_metrics(path: str | Path) -> None:
    """Очищает файл метрик перед прогоном: иначе повторные запуски дублируют строки."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def dedupe_metrics(path: str | Path) -> None:
    """Оставляет последнюю строку для каждой тройки (эксперимент, модель, протокол)."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    fields = list(rows[0].keys())
    last = {}
    for i, r in enumerate(rows):
        key = (r.get("experiment", ""), r.get("model", ""), r.get("protocol", ""))
        last[key] = i
    keep = sorted(last.values())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in keep:
            w.writerow(rows[i])
