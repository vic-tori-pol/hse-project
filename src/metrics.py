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

    Требует двух классов на валидации: по одному классу порог определить
    нельзя, и молчаливый возврат бесконечности даёт F1 = 0 на тесте
    (так и вышло в E6 при дообучении на кадрах камеры).
    """
    y_val = np.asarray(y_val).astype(int)
    prob_val = np.asarray(prob_val).astype(float)
    if len(np.unique(y_val)) < 2:
        raise ValueError(
            "pick_threshold: на валидации один класс "
            f"(label={np.unique(y_val).tolist()}, n={len(y_val)}) — "
            "порог подобрать нельзя, нужна валидация с подделками и подлинными")

    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr должен быть в диапазоне [0, 1]")
    fpr, tpr, thr = roc_curve(y_val, prob_val, drop_intermediate=False)
    # Порог выше 1 сохраняет точку без срабатываний для вероятностей из [0, 1].
    # Если остальные пороги нарушают бюджет, эта точка остаётся допустимой.
    thr[0] = np.nextafter(1.0, np.inf)
    feasible = fpr <= target_fpr
    tp = tpr[feasible] * np.count_nonzero(y_val == 1)
    fp = fpr[feasible] * np.count_nonzero(y_val == 0)
    scores = 2 * tp / (np.count_nonzero(y_val == 1) + tp + fp)
    # среди равных по F1 берём самый мягкий порог (полнота важнее при том же FPR);
    # массив порогов убывает, поэтому это последнее вхождение максимума
    idx = len(scores) - 1 - int(np.argmax(scores[::-1]))
    return float(thr[feasible][idx])


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    pred = (prob >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true, prob, drop_intermediate=False)
    fnr = 1 - tpr
    eer_idx = int(np.argmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

    # roc_curve отдаёт fpr по возрастанию, поэтому fnr убывает:
    #   для FNR при FPR <= 1 % нужен последний допустимый индекс (самый большой FPR),
    #   для FPR при FNR <= 10 % — первый (самый маленький FPR).
    fnr_at_1 = float(fnr[np.where(fpr <= 0.01)[0][-1]]) if np.any(fpr <= 0.01) else float("nan")
    fpr_at_10 = float(fpr[np.where(tpr >= 0.90)[0][0]]) if np.any(tpr >= 0.90) else float("nan")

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
