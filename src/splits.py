"""Протоколы разбиения данных и контроль утечек."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_index(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r.setdefault("group_id", r.get("doc_id", f"row_{i}"))
        r["group_id"] = r["group_id"] or f"row_{i}"
    return rows


def group_split(rows: list[dict], test_size: float = 0.25, val_size: float = 0.1,
                seed: int = 42) -> tuple[list[int], list[int], list[int]]:
    """Разбиение по компонентам связности: все объекты группы в одной части."""
    groups = sorted({r["group_id"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_test = int(round(test_size * n))
    n_val = int(round(val_size * n))
    test_g = set(groups[:n_test])
    val_g = set(groups[n_test:n_test + n_val])
    train_g = set(groups[n_test + n_val:])

    idx_train = [i for i, r in enumerate(rows) if r["group_id"] in train_g]
    idx_val = [i for i, r in enumerate(rows) if r["group_id"] in val_g]
    idx_test = [i for i, r in enumerate(rows) if r["group_id"] in test_g]
    return idx_train, idx_val, idx_test


def random_split(rows: list[dict], test_size: float = 0.25, val_size: float = 0.1,
                 seed: int = 42) -> tuple[list[int], list[int], list[int]]:
    """Наивное разбиение по изображениям — то, что даёт «красивые» метрики."""
    n = len(rows)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_test = int(round(test_size * n))
    n_val = int(round(val_size * n))
    return (sorted(idx[n_test + n_val:].tolist()),
            sorted(idx[n_test:n_test + n_val].tolist()),
            sorted(idx[:n_test].tolist()))


def loco_split(rows: list[dict], holdout_countries: list[str],
               val_size: float = 0.15, seed: int = 42) -> tuple[list[int], list[int], list[int]]:
    """Leave-one-country-out: указанные страны целиком в тест.

    Внутри оставшихся стран валидация выделяется по компонентам связности,
    чтобы исходники подделок не «протекали» между train и val.
    """
    test = [i for i, r in enumerate(rows) if r["country"] in holdout_countries]
    rest = [i for i, r in enumerate(rows) if r["country"] not in holdout_countries]

    groups = sorted({rows[i]["group_id"] for i in rest})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(val_size * len(groups))))
    val_g = set(groups[:n_val])
    val = [i for i in rest if rows[i]["group_id"] in val_g]
    train = [i for i in rest if rows[i]["group_id"] not in val_g]
    return sorted(train), sorted(val), sorted(test)


def leakage_report(rows: list[dict], train_idx: list[int], test_idx: list[int]) -> dict:
    """Сколько тестовых подделок имеют исходный документ в обучении."""
    train_src = {rows[i].get("src", "") for i in train_idx} | {rows[i].get("second_src", "") for i in train_idx
                                                    if rows[i].get("second_src", "")}
    fakes = [i for i in test_idx if rows[i]["label"] == "1"]
    leaked = [i for i in fakes if rows[i].get("src", "") in train_src]
    return {
        "n_test_fakes": len(fakes),
        "n_leaked": len(leaked),
        "leak_rate": len(leaked) / len(fakes) if fakes else 0.0,
    }


def check_groups_disjoint(rows: list[dict], train_idx: list[int], test_idx: list[int]) -> bool:
    g_tr = {rows[i]["group_id"] for i in train_idx}
    g_te = {rows[i]["group_id"] for i in test_idx}
    return not (g_tr & g_te)
