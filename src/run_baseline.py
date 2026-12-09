"""Baseline-модель на классических признаках и оценка по протоколам."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import features  # noqa: E402
import splits  # noqa: E402
from metrics import (append_metrics, compute_metrics, pick_threshold,  # noqa: E402
                    reset_metrics)

SEED = 42


def build_features(rows: list[dict], cache: Path, n_jobs: int = 8) -> np.ndarray:
    paths = [r["path"] for r in rows]
    fingerprint = hashlib.sha256(Path(features.__file__).read_bytes())
    for path in paths:
        stat = Path(path).stat()
        fingerprint.update(f"{Path(path).resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    key = fingerprint.hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if "fingerprint" in data and data["fingerprint"].item() == key:
                print(f"[cache] признаки из {cache}")
                return data["X"]
    print(f"[feat] извлекаю {len(paths)} признаковых векторов ({n_jobs} потоков)…", flush=True)
    X = Parallel(n_jobs=n_jobs, verbose=5)(delayed(features.extract)(p) for p in paths)
    X = np.asarray(X, dtype=np.float32)
    np.savez_compressed(cache, X=X, fingerprint=key)
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    reset_metrics(out / "metrics.csv")
    rows = splits.load_index(args.index)
    for r in rows:
        r["label"] = int(r["label"])
    X = build_features(rows, out / "features.npz", args.n_jobs)
    y = np.array([r["label"] for r in rows])

    holdout = ["fin", "grc", "lva"]
    protocols = {
        "P1_random": splits.random_split(rows, seed=args.seed),
        "P2_group_doc": splits.group_split(rows, seed=args.seed),
        "P3_loco_3countries": splits.loco_split(rows, holdout, seed=args.seed),
    }

    summary = {}
    for name, (tr, va, te) in protocols.items():
        leak = splits.leakage_report(rows, tr, te)
        Xtr, ytr = X[tr], y[tr]
        Xva, yva = X[va], y[va]
        Xte, yte = X[te], y[te]

        clf = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=args.seed)
        clf.fit(Xtr, ytr)
        p_va = clf.predict_proba(Xva)[:, 1]
        p_te = clf.predict_proba(Xte)[:, 1]

        thr = pick_threshold(yva, p_va)
        m = compute_metrics(yte, p_te, thr)
        append_metrics(out / "metrics.csv", {
            "experiment": "E2_baseline", "model": "HistGradientBoosting(ELA+noise+LBP+JPEG)",
            "protocol": name, "seed": args.seed, "threshold": float(thr),
            "n_test": m["n_test"], "balance": round(m["balance"], 4),
            **{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
            "note": f"утечка исходников в train: {splits.format_leak(leak)}",
        })
        summary[name] = {**{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
                          "leak_rate": (None if leak["leak_rate"] is None
                                        else round(leak["leak_rate"], 4)),
                          "threshold": float(thr),
                          "confusion": m["_confusion"]}
        print(f"[{name}] AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
              f"FNR@1%FPR={m['fnr_at_fpr_1pct']:.3f} "
              f"(утечка {splits.format_leak(leak)})", flush=True)

        np.save(out / f"probs_{name}.npy", p_te)
        np.save(out / f"ytest_{name}.npy", yte)

        if name == "P2_group_doc":
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xtr), ytr)
            p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
            m_lr = compute_metrics(yte, p_lr, pick_threshold(yva, lr.predict_proba(sc.transform(Xva))[:, 1]))
            append_metrics(out / "metrics.csv", {
                "experiment": "E2_control_logreg", "model": "LogReg(standardized features)",
                "protocol": name, "seed": args.seed, "threshold": "",
                "n_test": m_lr["n_test"], "balance": round(m_lr["balance"], 4),
                **{k: round(float(v), 5) for k, v in m_lr.items() if isinstance(v, float)},
                "note": "контрольная простая модель на ручных признаках",
            })
            print(f"[control logreg] AUC={m_lr['roc_auc']:.4f}")

    # важность признаков на честном разбиении
    tr, va, te = protocols["P2_group_doc"]
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                         random_state=args.seed).fit(X[tr], y[tr])
    perm = permutation_importance(clf, X[te], y[te], n_repeats=5, random_state=args.seed,
                                  scoring="roc_auc", n_jobs=args.n_jobs)
    imp = sorted(zip(perm.importances_mean, range(X.shape[1])), reverse=True)
    names = ([f"ELA_q{q}_{s}" for q in features.ELA_QUALITIES
              for s in ("mean", "std", "max", "p99", "p95")] +
             ["noise_var", "noise_std", "noise_corr", "noise_hp_abs"] +
             [f"lbp_{i}" for i in range(10)] +
             ["jpeg_qtable", "blockiness", "lap_var"] +
             ["b_mean", "b_std", "g_mean", "g_std", "r_mean", "r_std", "edges", "gray_std"])
    with (out / "feature_importance.csv").open("w", encoding="utf-8") as f:
        f.write("feature,importance\n")
        for v, i in imp:
            f.write(f"{names[i]},{v:.6f}\n")
    (out / "baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] метрики -> {out/'metrics.csv'}")


if __name__ == "__main__":
    main()
