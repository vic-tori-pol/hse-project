"""Перенос модели с шаблонов на кадры камеры на готовом чекпоинте."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from metrics import append_metrics, compute_metrics, dedupe_metrics, pick_threshold  # noqa: E402
from train_cnn import make_model, predict, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="controlled")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4, help="0 для загрузки без дочерних процессов")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = make_model(ck.get("arch", "resnet18"), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    thr0 = float(ck.get("threshold", 0.5))

    with open(args.clips, newline="", encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    for r in crows:
        r["label"] = int(r["label"])
    cpaths = [r["path"] for r in crows]
    cy = np.array([r["label"] for r in crows])

    # делим по компонентам связности (подделка и её исходный документ вместе),
    # а не по кадрам: иначе кадры одного видео и подделка со своим исходником
    # попадают и в дообучение, и в тест, и 0,97 после дообучения завышены
    def group_of(r: dict) -> str:
        return r.get("group_id") or r["doc_id"]

    groups = sorted({group_of(r) for r in crows})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(groups)
    n_ft = max(1, int(0.2 * len(groups)))
    ft_all, test_groups = groups[:n_ft], set(groups[n_ft:])
    # внутри дообучения выделяем валидацию тоже по группам: порог обязан
    # подбираться на данных, которых модель не видела, и в манифесте кадры
    # идут подряд (сначала подлинные), поэтому «первые 20 % кадров» давали
    # валидацию из одного класса и порог inf
    n_val = max(1, int(round(0.2 * len(ft_all))))
    val_groups, train_groups = set(ft_all[:n_val]), set(ft_all[n_val:])
    ft_idx = [i for i, r in enumerate(crows) if group_of(r) in train_groups]
    val_idx = [i for i, r in enumerate(crows) if group_of(r) in val_groups]
    te_idx = [i for i, r in enumerate(crows) if group_of(r) in test_groups]
    for name, idx in (("дообучение", ft_idx), ("валидация", val_idx), ("тест", te_idx)):
        if len(np.unique(cy[idx])) != 2:
            raise SystemExit(f"Перенос на камеру: в части «{name}» нужны оба класса.")
    print(f"[data] дообучение: {len(ft_idx)} кадров ({len(train_groups)} групп), "
          f"валидация: {len(val_idx)} кадров ({len(val_groups)} групп, "
          f"баланс {cy[val_idx].mean():.2f}), "
          f"тест: {len(te_idx)} кадров ({len(test_groups)} групп, "
          f"баланс {cy[te_idx].mean():.2f})", flush=True)

    # --- P4: без дообучения ---
    p_te = predict(model, [cpaths[i] for i in te_idx], device, num_workers=args.num_workers)
    m = compute_metrics(cy[te_idx], p_te, thr0)
    append_metrics(out / "metrics.csv", {
        "experiment": "E6_transfer", "model": f"{args.label}_templates",
        "protocol": "P4_cross_domain", "seed": args.seed, "threshold": float(thr0),
        "n_test": m["n_test"], "balance": round(m["balance"], 4),
        **{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
        "note": "модель на шаблонах -> тест на кадрах камеры, без дообучения",
    })
    print(f"[P4_cross_domain] AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
          f"FNR@1%FPR={m['fnr_at_fpr_1pct']:.3f}", flush=True)
    np.save(out / "probs_transfer.npy", p_te)
    np.save(out / "ytest_transfer.npy", cy[te_idx])

    # --- P5: после дообучения ---
    train(model, [cpaths[i] for i in ft_idx], cy[ft_idx].tolist(), args.epochs,
          args.seed, device, args.batch, lr=1e-4, num_workers=args.num_workers)
    p_ft = predict(model, [cpaths[i] for i in te_idx], device, num_workers=args.num_workers)
    p_val = predict(model, [cpaths[i] for i in val_idx], device, num_workers=args.num_workers)
    thr = pick_threshold(cy[val_idx], p_val)
    m2 = compute_metrics(cy[te_idx], p_ft, thr)
    append_metrics(out / "metrics.csv", {
        "experiment": "E6_transfer", "model": f"{args.label}_finetuned",
        "protocol": "P5_finetune_camera", "seed": args.seed, "threshold": float(thr),
        "n_test": m2["n_test"], "balance": round(m2["balance"], 4),
        **{k: round(float(v), 5) for k, v in m2.items() if isinstance(v, float)},
        "note": f"дообучение: {len(ft_idx)} кадров, валидация: {len(val_idx)} кадров; разбиение по группам",
    })
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "threshold": float(thr),
                "arch": ck.get("arch", "resnet18")},
               out / "checkpoints" / f"{ck.get('arch','resnet18')}_camera_finetuned.pt")
    print(f"[P5_finetune_camera] AUC={m2['roc_auc']:.4f} F1={m2['f1']:.4f} "
          f"FNR@1%FPR={m2['fnr_at_fpr_1pct']:.3f}", flush=True)
    np.save(out / "probs_finetune.npy", p_ft)
    dedupe_metrics(out / "metrics.csv")


if __name__ == "__main__":
    main()
