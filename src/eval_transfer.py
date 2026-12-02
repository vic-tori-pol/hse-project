"""Перенос модели с шаблонов на кадры камеры на готовом чекпоинте."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from metrics import (append_metrics, compute_metrics, dedupe_metrics,  # noqa: E402
                    pick_threshold)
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
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = make_model(ck.get("arch", "resnet18"), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    thr0 = float(ck.get("threshold", 0.5))

    with open(args.clips, newline="", encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    for r in crows:
        r["label"] = int(r["label"])
    cpaths = [r["path"] for r in crows]
    cy = np.array([r["label"] for r in crows])

    videos = sorted({r["doc_id"] for r in crows})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(videos)
    n_ft = max(1, int(0.2 * len(videos)))
    ft_videos, test_videos = set(videos[:n_ft]), set(videos[n_ft:])
    ft_idx = [i for i, r in enumerate(crows) if r["doc_id"] in ft_videos]
    te_idx = [i for i, r in enumerate(crows) if r["doc_id"] in test_videos]
    print(f"[data] дообучение: {len(ft_idx)} кадров ({len(ft_videos)} видео), "
          f"тест: {len(te_idx)} кадров ({len(test_videos)} видео); "
          f"баланс теста: {cy[te_idx].mean():.2f}", flush=True)

    # --- P4: без дообучения ---
    p_te = predict(model, [cpaths[i] for i in te_idx], device)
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
    hist = train(model, [cpaths[i] for i in ft_idx], cy[ft_idx].tolist(), args.epochs,
                 args.seed, device, args.batch, lr=1e-4)
    p_ft = predict(model, [cpaths[i] for i in te_idx], device)
    val_idx = ft_idx[:max(1, len(ft_idx) // 5)]
    p_val = predict(model, [cpaths[i] for i in val_idx], device)
    thr = pick_threshold(cy[val_idx], p_val)
    m2 = compute_metrics(cy[te_idx], p_ft, thr)
    append_metrics(out / "metrics.csv", {
        "experiment": "E6_transfer", "model": f"{args.label}_finetuned",
        "protocol": "P5_finetune_camera", "seed": args.seed, "threshold": float(thr),
        "n_test": m2["n_test"], "balance": round(m2["balance"], 4),
        **{k: round(float(v), 5) for k, v in m2.items() if isinstance(v, float)},
        "note": "дообучение на 20 % кадров камеры",
    })
    torch.save({"state_dict": model.state_dict(), "threshold": float(thr),
                "arch": ck.get("arch", "resnet18")},
               out / "checkpoints" / f"{ck.get('arch','resnet18')}_camera_finetuned.pt")
    print(f"[P5_finetune_camera] AUC={m2['roc_auc']:.4f} F1={m2['f1']:.4f} "
          f"FNR@1%FPR={m2['fnr_at_fpr_1pct']:.3f}", flush=True)
    np.save(out / "probs_finetune.npy", p_ft)


if __name__ == "__main__":
    main()
