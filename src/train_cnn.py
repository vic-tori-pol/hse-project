"""Обучение и оценка ResNet18: шаблоны, протоколы, перенос на кадры камеры."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).parent))
import splits  # noqa: E402
from metrics import (append_metrics, compute_metrics, pick_threshold,  # noqa: E402
                    reset_metrics)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DocDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int] | None = None, train: bool = False,
                 aug: str = "full"):
        self.paths, self.labels, self.train = paths, labels, train
        if train and aug == "full":
            self.tf = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        elif train and aug == "light":
            self.tf = transforms.Compose([
                transforms.Resize((240, 240)),
                transforms.RandomResizedCrop(224, scale=(0.95, 1.0)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.tf(img)
        y = self.labels[i] if self.labels is not None else 0
        return x, y


def make_model(arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    else:
        raise ValueError(arch)
    return m


def train(model: nn.Module, paths: list[str], labels: list[int], epochs: int, seed: int,
          device: torch.device, batch: int = 32, lr: float = 3e-4, aug: str = "full",
          *, num_workers: int = 4) -> list[dict]:
    torch.manual_seed(seed)
    if not paths or epochs < 1:
        raise ValueError("Для обучения нужны изображения и хотя бы одна эпоха")
    ds = DocDataset(paths, labels, train=True, aug=aug)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=num_workers,
                    drop_last=len(ds) >= batch)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(dl)))
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(epochs):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        t0 = time.time()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach().item() * yb.size(0)
            correct += int((out.argmax(1) == yb).sum())
            tot += yb.size(0)
        hist.append({"epoch": ep + 1, "loss": round(loss_sum / max(1, tot), 4),
                     "train_acc": round(correct / max(1, tot), 4),
                     "sec": round(time.time() - t0, 1)})
        print(f"    epoch {ep+1}/{epochs}: loss={loss_sum/max(1,tot):.4f} "
              f"acc={correct/max(1,tot):.4f} ({time.time()-t0:.0f} c)", flush=True)
    return hist


@torch.no_grad()
def predict(model: nn.Module, paths: list[str], device: torch.device,
            batch: int = 32, *, num_workers: int = 4) -> np.ndarray:
    model.eval().to(device)
    ds = DocDataset(paths)
    dl = DataLoader(ds, batch_size=batch, num_workers=num_workers)
    probs = []
    for xb, _ in dl:
        logits = model(xb.to(device))
        probs.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--clips", default="data/clips_subset/manifest.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--aug", default="full", choices=["full", "light"])
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    reset_metrics(out / "metrics.csv")
    device = torch.device(args.device)
    print(f"[device] {device}", flush=True)

    rows = splits.load_index(args.index)
    for r in rows:
        r["label"] = int(r["label"])
    paths = [r["path"] for r in rows]
    y = np.array([r["label"] for r in rows])

    protocols = {
        "P1_random": splits.random_split(rows, seed=args.seed),
        "P2_group_doc": splits.group_split(rows, seed=args.seed),
        "P3_loco_3countries": splits.loco_split(rows, ["fin", "grc", "lva"], seed=args.seed),
    }

    trained: dict[str, dict] = {}
    for name, (tr, va, te) in protocols.items():
        print(f"[{name}] обучение: train={len(tr)} val={len(va)} test={len(te)}", flush=True)
        torch.manual_seed(args.seed)
        model = make_model(args.arch)
        hist = train(model, [paths[i] for i in tr], y[tr].tolist(), args.epochs,
                     args.seed, device, args.batch, args.lr, args.aug)
        p_va = predict(model, [paths[i] for i in va], device)
        p_te = predict(model, [paths[i] for i in te], device)
        thr = pick_threshold(y[va], p_va)
        m = compute_metrics(y[te], p_te, thr)
        leak = splits.leakage_report(rows, tr, te)
        append_metrics(out / "metrics.csv", {
            "experiment": "E3_cnn", "model": f"{args.arch}_pretrained",
            "protocol": name, "seed": args.seed, "threshold": float(thr),
            "n_test": m["n_test"], "balance": round(m["balance"], 4),
            **{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
            "note": f"утечка исходников: {splits.format_leak(leak)}",
        })
        np.save(out / f"probs_cnn_{name}.npy", p_te)
        np.save(out / f"ytest_cnn_{name}.npy", y[te])
        torch.save({"state_dict": model.state_dict(), "threshold": float(thr),
                    "arch": args.arch}, out / f"checkpoints/{args.arch}_{name}.pt")
        trained[name] = {"model": model, "thr": float(thr), "hist": hist,
                         "test_idx": te, "metrics": m}
        print(f"[{name}] AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} "
              f"EER={m['eer']:.4f} FNR@1%FPR={m['fnr_at_fpr_1pct']:.3f}", flush=True)

    # ---- E6: перенос на кадры камеры ----
    if Path(args.clips).exists():
        with open(args.clips, newline="", encoding="utf-8") as f:
            crows = list(csv.DictReader(f))
        for r in crows:
            r["label"] = int(r["label"])
        cpaths = [r["path"] for r in crows]
        cy = np.array([r["label"] for r in crows])
        rng = np.random.default_rng(args.seed)
        # по компонентам связности, а не по кадрам (см. eval_transfer.py)
        group_of = lambda r: r.get("group_id") or r["doc_id"]  # noqa: E731
        groups = sorted({group_of(r) for r in crows})
        rng.shuffle(groups)
        n_ft = max(1, int(0.2 * len(groups)))
        ft_all, test_videos = groups[:n_ft], set(groups[n_ft:])
        # валидация для порога — отдельные группы, а не первые кадры дообучения
        n_val = max(1, int(round(0.2 * len(ft_all))))
        val_videos, ft_videos = set(ft_all[:n_val]), set(ft_all[n_val:])
        ft_idx = [i for i, r in enumerate(crows) if group_of(r) in ft_videos]
        va_idx = [i for i, r in enumerate(crows) if group_of(r) in val_videos]
        te_idx = [i for i, r in enumerate(crows) if group_of(r) in test_videos]

        for proto, tag in (("P2_group_doc", "P4_cross_domain"),):
            entry = trained.get(proto)
            if entry is None:
                continue
            p = predict(entry["model"], [cpaths[i] for i in te_idx], device)
            m = compute_metrics(cy[te_idx], p, entry["thr"])
            append_metrics(out / "metrics.csv", {
                "experiment": "E6_transfer", "model": f"{args.arch}_templates",
                "protocol": tag, "seed": args.seed,
                "threshold": float(entry["thr"]),
                "n_test": m["n_test"], "balance": round(m["balance"], 4),
                **{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
                "note": "модель на шаблонах, тест на кадрах камеры (без дообучения)",
            })
            print(f"[{tag}] AUC={m['roc_auc']:.4f} F1={m['f1']:.4f}", flush=True)
            np.save(out / "probs_transfer.npy", p)
            np.save(out / "ytest_transfer.npy", cy[te_idx])

            # дообучение на 20 % кадров
            model = entry["model"]
            print(f"[{tag}] дообучение на {len(ft_idx)} кадрах камеры…", flush=True)
            hist = train(model, [cpaths[i] for i in ft_idx], cy[ft_idx].tolist(),
                         max(2, args.epochs // 2), args.seed, device, args.batch, lr=1e-4)
            p_ft = predict(model, [cpaths[i] for i in te_idx], device)
            p_va_ft = predict(model, [cpaths[i] for i in va_idx], device)
            thr_ft = pick_threshold(cy[va_idx], p_va_ft)
            m_ft = compute_metrics(cy[te_idx], p_ft, thr_ft)
            append_metrics(out / "metrics.csv", {
                "experiment": "E6_transfer", "model": f"{args.arch}_finetuned",
                "protocol": "P5_finetune_camera", "seed": args.seed,
                "threshold": float(thr_ft),
                "n_test": m_ft["n_test"], "balance": round(m_ft["balance"], 4),
                **{k: round(float(v), 5) for k, v in m_ft.items() if isinstance(v, float)},
                "note": f"дообучение: {len(ft_idx)} кадров, валидация: {len(va_idx)} кадров; разбиение по группам",
            })
            torch.save({"state_dict": model.state_dict(), "threshold": float(thr_ft),
                        "arch": args.arch}, out / f"checkpoints/{args.arch}_camera_finetuned.pt")
            print(f"[P5_finetune_camera] AUC={m_ft['roc_auc']:.4f} F1={m_ft['f1']:.4f}", flush=True)
            np.save(out / "probs_finetune.npy", p_ft)

    (out / "cnn_history.json").write_text(json.dumps(
        {k: {"hist": v["hist"], "metrics": {kk: vv for kk, vv in v["metrics"].items()
                                           if kk != "_confusion"}}
         for k, v in trained.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] метрики -> {out/'metrics.csv'}")


if __name__ == "__main__":
    main()
