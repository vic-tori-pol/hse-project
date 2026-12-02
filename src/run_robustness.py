"""
E5: устойчивость моделей к искажениям.

Для тестовой выборки честного протокола (P2) строятся искажённые версии
изображений, и измеряется, как падает качество baseline-модели и CNN.

Искажения: JPEG-сжатие (качество 95..30), размытие по Гауссу, гауссов шум,
уменьшение с последующим увеличением.

Запуск:
    python src/run_robustness.py --index data/index.csv \
        --checkpoint results/checkpoints/resnet18_P2_group_doc.pt --out results
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import features  # noqa: E402
import splits  # noqa: E402
from metrics import (append_metrics, compute_metrics, pick_threshold,  # noqa: E402
                    reset_metrics)


def distort(img: np.ndarray, kind: str, level) -> np.ndarray:
    if kind == "jpeg":
        q = int(level)
        buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])[1]
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "blur":
        k = int(2 * round(float(level)) + 1)
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "noise":
        rng = np.random.default_rng(12345)
        out = img.astype(np.float32) + rng.normal(0, float(level), img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "downscale":
        h, w = img.shape[:2]
        s = float(level)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


RECODE_QUALITY = 92


def prepare_image(path: str, kind: str, level) -> np.ndarray:
    """Искажение + одинаковое для всех уровней перекодирование в JPEG.

    Перекодирование нужно, чтобы у всех уровней, включая чистый, был
    одинаковый «фон» сжатия: иначе разницу в метриках объясняло бы не
    искажение, а лишний проход JPEG.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(path)
    if kind != "clean":
        img = distort(img, kind, level)
    buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), RECODE_QUALITY])[1]
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def extract_distorted(path: str, kind: str, level) -> list[float]:
    img = prepare_image(path, kind, level)
    tmp = Path(f"/tmp/_distorted_{os.getpid()}_{abs(hash(path)) % 10**6}.jpg")
    cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), RECODE_QUALITY])
    f = features.extract(tmp)
    tmp.unlink(missing_ok=True)
    return f


DISTORTIONS = [
    ("clean", 0),
    ("jpeg", 95), ("jpeg", 85), ("jpeg", 75), ("jpeg", 60), ("jpeg", 45), ("jpeg", 30),
    ("blur", 1), ("blur", 2), ("blur", 3),
    ("noise", 5), ("noise", 10), ("noise", 20),
    ("downscale", 0.5), ("downscale", 0.25),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/controlled/manifest_templates.csv")
    ap.add_argument("--features", default="results_controlled/features.npz")
    ap.add_argument("--checkpoint", default="results/checkpoints/resnet18_P2_group_doc.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    reset_metrics(out / "metrics_robustness.csv")
    rows = splits.load_index(args.index)
    for r in rows:
        r["label"] = int(r["label"])
    tr, va, te = splits.group_split(rows, seed=args.seed)
    y_te = np.array([rows[i]["label"] for i in te])
    paths = [rows[i]["path"] for i in te]
    print(f"[data] тест честного протокола: {len(te)} изображений", flush=True)

    # baseline: признаки на искажённых изображениях
    from sklearn.ensemble import HistGradientBoostingClassifier
    print("[train] признаки для обучения считаем в том же конвейере, что и тест "
          "(перекодирование JPEG Q=92), иначе модель ломается на артефакте сжатия",
          flush=True)
    train_paths = [rows[i]["path"] for i in list(tr) + list(va)]
    feats_tr = np.asarray(Parallel(n_jobs=args.n_jobs)(
        delayed(extract_distorted)(p, "clean", 0) for p in train_paths), dtype=np.float32)
    n_tr = len(tr)
    X_fit, X_val = feats_tr[:n_tr], feats_tr[n_tr:]
    y_fit = np.array([rows[i]["label"] for i in tr])
    y_val = np.array([rows[i]["label"] for i in va])
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, random_state=args.seed)
    clf.fit(X_fit, y_fit)
    thr = pick_threshold(y_val, clf.predict_proba(X_val)[:, 1])

    # CNN
    cnn = None
    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        import torch
        from train_cnn import make_model, predict
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cnn = make_model(ck.get("arch", "resnet18"), pretrained=False)
        cnn.load_state_dict(ck["state_dict"])
        cnn.eval()
        thr_cnn = float(ck.get("threshold", 0.5))
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        cnn.to(device)

    cache = Path("/tmp/robustness_cache")
    cache.mkdir(exist_ok=True)
    records = []
    for kind, level in DISTORTIONS:
        cfile = cache / f"{kind}_{level}.npy"
        if cfile.exists():
            feats = np.load(cfile)
        else:
            feats = np.asarray(Parallel(n_jobs=args.n_jobs)(
                delayed(extract_distorted)(p, kind, level) for p in paths), dtype=np.float32)
            np.save(cfile, feats)
        probs_base = clf.predict_proba(feats)[:, 1]
        if cnn is not None:
            probs_cnn = predict_cnn_on(cnn, paths, kind, level, torch.device(device))

        m = compute_metrics(y_te, probs_base, thr)
        rec = {"kind": kind, "level": level, "model": "baseline",
               "roc_auc": round(m["roc_auc"], 5), "f1": round(m["f1"], 5),
               "fnr_at_fpr_1pct": round(m["fnr_at_fpr_1pct"], 5)}
        records.append(rec)
        append_metrics(out / "metrics_robustness.csv", {
            "experiment": "E5_robustness", "model": "HistGradientBoosting",
            "protocol": f"P2_group_doc_{kind}_{level}", "seed": args.seed,
            "threshold": float(thr), "n_test": m["n_test"],
            "balance": round(m["balance"], 4),
            **{k: round(float(v), 5) for k, v in m.items() if isinstance(v, float)},
            "note": f"искажение {kind} {level}",
        })
        line = f"  {kind:>9} {level}: baseline AUC={m['roc_auc']:.4f}"
        if cnn is not None:
            mc = compute_metrics(y_te, probs_cnn, thr_cnn)
            rec_cnn = {"kind": kind, "level": level, "model": "cnn",
                       "roc_auc": round(mc["roc_auc"], 5), "f1": round(mc["f1"], 5),
                       "fnr_at_fpr_1pct": round(mc["fnr_at_fpr_1pct"], 5)}
            records.append(rec_cnn)
            append_metrics(out / "metrics_robustness.csv", {
                "experiment": "E5_robustness", "model": "resnet18",
                "protocol": f"P2_group_doc_{kind}_{level}", "seed": args.seed,
                "threshold": float(thr_cnn), "n_test": mc["n_test"],
                "balance": round(mc["balance"], 4),
                **{k: round(float(v), 5) for k, v in mc.items() if isinstance(v, float)},
                "note": f"искажение {kind} {level}",
            })
            line += f" | CNN AUC={mc['roc_auc']:.4f}"
        print(line, flush=True)

    with (out / "robustness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "level", "model", "roc_auc", "f1",
                                           "fnr_at_fpr_1pct"])
        w.writeheader()
        w.writerows(records)
    print(f"[ok] -> {out/'robustness.csv'}")


def predict_cnn_on(cnn, paths, kind, level, device):
    """Прогон CNN по искажённым изображениям (на лету, без записи на диск)."""
    import torch
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    out_probs = []
    batch = 32
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            tensors = []
            for p in chunk:
                img = prepare_image(p, kind, level)
                tensors.append(tf(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
            x = torch.stack(tensors).to(device)
            logits = cnn(x)
            out_probs.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
    return np.concatenate(out_probs)


if __name__ == "__main__":
    main()
