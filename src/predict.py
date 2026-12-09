"""Прототип: вердикт, вероятность подделки и тепловая карта для изображения."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gradcam import grad_cam  # noqa: E402
from train_cnn import make_model  # noqa: E402

HSE_RED = "#D2270B"
HSE_BLUE = "#0F2D69"


def collect_images(path: Path) -> list[Path]:
    if path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in exts)
    return [path]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="файл или папка с изображениями")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--no-heatmap", action="store_true")
    ap.add_argument("--mode", choices=("strict", "review"), default="strict",
                    help="review использует отдельный порог для ручной проверки")
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = make_model(ck.get("arch", "resnet18"), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    if args.mode == "review" and "review_threshold" not in ck:
        ap.error("В этом чекпоинте нет порога review")
    thr = float(ck["review_threshold"] if args.mode == "review" else ck.get("threshold", 0.5))
    layer = model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]

    images = collect_images(Path(args.image))
    print(f"[predict] файлов: {len(images)}, порог: {thr:.3f}, устройство: {device}\n")
    rows = []
    for p in images:
        try:
            img = Image.open(p).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            print(f"  {p.name}: не удалось прочитать ({exc})")
            continue
        cam, prob = grad_cam(model, img, layer, device)
        flagged = prob >= thr
        if args.mode == "review":
            verdict = "НА ПРОВЕРКУ" if flagged else "НЕ НАПРАВЛЕН НА ПРОВЕРКУ"
        else:
            verdict = "ПОДДЕЛКА" if flagged else "ПОДЛИННЫЙ"
        print(f"  {p.name}: P(подделка) = {prob:.3f} -> {verdict}")
        rows.append({"file": str(p), "prob_fake": round(prob, 5), "verdict": verdict})

        if not args.no_heatmap:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            heat = plt.cm.jet(cam)[..., :3]
            base = np.array(img.resize((224, 224), Image.LANCZOS)) / 255.0
            overlay = np.clip(0.5 * base + 0.5 * heat, 0, 1)
            fig, ax = plt.subplots(figsize=(4, 3.2))
            ax.imshow(overlay)
            ax.set_title(f"{verdict}\nP(подделка) = {prob:.3f}", fontsize=11,
                         color=HSE_RED if flagged else HSE_BLUE)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(out / f"{p.stem}_heat.png", dpi=140)
            plt.close(fig)

    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "prob_fake", "verdict"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n[ok] результаты -> {out/'predictions.csv'}")


if __name__ == "__main__":
    main()
