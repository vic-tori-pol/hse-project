"""Grad-CAM: карты внимания модели и разбор ошибок по типам подделок."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import splits  # noqa: E402
from train_cnn import make_model  # noqa: E402

HSE_BLUE = "#0F2D69"
HSE_RED = "#D2270B"


def grad_cam(model: nn.Module, image: Image.Image, target_layer, device) -> tuple[np.ndarray, float]:
    """Классический Grad-CAM: тепловая карта по градиенту последнего свёрточного слоя."""
    model.eval()
    acts: dict[str, torch.Tensor] = {}

    def fwd_hook(_m, _inp, out):
        out.retain_grad()
        acts["v"] = out

    handle = target_layer.register_forward_hook(fwd_hook)

    arr = np.array(image.resize((224, 224), Image.LANCZOS), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    tensor = ((tensor - mean) / std).to(device).requires_grad_(True)

    out = model(tensor)
    out[0, 1].backward()
    a = acts["v"][0].detach()            # C x H x W
    g = acts["v"].grad[0].detach()       # C x H x W
    weights = g.mean(dim=(1, 2))         # C
    cam = F.relu((weights[:, None, None] * a).sum(0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = cam.cpu().numpy()
    cam = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
    handle.remove()
    prob = float(torch.softmax(out.detach(), 1)[0, 1])
    return cam, prob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = make_model(ck.get("arch", "resnet18"), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    thr = float(ck.get("threshold", 0.5))
    layer = model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]

    rows = list(csv.DictReader(Path(args.index).open(encoding="utf-8")))
    for r in rows:
        r["label"] = int(r["label"])
    fakes_cr = [r for r in rows if r.get("ctype") == "Crop_and_Replace"]
    fakes_ip = [r for r in rows if r.get("ctype") == "Inpaint_and_Rewrite"]
    reals = [r for r in rows if r["label"] == 0]

    picks = ([reals[0], reals[1]] + fakes_cr[:max(1, args.n // 4)] +
             fakes_ip[:max(1, args.n // 4 - 1)] + fakes_ip[max(1, args.n // 4):max(1, args.n // 4) + 2])

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, r in zip(axes.ravel(), picks):
        img = Image.open(r["path"]).convert("RGB")
        cam, prob = grad_cam(model, img, layer, device)
        heat = plt.cm.jet(cam)[..., :3]
        base = np.array(img.resize((224, 224), Image.LANCZOS)) / 255.0
        overlay = np.clip(0.5 * base + 0.5 * heat, 0, 1)
        ax.imshow(overlay)
        verdict = "ПОДДЕЛКА" if prob >= thr else "подлинный"
        color = HSE_RED if prob >= thr else HSE_BLUE
        ax.set_title(f"{verdict} · p={prob:.2f}\n{r.get('ctype', 'genuine')}", fontsize=9, color=color)
        ax.axis("off")
    fig.suptitle("Grad-CAM: на что смотрит модель (наложение карты внимания)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig_gradcam.png", dpi=150)
    plt.close(fig)
    print(f"[ok] галерея Grad-CAM -> {out/'fig_gradcam.png'}")

    from train_cnn import predict
    _, _, te = splits.group_split(rows, seed=42)
    idx_fake = [i for i in te if rows[i]["label"] == 1]
    paths = [rows[i]["path"] for i in idx_fake]
    probs = predict(model, paths, device)
    ctype = np.array([rows[i].get("ctype", "") for i in idx_fake])
    lines = [f"Разбор на тестовой выборке честного протокола P2 ({len(idx_fake)} подделок),",
             f"порог {thr:.3f}:"]
    for c in sorted(set(ctype)):
        m = ctype == c
        missed = float((probs[m] < thr).mean())
        lines.append(f"  {c}: {m.sum()} примеров, пропущено {missed:.1%}")
    (out / "errors_by_ctype.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
