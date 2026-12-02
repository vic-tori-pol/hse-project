"""Графики для отчёта и презентации."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})

HSE_BLUE = "#0F2D69"
HSE_RED = "#D2270B"
GREY = "#8A8A8A"


def read_metrics(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_examples(index: Path, out: Path) -> None:
    """Сетка примеров: подлинный документ, подделка Crop&Replace, подделка Inpaint."""
    import csv as _csv
    rows = list(_csv.DictReader((index).open(encoding="utf-8")))
    reals = [r for r in rows if r["label"] == "0"]
    cr = [r for r in rows if r.get("ctype") == "Crop_and_Replace"]
    ip = [r for r in rows if r.get("ctype") == "Inpaint_and_Rewrite"]
    picks = [reals[3], reals[40], cr[0], cr[1], ip[0], ip[1]]
    titles = ["Подлинный (1)", "Подлинный (2)", "Подделка: вклейка (Crop&Replace)",
              "Подделка: вклейка (2)", "Подделка: инпейнтинг", "Подделка: инпейнтинг (2)"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6))
    for ax, r, t in zip(axes.ravel(), picks, titles):
        im = Image.open(r["path"]).convert("RGB")
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.suptitle("Примеры объектов датасета SIDTD (шаблоны)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_examples.png")
    plt.close(fig)


def fig_artifacts(index: Path, clips_manifest: Path, out: Path) -> None:
    """Артефакты происхождения: JPEG-качество и размер файла по классам."""
    import csv as _csv
    rows = list(_csv.DictReader(index.open(encoding="utf-8")))

    def qf(p: str) -> float:
        try:
            with Image.open(p) as im:
                q = getattr(im, "quantization", None)
                if not q:
                    return 0.0
                return float(np.mean([np.mean(t) for t in q.values()]))
        except Exception:  # noqa: BLE001
            return 0.0

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    q_real = [qf(r["path"]) for r in rows[:400] if r["label"] == "0"]
    q_fake = [qf(r["path"]) for r in rows[:400] if r["label"] == "1"]
    axes[0].boxplot([q_real, q_fake], tick_labels=["подлинные", "подделки"])
    axes[0].set_title("Шаблоны: среднее по таблице\nквантования JPEG (меньше = выше качество)")
    axes[0].set_ylabel("среднее таблицы квантования")

    s_real = [Path(r["path"]).stat().st_size / 1e6 for r in rows[:400] if r["label"] == "0"]
    s_fake = [Path(r["path"]).stat().st_size / 1e6 for r in rows[:400] if r["label"] == "1"]
    axes[1].boxplot([s_real, s_fake], tick_labels=["подлинные", "подделки"])
    axes[1].set_title("Шаблоны: размер файла, МБ")
    axes[1].set_ylabel("МБ")

    if clips_manifest.exists():
        crows = list(_csv.DictReader(clips_manifest.open(encoding="utf-8")))
        cr = [r for r in crows if r["label_name"] == "reals"][:200]
        cf = [r for r in crows if r["label_name"] == "fakes"][:200]
        sz_r = [Image.open(r["path"]).size[0] for r in cr]
        sz_f = [Image.open(r["path"]).size[0] for r in cf]
        axes[2].scatter([0] * len(sz_r), sz_r, alpha=0.5, label="подлинные")
        axes[2].scatter([1] * len(sz_f), sz_f, alpha=0.5, color=HSE_RED, label="подделки")
        axes[2].set_xticks([0, 1])
        axes[2].set_xticklabels(["подлинные", "подделки"])
        axes[2].set_title("Кадры камеры: ширина кадра, px")
        axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_artifacts.png")
    plt.close(fig)


def fig_protocol_gap(metric_files: dict[str, Path], out: Path) -> None:
    """AUC по протоколам разбиения для разных версий данных."""
    protocols = ["P1_random", "P2_group_doc", "P3_loco_3countries"]
    labels = {"P1_random": "случайное", "P2_group_doc": "по документу",
              "P3_loco_3countries": "по странам (LOCO)"}
    colors_ = [HSE_BLUE, HSE_RED, "#7A7A7A"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, (title, path) in zip(axes, metric_files.items()):
        ms = read_metrics(Path(path))
        xs = np.arange(len(protocols))
        vals = []
        for p_ in protocols:
            row = next((m for m in ms if m["protocol"] == p_ and m["experiment"].startswith("E2")), None)
            vals.append(float(row["roc_auc"]) if row else np.nan)
        bars = ax.bar(xs, vals, 0.55, color=HSE_BLUE)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[p_] for p_ in protocols], fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("ROC-AUC")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_protocol_gap.png")
    plt.close(fig)


def fig_roc(prob_sets: list[tuple[str, Path, Path]], out: Path) -> None:
    """ROC-кривые по наборам."""
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for name, pfile, yfile in prob_sets:
        if not pfile.exists() or not yfile.exists():
            continue
        p = np.load(pfile)
        y = np.load(yfile)
        fpr, tpr, _ = roc_curve(y, p)
        auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, linewidth=1)
    ax.set_xlabel("доля ложных срабатываний (FPR)")
    ax.set_ylabel("доля обнаруженных подделок (TPR)")
    ax.set_title("ROC-кривые", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_roc.png")
    plt.close(fig)


def fig_importance_pair(raw: Path, controlled: Path, out: Path) -> None:
    """Важность признаков до и после снятия артефактов хранения."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, path, title in ((axes[0], raw, "Сырые данные"),
                             (axes[1], controlled, "Артефакт-контролируемые данные")):
        path = Path(path)
        if not path.exists():
            continue
        rows = read_metrics(path)
        if not rows:
            continue
        data = sorted([(r["feature"], float(r["importance"])) for r in rows],
                      key=lambda x: -x[1])[:10]
        ax.barh([d[0] for d in data][::-1], [d[1] for d in data][::-1], color=HSE_BLUE)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("важность (падение AUC при перестановке)")
    fig.suptitle("Какие признаки держут качество модели", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_importance.png")
    plt.close(fig)


def fig_fnr(metric_files: dict[str, Path], out: Path) -> None:
    """Доля пропущенных подделок при FPR = 1 % — операционный показатель."""
    protocols = ["P1_random", "P2_group_doc", "P3_loco_3countries"]
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    xs = np.arange(len(protocols))
    width = 0.35
    for k, (name, path) in enumerate(metric_files.items()):
        ms = read_metrics(Path(path))
        vals = []
        for p_ in protocols:
            row = next((m for m in ms if m["protocol"] == p_ and m["experiment"].startswith("E2")), None)
            vals.append(100 * float(row["fnr_at_fpr_1pct"]) if row else np.nan)
        ax.bar(xs + (k - 0.5) * width, vals, width, label=name,
               color=[HSE_BLUE, HSE_RED][k % 2])
    ax.set_xticks(xs)
    ax.set_xticklabels(["случайное", "по документу", "по странам"], fontsize=9)
    ax.set_ylabel("доля пропущенных подделок, %")
    ax.set_title("Операционный показатель: FNR при FPR = 1 %", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_fnr.png")
    plt.close(fig)


def fig_robustness(path: Path, out: Path) -> None:
    """Падение качества при искажениях: JPEG, размытие, шум, уменьшение."""
    if not path.exists():
        return
    rows = read_metrics(path)
    if not rows:
        return
    groups = [
        ("JPEG: качество 95 -> 30", [("jpeg", 95), ("jpeg", 85), ("jpeg", 75),
                                      ("jpeg", 60), ("jpeg", 45), ("jpeg", 30)]),
        ("Размытие: радиус 1 -> 3", [("blur", 1), ("blur", 2), ("blur", 3)]),
        ("Шум: сигма 5 -> 20", [("noise", 5), ("noise", 10), ("noise", 20)]),
        ("Уменьшение: 1 -> 0,25", [("downscale", 1.0), ("downscale", 0.5),
                                    ("downscale", 0.25)]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.5))
    for ax, (title, levels) in zip(axes, groups):
        xs = [0] + list(range(1, len(levels) + 1))
        for model, color, marker in (("baseline", HSE_BLUE, "o"), ("cnn", HSE_RED, "s")):
            ys = []
            for kind, lv in [("clean", 0)] + levels:
                row = next((r for r in rows if r["kind"] == kind and
                            float(r["level"]) == float(lv) and r["model"] == model), None)
                ys.append(float(row["roc_auc"]) if row else np.nan)
            ax.plot(xs, ys, marker=marker, color=color, label=model)
        base = next((r for r in rows if r["kind"] == "clean" and r["model"] == "baseline"), None)
        if base:
            ax.axhline(float(base["roc_auc"]), color=GREY, linestyle="--", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["исходник"] + [str(lv) for _, lv in levels], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("ROC-AUC")
        ax.legend(fontsize=8)
    fig.suptitle("Устойчивость к искажениям (тест честного протокола P2)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_robustness.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--index", default="данные/index.csv")
    ap.add_argument("--clips", default="данные/clips_subset/manifest.csv")
    ap.add_argument("--raw", default="results_raw")
    ap.add_argument("--controlled", default="results_controlled")
    ap.add_argument("--camera", default="results_camera")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig_examples(Path(args.index), out)
    fig_artifacts(Path(args.index), Path(args.clips), out)

    metric_files = {
        "Сырые данные (артефакты не сняты)": Path(args.raw) / "metrics.csv",
        "Артефакт-контролируемые данные": Path(args.controlled) / "metrics.csv",
    }
    fig_protocol_gap(metric_files, out)
    fig_fnr(metric_files, out)
    fig_roc([
        ("baseline, сырые шаблоны", Path(args.raw) / "probs_P2_group_doc.npy",
         Path(args.raw) / "ytest_P2_group_doc.npy"),
        ("baseline, контролируемые", Path(args.controlled) / "probs_P2_group_doc.npy",
         Path(args.controlled) / "ytest_P2_group_doc.npy"),
        ("baseline, кадры камеры", Path(args.camera) / "probs_P2_group_doc.npy",
         Path(args.camera) / "ytest_P2_group_doc.npy"),
    ], out)
    fig_robustness(Path(args.results) / "robustness.csv", out)
    fig_importance_pair(Path(args.raw) / "feature_importance.csv",
                        Path(args.controlled) / "feature_importance.csv", out)
    print(f"[ok] графики -> {out}")


if __name__ == "__main__":
    main()
