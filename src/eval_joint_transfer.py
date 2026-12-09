"""Перенос на камеру с общим разбиением шаблонов и кадров по исходникам."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from build_aligned_camera import video_id
from build_index import DSU, doc_key
from metrics import append_metrics, compute_metrics, pick_threshold
from train_cnn import make_model, predict, train


def load_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Пустой манифест: {path}")
    return rows


def source_ids(row: dict) -> set[str]:
    sources = set()
    for field in ("src", "second_src"):
        filename = row.get(field)
        if filename and filename != "None":
            key = doc_key(filename)
            if not key:
                raise ValueError(f"Нераспознанный исходник {filename!r}: {row['path']}")
            sources.add(key)
    return sources


def joint_split(templates: list[dict], camera: list[dict], seed: int) -> list[dict]:
    """Компоненты включают варианты документа и все размеченные исходники."""
    graph = DSU()
    known_sources = {}
    rows = []
    seen_paths = set()
    for domain, manifest in (("templates", templates), ("camera", camera)):
        for row in manifest:
            path = Path(row["path"])
            if path.resolve() in seen_paths or not path.is_file():
                raise ValueError(f"Файл отсутствует или повторяется: {path}")
            seen_paths.add(path.resolve())
            sample = video_id(path.stem.removesuffix("_extracted")) if domain == "camera" else row["doc_id"]
            supplied = source_ids(row)
            if int(row["label"]) == 0:
                origins = {doc_key(sample)}
            elif domain == "templates":
                origins = supplied
                known_sources[sample] = origins
            else:
                indexed = known_sources.get(sample)
                if indexed is not None and supplied and supplied != indexed:
                    raise ValueError(f"Исходники шаблона и кадра различаются: {sample}")
                origins = indexed if indexed is not None else supplied
            if not origins or "" in origins:
                raise ValueError(f"Нет надёжной привязки к исходнику: {path}")
            for origin in sorted(origins):
                graph.union(sample, origin)
            rows.append({"domain": domain, "path": str(path), "label": int(row["label"]),
                         "doc_id": sample, "origin_ids": "|".join(sorted(origins))})

    canonical = {}
    for item in sorted(graph.parent):
        canonical.setdefault(graph.find(item), item)
    for row in rows:
        row["group_id"] = canonical[graph.find(row["doc_id"])]

    # Доли считаются среди групп с кадрами. Группы, представленные только
    # шаблонами, пополняют исходное обучение.
    groups = sorted({row["group_id"] for row in rows if row["domain"] == "camera"})
    np.random.default_rng(seed).shuffle(groups)
    n_test, n_val, n_adapt = (round(len(groups) * share) for share in (.25, .15, .20))
    assignments = dict.fromkeys(groups[:n_test], "test")
    assignments.update(dict.fromkeys(groups[n_test:n_test + n_val], "validation"))
    assignments.update(dict.fromkeys(groups[n_test + n_val:n_test + n_val + n_adapt], "adaptation"))
    for row in rows:
        row["split"] = assignments.get(row["group_id"], "source_train")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=Path("data/controlled/manifest_templates.csv"))
    parser.add_argument("--camera", type=Path, default=Path("data/aligned_camera/manifest.csv"))
    parser.add_argument("--out", type=Path, required=True, help="новый каталог эксперимента")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--adapt-epochs", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.adapt_epochs < 1:
        parser.error("Число эпох должно быть положительным")

    rows = joint_split(load_manifest(args.templates), load_manifest(args.camera), args.seed)
    subsets = defaultdict(list)
    for row in rows:
        subsets[row["domain"], row["split"]].append(row)
    required = (("templates", "source_train"), ("templates", "validation"),
                ("camera", "adaptation"), ("camera", "validation"), ("camera", "test"))
    for key in required:
        if {row["label"] for row in subsets[key]} != {0, 1}:
            raise ValueError(f"В части {key} нужны оба класса. Проверьте манифесты и seed.")

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {"/".join(key): dict(Counter(row["label"] for row in part))
              for key, part in sorted(subsets.items())}
    print(json.dumps(counts, ensure_ascii=False), flush=True)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = make_model("resnet18")

    def paths(part: list[dict]) -> list[str]:
        return [row["path"] for row in part]

    def labels(part: list[dict]) -> list[int]:
        return [row["label"] for row in part]

    train_templates, val_templates, adapt, val_camera, test = (subsets[key] for key in required)
    history = train(model, paths(train_templates), labels(train_templates), args.epochs,
                    args.seed, device, lr=1e-4, aug="light", num_workers=args.num_workers)
    threshold = pick_threshold(labels(val_templates), predict(
        model, paths(val_templates), device, num_workers=args.num_workers))
    predictions = {"path": paths(test), "label": labels(test)}
    outcomes = {}
    for protocol in ("P4_joint_unseen", "P5_joint_unseen"):
        if protocol == "P5_joint_unseen":
            adapt_history = train(model, paths(adapt), labels(adapt), args.adapt_epochs,
                                  args.seed, device, lr=1e-4, num_workers=args.num_workers)
            threshold = pick_threshold(labels(val_camera), predict(
                model, paths(val_camera), device, num_workers=args.num_workers))
        scores = predict(model, paths(test), device, num_workers=args.num_workers)
        metrics = compute_metrics(np.asarray(labels(test)), scores, threshold)
        outcomes[protocol] = metrics["_confusion"]
        append_metrics(out / "metrics.csv", {
            "experiment": "E6_joint_transfer", "model": "resnet18", "protocol": protocol,
            "seed": args.seed, "threshold": threshold, **metrics,
            "note": "общие группы исходников для шаблонов и кадров",
        })
        predictions[protocol] = scores.tolist()
        print(f"{protocol}: AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}, "
              f"FNR@1%={metrics['fnr_at_fpr_1pct']:.4f}, confusion={metrics['_confusion']}", flush=True)
        torch.save({"arch": "resnet18", "state_dict": model.state_dict(), "threshold": threshold},
                   out / f"{protocol}.pt")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(predictions)
        writer.writerows(zip(*predictions.values(), strict=True))
    (out / "run.json").write_text(json.dumps({
        "seed": args.seed, "device": args.device, "counts": counts, "test_confusion": outcomes,
        "template_training": history, "camera_training": adapt_history,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
