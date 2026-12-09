"""Подбор модели и рабочих порогов камеры на зафиксированном общем разбиении."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from metrics import compute_metrics, pick_threshold
from train_cnn import make_model, predict, train


def load_model(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(checkpoint["arch"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("results_joint_transfer/split.csv"))
    parser.add_argument("--base", type=Path, default=Path("results_joint_transfer/P4_joint_unseen.pt"))
    parser.add_argument("--previous", type=Path, default=Path("results_joint_transfer/P5_joint_unseen.pt"))
    parser.add_argument("--template-demo", type=Path, default=Path("models/resnet18_P2_group_doc.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    with args.split.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assignments = {}
    for row in rows:
        for key in [row["group_id"], *row["origin_ids"].split("|")]:
            split = assignments.setdefault(key, row["split"])
            if split != row["split"]:
                raise ValueError(f"{key} встречается в группах {split} и {row['split']}")
    parts = {
        key: [row for row in rows if row["domain"] == "camera" and row["split"] in splits]
        for key, splits in {
            "train": {"source_train", "adaptation"}, "validation": {"validation"}, "test": {"test"},
        }.items()
    }

    def paths(key):
        return [r["path"] for r in parts[key]]

    def labels(key):
        return np.array([int(r["label"]) for r in parts[key]])

    def evaluate(model, key):
        return predict(model, paths(key), device, num_workers=0)

    def at_budgets(y, scores):
        return {str(budget): pick_threshold(y, scores, target_fpr=budget)
                for budget in (0.01, 0.05)}

    def validation_summary(scores):
        y = labels("validation")
        cuts = at_budgets(y, scores)
        measured = {fpr: compute_metrics(y, scores, cut) for fpr, cut in cuts.items()}
        key = (measured["0.01"]["_confusion"]["tp"], measured["0.05"]["_confusion"]["tp"],
               measured["0.01"]["roc_auc"])
        return key, cuts, measured

    args.out.mkdir(parents=True, exist_ok=False)
    print({key: len(part) for key, part in parts.items()}, flush=True)

    previous, previous_ck = load_model(args.previous)
    previous_result = validation_summary(evaluate(previous, "validation"))
    print(f"Предыдущая модель, валидация: {previous_result[0]}", flush=True)
    candidates = [("previous", previous_result, previous_ck)]
    histories = {}
    for epochs, learning_rate, aug in ((2, 1e-4, "full"), (3, 5e-5, "light")):
        name = f"camera_{epochs}ep_{aug}"
        model, ck = load_model(args.base)
        histories[name] = train(model, paths("train"), labels("train").tolist(), epochs,
                                42, device, lr=learning_rate, aug=aug, num_workers=0)
        result = validation_summary(evaluate(model, "validation"))
        print(f"{name}, валидация: {result[0]}", flush=True)
        ck["state_dict"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        candidates.append((name, result, ck))
        del model

    selected, result, checkpoint = max(candidates, key=lambda item: item[1][0])
    model = make_model(checkpoint["arch"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    scores = evaluate(model, "test")
    previous_scores = evaluate(previous, "test")
    demo, demo_ck = load_model(args.template_demo)
    demo_scores = evaluate(demo, "test")
    y = labels("test")
    # Старые шаблонные веса могли видеть исходники из теста камеры.
    # Сравнение на тех же кадрах описательное. Выбор весов сделан до него.
    demo_train = _template_training_ids()
    unseen = np.array([not (set(row["origin_ids"].split("|")) & demo_train)
                       for row in parts["test"]])
    summaries = {
        "selected": {key: compute_metrics(y, scores, cut) for key, cut in result[1].items()},
        "previous": compute_metrics(y, previous_scores, previous_ck["threshold"]),
        "template_demo_all_frames_descriptive": compute_metrics(y, demo_scores, demo_ck["threshold"]),
    }
    if len(np.unique(y[unseen])) == 2:
        summaries["no_demo_training_sources_subset"] = {
            "template_demo": compute_metrics(y[unseen], demo_scores[unseen], demo_ck["threshold"]),
            "selected": compute_metrics(y[unseen], scores[unseen], result[1]["0.01"]),
        }
    checkpoint["threshold"] = result[1]["0.01"]
    checkpoint["review_threshold"] = result[1]["0.05"]
    torch.save(checkpoint, args.out / "resnet18_camera.pt")
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "label", "selected", "previous", "template_demo", "unseen_for_demo"])
        writer.writerows(zip(paths("test"), y, scores, previous_scores, demo_scores, unseen, strict=True))
    report = {
        "selection_rule": "validation true positives at FPR <= 1%, then <= 5%, then AUC",
        "selected": selected, "seed": 42, "counts": {key: len(part) for key, part in parts.items()},
        "training": histories, "thresholds": result[1], "test": summaries,
        "validation": {name: valid[2] for name, valid, _ in candidates},
    }
    (args.out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"Выбрано на валидации: {selected}. Тест: {summaries}", flush=True)


def _template_training_ids() -> set[str]:
    from splits import group_split, load_index

    rows = load_index("data/controlled/manifest_templates.csv")
    training, _, _ = group_split(rows, seed=42)
    return {Path(value).stem for i in training for field in ("src", "second_src")
            if (value := rows[i].get(field)) not in ("", "None", None)}


if __name__ == "__main__":
    main()
