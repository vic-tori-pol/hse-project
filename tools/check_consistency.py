"""
Сверка чисел между отчётом, презентацией, README и файлами метрик.

Проверяются два направления:
  1) ключевые значения из метрик должны присутствовать в документах;
  2) числа, похожие на метрики, в отчёте не должны противоречить метрикам.

Запуск:
    python tools/check_consistency.py --report docs/Отчёт.md \
        --readme README.md --results results --controlled results_controlled \
        --camera results_camera --cnn results_cnn_long
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

KEY = [
    ("E2_baseline", "P1_random", "roc_auc", "сырые шаблоны, случайное"),
    ("E2_baseline", "P2_group_doc", "roc_auc", "сырые шаблоны, по документу"),
    ("E2_baseline", "P2_group_doc", "fnr_at_fpr_1pct", "сырые шаблоны, по документу"),
    ("E2_baseline", "P3_loco_3countries", "roc_auc", "сырые шаблоны, по странам"),
    ("E2_baseline", "P1_random", "roc_auc", "контролируемые, случайное"),
    ("E2_baseline", "P2_group_doc", "roc_auc", "контролируемые, по документу"),
    ("E2_baseline", "P2_group_doc", "fnr_at_fpr_1pct", "контролируемые, по документу"),
    ("E2_baseline", "P3_loco_3countries", "roc_auc", "контролируемые, по странам"),
    ("E2_baseline", "P3_loco_3countries", "fnr_at_fpr_1pct", "контролируемые, по странам"),
    ("E2_baseline", "P2_group_doc", "roc_auc", "камера, по документу"),
    ("E2_baseline", "P2_group_doc", "fnr_at_fpr_1pct", "камера, по документу"),
    ("E2_control_logreg", "P2_group_doc", "roc_auc", "контрольная логрегрессия"),
    ("E3_cnn", "P1_random", "roc_auc", "CNN, случайное"),
    ("E3_cnn", "P2_group_doc", "roc_auc", "CNN, по документу"),
    ("E3_cnn", "P2_group_doc", "fnr_at_fpr_1pct", "CNN, по документу"),
    ("E3_cnn", "P3_loco_3countries", "roc_auc", "CNN, по странам"),
    ("E6_transfer", "P4_cross_domain", "roc_auc", "перенос на камеру"),
    ("E6_transfer", "P5_finetune_camera", "roc_auc", "дообучение на камере"),
    ("E6_joint_transfer", "P4_joint_unseen", "roc_auc", "перенос на новые документы"),
    ("E6_joint_transfer", "P5_joint_unseen", "roc_auc", "дообучение, тест на новых документах"),
]


def read_all(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        p = Path(d) / "metrics.csv"
        if not p.exists():
            p = Path(d) / "metrics_all.csv"
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["_dir"] = d
                rows.append(r)
    return rows


def read_extra(path: Path) -> list[dict]:
    """Значения из дополнительных таблиц: устойчивость, разбор по странам."""
    out = []
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k in ("roc_auc", "f1", "fnr_at_fpr_1pct", "recall_fakes", "recall",
                         "missed_share"):
                    try:
                        out.append({"field": k, "value": float(v)})
                    except (TypeError, ValueError):
                        pass
    return out


def variants(x: float) -> list[str]:
    out = []
    for nd in (2, 3, 4):
        out.append(f"{x:.{nd}f}".replace(".", ","))
        out.append(f"{x:.{nd}f}")
    for p in (0, 1):
        out.append(f"{x*100:.{p}f}".replace(".", ",") + " %")
        out.append(f"{x*100:.{p}f} %")
    return out


def text_of(path: Path) -> str:
    if path.suffix == ".pdf":
        try:
            import subprocess
            return subprocess.run(["pdftotext", str(path), "-"], capture_output=True,
                                  text=True, check=True).stdout
        except Exception:  # noqa: BLE001
            return ""
    return path.read_text(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="docs/Отчёт.md")
    ap.add_argument("--slides", type=Path, help="опциональный путь к внешней презентации в PDF")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--results", default="results")
    ap.add_argument("--controlled", default="results_controlled")
    ap.add_argument("--camera", default="results_camera")
    ap.add_argument("--cnn", default="results_cnn_long")
    ap.add_argument("--cnn3", default="results_cnn_3ep_controlled")
    ap.add_argument("--cnn3raw", default="results_cnn_3ep_raw")
    ap.add_argument("--cnnraw", default="results_cnn_8ep_raw")
    ap.add_argument("--joint", default="results_joint_transfer")
    ap.add_argument("--tuned", default="results_camera_tuned")
    args = ap.parse_args()

    rows = read_all([args.results, args.controlled, args.camera, args.cnn,
                     args.cnn3, args.cnn3raw, args.cnnraw, args.joint])
    docs = {"README": text_of(Path(args.readme))}
    sources = [("отчёт", Path(args.report))]
    if args.slides is not None:
        sources.append(("презентация", args.slides))
    for label, path in sources:
        if path.is_file():
            docs[label] = text_of(path)
        else:
            print(f"[skip] {label}: {path} отсутствует")

    missing = []
    for experiment, protocol, field, label in KEY:
        if label.startswith("сырые шаблоны"):
            directory = args.results
        elif label.startswith("камера,"):
            directory = args.camera
        elif experiment.startswith("E2"):
            directory = args.controlled
        elif experiment == "E6_joint_transfer":
            directory = args.joint
        else:
            directory = args.cnn
        cand = [r for r in rows if r["_dir"] == directory
                and r["experiment"] == experiment and r["protocol"] == protocol]
        if not cand:
            missing.append((label, field, "нет такой строки в метриках"))
            continue
        val = float(cand[-1][field])
        vs = variants(val)
        where = [name for name, txt in docs.items() if any(v in txt for v in vs)]
        if not where:
            missing.append((label, field, f"значение {val} не найдено ни в одном документе"))

    tuned_test = json.loads((Path(args.tuned) / "evaluation.json").read_text(
        encoding="utf-8"
    ))["test"]
    camera_cases = (
        ("предыдущая", tuned_test["previous"]),
        ("strict", tuned_test["selected"]["0.01"]),
        ("review", tuned_test["selected"]["0.05"]),
    )
    camera_checks = []
    for mode, metrics in camera_cases:
        counts = metrics["_confusion"]
        fnr = 100 * counts["fn"] / (counts["fn"] + counts["tp"])
        fpr = 100 * counts["fp"] / (counts["fp"] + counts["tn"])
        camera_checks.append((mode, "пропуски", f'{counts["fn"]} ({fnr:.1f} %)'))
        camera_checks.append((mode, "ложные срабатывания", f'{counts["fp"]} ({fpr:.2f} %)'))
    camera_checks.append(("новая модель", "roc_auc", f'{camera_cases[1][1]["roc_auc"]:.4f}'))
    camera_doc = "отчёт" if "отчёт" in docs else "README"
    for mode, field, value in camera_checks:
        value = value.replace(".", ",")
        if value not in docs[camera_doc]:
            missing.append((mode, field, f"{value} отсутствует в документе «{camera_doc}»"))

    print(f"ключевых значений проверено: {len(KEY) + len(camera_checks)}")
    if missing:
        print("не найдено в документах:")
        for label, field, why in missing:
            print(f"  {label} ({field}): {why}")
    else:
        print("все ключевые значения найдены в документах")

    # обратная проверка: числа вида 0,xxxx в отчёте должны встречаться в метриках
    metric_values = set()
    for r in rows:
        for field in ("roc_auc", "pr_auc", "f1", "eer", "fnr_at_fpr_1pct", "fpr_at_fnr_10pct"):
            try:
                metric_values.update(variants(float(r[field])))
            except (TypeError, ValueError):
                pass
    for r in read_extra(Path(args.results) / "robustness.csv"):
        metric_values.update(variants(r["value"]))
    for r in read_extra(Path(args.results) / "analysis_per_country.csv"):
        metric_values.update(variants(r["value"]))
    for r in read_extra(Path(args.results) / "analysis_per_ctype.csv"):
        metric_values.update(variants(r["value"]))
    camera_metrics = [metrics for _, metrics in camera_cases]
    camera_metrics.extend(tuned_test["no_demo_training_sources_subset"].values())
    for metrics in camera_metrics:
        for field in ("roc_auc", "pr_auc", "f1", "eer", "fnr_at_fpr_1pct", "fpr_at_fnr_10pct"):
            metric_values.update(variants(metrics[field]))
    for fname in ("feature_importance_raw.csv", "feature_importance_controlled.csv"):
        fpath = Path(args.results) / fname
        if fpath.exists():
            with fpath.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        metric_values.update(variants(float(r["importance"])))
                    except (TypeError, ValueError):
                        pass
    report = docs.get("отчёт", "")
    candidates = set(re.findall(r"\d[,\d]*,\d{3,4}\b", report))
    numeric = []
    for c in metric_values:
        try:
            numeric.append(float(c.replace(",", ".").replace(" %", "")))
        except ValueError:
            pass
    unknown = []
    for c in sorted(candidates):
        try:
            x = float(c.replace(",", "."))
        except ValueError:
            continue
        if not any(abs(x - v) <= 0.0015 for v in numeric):
            unknown.append(c)
    print(f"\nчисел вида 0,xxx в отчёте: {len(candidates)}, из них не найдено в метриках: "
          f"{len(unknown)}")
    if unknown:
        print("  ", ", ".join(sorted(unknown)[:20]))
    if missing or unknown:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
