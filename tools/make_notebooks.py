"""Генерация ноутбуков проекта и их выполнение (сохранение выводов всех ячеек)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

NB_DIR = Path("notebooks")
KERNEL = "python3"


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


SETUP = """import os, sys, json, subprocess, zipfile
from pathlib import Path

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

DATA = REPO / "data"
OUT = REPO / "results"
OUT.mkdir(exist_ok=True)

import numpy as np, pandas as pd
print("python:", sys.version.split()[0])
print("данные:", DATA.relative_to(REPO))
"""


def notebook_eda() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# E0–E1. Инвентаризация данных и анализ артефактов\n\n"
           "Проверяем лицензию и состав датасета SIDTD, строим карту «подделка → её исходники» "
           "и компоненты связности для честных разбиений, затем смотрим, чем подлинные и "
           "поддельные объекты различаются вне содержания."),
        code(SETUP),
        md("## 1. Индекс объектов и компоненты связности"),
        code("""import subprocess, sys
_ = subprocess.run([sys.executable, "src/build_index.py", "--root", "data/templates/templates",
                    "--out", "data/index.csv", "--stats", "data/index_stats.txt"], check=True)"""),
        code("""index = pd.read_csv("data/index.csv")
print("объектов:", len(index), "| подделок:", int(index["label"].sum()))
print(index.groupby(["label_name", "ctype"]).size())"""),
        md("## 2. Размеры компонент связности: сколько объектов связаны между собой"),
        code("""groups = index.groupby("group_id").agg(n=("label", "size"), fake=("label", "sum"))
linked = groups[groups["n"] > 1]
print(f"компонент: {len(groups)}, из них связанных: {len(linked)}")
print(f"объектов в связанных компонентах: {int(linked['n'].sum())} из {len(index)} "
      f"({linked['n'].sum()/len(index):.1%})")
print(groups.sort_values("n", ascending=False).head(8))"""),
        md("## 3. Артефакты происхождения: качество JPEG, размер файла, разрешение"),
        code("""from PIL import Image
import numpy as np

def qtable_mean(path):
    with Image.open(path) as im:
        q = getattr(im, "quantization", None)
        if not q:
            return 0.0
        return float(np.mean([np.mean(t) for t in q.values()]))

sample = index.sample(300, random_state=42)
rows = []
for _, r in sample.iterrows():
    p = Path(r["path"])
    with Image.open(p) as im:
        size = im.size
    rows.append({"label": r["label_name"], "qtable": qtable_mean(p),
                 "size_kb": p.stat().st_size / 1024, "width": size[0], "height": size[1]})
art = pd.DataFrame(rows)
print(art.groupby("label").agg(["mean", "median"]).round(2).T)"""),
        md("Вывод: подлинные и поддельные шаблоны различаются качеством JPEG и размером файла, "
           "а в кадрах камеры — форматом хранения, разрешением и кадрированием. Это артефакты "
           "происхождения, а не следы подделки: их нужно нейтрализовать, чтобы измерять "
           "способность модели обнаруживать подделку."),
    ]
    return nb


def notebook_baseline() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# E2. Baseline на классических признаках и сравнение протоколов разбиения\n\n"
           "Признаки: ELA (7 уровней пересжатия), шум, LBP, JPEG-статистика, глобальная геометрия. "
           "Модель: градиентный бустинг. Порог подбирается на валидации, тест используется один раз."),
        code(SETUP),
        md("## 1. Признаки"),
        code("""import features
print("признаков на изображение:", features.N_FEATURES)"""),
        md("## 2. Обучение и оценка по трём протоколам"),
        code("""_ = subprocess.run([sys.executable, "src/run_baseline.py", "--index", "data/index.csv",
                    "--out", "results", "--n-jobs", "8"], check=True)"""),
        code("""metrics = pd.read_csv("results/metrics.csv")
cols = ["experiment", "protocol", "n_test", "roc_auc", "pr_auc", "f1", "eer",
        "fnr_at_fpr_1pct", "fpr_at_fnr_10pct", "note"]
print(metrics[cols].round(4).to_string(index=False))"""),
        md("## 3. Важность признаков: на сырых данных качество обеспечивается одним техническим признаком"),
        code("""imp = pd.read_csv("results/feature_importance_raw.csv")
print(imp.head(10).to_string(index=False))"""),
        md("Вывод: на сырых данных AUC = 1,0000 при любом протоколе, а доминирующий признак "
           "`jpeg_qtable` показывает, что модель классифицирует способ хранения файла. "
           "После нейтрализации артефактов качество падает, особенно при переносе на незнакомые "
           "страны, а доля пропущенных подделок при 1 % ложных срабатываний достигает десятков процентов."),
    ]
    return nb


def notebook_cnn() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# E3, E6, E7, E8. Нейросеть, перенос на кадры камеры, объяснимость и прототип\n\n"
           "Используются обученные чекпоинты из results/checkpoints. Модель ResNet18: "
           "оценка на шаблонах по трём протоколам, перенос на кадры камеры и дообучение, "
           "карты Grad-CAM и работа прототипа predict.py."),
        code(SETUP),
        md("## 1. Метрики обучения и переноса"),
        code("""import glob
for f in sorted(glob.glob("results/metrics_*.csv")):
    df = pd.read_csv(f)
    cols = ["experiment", "model", "protocol", "roc_auc", "f1", "eer", "fnr_at_fpr_1pct"]
    print(f"--- {f}")
    print(df[cols].round(4).to_string(index=False), "\\n")"""),
        md("## 2. Grad-CAM: на какие области смотрит модель"),
        code("""ckpt = sorted(glob.glob("results/checkpoints/resnet18_P2_group_doc.pt"))
if ckpt:
    _ = subprocess.run([sys.executable, "src/gradcam.py", "--checkpoint", ckpt[0],
                        "--index", "data/controlled/manifest_templates.csv",
                        "--out", "results/figures"], check=True)
else:
    print("чекпоинт не найден: сначала обучите модену командой src/train_cnn.py")"""),
        code("""from IPython.display import Image as IPImage, display
import glob
for f in sorted(glob.glob("results/figures/fig_gradcam.png")):
    display(IPImage(filename=f))"""),
        md("## 3. Прототип: вердикт по одному файлу"),
        code("""ckpt = sorted(glob.glob("results/checkpoints/resnet18_P2_group_doc.pt"))
if not (DATA / "demo" / "templates").exists():
    with zipfile.ZipFile(DATA / "demo_sample.zip") as z:
        z.extractall(DATA)
demo = sorted((DATA / "demo" / "templates" / "fakes").glob("*.jpg"))[:3]
print("примеров из демо-выборки:", len(demo))
if ckpt and demo:
    _ = subprocess.run([sys.executable, "src/predict.py", "--image", str(demo[0]),
                        "--weights", ckpt[0], "--out", "results/demo"], check=True)
else:
    print("нужны чекпоинт и демо-выборка")"""),
        md("## 4. Разбор по странам и типам подделок"),
        code("""_ = subprocess.run([sys.executable, "src/analysis_extra.py",
                    "--index", "data/index.csv", "--results", "results",
                    "--cnn-results", "results_cnn_long", "--out", "results"], check=True)"""),
        code("""p = "results/figures/errors_by_ctype.txt"
print(open(p, encoding="utf-8").read() if os.path.exists(p) else "файл не найден")
per_country = pd.read_csv("results/analysis_per_country.csv")
print(per_country.round(4).to_string(index=False))"""),
    ]
    return nb


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, builder in (("01_data_eda.ipynb", notebook_eda),
                           ("02_baseline_protocols.ipynb", notebook_baseline),
                           ("03_cnn_transfer.ipynb", notebook_cnn)):
        nb = builder()
        nb.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python",
                                           "name": "python3"},
                            "language_info": {"name": "python", "version": "3.11"}})
        path = NB_DIR / name
        nbf.write(nb, str(path))
        print(f"[nb] {path} создан, выполняю…", flush=True)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                        "--execute", "--inplace", "--ExecutePreprocessor.timeout=3600",
                        str(path)], check=True)
        nb = nbformat.read(path, as_version=4)
        for cell in nb.cells:
            cell.metadata.pop("execution", None)
        nbformat.write(nb, str(path))
        print(f"[nb] {path} выполнен", flush=True)


if __name__ == "__main__":
    main()
