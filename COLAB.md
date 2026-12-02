# Работа в Google Colab (T4)

Ноутбуки из `notebooks/` запускаются в Colab без ручной правки путей: все пути заданы
относительно корня репозитория, который определяется в первой ячейке.

## 1. Подготовка Google Drive

```
MyDrive/
└── hse-project/            # клон репозитория
    ├── src/ notebooks/ tools/ requirements.txt
    ├── data/               # сюда скачиваются и распаковываются данные
    └── results/            # метрики, графики, чекпоинты
```

Ноутбуки работают с папкой на Drive, чтобы результаты и веса не пропали при обрыве сессии.

## 2. Первая ячейка (шаблон)

```python
# @title 0. Окружение и данные
!pip -q install -r requirements.txt

import os, random, sys, zipfile, subprocess
from pathlib import Path
import numpy as np, pandas as pd, torch

from google.colab import drive
drive.mount('/content/drive')

REPO = Path('/content/drive/MyDrive/hse-project')
DATA = REPO / 'data'
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print('CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')

# данные: шаблоны и официальные разбиения
if not (DATA / 'templates' / 'templates' / 'Images').exists():
    !python src/download_data.py --files templates kfold_split hold_out_split --out {DATA} --unzip
```

## 3. Порядок запуска

| Ноутбук | Эксперимент | Что делает | Результат |
|---|---|---|---|
| `01_data_eda.ipynb` | E0, E1 | инвентаризация, карта утечек, разбор артефактов | `data/index.csv`, `data/index_stats.txt` |
| `02_baseline_protocols.ipynb` | E2 | признаки (ELA, шум, LBP, JPEG) и три протокола разбиения | `results/metrics.csv`, `results/feature_importance.csv` |
| `03_cnn_transfer.ipynb` | E3, E6, E7, E8 | ResNet18, перенос на кадры камеры, Grad-CAM, прототип | `results/metrics_*.csv`, `results/figures/`, `results/demo/` |

Ноутбуки используют уже обученные чекпоинты из `results/checkpoints/`. Если их нет,
модель сначала обучается:

```bash
python src/train_cnn.py --index data/controlled/manifest_templates.csv \
       --clips data/controlled/manifest_clips.csv --out results_cnn_long \
       --epochs 8 --aug light --lr 1e-4
```

## 4. Правила, чтобы всё воспроизводилось

1. **Seed** фиксируется в первой ячейке, значение пишется в `results/metrics.csv`.
2. **Порог** подбирается только на валидации и сохраняется в метриках прогона.
3. **Метрики** пишутся в `results/metrics.csv` через общий модуль `src/metrics.py`:
   это единое место истины для отчёта, презентации и README.
4. **Все ячейки с результатами должны быть выполнены**; перед сдачей:
   `jupyter nbconvert --execute --inplace notebooks/*.ipynb`.
5. **Сессия Colab ограничена** (около 12 часов): сохраняйте чекпоинты в
   `results/checkpoints/` после каждого обучения и не запускайте долгие прогоны в одной сессии.
6. **GPU**: перед долгим обучением проверьте `nvidia-smi` (T4, около 15 ГБ).
   При 224 px и batch 32 памяти хватает с большим запасом.
7. **Диск Colab** (около 78 ГБ): распаковывайте только нужные данные и убирайте
   временные архивы, например `rm -rf /content/clips`.

## 5. Локально (для EDA, baseline и отладки)

```bash
bash tools/setup.sh --data
```

На Apple Silicon доступен MPS (`device = "mps" if torch.backends.mps.is_available() else "cpu"`),
но обучение CNN всё равно быстрее идти на T4.
