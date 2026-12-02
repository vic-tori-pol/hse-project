#!/usr/bin/env bash
# Подготовка окружения и данных одной командой (локально или в Colab).
#   bash tools/setup.sh            — только окружение
#   bash tools/setup.sh --data     — окружение + данные + производные наборы
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3
echo "== 1. Окружение (Python 3.10+) =="
if command -v uv >/dev/null 2>&1; then
  uv python install 3.11 >/dev/null 2>&1 || true
  uv venv --python 3.11 .venv >/dev/null 2>&1 || true
  uv pip install --python .venv/bin/python -r requirements.txt
else
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| MPS:', torch.backends.mps.is_available())"

if [ "${1:-}" != "--data" ]; then
  echo "== Готово. Для данных: bash tools/setup.sh --data"
  exit 0
fi

echo "== 2. Данные (открытые, CC BY-SA) =="
.venv/bin/python src/download_data.py --files templates kfold_split hold_out_split kfold_split_clips \
    --out data --unzip
.venv/bin/python src/fetch_clips_subset.py --out data/clips_subset --per-country 120 \
    --classes reals fakes --frames-per-doc 3 --threads 16 --with-annotations

echo "== 3. Производные наборы =="
.venv/bin/python src/build_index.py --root data/templates/templates --out data/index.csv
.venv/bin/python src/build_controlled.py --index data/index.csv \
    --clips data/clips_subset/manifest.csv --out data/controlled
.venv/bin/python src/build_aligned_camera.py --clips data/clips_subset --out data/aligned_camera

echo "== Готово =="
echo "Baseline:  .venv/bin/python src/run_baseline.py --index data/index.csv --out results"
echo "CNN:       .venv/bin/python src/train_cnn.py --index data/controlled/manifest_templates.csv \\"
echo "               --clips data/controlled/manifest_clips.csv --out results_controlled --epochs 5"
echo "Графики:   .venv/bin/python src/make_figures.py --out results/figures"
