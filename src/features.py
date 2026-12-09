"""Классические признаки: ELA, шум, LBP, JPEG-статистика, глобальная геометрия."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

ELA_QUALITIES = (95, 90, 85, 75, 60, 45, 30)


def _ela_features(img: np.ndarray, qualities=ELA_QUALITIES) -> list[float]:
    """Error Level Analysis: пересжимаем и смотрим на ошибку пересжатия."""
    feats: list[float] = []
    h, w = img.shape[:2]
    scale = min(1.0, 512 / max(h, w))
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else img
    for q in qualities:
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        rec = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if rec.shape != small.shape:
            rec = cv2.resize(rec, (small.shape[1], small.shape[0]))
        diff = cv2.absdiff(small, rec).astype(np.float32)
        feats.extend([float(diff.mean()), float(diff.std()), float(diff.max()),
                      float(np.percentile(diff, 99)), float(np.percentile(diff, 95))])
    return feats


def _noise_features(gray: np.ndarray) -> list[float]:
    """Оценка шума: остаток после медианного фильтра (kernel 3x3)."""
    med = cv2.medianBlur(gray, 3).astype(np.float32)
    resid = gray.astype(np.float32) - med
    hp = resid - cv2.GaussianBlur(resid, (0, 0), 3)
    var = float(hp.var())
    a = resid.ravel() - resid.mean()
    b = gray.astype(np.float32).ravel() - gray.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    corr = float((a * b).sum() / denom) if denom > 0 else 0.0
    return [var, float(resid.std()), corr, float(np.abs(hp).mean())]


def _lbp_features(gray: np.ndarray) -> list[float]:
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    return [float(x) for x in hist]


def _jpeg_features(source: Path | io.BytesIO, gray: np.ndarray) -> list[float]:
    """Оценка качества JPEG по таблице квантования + блочность + резкость."""
    qf = 0.0
    try:
        with Image.open(source) as im:
            tables = getattr(im, "quantization", None)
            if tables:
                qf = float(np.mean([np.mean(t) for t in tables.values()]))
    except Exception:  # noqa: BLE001
        qf = 0.0
    # блочность: средняя разница по сетке 8 px
    d = np.abs(np.diff(gray.astype(np.float32), axis=1))
    block = float(d[:, 7::8].mean() - d[:, ::8].mean()) if d.shape[1] >= 8 else 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F).var()
    return [qf, block, float(np.log1p(lap))]


def _global_features(img: np.ndarray, gray: np.ndarray) -> list[float]:
    b, g, r = cv2.split(img)
    edges = cv2.Canny(gray, 80, 160)
    return [float(b.mean()), float(b.std()), float(g.mean()), float(g.std()),
            float(r.mean()), float(r.std()), float(edges.mean() / 255.0),
            float(cv2.meanStdDev(gray)[1][0, 0])]


def extract(path: str | Path | bytes) -> list[float]:
    """Возвращает вектор признаков для одного изображения."""
    if isinstance(path, bytes):
        source = io.BytesIO(path)
        img = cv2.imdecode(np.frombuffer(path, np.uint8), cv2.IMREAD_COLOR)
    else:
        source = Path(path)
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if img is None:
        name = "изображение из буфера" if isinstance(path, bytes) else path
        raise ValueError(f"Не удалось прочитать {name}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feats: list[float] = []
    feats += _ela_features(img)
    feats += _noise_features(gray)
    feats += _lbp_features(gray)
    feats += _jpeg_features(source, gray)
    feats += _global_features(img, gray)
    return feats


N_FEATURES = 7 * 5 + 4 + 10 + 3 + 8
