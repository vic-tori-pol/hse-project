"""Выборочное получение кадров и аннотаций из удалённого архива clips.zip."""
from __future__ import annotations

import argparse
import random
import re
import struct
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLIPS_URLS = [
    "https://ndownloader.figshare.com/files/49514154",
    "http://datasets.cvc.uab.es/SIDTD/clips.zip",
]
FRAME_RE = re.compile(r"^(?P<doc>.+)_frame_(?P<frame>\d+)$")


def _http_get(url: str, start: int, end: int, timeout: int = 120) -> bytes:
    import urllib.request
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}",
                      "User-Agent": "Mozilla/5.0 (compatible; sidtd/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(?:\d+|\*)", r.headers.get("Content-Range", ""))
        if r.status != 206 or not match or (int(match[1]), int(match[2])) != (start, end):
            raise ValueError(f"Сервер не вернул диапазон {start}-{end}")
        data = r.read(end - start + 1)
        if len(data) != end - start + 1:
            raise ValueError(f"Неполный диапазон {start}-{end}")
        return data


def read_catalog(url: str) -> dict[str, tuple[int, int, int, int]]:
    """Координаты сжатых данных и CRC для каждого элемента архива."""
    from remotezip import RemoteZip
    with RemoteZip(url) as z:
        return {i.filename: (i.header_offset, i.compress_size, i.compress_type, i.CRC)
                for i in z.infolist()}


def pick_members(names: list[str], countries: list[str], per_country: int,
                 seed: int = 42, classes: tuple[str, ...] = ("reals", "fakes"),
                 frames_per_doc: int = 3, balance: bool = True) -> list[str]:
    """Подвыборка кадров по странам и по документам: все кадры одного документа
    (одного видео) держим вместе — иначе появится утечка между кадрами.

    balance=True — по каждой стране берём одинаковое число видео с подлинными и
    поддельными кадрами (подделок в SIDTD на порядок меньше), иначе тест будет
    несбалансированным.
    """
    rng = random.Random(seed)
    by_country: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for n in names:
        if not n.endswith(".jpg"):
            continue
        parts = n.split("/")
        cls = "fakes" if "fakes" in parts else ("reals" if "reals" in parts else "")
        if cls not in classes:
            continue
        base = parts[-1]
        if base.endswith("_extracted.jpg"):
            base = base[: -len("_extracted.jpg")]
        m = FRAME_RE.match(base[:-4] if base.endswith(".jpg") else base)
        if not m:
            continue
        country = m.group("doc").split("_")[0]
        if countries and country not in countries:
            continue
        by_country[country][cls][m.group("doc")].append(n)

    picked: list[str] = []
    for country, per_cls in sorted(by_country.items()):
        # сколько видео брать на класс
        counts = {cls: len(docs) for cls, docs in per_cls.items()}
        n_videos = min(counts.values()) if balance else max(counts.values())
        n_videos = max(1, min(n_videos, max(1, per_country // max(1, frames_per_doc))))
        for cls, docs in sorted(per_cls.items()):
            doc_list = sorted(docs)
            rng.shuffle(doc_list)
            for d in doc_list[:n_videos]:
                picked.extend(sorted(docs[d])[:frames_per_doc])
    return picked


def extract_member(url: str, header_offset: int, compress_size: int, compress_type: int,
                   retries: int = 6) -> bytes:
    """Скачивает сжатые данные элемента ZIP и распаковывает их."""
    # локальный заголовок: 30 байт + имя + extra
    head = _http_get(url, header_offset, header_offset + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Не локальный заголовок ZIP по смещению {header_offset}")
    fname_len, extra_len = struct.unpack("<HH", head[26:30])
    data_off = header_offset + 30 + fname_len + extra_len
    raw = b""
    for attempt in range(retries):
        try:
            raw = _http_get(url, data_off, data_off + compress_size - 1)
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"  [обрыв] offset {data_off}: {exc}", flush=True)
            time.sleep(3)
    if compress_type == 0:
        return raw
    if compress_type == 8:
        return zlib.decompress(raw, -15)
    raise RuntimeError(f"Неподдерживаемый метод сжатия {compress_type}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/clips")
    ap.add_argument("--countries", nargs="*", default=[])
    ap.add_argument("--per-country", type=int, default=120)
    ap.add_argument("--classes", nargs="*", default=["reals", "fakes"], choices=["reals", "fakes"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--catalog-url", default=CLIPS_URLS[0])
    ap.add_argument("--frames-per-doc", type=int, default=3)
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--with-annotations", action="store_true",
                    help="дополнительно скачать JSON-аннотации (координаты документа в кадре)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[catalog] читаю центральный каталог {args.catalog_url}", flush=True)
    catalog = read_catalog(args.catalog_url)
    print(f"[catalog] элементов: {len(catalog)}", flush=True)

    members = pick_members(list(catalog), args.countries, args.per_country, args.seed,
                           tuple(args.classes), args.frames_per_doc, not args.no_balance)

    if args.with_annotations:
        wanted = set()
        for m in members:
            base = m.rsplit("/", 1)[-1].replace(".jpg", "")
            base = base.replace("_extracted", "")   # у кадров с подделкой в имени есть суффикс
            wanted.add(f"clips/annotations/{m.split('/')[2]}/{base}_info.json")
        ann = [n for n in catalog if n in wanted]
        print(f"[pick] аннотаций найдено: {len(ann)} из {len(wanted)}", flush=True)
        members = members + ann
    print(f"[pick] выбрано {len(members)} файлов", flush=True)

    todo = [m for m in members if not (out / m).is_file() or (out / m).stat().st_size == 0]
    print(f"[pick] к скачиванию: {len(todo)}", flush=True)

    def fetch(name: str) -> str:
        header_offset, compress_size, compress_type, crc = catalog[name]
        target = out / name
        if target.exists() and target.stat().st_size > 0:
            return name
        errors = []
        urls = list(dict.fromkeys([args.catalog_url, *CLIPS_URLS]))
        for url in urls:
            try:
                data = extract_member(url, header_offset, compress_size, compress_type)
                if zlib.crc32(data) != crc:
                    raise ValueError(f"Контрольная сумма элемента не совпала: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_name(f".{target.name}.part")
                temp.write_bytes(data)
                temp.replace(target)
                return name
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url.split('/')[2]}: {exc}")
        raise RuntimeError(f"Не удалось получить {name}: {'; '.join(errors)}")

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for _ in ex.map(fetch, todo):
            done += 1
            if done % 50 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(todo)} ({done/el:.1f} файлов/с)", flush=True)
    print(f"[ok] скачано {done} файлов за {(time.time()-t0)/60:.1f} мин -> {out}")


if __name__ == "__main__":
    sys.exit(main())
