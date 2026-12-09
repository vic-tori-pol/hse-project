"""Скачивание датасета SIDTD по HTTP Range с докачкой и проверкой по MD5."""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRRORS = {
    "templates": {
        "figshare": "https://ndownloader.figshare.com/files/49511154",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/templates.zip",
        "md5": "a790947e773686a2f1b2ab35be0ae38d",
    },
    "clips": {
        "figshare": "https://ndownloader.figshare.com/files/49514154",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/clips.zip",
        "md5": "996202bc7780f8ec346f779c912be10b",
    },
    "kfold_split": {
        "figshare": "https://ndownloader.figshare.com/files/49510851",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/split_kfold.zip",
        "md5": "",
    },
    "hold_out_split": {
        "figshare": "https://ndownloader.figshare.com/files/49510854",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/split_normal.zip",
        "md5": "",
    },
    "kfold_split_clips": {
        "figshare": "https://ndownloader.figshare.com/files/49510866",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/split_kfold_unbalanced.zip",
        "md5": "",
    },
    "few_shot_split": {
        "figshare": "https://ndownloader.figshare.com/files/49510848",
        "cvc": "http://datasets.cvc.uab.es/SIDTD/split_shot.zip",
        "md5": "",
    },
}


def _request(url: str, start: int | None = None, end: int | None = None, timeout: int = 60):
    headers = {"User-Agent": "Mozilla/5.0 (compatible; sidtd-downloader/1.0)"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def remote_size(url: str) -> int | None:
    """Размер файла: пробуем Content-Range (Range 0-0), затем Content-Length."""
    try:
        with _request(url, 0, 0) as r:
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                return int(cr.split("/")[-1])
            cl = r.headers.get("Content-Length")
            if cl:
                return int(cl)
    except Exception:  # noqa: BLE001
        pass
    try:
        with _request(url) as r:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl else None
    except Exception:  # noqa: BLE001
        return None


def _download_part(url: str, part: Path, start: int, end: int, retries: int = 40) -> None:
    """Докачивает байты [start, end] в part. Каждый запрос берёт ТОЛЬКО недостающее."""
    expected = end - start + 1
    last_err = ""
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have >= expected:
            if have > expected:  # защита от «лишних» байтов
                with part.open("r+b") as f:
                    f.truncate(expected)
            return
        try:
            with _request(url, start + have, end, timeout=120) as r:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(?:\d+|\*)",
                                     r.headers.get("Content-Range", ""))
                if r.status != 206 or not match or (int(match[1]), int(match[2])) != (start + have, end):
                    raise ValueError(f"Сервер не вернул диапазон {start + have}-{end}")
                with part.open("ab") as f:
                    remaining = expected - have
                    while remaining:
                        block = r.read(min(1 << 20, remaining))
                        if not block:
                            break
                        f.write(block)
                        remaining -= len(block)
                if remaining == 0:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            print(f"  [обрыв] {part.name} @{part.stat().st_size if part.exists() else 0}: {last_err}", flush=True)
            time.sleep(min(30, 2 + attempt))
    have = part.stat().st_size if part.exists() else 0
    raise RuntimeError(f"Не удалось докачать {part.name}: {have}/{expected} ({last_err})")


def md5sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def download(name: str, out: Path, threads: int = 8) -> Path:
    if threads < 1:
        raise ValueError("Число потоков должно быть положительным")
    meta = MIRRORS[name]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        if not meta["md5"] or md5sum(out) == meta["md5"]:
            print(f"[skip] {out.name}: уже скачан")
            return out
        print(f"[warn] {out.name} есть, но MD5 не совпал — перекачиваем")

    url, total = None, None
    sources: list[tuple[str, int]] = []
    for candidate in (meta["figshare"], meta["cvc"]):
        size = remote_size(candidate)
        if size:
            sources.append((candidate, size))
    if not sources:
        raise RuntimeError(f"Не удалось определить размер {name}")
    total = sources[0][1]
    url = sources[0][0]
    if len(sources) > 1 and sources[1][1] != total:
        print(f"[warn] размеры зеркал различаются ({total} vs {sources[1][1]}) — берём первое")
        sources = sources[:1]

    print(f"[dl] {out.name}: {total/1e9:.2f} GB, потоков {threads}, "
          f"зеркал: {len(sources)} ({', '.join(u.split('/')[2] for u, _ in sources)})", flush=True)
    # Старые части пригодны только при тех же границах и зеркале.
    prefix = hashlib.sha256(f"{sources!r}:{threads}".encode()).hexdigest()[:12]
    tmp = out.with_suffix(out.suffix + f".{prefix}.parts")
    tmp.mkdir(exist_ok=True)

    chunk = (total + threads - 1) // threads
    jobs = []
    for i in range(threads):
        s = i * chunk
        e = min(s + chunk - 1, total - 1)
        if s > e:
            break
        jobs.append((tmp / f"part_{i}", s, e, sources[i % len(sources)][0]))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(_download_part, url, p, s, e) for p, s, e, url in jobs]
        for f in futs:
            f.result()

    assembled = tmp / "assembled.zip"
    with assembled.open("wb") as fo:
        for p, _, _, _ in jobs:
            with p.open("rb") as fi:
                while blk := fi.read(1 << 22):
                    fo.write(blk)
    size = assembled.stat().st_size
    dt = time.time() - t0
    print(f"[ok] {out.name}: {size/1e9:.2f} GB за {dt/60:.1f} мин ({size/dt/1e6:.2f} МБ/с)")
    if size != total:
        raise RuntimeError(f"Размер не сошёлся: {size} != {total}")
    if meta["md5"]:
        digest = md5sum(assembled)
        if digest == meta["md5"]:
            print(f"[md5] OK: {digest}")
        else:
            # При повторном запуске повреждённые части надо скачать заново.
            for p, _, _, _ in jobs:
                p.unlink()
            raise RuntimeError(f"MD5 не совпал: {digest} != {meta['md5']}")
    assembled.replace(out)
    for p, _, _, _ in jobs:
        p.unlink()
    tmp.rmdir()
    return out


def unzip(path: Path, dest: Path, members_prefix: list[str] | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if members_prefix:
            names = [n for n in names if any(n.startswith(p) for p in members_prefix)]
        print(f"[unzip] {path.name}: {len(names)} файлов -> {dest}", flush=True)
        for i, n in enumerate(names):
            if n.endswith("/"):
                continue
            target = (dest / n).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError(f"Путь за пределами каталога распаковки: {n}")
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with z.open(n) as src, tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False,
                ) as f:
                    temporary = Path(f.name)
                    while blk := src.read(1 << 22):
                        f.write(blk)
                temporary.replace(target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            if i % 5000 == 0:
                print(f"  {i}/{len(names)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["templates"], choices=sorted(MIRRORS))
    ap.add_argument("--out", default="data")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--unzip", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for name in args.files:
        p = download(name, out / f"{name}.zip", args.threads)
        if args.unzip:
            unzip(p, out)


if __name__ == "__main__":
    sys.exit(main())
