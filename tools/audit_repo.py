"""Аудит репозитория: проверка перекрёстных ссылок в текстах и команд в README.

    python tools/audit_repo.py --repo . --data-branch /tmp/hse-data
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--data-branch", default="", help="папка ветки с данными")
    args = ap.parse_args()
    repo = Path(args.repo)
    data = Path(args.data_branch) if args.data_branch else None

    problems = []

    # 1) упомянутые файлы существуют
    for md in sorted(repo.glob("*.md")) + sorted(repo.glob("docs/*.md")):
        text = md.read_text(encoding="utf-8")
        for ref in sorted(set(re.findall(r"`((?:src|tools|notebooks|data|results)/[\w./-]+)`", text))):
            if ref.startswith("data/") and data and (data / ref).exists():
                continue
            if (repo / ref).exists():
                continue
            if ref.endswith("/") :
                continue
            problems.append(f"{md.name}: ссылка на несуществующий путь {ref}")

    # 2) команды из README: файлы существуют, флаги есть в скриптах
    readme = (repo / "README.md").read_text(encoding="utf-8")
    for cmd in re.findall(r"python (src/[\w./]+\.py)((?:[^\n`]|\\\n)*)", readme):
        script, args_part = cmd
        path = repo / script
        if not path.exists():
            problems.append(f"README: команда ссылается на несуществующий скрипт {script}")
            continue
        source = path.read_text(encoding="utf-8")
        for flag in re.findall(r"--([a-z][\w-]+)", args_part):
            if f'"--{flag}"' not in source and f"'--{flag}'" not in source:
                problems.append(f"README: у {script} нет флага --{flag}")

    # 3) упоминания ноутбуков существуют
    for md in sorted(repo.glob("*.md")):
        for nb in set(re.findall(r"`(\d{2}_[\w]+\.ipynb)`", md.read_text(encoding="utf-8"))):
            if not (repo / "notebooks" / nb).exists():
                problems.append(f"{md.name}: упомянут несуществующий ноутбук {nb}")

    # 4) в текстах нет путей и следов инструментов
    for md in sorted(repo.glob("*.md")) + sorted(repo.glob("docs/*.md")):
        text = md.read_text(encoding="utf-8")
        for bad in ("/Users/", "Майнор", "TODO", "FIXME", "check_consistency"):
            if bad in text:
                problems.append(f"{md.name}: найдено '{bad}'")

    if problems:
        print(f"замечаний: {len(problems)}")
        for p in problems:
            print("  -", p)
    else:
        print("замечаний нет: все ссылки, флаги и файлы на месте")


if __name__ == "__main__":
    main()
