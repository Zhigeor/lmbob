"""Чистая копия решения для организаторов: весь код + данные + ответ + единый файл со всем кодом.

Берёт закоммиченное состояние ветки (git archive), убирает внутренние заметки команды,
добавляет ALL_CODE.md (весь Python-код одним файлом) и упаковывает в zip.
Запуск: python scripts/make_jury_bundle.py [--ref main] [--out ../metrix_solution]
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Внутренние файлы команды: в копию для жюри не идут
EXCLUDE_PREFIXES = (
    ".planning/", "submissions_history/", "PLAN.md", "PROGRESS.md",
    "ИТОГИ_ДЛЯ_СПИЧА.txt", "ТЕОРИЯ_И_СПИЧ.txt",
    "presentation/qa_prep.md", "presentation/xcelerate_metrix_new.pptx",
)

# Порядок в ALL_CODE.md = порядок выполнения пайплайна
CODE_ORDER = [
    ("solve.py", "Точка входа: весь ответ одной командой"),
    ("src/config.py", "Пути, SEED, потоки, константы"),
    ("src/data.py", "Загрузка данных"),
    ("src/cleaning.py", "Очистка отгрузок, статистика пар"),
    ("src/features.py", "Признаки любой пары «точка × товар»"),
    ("src/stage1.py", "Модель на истории (Stage 1)"),
    ("src/collab.py", "Разложение матрицы (ALS) и похожесть товаров"),
    ("src/modeling.py", "Финальная модель CatBoost, интервалы, кросс-валидация"),
    ("src/metrics.py", "Метрики"),
    ("src/categories.py", "Категории точек (S2)"),
    ("src/planning.py", "План для ТП, польза EV (S3), do_not_sell"),
    ("src/validate.py", "Автопроверка формата ответа"),
    ("experiments/run_cv.py", "Честная проверка и калибровка интервалов"),
]


def export(ref: str, out: Path) -> None:
    tar_bytes = subprocess.run(["git", "archive", "--format=tar", ref], cwd=ROOT,
                               check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        members = [m for m in tf.getmembers()
                   if not (m.name + "/").startswith(EXCLUDE_PREFIXES) and not m.name.startswith(EXCLUDE_PREFIXES)]
        tf.extractall(out, members=members, filter="data")


def all_code(out: Path) -> None:
    listed = {p for p, _ in CODE_ORDER}
    rest = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*.py"))
    rest = [p for p in rest if p not in listed]
    parts = ["# Весь код решения (кейс metrix, XCELERATE 2026)\n",
             "Сначала пайплайн `python solve.py` в порядке выполнения, затем эксперименты, отчёты и сборка презентации.\n",
             "## Оглавление\n"]
    parts += [f"- `{p}` — {d}" for p, d in CODE_ORDER] + [f"- `{p}`" for p in rest] + [""]
    for p, desc in CODE_ORDER + [(p, "") for p in rest]:
        text = (out / p).read_text(encoding="utf-8")
        head = f"## `{p}`" + (f" — {desc}" if desc else "")
        parts.append(f"{head}\n\n```python\n{text.rstrip()}\n```\n")
    (out / "ALL_CODE.md").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--out", default=str(ROOT.parent / "metrix_solution"))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists():
        # Если файл из старой копии открыт (например, презентация в PowerPoint), Windows не даст
        # его удалить. Проверяем это до удаления, чтобы не оставить папку наполовину пустой.
        busy = []
        for f in out.rglob("*"):
            if f.is_file():
                try:
                    with open(f, "ab"):
                        pass
                except PermissionError:
                    busy.append(str(f))
        if busy:
            raise SystemExit("Закройте файлы и запустите снова:\n" + "\n".join(busy))
        shutil.rmtree(out)
    out.mkdir(parents=True)
    export(a.ref, out)
    all_code(out)
    zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    n_py = len(list(out.rglob("*.py")))
    print(f"Папка: {out}\nАрхив: {zip_path}\nPython-файлов: {n_py}, ALL_CODE.md: {(out / 'ALL_CODE.md').stat().st_size:,} байт")


if __name__ == "__main__":
    main()
