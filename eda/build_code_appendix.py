"""Приложение к презентации: архитектура, ключевой код и ВЕСЬ код решения.

Строится из текущих исходников автоматически (код на слайдах всегда совпадает с репозиторием).
Выход: presentation/xcelerate_metrix_code.pptx
Запуск: python eda/build_code_appendix.py
"""
from __future__ import annotations

import ast
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "xcelerate_metrix_code.pptx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
TEXT = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5C, 0x6B, 0x7A)
BG = RGBColor(0xF4, 0xF7, 0xFA)
BORDER = RGBColor(0xD6, 0xDF, 0xE8)
CODE_BG = RGBColor(0xF7, 0xF7, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# Порядок файлов = порядок выполнения пайплайна
FILES = [
    ("solve.py", "Точка входа: весь ответ одной командой"),
    ("src/config.py", "Пути, SEED, потоки, константы"),
    ("src/data.py", "Загрузка данных"),
    ("src/cleaning.py", "Очистка отгрузок, статистика пар"),
    ("src/features.py", "Признаки любой пары «точка × товар»"),
    ("src/stage1.py", "Модель на истории (Stage 1)"),
    ("src/collab.py", "Разложение матрицы (ALS) и похожесть товаров"),
    ("src/modeling.py", "CatBoost на val_pairs, 5 сидов, интервалы, CV"),
    ("src/metrics.py", "Метрики"),
    ("src/categories.py", "Категории точек (S2)"),
    ("src/planning.py", "План для ТП, польза EV (S3), do_not_sell"),
    ("src/validate.py", "Автопроверка формата ответа"),
    ("experiments/run_cv.py", "Честная проверка: 5-fold по точкам, калибровка"),
]

# Ключевые фрагменты: (файл, имя функции/класса, заголовок, пояснение)
KEY = [
    ("src/collab.py", "_als", "Разложение матрицы «точка × товар» (ALS)",
     "log(продажи) ≈ μ + b_точки + b_товара + u·v; чередуем точные решения для точек и товаров"),
    ("src/collab.py", "_item_cf", "Похожесть товаров (item-based CF)",
     "Корреляция товаров по остаткам → как точка продаёт 8 самых похожих товаров"),
    ("src/stage1.py", "fit_predict_all", "Модель на истории (Stage 1) с leave-one-out",
     "Учится на 37 000 стоящих парах; прогноз — признак для финальной модели"),
    ("src/modeling.py", "_fit_cb", "Финальная модель: CatBoost, 5 сидов",
     "loss = MAE на log1p(y) — ровно метрика жюри S1"),
    ("src/modeling.py", "cross_validate", "Честная проверка: GroupKFold по точкам",
     "Точки val и test не пересекаются → фолды по outlet_id; фолды параллельно"),
    ("src/modeling.py", "calibrate_qlog", "Калибровка интервалов",
     "Квантиль = прогноз + ширина сырого интервала × эмпирический Z_α по OOF"),
    ("src/planning.py", "ev_month", "Польза постановки для S3",
     "EV = цена·E[y·1(успех)] − P(провал)·min_pack·цена"),
    ("src/planning.py", "success_units", "Ожидаемые продажи в успешных сценариях",
     "E[y·1(2y ≥ min_pack)] по сетке калиброванных квантилей"),
    ("src/categories.py", "_partition_1d_l1", "Категории: 1D L1-разбиение потенциала",
     "≤ 6 категорий на товар с минимальным модулем отклонения от медианы (под S2)"),
]

LINES_PER_SLIDE = 42


def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _box(slide, x, y, w, h, fill, border=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if border is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = border
        s.line.width = Pt(1)
    s.shadow.inherit = False
    s.adjustments[0] = 0.08
    return s


def _text(slide, x, y, w, h, text, size=12, bold=False, color=TEXT, font=None, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        if font:
            r.font.name = font
    return tb


def _title(slide, title, sub=None):
    _text(slide, 0.4, 0.22, 12.5, 0.6, title, size=24, bold=True, color=NAVY)
    if sub:
        _text(slide, 0.4, 0.78, 12.5, 0.4, sub, size=12, color=MUTED)


def _code(slide, lines: list[str], x=0.4, y=1.15, w=12.5, h=6.1, size=8.5):
    _box(slide, x, y, w, h, CODE_BG, border=BORDER)
    tb = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.06), Inches(w - 0.24), Inches(h - 0.12))
    tf = tb.text_frame
    tf.word_wrap = False
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        r = p.add_run()
        r.text = line.replace("\t", "    ") or " "
        r.font.size = Pt(size)
        r.font.name = "Consolas"
        r.font.color.rgb = TEXT


def _arrow(slide, x1, y1, x2, y2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = MUTED
    c.line.width = Pt(1.5)
    c.line._get_or_add_ln().append(_arrowhead())


def _arrowhead():
    from pptx.oxml.ns import qn
    from lxml import etree
    e = etree.Element(qn("a:tailEnd"))
    e.set("type", "triangle")
    return e


def _node(slide, x, y, w, h, head, body, fill=WHITE, border=NAVY):
    _box(slide, x, y, w, h, fill, border=border)
    _text(slide, x + 0.08, y + 0.04, w - 0.16, 0.3, head, size=11, bold=True, color=NAVY)
    _text(slide, x + 0.08, y + 0.34, w - 0.16, h - 0.38, body, size=9, color=TEXT)


WRAP = 168   # символов в строке кода при 8 pt Consolas на ширине слайда


def _wrap(lines: list[str], width: int = WRAP) -> list[str]:
    """Длинные строки переносим с пометкой «↪», чтобы код не выходил за слайд."""
    out = []
    for ln in lines:
        ln = ln.replace("\t", "    ")
        while len(ln) > width:
            out.append(ln[:width])
            ln = "      ↪ " + ln[width:]
        out.append(ln)
    return out


def _source(path: str) -> list[str]:
    return (ROOT / path).read_text(encoding="utf-8").splitlines()


def _func_lines(path: str, name: str) -> list[str]:
    src = (ROOT / path).read_text(encoding="utf-8")
    lines = src.splitlines()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            return lines[start:node.end_lineno]
    raise KeyError(f"{name} не найден в {path}")


def slide_title(prs):
    s = _blank(prs)
    _box(s, 0, 0, 13.333, 7.5, NAVY)
    _text(s, 0.8, 2.3, 11.7, 1.0, "Приложение: архитектура и код решения", size=36, bold=True, color=WHITE)
    _text(s, 0.8, 3.4, 11.7, 1.6,
          "Кейс metrix · XCELERATE 2026\n"
          "Слайды с кодом построены автоматически из репозитория (eda/build_code_appendix.py) —\n"
          "код на слайдах совпадает с тем, что запускается командой python solve.py.",
          size=16, color=WHITE)


def slide_architecture(prs):
    s = _blank(prs)
    _title(s, "Архитектура: один запуск — три файла ответа",
           "python solve.py · SEED 42 · 4 потока · 5–15 мин · повторный запуск побайтно совпадает")
    # Ряд 1: данные → очистка → статистика
    _node(s, 0.4, 1.35, 2.6, 1.15, "Данные", "outlets, skus, reps,\nshipments (578 тыс. строк),\nval_pairs, test_pairs", fill=BG)
    _node(s, 3.4, 1.35, 2.8, 1.15, "cleaning.py", "дубли, лишняя цифра, нулевые\nи обрезанные units → по сумме\n(8 548 дефектов)")
    _node(s, 6.6, 1.35, 2.9, 1.15, "Статистика пар", "сезонная скорость q_janfeb,\nритм заказов, стоит/не стоит")
    _arrow(s, 3.0, 1.92, 3.4, 1.92)
    _arrow(s, 6.2, 1.92, 6.6, 1.92)
    # Ряд 2: контекст по истории
    _box(s, 0.4, 2.85, 12.5, 1.75, BG, border=BORDER)
    _text(s, 0.55, 2.88, 12, 0.3, "Контекст по истории (features.py) — признаки для ЛЮБОЙ из 120 000 пар", size=11, bold=True, color=NAVY)
    _node(s, 0.55, 3.22, 2.35, 1.25, "Профиль точки", "оборот, ассортимент,\nвозраст, ритм, район")
    _node(s, 3.0, 3.22, 2.35, 1.25, "Приоры", "медиана SKU × тип,\nрайон; проникновение")
    _node(s, 5.45, 3.22, 2.35, 1.25, "Похожие точки", "kNN: 20 соседей\nпо профилю продаж")
    _node(s, 7.9, 3.22, 2.35, 1.25, "stage1.py", "CatBoost на 37 тыс.\nстоящих пар (LOO)")
    _node(s, 10.35, 3.22, 2.4, 1.25, "collab.py", "разложение матрицы\nALS 4/8/16 + item-CF")
    _arrow(s, 8.05, 2.5, 8.05, 2.85)
    # Ряд 3: модель
    _node(s, 0.4, 4.95, 4.1, 1.35, "modeling.py — финальная модель",
          "CatBoost, loss MAE на log1p(y), учится на 2 000\nнастоящих новых постановках (val_pairs),\n5 сидов; сети — правило «приор × оборот»", border=TEAL)
    _node(s, 4.85, 4.95, 3.5, 1.35, "Неопределённость",
          "квантильная модель (23 квантиля),\nкалибровка по OOF → интервалы\n85/95%, риск провала, среднее", border=TEAL)
    _node(s, 8.7, 4.95, 4.2, 1.35, "Честная проверка (run_cv.py)",
          "5-fold GroupKFold по точкам: log_mae 0.4797\n(1.62×), интервалы 85.0% / 95.1%,\nBrier риска 0.148", border=TEAL)
    _arrow(s, 6.65, 4.6, 6.65, 4.95)
    # Ряд 4: выходы
    _node(s, 0.4, 6.55, 4.1, 0.8, "forecast.csv", "4 000 пар test: units_per_month", fill=BG)
    _node(s, 4.85, 6.55, 3.5, 0.8, "categories.py → categories.csv", "120 000 пар: C1..C6 + KA", fill=BG)
    _node(s, 8.7, 6.55, 4.2, 0.8, "planning.py → plan.csv", "current / new (EV>0, 15 на ТП) / do_not_sell", fill=BG)
    _arrow(s, 2.45, 6.3, 2.45, 6.55)
    _arrow(s, 6.6, 6.3, 6.6, 6.55)
    _arrow(s, 10.8, 6.3, 10.8, 6.55)


def slide_files(prs):
    s = _blank(prs)
    _title(s, "Структура кода", "src/ — библиотека решения; experiments/ — честные проверки; eda/ — отчёты и презентация")
    rows = [(p, desc, len(_source(p))) for p, desc in FILES]
    y = 1.3
    _text(s, 0.5, y, 3.5, 0.3, "Файл", size=12, bold=True, color=NAVY)
    _text(s, 4.0, y, 7.0, 0.3, "Что делает", size=12, bold=True, color=NAVY)
    _text(s, 11.3, y, 1.5, 0.3, "Строк", size=12, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
    for i, (p, desc, n) in enumerate(rows):
        yy = y + 0.38 + i * 0.4
        if i % 2 == 0:
            _box(s, 0.4, yy - 0.03, 12.5, 0.38, BG)
        _text(s, 0.5, yy, 3.5, 0.3, p, size=11, font="Consolas")
        _text(s, 4.0, yy, 7.2, 0.3, desc, size=11)
        _text(s, 11.3, yy, 1.5, 0.3, str(n), size=11, align=PP_ALIGN.RIGHT)
    total = sum(n for *_, n in rows)
    _text(s, 0.5, y + 0.45 + len(rows) * 0.4, 12, 0.3,
          f"Итого {total} строк Python. Модель: numpy, pandas, scipy, scikit-learn, catboost; все версии закреплены в requirements.txt.",
          size=11, color=MUTED)


def slides_key(prs):
    for path, name, title, note in KEY:
        lines = _wrap(_func_lines(path, name), WRAP + 6)
        for part in range(0, len(lines), LINES_PER_SLIDE):
            s = _blank(prs)
            suffix = f" ({part // LINES_PER_SLIDE + 1})" if len(lines) > LINES_PER_SLIDE else ""
            _title(s, f"Ключевой код: {title}{suffix}", f"{path} · {name}() — {note}")
            _code(s, lines[part:part + LINES_PER_SLIDE], size=8.5 if len(lines) <= 36 else 8)


def slides_full(prs):
    s = _blank(prs)
    _box(s, 0, 0, 13.333, 7.5, NAVY)
    _text(s, 0.8, 2.8, 11.7, 1.0, "Весь код решения", size=34, bold=True, color=WHITE)
    _text(s, 0.8, 3.8, 11.7, 1.0, "Файлы в порядке выполнения пайплайна · репозиторий: github.com/Zhigeor/lmbob",
          size=16, color=WHITE)
    for path, desc in FILES:
        lines = _source(path)
        numbered = _wrap([f"{i + 1:4d}  {ln}" for i, ln in enumerate(lines)])
        pages = max(1, -(-len(numbered) // LINES_PER_SLIDE))
        for k in range(pages):
            s = _blank(prs)
            chunk = numbered[k * LINES_PER_SLIDE:(k + 1) * LINES_PER_SLIDE]
            first = next((c[:4].strip() for c in chunk if c[:4].strip().isdigit()), "")
            _title(s, f"{path}  ({k + 1}/{pages})", f"{desc} · всего {len(lines)} строк, слайд с строки {first}")
            _code(s, chunk, size=8)


def main() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide_title(prs)
    slide_architecture(prs)
    slide_files(prs)
    slides_key(prs)
    slides_full(prs)
    OUT.parent.mkdir(exist_ok=True)
    prs.save(OUT)
    print(f"Saved {len(prs.slides)} slides -> {OUT}")


if __name__ == "__main__":
    main()
