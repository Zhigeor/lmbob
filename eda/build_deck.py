"""Build the 7-slide executive PPTX presentation (paced for 5 minutes, expandable to 7).

Owner: PC-2 (biz branch).
Usage: python eda/build_deck.py -> presentation/xcelerate_metrix.pptx

Метрики читаются из JSON-отчётов (load_metrics): после новой модели ПК-1 достаточно перезапустить
experiments/run_cv.py, eda/s3_sim.py, solve.py и затем этот скрипт.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS = REPO_ROOT / "reports"
SUB = REPO_ROOT / "submission"
DATA = REPO_ROOT / "xcelerate-metrix-case" / "xcelerate-metrix-case" / "data"
OUT_PPTX = Path(os.environ.get("DECK_OUT", REPO_ROOT / "presentation" / "xcelerate_metrix.pptx"))

# =============================================================================
# МЕТРИКИ: читаются автоматически из JSON (ПК-1 обновляет модель -> перезапуск этого скрипта).
#   artifacts/cv_report.json, artifacts/risk_report.json  (experiments/run_cv.py)
#   reports/s3_sim.json (eda/s3_sim.py), reports/s2_proxy.json (eda/s2_proxy.py), reports/biz_summary.json
# Запасные значения — последние проверенные цифры (OOF, 5 сидов), если файла нет.
# =============================================================================
ARTIFACTS = REPO_ROOT / "artifacts"
STARTER_LOG_MAE = 0.959            # starter.ipynb на val_pairs (OOF-эквивалент, считали один раз)
STARTER_PET_LOG_MAE = 1.373


def _read_json(path: Path) -> dict:
    try:
        import json
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _get(dct: dict, keys: list, default):
    cur = dct
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _x(log_mae: float) -> str:
    import math
    return f"{math.exp(log_mae):.2f}×"


def load_metrics() -> dict:
    cv = _read_json(ARTIFACTS / "cv_report.json")
    rk = _read_json(ARTIFACTS / "risk_report.json")
    s3 = _read_json(REPORTS / "s3_sim.json")
    s2 = _read_json(REPORTS / "s2_proxy.json")
    cb = lambda sl, k="log_mae", dflt=None: _get(cv, [sl, "catboost", k], dflt)  # noqa: E731
    m = {
        "log_mae": cb("all", "log_mae", 0.4797), "wape": cb("all", "wape", 0.514), "within30": cb("all", "within_30pct", 0.363),
        "rule": _get(cv, ["all", "simple_rule", "log_mae"], 0.631),
        "imp": cb("group=Импульс", dflt=0.381), "snk": cb("group=Снеки", dflt=0.426),
        "drk": cb("group=Напитки и энергетики", dflt=0.449), "choc": cb("group=Шоколад плиточный", dflt=0.506),
        "pet": cb("group=Корма для животных", dflt=0.637), "new": cb("new_outlets", dflt=0.516), "ka": cb("key_accounts", dflt=0.604),
        "cover85": _get(rk, ["calibrated_crosshalf", "cover85"], 0.850), "cover95": _get(rk, ["calibrated_crosshalf", "cover95"], 0.951),
        "brier": _get(rk, ["calibrated_crosshalf", "brier_p_fail"], 0.148), "brier_const": _get(rk, ["calibrated_crosshalf", "brier_const"], 0.247),
    }
    k15 = _get(s3, ["by_k", "15", "matched_count"], {})
    m["s3_new"] = _get(k15, ["new_ev_month", "s3_kzt"], 7904320.0)
    m["s3_old"] = _get(k15, ["old_ev_2x", "s3_kzt"], 7851525.0)
    m["s3_naive"] = _get(k15, ["naive_volume", "s3_kzt"], 7769045.0)
    m["s3_prior"] = _get(k15, ["prior_volume", "s3_kzt"], 4973735.0)
    m["s3_random"] = _get(k15, ["random_mean_s3_kzt"], 993165.0)
    m["s3_oracle"] = _get(k15, ["oracle", "s3_kzt"], 9820680.0)
    m["s3_fail_new"] = _get(k15, ["new_ev_month", "fail_rate"], 0.129)
    m["s3_fail_prior"] = _get(k15, ["prior_volume", "fail_rate"], 0.4365)
    m["s3_n"] = _get(k15, ["new_ev_month", "n"], 433)
    bt = _get(s3, ["do_not_sell_backtest"], {})
    m["dns_prec_ours"] = _get(bt, ["rhythm_seasonal", "precision_no_pack_2m"], 0.953)
    m["dns_prec_starter"] = _get(bt, ["starter_10w", "precision_no_pack_2m"], 0.8446)
    m["dns_fp_ours"] = _get(bt, ["rhythm_seasonal", "false_positive_rate_pct"], 4.7)
    m["dns_fp_starter"] = _get(bt, ["starter_10w", "false_positive_rate_pct"], 15.54)
    cuts = _get(s3, ["do_not_sell_backtest_cutoffs"], {})
    precs = [v["rhythm_seasonal"]["precision_no_pack_2m"] for v in cuts.values()] or [0.950, 0.953]
    m["dns_prec_min"], m["dns_prec_max"] = min(precs), max(precs)
    thr = _get(s3, ["white_dns_threshold"], 0.9)
    m["white_thr"] = thr
    m["white_prec"] = next((r["precision_fail"] for r in _get(s3, ["white_dns_curve"], []) if abs(r["t"] - thr) < 1e-9), 0.913)
    kc = {(r.get("method"), r.get("k")): r for r in _get(_read_json(REPORTS / "biz_summary.json"), ["k_curve_oof"], [])}
    m["s2_base"] = _get(kc, [("baseline_type", 6), "s2_insample_x_error"], 1.685)
    m["s2_k6"] = next((r["s2_insample_x_error"] for (meth, k), r in kc.items() if k == 6 and meth != "baseline_type"), 1.601)
    rows = {r["variant"]: r for r in _get(s2, ["rows"], [])}
    m["s2_old"] = _get(rows, ["model_all (было)", "proxy_pot_q_janfeb", "x_error"], None)
    m["s2_new"] = _get(rows, ["history_q_janfeb", "proxy_pot_q_janfeb", "x_error"], None)

    f = {
        "oof_log_mae": f"{m['log_mae']:.4f}", "oof_x_error": _x(m["log_mae"]), "oof_wape": f"{m['wape']:.1%}",
        "oof_within30": f"{m['within30']:.1%}", "base_x_error": _x(STARTER_LOG_MAE), "base_log_mae": f"{STARTER_LOG_MAE:.3f}",
        "rule_x_error": _x(m["rule"]), "rule_log_mae": f"{m['rule']:.3f}",
        "pet_x_error": _x(m["pet"]), "pet_base_x_error": _x(STARTER_PET_LOG_MAE), "ka_x_error": _x(m["ka"]),
        "new_outlet_x_error": _x(m["new"]), "imp_x_error": _x(m["imp"]), "drk_x_error": _x(m["drk"]), "snk_x_error": _x(m["snk"]),
        "choc_x_error": _x(m["choc"]),
        "cover85": f"{m['cover85']:.1%}", "cover95": f"{m['cover95']:.1%}", "brier_pfail": f"{m['brier']:.3f}",
        "brier_const": f"{m['brier_const']:.3f}",
        "gain_rule_share": f"{(STARTER_LOG_MAE - m['rule']) / (STARTER_LOG_MAE - m['log_mae']):.0%}",
        "gain_cb_vs_rule": f"{m['rule'] - m['log_mae']:.3f}",
        "s3_new": f"{m['s3_new'] / 1e6:.2f} млн ₸", "s3_old": f"{m['s3_old'] / 1e6:.2f} млн ₸",
        "s3_naive": f"{m['s3_naive'] / 1e6:.2f} млн ₸", "s3_prior": f"{m['s3_prior'] / 1e6:.2f} млн ₸",
        "s3_random": f"{m['s3_random'] / 1e6:.2f} млн ₸", "s3_oracle": f"{m['s3_oracle'] / 1e6:.2f} млн ₸",
        "s3_fail_new": f"{m['s3_fail_new']:.0%}", "s3_fail_prior": f"{m['s3_fail_prior']:.0%}", "s3_n": f"{m['s3_n']}",
        "dns_prec_ours": f"{m['dns_prec_ours']:.1%}", "dns_prec_starter": f"{m['dns_prec_starter']:.1%}",
        "dns_fp_ours": f"{m['dns_fp_ours']:.1f}%", "dns_fp_starter": f"{m['dns_fp_starter']:.1f}%",
        "dns_fp_ratio": f"{m['dns_fp_starter'] / max(m['dns_fp_ours'], 1e-9):.1f}×",
        "dns_prec_range": f"{m['dns_prec_min']:.0%}–{m['dns_prec_max']:.0%}",
        "white_thr": f"{m['white_thr']:.0%}", "white_prec": f"{m['white_prec']:.0%}",
        "s2_base_x_error": f"{m['s2_base']:.2f}×", "s2_k6_x_error": f"{m['s2_k6']:.2f}×",
        "s2_proxy": (f"{m['s2_old']:.2f}× → {m['s2_new']:.2f}×" if m["s2_old"] and m["s2_new"] else ""),
    }
    return f


METRICS = load_metrics()
PLAN_STATS: dict = {}

# Color palette (matching reports/ charts)
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_BLUE = RGBColor(0x2E, 0x6F, 0x9E)
C_TEAL = RGBColor(0x2A, 0x9D, 0x8F)
C_RED = RGBColor(0xC8, 0x3E, 0x3B)
C_AMBER = RGBColor(0xD9, 0x8A, 0x16)
C_TEXT = RGBColor(0x1F, 0x29, 0x37)
C_MUTED = RGBColor(0x5C, 0x6B, 0x7A)
C_BG_LIGHT = RGBColor(0xF4, 0xF7, 0xFA)
C_BORDER = RGBColor(0xD6, 0xDF, 0xE8)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_RED_BG = RGBColor(0xFD, 0xED, 0xEC)
C_TEAL_BG = RGBColor(0xE8, 0xF6, 0xF4)
C_AMBER_BG = RGBColor(0xFE, 0xF5, 0xE7)

FONT = "DejaVu Sans"


def _add_rect(slide, x, y, w, h, fill, border=None, border_pt=1.0):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if border is not None:
        shape.line.color.rgb = border
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def _add_textbox(slide, x, y, w, h, text="", size=12, bold=False, color=C_TEXT, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def _add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size=11.5, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = "• " + lead
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = C_NAVY
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.color.rgb = C_TEXT
    return tb


def _add_header(slide, title: str, subtitle: str, slide_num: int, timing: str):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Длинный заголовок уменьшаем, чтобы он помещался в одну строку и не наезжал на подзаголовок
    title_size = min(21, int(10.6 * 72 / (0.66 * max(len(title), 1))))
    _add_textbox(slide, 0.45, 0.10, 10.6, 0.45, title, size=title_size, bold=True, color=C_WHITE)
    _add_textbox(slide, 0.45, 0.54, 10.6, 0.34, subtitle, size=11.5, bold=False, color=RGBColor(0xD0, 0xDE, 0xEC))
    _add_textbox(
        slide, 11.2, 0.16, 1.8, 0.55,
        f"{slide_num} / 7\n⏱ {timing}",
        size=10.5, bold=True, color=RGBColor(0xA8, 0xE6, 0xDF), align=PP_ALIGN.RIGHT,
    )


def _add_footer(slide, text: str):
    _add_textbox(slide, 0.45, 7.12, 12.4, 0.30, text, size=9, color=C_MUTED)


def _set_notes(slide, notes: str):
    slide.notes_slide.notes_text_frame.text = notes


def _add_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float], font_size=9.5, highlight_row: int | None = None):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header row
    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row in enumerate(rows):
        is_hl = (highlight_row is not None and ri == highlight_row)
        bg = C_TEAL_BG if is_hl else (C_BG_LIGHT if ri % 2 == 1 else C_WHITE)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in (0, len(row) - 1) and len(str(val)) > 12 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (ci == 0)
            r.font.color.rgb = C_NAVY if is_hl else C_TEXT
    return tbl_shape


def _add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    dx = x + (max_w - w) / 2.0
    dy = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(w), height=Inches(h))


def _load_rep01_preview():
    """Load real R01 Айгерим top placements & do_not_sell rows from submission/plan.csv."""
    plan = pd.read_csv(SUB / "plan.csv")
    skus = pd.read_csv(DATA / "skus.csv")[["sku_id", "name", "group", "min_pack"]]
    outlets = pd.read_csv(DATA / "outlets.csv")[["outlet_id", "type", "district"]]
    reps = pd.read_csv(DATA / "reps.csv")

    r01 = reps.iloc[0]
    p_new = (
        plan[(plan["rep_id"] == r01["rep_id"]) & (plan["action"] == "new")]
        .merge(skus, on="sku_id")
        .merge(outlets, on="outlet_id")
        .sort_values("amount_kzt", ascending=False)
    )
    total_new_all = plan.loc[plan["action"] == "new", "amount_kzt"].sum()
    global PLAN_STATS
    PLAN_STATS = {
        "n_new": int((plan["action"] == "new").sum()),
        "n_dns": int((plan["action"] == "do_not_sell").sum()),
        "new_kg": float(plan.loc[plan["action"] == "new", "kg"].sum()),
    }
    total_new_r01 = p_new["amount_kzt"].sum()

    p_dns = (
        plan[(plan["rep_id"] == r01["rep_id"]) & (plan["action"] == "do_not_sell")]
        .merge(skus, on="sku_id")
        .merge(outlets, on="outlet_id")
    )
    return r01, p_new, p_dns, total_new_all, total_new_r01


def build_presentation() -> Path:
    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    r01, p_new, p_dns, total_new_all, total_new_r01 = _load_rep01_preview()

    # =========================================================================
    # SLIDE 1: Title, Problem & Executive Summary (0:25)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    # Deep navy hero top band
    hero = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(2.55))
    hero.fill.solid()
    hero.fill.fore_color.rgb = C_NAVY
    hero.line.fill.background()

    _add_textbox(s1, 0.6, 0.32, 11.0, 0.35, "ХАКАТОН XCELERATE 2026  •  КЕЙС METRIX", size=11, bold=True, color=RGBColor(0x8E, 0xD6, 0xCE))
    _add_textbox(s1, 0.6, 0.72, 12.1, 0.85, "Куда поставить товар и сколько он продаст", size=34, bold=True, color=C_WHITE)
    _add_textbox(
        s1, 0.6, 1.65, 11.8, 0.65,
        "Два риска дистрибуции: товара нет там, где его купят (потеря выручки) vs товар лежит там, где его не берут (заморозка денег точки и потеря доверия к ТП).",
        size=13.5, color=RGBColor(0xDC, 0xE7, 0xF3),
    )

    # 4 KPI Cards
    cards = [
        ("ПРОГНОЗ (S1)", f"{METRICS['base_x_error']} → {METRICS['oof_x_error']}", f"OOF log_mae {METRICS['oof_log_mae']}\nWAPE {METRICS['oof_wape']}  |  ±30%: {METRICS['oof_within30']}", C_TEAL),
        ("КАТЕГОРИИ (S2)", f"{METRICS['s2_base_x_error']} → {METRICS['s2_k6_x_error']}", "До 6 категорий + KA на SKU\nПонятны менеджеру одной фразой", C_BLUE),
        ("ПЛАН ТП (S3)", f"+{total_new_all / 1e6:.1f} млн ₸/мес", f"{PLAN_STATS['n_new']} новых постановок по пользе S3\nс 85%-интервалом и риском неликвида", C_NAVY),
        ("СЮДА НЕ ПРОДАВАТЬ", f"точность {METRICS['dns_prec_ours']}", f"бэктест 29.09.2026: не взяли партию за 2 мес\n(правило стартера — {METRICS['dns_prec_starter']})", C_RED),
    ]
    cw = 2.92
    gap = 0.24
    start_x = 0.55
    for idx, (label, big, sub, accent) in enumerate(cards):
        cx = start_x + idx * (cw + gap)
        _add_rect(s1, cx, 2.95, cw, 2.55, C_BG_LIGHT, border=C_BORDER)
        top_strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(2.95), Inches(cw), Inches(0.10))
        top_strip.fill.solid()
        top_strip.fill.fore_color.rgb = accent
        top_strip.line.fill.background()

        _add_textbox(s1, cx + 0.16, 3.18, cw - 0.32, 0.35, label, size=10.5, bold=True, color=accent)
        _add_textbox(s1, cx + 0.16, 3.62, cw - 0.32, 0.72, big, size=24, bold=True, color=C_NAVY)
        _add_textbox(s1, cx + 0.16, 4.42, cw - 0.32, 0.95, sub, size=10.5, color=C_TEXT)

    # Bottom engineering bar
    _add_rect(s1, 0.55, 5.82, 12.23, 0.98, C_TEAL_BG, border=C_TEAL)
    _add_textbox(
        s1, 0.78, 5.95, 11.8, 0.72,
        "Воспроизводимость и готовность к бою:  один запуск `python solve.py` (~14 мин на ноутбуке, SEED = 42, повторный запуск побайтно совпадает) → `categories.csv`, `forecast.csv`, `plan.csv` с готовыми пояснениями `reason` для 30 ТП и 5 супервайзеров.",
        size=11.5, bold=False, color=C_NAVY,
    )
    _add_footer(s1, "Тайминг презентации: 5 минут (7 слайдов) + 3 минуты Q&A  •  Все цифры — честная проверка OOF и бэктест")
    _set_notes(s1, (
        "Тайминг: 0:25.\n"
        "Добрый день! Каждый месяц 30 ТП дистрибьютора решают, какой товар из 40 SKU поставить в 3 000 точек. "
        "Ошибиться можно двояко: не поставить туда, где товар бы пошёл, или завезти туда, где партия зависнет. "
        f"Мы построили воспроизводимый пайплайн: сократили ошибку прогноза с {METRICS['base_x_error']} до {METRICS['oof_x_error']}, построили понятные категории, "
        f"собрали план на +{total_new_all / 1e6:.1f} млн ₸/мес новых продаж, а стоп-лист на истории попадает в {METRICS['dns_prec_ours']} случаев."
    ))

    # =========================================================================
    # SLIDE 2: Data Cleaning & Seasonality (0:35)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(
        s2,
        "Данные и очистка: почему нельзя строить модель на сырой выгрузке",
        "В 578 239 строках shipments.csv найдено 8 548 дефектов; shipments_monthly.csv содержит все ошибки без очистки",
        2, "0:35",
    )

    _add_table(
        s2, 0.45, 1.18, 5.55, 3.05,
        ["Тип аномалии в shipments.csv", "Строк", "Как исправили"],
        [
            ["Полные дубли документов", "2 854", "Удалены (+ 6 пустых возвратов)"],
            ["Лишняя цифра (24 → 242)", "3 437", "units // 10 (100% кратно min_pack)"],
            ["Обнулённые units = 0", "747", "Восстановлены из amount / price"],
            ["Обрезанные units ±1 / ±2", "1 504", "Восстановлены кратно min_pack"],
            ["Итог после очистки", "0 ошибок", "−1.13 млн фиктивных шт (−4.6%)"],
        ],
        col_widths=[2.35, 0.90, 2.30],
        font_size=9.5,
        highlight_row=4,
    )

    _add_rect(s2, 0.45, 4.42, 5.55, 2.50, C_BG_LIGHT, border=C_BORDER)
    _add_textbox(s2, 0.62, 4.54, 5.2, 0.35, "Подтверждённый эффект очистки (до всякого ML):", size=11.5, bold=True, color=C_NAVY)
    _add_bullets(s2, 0.62, 4.92, 5.2, 1.90, [
        ("Холд-аут окт–нояб 2026 (30 791 пара): ", "WAPE скорости q упал с 0.246 до 0.200; точность ±30% выросла с 57.6% до 61.5%."),
        ("Сезонность таргета (янв–фев 2027): ", "напитки зимой падают на −30% (0.70×), снеки на −16% (0.84×)."),
        ("Шоколад летом (−24%): ", "точки делают летнюю паузу и возвращаются в октябре — критично для do_not_sell!"),
    ], size=10.5, space_after=5)

    _add_picture_fit(s2, REPORTS / "03_seasonality_jan_feb.png", 6.18, 1.18, 6.75, 5.75)
    _add_footer(s2, "Инварианты чистых отгрузок: скидка строго [0%, 7%] (price_ratio ∈ [0.93, 1.00]) и 100.0% кратность min_pack")
    _set_notes(s2, (
        "Тайминг: 0:35 (можно сократить до 0:20 при жёстком лимите).\n"
        "Прежде чем строить модели, мы проверили выгрузку: shipments_monthly полностью грязный. "
        "По инвариантам цены и кратности min_pack мы точно исправили 5 688 ошибок количества и убрали 2 854 дубля — минус 1.13 млн фиктивных штук. "
        "На графике справа видно два ключевых сезонных эффекта: напитки в целевые январь–февраль падают на 30%, а шоколад делает летнюю паузу."
    ))

    # =========================================================================
    # SLIDE 3: THE TRAP — Selection Bias (Main Slide! 0:55)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(
        s3,
        "Главная ловушка: гипотеза «похожие точки» ломается на перекосе выбора",
        "Товар уже стоит в лучших точках — медиана стоящих точек завышает потенциал новых в 3.3–8.0 раз",
        3, "0:55",
    )

    _add_picture_fit(s3, REPORTS / "01_selection_bias_trap.png", 0.35, 1.05, 12.63, 4.55)

    # Bottom 3 callout boxes
    boxes = [
        ("КОРМА: ЗАВЫШЕНИЕ ~8×", "Покрытие всего 12% → товар уже стоит в лучших точках. Ошибка бейзлайна — 3.86–3.95× (хуже всех групп).", C_RED_BG, C_RED),
        ("КАФЕ И КИОСКИ: +2.3× ЗАВЫШЕНИЕ", "В малых форматах бейзлайн переоценивает спрос в 2.3× — риск массово завезти неликвид (55% пар val < min_pack).", C_AMBER_BG, C_AMBER),
        ("СЕТИ (KA): −2× НЕДОПРОГНОЗ", "Отношение Прогноз/Факт у сетей = 0.45×! У сетей перекоса почти нет, но нужен отдельный масштаб по обороту.", C_TEAL_BG, C_TEAL),
    ]
    bw = 3.98
    for i, (ttl, txt, bg, col) in enumerate(boxes):
        bx = 0.45 + i * (bw + 0.24)
        _add_rect(s3, bx, 5.72, bw, 1.30, bg, border=col, border_pt=1.3)
        _add_textbox(s3, bx + 0.14, 5.80, bw - 0.28, 0.30, ttl, size=10.5, bold=True, color=col)
        _add_textbox(s3, bx + 0.14, 6.12, bw - 0.28, 0.85, txt, size=9.8, color=C_TEXT)

    _add_footer(s3, "Вывод для бизнеса: брать средние по «стоящим» точкам нельзя — нужна поправка на перекос выбора, зависящая от группы и формата")
    _set_notes(s3, (
        "Тайминг: 0:55 — ГЛАВНЫЙ СЛАЙД.\n"
        "Вот почему наивный подход «похожие точки продают похожее» не работает. "
        "В четырёх группах товар уже стоит в 22–49% лучших точек, поэтому новые постановки продают в 3.3–3.6 раза меньше. "
        "А в Кормах для животных покрытие всего 12% — дистрибьютор уже собрал «сливки», и медиана стоящих точек почти в 8 раз выше новых! "
        "Поэтому бейзлайн в кормах ошибается почти в 4 раза. По типам точек картина разнонаправленная: кафе и киоски завышены в 2.3 раза, а сети, наоборот, недопрогнозированы вдвое."
    ))

    # =========================================================================
    # SLIDE 4: Interpretable Categories (S2) (0:45)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(
        s4,
        "Категории (S2): продаёт профиль спроса, а не площадь",
        "1D L1-разбиение прогноза на K = 6 категорий + KA на каждый SKU — оптимально для S2 и понятно менеджеру",
        4, "0:45",
    )

    _add_picture_fit(s4, REPORTS / "04_categories_k_curve.png", 0.35, 1.15, 6.55, 3.65)

    _add_rect(s4, 0.45, 4.95, 6.35, 2.02, C_BG_LIGHT, border=C_BORDER)
    _add_textbox(s4, 0.62, 5.04, 6.0, 0.32, "Почему выбрано K = 6 + KA (и как ведёт себя кривая):", size=11, bold=True, color=C_NAVY)
    _add_bullets(s4, 0.62, 5.38, 6.0, 1.55, [
        ("Даже K = 3 бьёт 6 типов бейзлайна: ", "ошибка S2 падает с 1.685× до 1.648× (строгий OOF: 1.927× → 1.771×)."),
        ("K = 6 даёт минимум ошибки S2: ", "1.558× (log_mae 0.443 vs 0.522 у бейзлайна); на строгом OOF K = 4–6 равны (1.76×). Разбивать стоящие пары по истории вместо модели — не лучше (проверили, отказались)."),
        ("Стабильность (без ноября 2026): ", "сети KA — 0% смен; старые точки — переходы на границах (38%), новые — 51% (пересмотр раз в квартал)."),
    ], size=10.0, space_after=4)

    # Right: concrete SKU S19 table
    _add_textbox(s4, 7.05, 1.12, 5.9, 0.35, "Пример: S19 «Энергетик 0,45 л» (Напитки и энергетики)", size=12, bold=True, color=C_NAVY)
    _add_table(
        s4, 7.05, 1.50, 5.85, 3.70,
        ["Кат.", "Точек", "Портрет одной фразой", "Прогноз", "Пример"],
        [
            ["C1", "309", "Малые «у дома» и киоски, напитки ~23 шт/м", "4.4", "O1611"],
            ["C2", "434", "Магазины у дома, напитки ~43", "7.0", "O1140"],
            ["C3", "888", "У дома и продуктовые, ~72", "11.5", "O2654"],
            ["C4", "785", "Активные продуктовые, ~145", "24.6", "O2705"],
            ["C5", "284", "Сильные «у дома» и АЗС, ~258", "49.0", "O0882"],
            ["C6", "155", "83% АЗС (40 м², напитки 411!)", "105.7", "O2268"],
            ["KA", "145", "Ключевые клиенты (сети, 1193 м²)", "134.1", "O0329"],
        ],
        col_widths=[0.55, 0.65, 2.95, 0.85, 0.85],
        font_size=9.2,
        highlight_row=5,
    )

    _add_rect(s4, 7.05, 5.38, 5.85, 1.58, C_TEAL_BG, border=C_TEAL, border_pt=1.3)
    _add_textbox(s4, 7.22, 5.48, 5.5, 0.32, "Бизнес-инсайт прямо из категорий:", size=11, bold=True, color=C_TEAL)
    _add_textbox(
        s4, 7.22, 5.82, 5.5, 1.05,
        "Категория C6 (83% — АЗС, медиана площади 40 м²) продаёт энергетик S19 по 106 шт/мес — почти как сети (134 шт/мес) на 1 193 м² и в 24× больше малых магазинов C1. Модель сама подтвердила главный принцип кейса: продаёт аудитория точки, а не квадратные метры.",
        size=10.3, color=C_NAVY,
    )

    _add_footer(s4, "Сети KA всегда изолированы в отдельную категорию, чтобы их масштаб не искажал пороги для одиночных точек")
    _set_notes(s4, (
        "Тайминг: 0:45.\n"
        "Чтобы категории были одновременно точными по S2 и понятными менеджеру, мы отделяем сети в KA, а остальные точки "
        "для каждого SKU делим 1D L1-деревом по прогнозу потенциала. Даже 3 категории бьют 6 типов бейзлайна, а 6 категорий дают 1.56× против 1.69×. "
        "Посмотрите на энергетик S19: топ-категория C6 — на 83% АЗС площадью около 40 м²; они продают 106 штук в месяц — почти столько же, сколько сети на 1 200 м²."
    ))

    # =========================================================================
    # SLIDE 5: Simple vs Complex & Uncertainty Intervals (S1) (0:45)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(
        s5,
        "Простое против сложного: честный прирост модели и калибровка риска",
        "Валидация 5-fold GroupKFold по outlet_id (точки val и test не пересекаются); целевой лосс = MAE на ln(1 + y)",
        5, "0:45",
    )

    _add_picture_fit(s5, REPORTS / "06_model_progression.png", 0.35, 1.12, 8.20, 5.75)

    # Right column: architecture + metrics box + interval calibration
    _add_rect(s5, 8.70, 1.15, 4.22, 2.85, C_BG_LIGHT, border=C_BORDER)
    _add_textbox(s5, 8.86, 1.25, 3.9, 0.32, "Что даёт каждый шаг (OOF):", size=11.5, bold=True, color=C_NAVY)
    _add_bullets(s5, 8.86, 1.60, 3.9, 2.30, [
        (f"Простое правило ({METRICS['rule_x_error']}): ", f"медиана стоящих × поправка группы — даёт {METRICS['gain_rule_share']} всего выигрыша!"),
        ("CatBoost 5 сидов + KA: ", f"снижает до {METRICS['oof_x_error']} (log_mae {METRICS['oof_log_mae']})."),
        ("Корма / Новые / Сети: ", f"Корма {METRICS['pet_x_error']} (бейзлайн {METRICS['pet_base_x_error']}), Новые {METRICS['new_outlet_x_error']}, Сети {METRICS['ka_x_error']}."),
    ], size=10.2, space_after=5)

    _add_rect(s5, 8.70, 4.18, 4.22, 2.72, C_TEAL_BG, border=C_TEAL, border_pt=1.3)
    _add_textbox(s5, 8.86, 4.28, 3.9, 0.34, "Квантили и риск провала (predict_risk):", size=11.2, bold=True, color=C_TEAL)
    _add_bullets(s5, 8.86, 4.66, 3.9, 2.15, [
        ("Проблема сырых квантилей: ", "CatBoost давал слишком узкие коридоры (85% накрывал лишь 49%)."),
        ("После OOF-калибровки: ", f"покрытие 85% → {METRICS['cover85']}, 95% → {METRICS['cover95']}."),
        ("Точный риск для S3: ", f"Brier P(2y < min_pack) = {METRICS['brier_pfail']} (константа {METRICS['brier_const']}); E[y]/факт = 1.01."),
    ], size=10.0, space_after=5)

    _add_footer(s5, f"Усложнение до CatBoost оправдано: −{METRICS['gain_cb_vs_rule']} log_mae сверх простого правила + честные доверительные интервалы")
    _set_notes(s5, (
        "Тайминг: 0:45.\n"
        "Мы честно сравнили простое правило со сложной моделью на 5-fold GroupKFold по точкам. "
        f"Обычная поправка на перекос по группе уже даёт {METRICS['gain_rule_share']} выигрыша: ошибка падает с {METRICS['base_x_error']} до {METRICS['rule_x_error']}. "
        f"CatBoost на профиле точки, проникновении SKU и kNN-соседях снижает ошибку до {METRICS['oof_x_error']} (в кормах до {METRICS['pet_x_error']}). "
        f"Плюс мы откалибровали 23 квантиля по OOF: 85%-интервал реально накрывает {METRICS['cover85']} фактов — из этого напрямую считаем риск неликвида."
    ))

    # =========================================================================
    # SLIDE 6: Rep Plan (R01 Айгерим) & Do Not Sell (S3) (0:50)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(
        s6,
        f"План для ТП ({r01['rep_id']} {r01['rep_name']}) и стоп-лист «Сюда не продавать»",
        f"Ранжирование по пользе S3 за месяц; симуляция на val: {METRICS['s3_new']} против {METRICS['s3_prior']} «по приору» и {METRICS['s3_random']} наугад",
        6, "0:50",
    )

    # Left top: R01 concrete top 5 placements table
    _add_textbox(
        s6, 0.45, 1.08, 6.85, 0.34,
        f"Топ новых постановок {r01['rep_id']} {r01['rep_name']} (всего {len(p_new)} = {total_new_r01 / 1e6:.2f} млн ₸/мес):",
        size=11.0, bold=True, color=C_NAVY,
    )
    rep_rows = []
    for row in p_new.head(5).itertuples(index=False):
        # Extract concise interval from reason e.g. "94 шт/мес (39–247..."
        short_reason = row.reason.split(", ожидаемо")[0].replace(" с вероятностью 85%", "")
        rep_rows.append([
            f"{row.outlet_id} ({row.type})",
            f"{row.sku_id} {row.name[:21]}",
            short_reason,
            f"{row.amount_kzt:,.0f} ₸".replace(",", " "),
        ])
    _add_table(
        s6, 0.45, 1.44, 6.85, 2.55,
        ["Точка", "Товар", "Прогноз (85% инт.)", "Оборот/мес"],
        rep_rows,
        col_widths=[1.45, 2.15, 2.10, 1.15],
        font_size=8.8,
    )

    # Left bottom: Concrete do_not_sell examples + supervisor summary
    _add_rect(s6, 0.45, 4.14, 6.85, 2.82, C_RED_BG, border=C_RED)
    _add_textbox(s6, 0.62, 4.22, 6.5, 0.30, "Конкретные стоп-сигналы «сюда не продавать» для R01:", size=10.8, bold=True, color=C_RED)
    dead_ex = p_dns[p_dns["reason"].str.contains("пробная")].head(2)
    white_ex = p_dns[p_dns["reason"].str.contains("заморозит")].head(1)
    dead_txt = ", ".join(f"{r.outlet_id} × {r.sku_id} ({r.reason.split('отгрузка ')[-1].split(' назад')[0]})" for r in dead_ex.itertuples())
    white_txt = "; ".join(f"{r.outlet_id} ({r.type}) × {r.sku_id} {r.name[:18]}: {r.reason}" for r in white_ex.itertuples())
    dns_bullets = [
        (f"Мёртвые пробы (1 отгрузка, ≥ 90 дн; точность {METRICS['dns_prec_range']} на 4 срезах): ", f"{dead_txt} — товар завис."),
        (f"Белые пятна с риском провала ≥ {METRICS['white_thr']} (на val точность {METRICS['white_prec']}): ", white_txt or "—"),
        ("Защита сезонного шоколада: ", "живые точки шоколада паузят летом и возвращаются в октябре — правило по ритму их не отрезает."),
        ("Сводка для 5 супервайзеров: ", f"{PLAN_STATS['n_new']} постановок = +{total_new_all / 1e6:.1f} млн ₸/мес ({PLAN_STATS['new_kg'] / 1000:.1f} т), " + f"{PLAN_STATS['n_dns']:,}".replace(",", " ") + " стоп-сигналов."),
    ]
    _add_bullets(s6, 0.62, 4.56, 6.5, 2.35, dns_bullets, size=9.6, space_after=4)

    # Right: do_not_sell backtest chart
    _add_picture_fit(s6, REPORTS / "05_do_not_sell_backtest.png", 7.45, 1.12, 5.55, 5.82)

    _add_footer(s6, f"Польза = price · E[y · 1(2y ≥ min_pack)] − P(2y < min_pack) · min_pack · price  •  Ложные отсечения: {METRICS['dns_fp_starter']} → {METRICS['dns_fp_ours']}")
    _set_notes(s6, (
        "Тайминг: 0:50.\n"
        f"Вот конкретный план для ТП {r01['rep_id']} {r01['rep_name']}: {len(p_new)} новых постановок на {total_new_r01 / 1e6:.2f} млн ₸ в месяц, "
        "и в каждой строке ТП видит не одну цифру, а 85%-диапазон и риск не продать партию. "
        f"Отбор — по честной пользе S3: на val топ-15 на ТП дают {METRICS['s3_new']} против {METRICS['s3_old']} у прежней формулы с удвоенной выручкой, "
        f"{METRICS['s3_naive']} — по объёму прогноза и {METRICS['s3_prior']} — по «похожим точкам». "
        f"Справа — проверка «сюда не продавать» на истории (срез 29 сентября): правило по ритму ошибается в {METRICS['dns_fp_ours']} случаев против {METRICS['dns_fp_starter']} у 10 недель."
    ))

    # =========================================================================
    # SLIDE 7: Where It Fails (Top Misses) & Monthly Playbook (0:45)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(
        s7,
        "Где модель ошибается и как пользоваться решением каждый месяц",
        "8 из 8 крупнейших промахов OOF — Корма для животных + кейс «магазин у школы» (скрытые локальные факторы)",
        7, "0:45",
    )

    _add_textbox(s7, 0.45, 1.10, 6.75, 0.34, "Крупнейшие промахи на честном OOF: почему похожие точки бессильны", size=10.5, bold=True, color=C_RED)
    _add_table(
        s7, 0.45, 1.48, 6.75, 3.05,
        ["Точка и формат", "Товар", "Прогноз", "Факт", "Причина промаха"],
        [
            ["O2246 (у дома, 42 м²)", "S40 Наполнитель", "1.7", "29.0", "Скрытый кластер владельцев животных"],
            ["O0442 (прод., 172 м², село)", "S39 Премиум-корм", "4.4", "0.0", "Нет спроса на премиум в селе (590 ₸)"],
            ["O1900 (у дома, 28 м²)", "S35 Сухой корм", "9.3", "88.5", "Локальный спрос не виден из площади"],
            ["O1667 (у дома, 30 м²)", "S24 Детский сок", "34.2", "126.0", "Эффект «магазина у школы» (3.7×)"],
        ],
        col_widths=[1.75, 1.35, 0.72, 0.65, 2.28],
        font_size=8.8,
    )

    _add_rect(s7, 0.45, 4.72, 6.75, 2.22, C_AMBER_BG, border=C_AMBER)
    _add_textbox(s7, 0.62, 4.82, 6.4, 0.30, "Честный вывод — граница применимости данных 1С:", size=10.8, bold=True, color=C_AMBER)
    _add_bullets(s7, 0.62, 5.16, 6.4, 1.65, [
        ("В Кормах и детских соках: ", "аудитория двора (ЖК, школы, ветклиники) не видна из отгрузок снеков → для них нужны гео-данные (2ГИС/POI) или тестовый завоз малой партией."),
        ("В Импульсе, Снеках, Напитках: ", f"профиль точки и тип работают надёжно (ошибка {METRICS['imp_x_error']}–{METRICS['drk_x_error']})."),
    ], size=10.0, space_after=4)

    # Right: Monthly Playbook for metrix analyst
    _add_rect(s7, 7.42, 1.15, 5.46, 5.79, C_BG_LIGHT, border=C_NAVY, border_pt=1.4)
    _add_textbox(s7, 7.62, 1.28, 5.1, 0.36, "Простой регламент для аналитика на каждый месяц", size=12.5, bold=True, color=C_NAVY)
    _add_bullets(s7, 7.62, 1.78, 5.1, 4.95, [
        ("Шаг 1. Авточистка 1С: ", "удалить дубли и проверить amount / (units · price) ∈ [0.90, 1.05] — опечатки ×10 и нули чинить по сумме документа."),
        ("Шаг 2. Категории раз в квартал: ", "делить точки по обороту целевой группы (сети KA отдельно); новые точки пересматривать через 2 месяца работы."),
        ("Шаг 3. Поправка на перекос и сезон: ", "не переносить медиану стоящих 1-в-1; умножать на поправку группы (0.35–0.45; для Кормов 0.15–0.25) и индекс месяца."),
        ("Шаг 4. Защита от заморозки: ", f"ставить только при пользе > 0 (выручка за месяц минус риск × партия); в стоп-лист — разовые пробы ≥ 90 дн, сбои ритма и белые пятна с риском ≥ {METRICS['white_thr']}."),
    ], size=10.5, space_after=10)

    _add_footer(s7, "Спасибо за внимание! Готовы ответить на вопросы (3 минуты Q&A)")
    _set_notes(s7, (
        "Тайминг: 0:45.\n"
        "Честно покажем, где наша модель всё ещё ошибается: 8 из 8 крупнейших промахов — это Корма для животных, плюс классический "
        "эффект «магазина у школы» на детском соке S24 (факт 126 при прогнозе 12). Из одной выгрузки 1С невозможно увидеть школу или жилой комплекс с питомцами — "
        "поэтому для таких групп нужны либо внешние гео-данные, либо тест малой партией. "
        "Справа — простой 4-шаговый регламент, который аналитик metrix может применять каждый месяц даже без сложного ML. Спасибо, готовы к вопросам!"
    ))

    prs.save(str(OUT_PPTX))
    print(f"Saved 7-slide deck -> {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
