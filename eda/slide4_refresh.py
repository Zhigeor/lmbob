"""Пересчёт данных слайда 4 (категории) на финальной модели — без тяжёлого generate_reports.

Берёт честные OOF-прогнозы из artifacts/oof_val.csv (experiments/run_cv.py), обучает финальную
модель один раз, строит кривую S2 по K и портрет категорий энергетика S19.
Пишет: reports/04_categories_k_curve.png, reports/sku_S19_categories.csv, reports/slide4.json.
Запуск: python eda/slide4_refresh.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eda"))

from src import categories, cleaning, modeling  # noqa: E402
from src.config import ARTIFACTS, DATA  # noqa: E402
from src.data import load  # noqa: E402
from generate_reports import REPORTS, chart_04_categories_k_curve_oof  # noqa: E402

d = load(DATA)
stats = cleaning.pair_stats(d)
oof = pd.read_csv(ARTIFACTS / "oof_val.csv")
oof = d.val_pairs[["outlet_id", "sku_id"]].merge(oof[["outlet_id", "sku_id", "pred_cb"]], on=["outlet_id", "sku_id"], how="left")
assert oof["pred_cb"].notna().all(), "oof_val.csv не совпадает с val_pairs"
model = modeling.fit(d, stats)
k_curve = chart_04_categories_k_curve_oof(d, model, oof)
cats = categories.build(d, model)
desc_df, rules = categories.describe_sku_categories(d, stats, cats, model, sku_id="S19")
desc_df.to_csv(REPORTS / "sku_S19_categories.csv", index=False)
(REPORTS / "slide4.json").write_text(json.dumps({"k_curve_oof": k_curve, "sku_S19_rules": rules},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(k_curve, ensure_ascii=False))
print(desc_df[["category", "n_outlets", "median_pred_units", "median_area_m2", "median_group_q", "top_types", "example_outlet_id"]].to_string())
print("\n".join(rules))
