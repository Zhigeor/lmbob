"""Категории точек по каждому SKU. Владелец: ПК-2.

КОНТРАКТ: build(d, model) -> DataFrame[outlet_id, sku_id, category] на все 3000 x 40 пар.
Сейчас — бейзлайн (тип точки, сети = KA). TODO ПК-2: 1D-разбиение log(pred) на <=6 + описание деревом.
"""
import numpy as np
import pandas as pd

from .data import Data, all_pairs


def build(d: Data, model) -> pd.DataFrame:
    pairs = all_pairs(d)
    o = d.outlets.set_index("outlet_id")
    cat = pd.Series(np.where(o["is_key_account"] == 1, "KA", o["type"]), index=o.index)
    pairs["category"] = pairs["outlet_id"].map(cat)
    return pairs
