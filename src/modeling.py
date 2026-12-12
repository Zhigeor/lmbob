"""Прогноз units_per_month для пар. Владелец: ПК-1.

КОНТРАКТ (не менять сигнатуры — на них пишет ПК-2):
  fit(d, stats) -> Model
  Model.predict(pairs: DataFrame[outlet_id, sku_id]) -> np.ndarray (>= 0, штук в месяц)
Работает для ЛЮБЫХ пар: test, val, все белые пятна.
Сейчас — бейзлайн starter.ipynb (медиана q по SKU x тип точки). TODO ПК-1: модель на val_pairs.
"""
import numpy as np
import pandas as pd

from .data import Data


class Model:
    def __init__(self, d: Data, stats: pd.DataFrame):
        o = d.outlets
        self.cat_of = pd.Series(np.where(o["is_key_account"] == 1, "KA", o["type"]), index=o["outlet_id"])
        stocked = stats[stats["n_ship"] >= 2].copy()
        stocked["category"] = stocked["outlet_id"].map(self.cat_of)
        self.rate = stocked.groupby(["sku_id", "category"])["q"].median().rename("rate").reset_index()
        self.sku_median = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        f = pairs[["outlet_id", "sku_id"]].copy()
        f["category"] = f["outlet_id"].map(self.cat_of)
        f = f.merge(self.rate, on=["sku_id", "category"], how="left").merge(self.sku_median, on="sku_id", how="left")
        return np.clip(f["rate"].fillna(f["sku_median"]).fillna(0).to_numpy(float), 0, None)


def fit(d: Data, stats: pd.DataFrame) -> Model:
    return Model(d, stats)
