"""Прогноз units_per_month для пар. Владелец: ПК-1.

КОНТРАКТ (не менять сигнатуры — на них пишет ПК-2):
  fit(d, stats) -> Model
  Model.predict(pairs: DataFrame[outlet_id, sku_id]) -> np.ndarray (>= 0, штук в месяц)
Работает для ЛЮБЫХ пар: test, val, все белые пятна.

Схема:
  Stage 1 (приоры из истории)   — медианы q_janfeb стоящих пар по SKU x тип/район/местность, «похожие точки» (kNN).
                                   Это «как продаётся там, где уже стоит» — завышено перекосом выбора.
  Stage 2 (финальная модель)    — CatBoost на val_pairs, таргет log1p(y), loss MAE (= метрика S1).
                                   Сам учит поправку на перекос и сезон янв–фев.
  Простое правило (для method.md п.9) — prior(SKU x тип) * поправка по группе.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import GroupKFold

from .config import N_THREADS, SEED
from .data import Data
from .features import CAT_COLS, Context, build_context, build_features

N_FOLDS = 5
DROP = ["outlet_id"]
CB_PARAMS = dict(loss_function="MAE", iterations=1500, learning_rate=0.03, depth=6,
                 l2_leaf_reg=5, random_seed=SEED, thread_count=N_THREADS, verbose=0,
                 allow_writing_files=False)


# ---------- простое правило ----------
def _rule_prior(f: pd.DataFrame) -> np.ndarray:
    return np.log1p(f["pr_type_median"].fillna(f["pr_sku_median"]).fillna(0).to_numpy(float))


class SimpleRule:
    """log1p(pred) = log1p(медиана q_janfeb по SKU x тип точки) + сдвиг группы (медиана остатка)."""

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "SimpleRule":
        resid = np.log1p(y) - _rule_prior(f)
        self.shift = pd.Series(resid).groupby(f["group"].to_numpy()).median()
        return self

    def predict_log(self, f: pd.DataFrame) -> np.ndarray:
        return _rule_prior(f) + f["group"].map(self.shift).fillna(0).to_numpy(float)


# ---------- сети (KA): своя шкала ----------
KA_W_CB = 0.3   # доля CatBoost в смеси для KA (подобрано на 18 KA-парах val, LOO: 0.86 -> 0.79)


class KAAdjust:
    """У сетей перекоса выбора почти нет, а примеров в val всего ~18 — CatBoost их не выучивает.

    Для KA: log_pred = 0.3 * CatBoost + 0.7 * (log1p(prior SKU x тип) + медианный сдвиг по KA).
    """

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "KAAdjust":
        m = (f["is_key_account"] == 1).to_numpy()
        self.shift = float(np.median(np.log1p(y[m]) - _rule_prior(f[m]))) if m.any() else 0.0
        return self

    def apply(self, f: pd.DataFrame, log_cb: np.ndarray) -> np.ndarray:
        m = (f["is_key_account"] == 1).to_numpy()
        out = log_cb.copy()
        out[m] = KA_W_CB * log_cb[m] + (1 - KA_W_CB) * (_rule_prior(f[m]) + self.shift)
        return out


# ---------- CatBoost ----------
def _xy(f: pd.DataFrame) -> pd.DataFrame:
    return f.drop(columns=DROP)


def _fit_cb(f: pd.DataFrame, y: np.ndarray, params: dict | None = None) -> CatBoostRegressor:
    x = _xy(f)
    m = CatBoostRegressor(**(params or CB_PARAMS))
    m.fit(Pool(x, np.log1p(y), cat_features=CAT_COLS))
    return m


def _pred_cb(m: CatBoostRegressor, f: pd.DataFrame) -> np.ndarray:
    return m.predict(Pool(_xy(f), cat_features=CAT_COLS))


class Model:
    def __init__(self, ctx: Context, cb: CatBoostRegressor, rule: SimpleRule, ka: KAAdjust):
        self.ctx, self.cb, self.rule, self.ka = ctx, cb, rule, ka

    def features(self, pairs: pd.DataFrame) -> pd.DataFrame:
        return build_features(self.ctx, pairs)

    def predict_log(self, pairs: pd.DataFrame) -> np.ndarray:
        f = self.features(pairs)
        return self.ka.apply(f, _pred_cb(self.cb, f))

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.predict_log(pairs)), 0, None)

    def predict_rule(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.rule.predict_log(self.features(pairs))), 0, None)


def fit(d: Data, stats: pd.DataFrame) -> Model:
    ctx = build_context(d, stats)
    f = build_features(ctx, d.val_pairs)
    y = d.val_pairs["units_per_month"].to_numpy(float)
    return Model(ctx, _fit_cb(f, y), SimpleRule().fit(f, y), KAAdjust().fit(f, y))


# ---------- честная проверка (OOF по точкам) ----------
def cross_validate(d: Data, stats: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """OOF-прогнозы на val_pairs: GroupKFold по outlet_id (точки val и test не пересекаются).

    Возвращает val_pairs + признаки + колонки pred_cb, pred_rule, pred_baseline_prior.
    """
    ctx = build_context(d, stats)
    f = build_features(ctx, d.val_pairs)
    y = d.val_pairs["units_per_month"].to_numpy(float)
    oof_cb, oof_rule = np.zeros(len(f)), np.zeros(len(f))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(f, y, groups=f["outlet_id"]):
        ftr, fte = f.iloc[tr].reset_index(drop=True), f.iloc[te].reset_index(drop=True)
        oof_cb[te] = KAAdjust().fit(ftr, y[tr]).apply(fte, _pred_cb(_fit_cb(ftr, y[tr], params), fte))
        oof_rule[te] = SimpleRule().fit(ftr, y[tr]).predict_log(fte)
    out = f.copy()
    out["y"] = y
    out["pred_cb"] = np.clip(np.expm1(oof_cb), 0, None)
    out["pred_rule"] = np.clip(np.expm1(oof_rule), 0, None)
    out["pred_prior"] = np.expm1(_rule_prior(f))
    return out
