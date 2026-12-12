"""Stage 1: модель на ИСТОРИИ — «сколько продавала бы точка, если бы товар у неё стоял». Владелец: ПК-1.

Учится на ~37 000 стоящих парах (n_ship >= 2), таргет log1p(q_janfeb).
Признаки: атрибуты точки, её профиль по группам БЕЗ самой пары (leave-one-out — иначе утечка),
атрибуты SKU. Это в ~20 раз больше данных, чем val_pairs, для взаимосвязей «какая точка x какой товар».

Прогноз Stage 1 завышен перекосом выбора (учился на «удачных» парах) — это ожидаемо:
финальная модель на val_pairs получает его как признак s1_log и сама учит поправку.
Для белых пятен / val / test пары нет в истории, поэтому их профиль = полный профиль точки
(ровно то же, что leave-one-out для стоящих пар).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from .config import N_THREADS, SEED

S1_CAT = ["sku_id", "group", "type", "locality", "district"]
S1_PARAMS = dict(loss_function="MAE", iterations=700, learning_rate=0.08, depth=7, l2_leaf_reg=3,
                 random_seed=SEED, thread_count=N_THREADS, verbose=0, allow_writing_files=False)


def _profile(outlet: pd.DataFrame, pairs: pd.DataFrame, own_q: np.ndarray, own_stocked: np.ndarray) -> pd.DataFrame:
    """Профиль точки для пары; own_q / own_stocked — вклад самой пары (вычитается, LOO)."""
    gq_cols = [c for c in outlet.columns if c.startswith("gq::")]
    gn_cols = [c for c in outlet.columns if c.startswith("gn::")]
    oi = outlet.index.get_indexer(pairs["outlet_id"])
    gi = pd.Index([c[4:] for c in gq_cols]).get_indexer(pairs["group"])
    gq = outlet[gq_cols].to_numpy()[oi].copy()
    gn = outlet[gn_cols].to_numpy()[oi].copy()
    rows = np.arange(len(pairs))
    gq[rows, gi] -= own_q
    gn[rows, gi] -= own_stocked
    tot = np.clip(gq.sum(axis=1), 1e-9, None)
    p = pd.DataFrame({
        "log_tot_q": np.log1p(tot), "n_sku": gn.sum(axis=1),
        "log_own_group_q": np.log1p(np.clip(gq[rows, gi], 0, None)), "own_group_n": gn[rows, gi],
    })
    for j, c in enumerate(gq_cols):
        p["share::" + c[4:]] = gq[:, j] / tot
    return p


def _frame(outlet: pd.DataFrame, sku: pd.DataFrame, pairs: pd.DataFrame, own_q, own_stocked) -> pd.DataFrame:
    f = pairs[["outlet_id", "sku_id"]].reset_index(drop=True).copy()
    f = f.join(outlet[["type", "locality", "district", "area_m2", "checkouts", "is_key_account", "is_new",
                       "age_days", "med_gap"]], on="outlet_id")
    f = f.join(sku, on="sku_id")
    f = pd.concat([f, _profile(outlet, f, np.asarray(own_q, float), np.asarray(own_stocked, float))], axis=1)
    for c in S1_CAT:
        f[c] = f[c].astype(str)
    return f.drop(columns=["outlet_id"])


def fit_predict_all(stats: pd.DataFrame, outlet: pd.DataFrame, sku: pd.DataFrame) -> pd.Series:
    """Учит Stage 1 на стоящих парах и возвращает s1_log для всех 3000 x 40 пар (index = outlet_id, sku_id)."""
    s = stats[stats["is_stocked"]].reset_index(drop=True)
    tr = _frame(outlet, sku, s, s["q_janfeb"].to_numpy(), np.ones(len(s)))
    m = CatBoostRegressor(**S1_PARAMS)
    m.fit(Pool(tr, np.log1p(s["q_janfeb"].to_numpy()), cat_features=S1_CAT))

    allp = pd.MultiIndex.from_product([outlet.index, sku.index], names=["outlet_id", "sku_id"]).to_frame(index=False)
    key = pd.MultiIndex.from_frame(allp)
    st_idx = pd.MultiIndex.from_frame(s[["outlet_id", "sku_id"]])
    own_q = pd.Series(s["q_janfeb"].to_numpy(), index=st_idx).reindex(key).fillna(0.0).to_numpy()
    own_st = pd.Series(1.0, index=st_idx).reindex(key).fillna(0.0).to_numpy()
    pred = m.predict(Pool(_frame(outlet, sku, allp, own_q, own_st), cat_features=S1_CAT))
    return pd.Series(pred, index=key, name="s1_log")
