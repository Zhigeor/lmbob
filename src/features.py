"""Признаки для любых пар «точка x SKU». Владелец: ПК-1.

build_features(ctx, pairs) -> DataFrame (та же длина и порядок, что pairs).
Всё считается только по истории отгрузок (stats) и справочникам — без val/test ответов,
поэтому одинаково работает для val_pairs, test_pairs и всех белых пятен.
Утечки нет: у val/test пар нет истории, а сами признаки не используют таргет.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import HIST_END
from .data import Data

CAT_COLS = ["sku_id", "group", "type", "locality", "district"]
USE_STAGE1 = True   # признак s1_log: модель на истории (src/stage1.py)
USE_COLLAB = True   # mf_pred / mf_inter / icf_resid: разложение матрицы и похожесть товаров (src/collab.py)
K_NEIGHBORS = 20


@dataclass
class Context:
    """Всё, что считается один раз по истории и переиспользуется для любых пар."""
    outlet: pd.DataFrame          # атрибуты + профиль точки, index = outlet_id
    sku: pd.DataFrame             # атрибуты SKU, index = sku_id
    priors: dict                  # имя -> (ключевые колонки, DataFrame с медианой и проникновением)
    knn: pd.DataFrame             # index = (outlet_id, sku_id): соседская статистика
    s1: pd.Series | None = None   # Stage 1: log-прогноз модели на истории для всех пар
    collab: pd.DataFrame | None = None  # коллаборативные признаки для всех пар


def _outlet_table(d: Data, stats: pd.DataFrame) -> pd.DataFrame:
    o = d.outlets.set_index("outlet_id").copy()
    end = pd.Timestamp(HIST_END)
    opened = pd.to_datetime(o["opened_at"])
    o["is_new"] = opened.notna().astype(int)
    o["age_days"] = (end - opened).dt.days.fillna(9999).astype(float)
    o["area_m2"] = o["area_m2"].astype(float)
    o["checkouts"] = o["checkouts"].astype(float)

    s = stats[stats["is_stocked"]]
    o["tot_q"] = s.groupby("outlet_id")["q_janfeb"].sum().reindex(o.index).fillna(0.0)
    o["tot_kzt"] = (s["q"] * s["price_kzt"]).groupby(s["outlet_id"]).sum().reindex(o.index).fillna(0.0)
    o["n_sku"] = s.groupby("outlet_id").size().reindex(o.index).fillna(0).astype(float)
    o["med_gap"] = s.groupby("outlet_id")["med_gap_days"].median().reindex(o.index)
    gq = s.pivot_table(index="outlet_id", columns="group", values="q_janfeb", aggfunc="sum").reindex(o.index).fillna(0.0)
    gn = s.pivot_table(index="outlet_id", columns="group", values="sku_id", aggfunc="count").reindex(o.index).fillna(0.0)
    for g in gq.columns:
        o[f"gq::{g}"] = gq[g]
        o[f"gn::{g}"] = gn[g]
    return o


def _priors(d: Data, stats: pd.DataFrame, outlet: pd.DataFrame) -> dict:
    """Медиана q_janfeb стоящих пар и проникновение SKU по срезам (SKU x тип / район / местность)."""
    s = stats[stats["is_stocked"]].join(outlet[["type", "district", "locality"]], on="outlet_id")
    out = {}
    for name, keys in {"type": ["type"], "district": ["district"], "locality": ["locality"],
                       "type_loc": ["type", "locality"]}.items():
        med = s.groupby(["sku_id"] + keys)["q_janfeb"].agg(["median", "count"])
        n_out = outlet.groupby(keys).size().rename("n_out")
        med = med.join(n_out, on=keys)
        med["pen"] = med["count"] / med["n_out"]
        out[name] = (keys, med[["median", "pen", "count"]].add_prefix(f"pr_{name}_").reset_index())
    sku_all = s.groupby("sku_id")["q_janfeb"].median().rename("pr_sku_median").reset_index()
    out["sku"] = ([], sku_all)
    return out


def _knn(d: Data, stats: pd.DataFrame, outlet: pd.DataFrame) -> pd.DataFrame:
    """«Похожие точки»: K ближайших по профилю log1p(q) по 40 SKU (косинус).

    Для каждой пары: доля соседей, у которых SKU стоит, и медиана их q_janfeb.
    """
    s = stats[stats["is_stocked"]]
    mat = s.pivot_table(index="outlet_id", columns="sku_id", values="q_janfeb", aggfunc="sum")
    mat = mat.reindex(index=outlet.index, columns=d.skus["sku_id"]).fillna(0.0)
    x = np.log1p(mat.to_numpy())
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, metric="cosine", algorithm="brute").fit(x)
    _, idx = nn.kneighbors(x)
    idx = idx[:, 1:]                                   # без самой точки
    q = mat.to_numpy()
    nq = q[idx]                                        # (outlets, K, skus)
    has = nq > 0
    pen = has.mean(axis=1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():   # у соседей нет товара -> NaN, это ожидаемо
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.where(has.any(axis=1), np.nanmedian(np.where(has, nq, np.nan), axis=1), np.nan)
    res = pd.DataFrame({
        "outlet_id": np.repeat(mat.index.to_numpy(), q.shape[1]),
        "sku_id": np.tile(mat.columns.to_numpy(), q.shape[0]),
        "knn_pen": pen.ravel(),
        "knn_q": med.ravel(),
    })
    return res.set_index(["outlet_id", "sku_id"])


PLACE_FROM, PLACE_TO = "2026-02-01", "2026-09-01"   # месяцы +1, +2 после постановки целиком внутри истории


def placements(d: Data, stats: pd.DataFrame) -> pd.DataFrame:
    """Естественные эксперименты: постановки ВНУТРИ истории в давно работающих точках.

    Пара в старой точке (opened_at пусто), впервые отгруженная в [PLACE_FROM, PLACE_TO] —
    точка заказывает раз в 1–3 недели, значит товара раньше не было: это новая постановка.
    Аналог таргета: средние отгрузки за 2-й и 3-й календарный месяц после первого завоза
    (как янв–фев после постановки в начале декабря). Нули учитываются.
    """
    from .cleaning import clean_shipments
    ship, _ = clean_shipments(d.ship, d.skus)
    old = set(d.outlets.loc[d.outlets["opened_at"].isna(), "outlet_id"])
    s = stats[stats["outlet_id"].isin(old) & (stats["first_dt"] >= PLACE_FROM) & (stats["first_dt"] < PLACE_TO)]
    pl = s[["outlet_id", "sku_id", "first_dt"]].copy()
    pl["m0"] = pl["first_dt"].dt.to_period("M")
    mon = ship.assign(m=ship["date_dt"].dt.to_period("M")).groupby(["outlet_id", "sku_id", "m"])["units"].sum()
    u = []
    for k in (1, 2):
        idx = pd.MultiIndex.from_arrays([pl["outlet_id"], pl["sku_id"], pl["m0"] + k])
        u.append(mon.reindex(idx).fillna(0.0).to_numpy())
    pl["pl_y"] = np.clip((u[0] + u[1]) / 2, 0, None)
    return pl.drop(columns=["first_dt", "m0"])


def _placement_priors(pl: pd.DataFrame, outlet: pd.DataFrame) -> dict:
    p = pl.join(outlet[["type", "district", "locality"]], on="outlet_id")
    p["log_pl_y"] = np.log1p(p["pl_y"])
    out = {}
    for name, keys in {"pl_type": ["type"], "pl_loc": ["locality"], "pl_sku": []}.items():
        g = p.groupby(["sku_id"] + keys)
        tab = pd.DataFrame({f"{name}_median": g["pl_y"].median(), f"{name}_logmean": g["log_pl_y"].mean(),
                            f"{name}_zero": g["pl_y"].apply(lambda x: float((x == 0).mean())),
                            f"{name}_n": g.size()}).reset_index()
        out[name] = (keys, tab)
    return out


def build_context(d: Data, stats: pd.DataFrame) -> Context:
    outlet = _outlet_table(d, stats)
    sku = d.skus.set_index("sku_id")[["group", "price_kzt", "weight_kg", "min_pack"]].copy()
    priors = _priors(d, stats, outlet)
    priors.update(_placement_priors(placements(d, stats), outlet))
    s1 = None
    if USE_STAGE1:
        from .stage1 import fit_predict_all
        s1 = fit_predict_all(stats, outlet, sku)
    collab = None
    if USE_COLLAB:
        from .collab import fit_collab
        collab = fit_collab(stats, outlet.index, pd.Index(d.skus["sku_id"]))
    return Context(outlet, sku, priors, _knn(d, stats, outlet), s1, collab)


def build_features(ctx: Context, pairs: pd.DataFrame) -> pd.DataFrame:
    f = pairs[["outlet_id", "sku_id"]].reset_index(drop=True).copy()
    o = ctx.outlet
    base_cols = ["type", "locality", "district", "area_m2", "checkouts", "is_key_account",
                 "is_new", "age_days", "tot_q", "tot_kzt", "n_sku", "med_gap"]
    f = f.join(o[base_cols], on="outlet_id")
    f = f.join(ctx.sku, on="sku_id")

    # профиль своей группы
    gq = o[[c for c in o.columns if c.startswith("gq::")]]
    gn = o[[c for c in o.columns if c.startswith("gn::")]]
    oi = o.index.get_indexer(f["outlet_id"])
    gi = gq.columns.get_indexer("gq::" + f["group"])
    f["own_group_q"] = gq.to_numpy()[oi, gi]
    f["own_group_n"] = gn.to_numpy()[oi, gi]
    f["own_group_share"] = f["own_group_q"] / f["tot_q"].clip(lower=1e-9)
    for c in gq.columns:  # доли всех групп — «кто ходит в точку»
        f["share::" + c[4:]] = gq[c].to_numpy()[oi] / f["tot_q"].clip(lower=1e-9).to_numpy()

    # «любит ли район / точка эту группу» относительно типичной точки своего типа
    # (скрытые локальные кластеры: владельцы животных, школа рядом и т.п.)
    share = gq.div(o["tot_q"].clip(lower=1e-9), axis=0)
    share.columns = [c[4:] for c in share.columns]
    dist_med = share.groupby(o["district"]).median()
    type_med = share.groupby(o["type"]).median()
    own_share = share.to_numpy()[oi, gi]
    f["district_group_share"] = dist_med.to_numpy()[dist_med.index.get_indexer(f["district"]), gi]
    f["type_group_share"] = type_med.to_numpy()[type_med.index.get_indexer(f["type"]), gi]
    f["group_over_index"] = own_share - f["type_group_share"]
    f["district_over_index"] = f["district_group_share"] - f["type_group_share"]

    for name, (keys, tab) in ctx.priors.items():
        f = f.merge(tab, on=["sku_id"] + keys, how="left")
    f = f.join(ctx.knn, on=["outlet_id", "sku_id"])
    if ctx.s1 is not None:
        f = f.join(ctx.s1, on=["outlet_id", "sku_id"])
        f["s1_minus_prior"] = f["s1_log"] - np.log1p(f["pr_type_median"].fillna(f["pr_sku_median"]).fillna(0))
    if ctx.collab is not None:
        f = f.join(ctx.collab, on=["outlet_id", "sku_id"])

    # логарифмы для удобства и простого правила
    for c in ["tot_q", "tot_kzt", "own_group_q", "pr_type_median", "pr_district_median",
              "pr_locality_median", "pr_type_loc_median", "pr_sku_median", "knn_q", "area_m2",
              "pl_type_median", "pl_sku_median"]:
        f["log_" + c] = np.log1p(f[c])
    f["log_price_x_pack"] = np.log(f["price_kzt"] * f["min_pack"])
    for c in CAT_COLS:
        f[c] = f[c].astype(str)
    return f
