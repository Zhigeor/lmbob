"""Коллаборативные признаки «точка x SKU» по истории (идеи рекомендательных систем). Владелец: ПК-1.

1. Разложение матрицы (ALS со смещениями): log1p(q_janfeb) ≈ μ + b_точки + b_SKU + u_точки · v_SKU.
   Скрытые факторы u, v — «вкусы» точки (животные, дети, трасса...) и «профиль» товара.
   Обучается только по стоящим парам; для белых пятен (val/test) это честный прогноз.
2. Похожесть товаров (item-based CF): корреляция SKU по остаткам после вычета уровня точки и товара.
   Для пары (o, s): взвешенное среднее остатков точки o по товарам, похожим на s.

Всё детерминировано (SEED), без val/test ответов.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import SEED

MF_RANK = 8
MF_EXTRA_RANKS: tuple = (4, 16)   # доп. ранги: признаки mf_pred_r{k}, mf_inter_r{k} (ансамбль рангов)
MF_LAMBDA = 3.0
MF_ITERS = 20
ICF_TOP = 8          # сколько самых похожих товаров брать
ICF_MIN_SUPPORT = 30  # минимум общих точек для корреляции


def _matrix(stats: pd.DataFrame, outlets: pd.Index, skus: pd.Index) -> np.ndarray:
    s = stats[stats["is_stocked"]]
    m = s.pivot_table(index="outlet_id", columns="sku_id", values="q_janfeb", aggfunc="sum")
    m = m.reindex(index=outlets, columns=skus)
    return np.log1p(m.to_numpy(float))          # NaN = товар не стоит


def _als(x: np.ndarray, rank: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ALS по наблюдаемым ячейкам. Возвращает (полный прогноз, только взаимодействие u·v)."""
    k = rank or MF_RANK
    obs = ~np.isnan(x)
    rng = np.random.default_rng(SEED)
    n, m = x.shape
    mu = np.nanmean(x)
    bo, bs = np.zeros(n), np.zeros(m)
    u = rng.normal(0, 0.1, (n, k))
    v = rng.normal(0, 0.1, (m, k))
    xz = np.where(obs, x, 0.0)
    eye = np.eye(k + 1)
    eye[0, 0] = 0.0                              # смещение не штрафуем сильно
    for _ in range(MF_ITERS):
        # точки: решаем [b_o, u_o] при фиксированных b_s, v
        r = xz - mu - bs[None, :]
        vb = np.hstack([np.ones((m, 1)), v])
        for i in range(n):
            o = obs[i]
            if not o.any():
                bo[i], u[i] = 0.0, 0.0
                continue
            a = vb[o].T @ vb[o] + MF_LAMBDA * eye + 1e-6 * np.eye(k + 1)
            sol = np.linalg.solve(a, vb[o].T @ r[i, o])
            bo[i], u[i] = sol[0], sol[1:]
        # товары: [b_s, v_s] при фиксированных b_o, u
        r = xz - mu - bo[:, None]
        ub = np.hstack([np.ones((n, 1)), u])
        for j in range(m):
            o = obs[:, j]
            a = ub[o].T @ ub[o] + MF_LAMBDA * eye + 1e-6 * np.eye(k + 1)
            sol = np.linalg.solve(a, ub[o].T @ r[o, j])
            bs[j], v[j] = sol[0], sol[1:]
    inter = u @ v.T
    return mu + bo[:, None] + bs[None, :] + inter, inter


def _item_cf(x: np.ndarray) -> np.ndarray:
    """Остаток точки по похожим товарам: Σ sim·resid / Σ|sim| по ICF_TOP соседям, стоящим в точке."""
    obs = ~np.isnan(x)
    mu = np.nanmean(x)
    with warnings.catch_warnings():   # у точек без единого стоящего товара строка вся NaN -> 0 ниже
        warnings.simplefilter("ignore", RuntimeWarning)
        bo = np.nanmean(x - mu, axis=1)
    bo = np.where(np.isnan(bo), 0.0, bo)
    bs = np.nanmean(x - mu - bo[:, None], axis=0)
    res = x - mu - bo[:, None] - bs[None, :]       # NaN где не стоит
    m = x.shape[1]
    sim = np.zeros((m, m))
    for a in range(m):
        for b in range(a + 1, m):
            both = obs[:, a] & obs[:, b]
            if both.sum() < ICF_MIN_SUPPORT:
                continue
            ra, rb = res[both, a], res[both, b]
            den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
            sim[a, b] = sim[b, a] = (ra * rb).sum() / den if den > 0 else 0.0
    out = np.full(x.shape, np.nan)
    rz = np.where(obs, res, 0.0)
    for s in range(m):
        order = np.argsort(-sim[s])
        order = order[(order != s) & (sim[s, order] > 0)][:ICF_TOP]
        if len(order) == 0:
            continue
        w = sim[s, order][None, :] * obs[:, order]
        num = (w * rz[:, order]).sum(axis=1)
        den = w.sum(axis=1)
        out[:, s] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    return out


def fit_collab(stats: pd.DataFrame, outlets: pd.Index, skus: pd.Index) -> pd.DataFrame:
    """Признаки для всех пар: mf_pred, mf_inter, icf_resid. index = (outlet_id, sku_id)."""
    x = _matrix(stats, outlets, skus)
    full, inter = _als(x)
    icf = _item_cf(x)
    n, m = x.shape
    cols = {
        "outlet_id": np.repeat(outlets.to_numpy(), m),
        "sku_id": np.tile(skus.to_numpy(), n),
        "mf_pred": full.ravel(),
        "mf_inter": inter.ravel(),
        "icf_resid": icf.ravel(),
    }
    for r in MF_EXTRA_RANKS:
        fr, ir = _als(x, r)
        cols[f"mf_pred_r{r}"], cols[f"mf_inter_r{r}"] = fr.ravel(), ir.ravel()
    return pd.DataFrame(cols).set_index(["outlet_id", "sku_id"])
