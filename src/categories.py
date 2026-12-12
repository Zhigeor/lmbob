"""Категории точек по каждому SKU. Владелец: ПК-2.

КОНТРАКТ: build(d, model) -> DataFrame[outlet_id, sku_id, category] на все 3000 x 40 пар.
- Ключевые клиенты (is_key_account == 1) всегда вынесены в отдельную категорию "KA".
- Для остальных точек по каждому SKU выполняется 1D L1-разбиение log1p(model.predict)
  на <= N_CATEGORIES (=6) упорядоченных категорий C1..CK (C1 — минимальный потенциал, CK — максимальный).
- Дополнительно: расчёт кривой S2 для K=3..6, словесное описание категорий мелким деревом
  решений с примерами точек и бонусный тест стабильности без последнего месяца (ноябрь 2026).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import N_CATEGORIES, SEED
from .data import Data, all_pairs
from .metrics import self_check


def _partition_1d_l1(z: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Partition 1D log1p-predictions into <= k ordered categories minimizing L1 error to medians."""
    n = len(z)
    if n == 0:
        return np.array([], dtype=object)

    rounded = np.round(z, 8)
    uniq = np.unique(rounded)
    if len(uniq) <= k:
        rank_map = {val: f"C{idx + 1}" for idx, val in enumerate(uniq)}
        return np.array([rank_map[val] for val in rounded], dtype=object)

    min_leaf = max(25, n // (k * 6))
    tree = DecisionTreeRegressor(
        criterion="absolute_error",
        max_leaf_nodes=k,
        min_samples_leaf=min_leaf,
        random_state=seed,
    )
    tree.fit(z.reshape(-1, 1), z)
    leaf_ids = tree.apply(z.reshape(-1, 1))

    # Order leaves strictly from lowest median z (C1) to highest median z (CK)
    leaf_meds = {
        leaf: float(np.median(z[leaf_ids == leaf]))
        for leaf in np.unique(leaf_ids)
    }
    ordered_leaves = sorted(leaf_meds.keys(), key=lambda lid: (leaf_meds[lid], lid))
    label_map = {lid: f"C{rank + 1}" for rank, lid in enumerate(ordered_leaves)}
    return np.array([label_map[lid] for lid in leaf_ids], dtype=object)


def assign_categories(d: Data, model, k: int = N_CATEGORIES) -> pd.DataFrame:
    """Assign up to k non-KA categories + KA for every (outlet_id, sku_id) pair (z = log1p(model.predict))."""
    pairs = all_pairs(d)
    preds = np.clip(np.asarray(model.predict(pairs), dtype=float), 0.0, None)
    return assign_categories_z(d, np.log1p(preds), k=k)


def assign_categories_z(d: Data, z_all: np.ndarray, k: int = N_CATEGORIES) -> pd.DataFrame:
    """Категории по готовому потенциалу z (порядок пар — all_pairs(d)): KA + <= k уровней на SKU."""
    pairs = all_pairs(d)
    z_all = np.asarray(z_all, dtype=float)
    is_ka_map = d.outlets.set_index("outlet_id")["is_key_account"].eq(1)
    is_ka = pairs["outlet_id"].map(is_ka_map).to_numpy(dtype=bool)

    cats = np.empty(len(pairs), dtype=object)
    cats[is_ka] = "KA"

    sku_vals = pairs["sku_id"].to_numpy()
    for sku_id in d.skus["sku_id"].tolist():
        mask = (sku_vals == sku_id) & (~is_ka)
        if mask.any():
            cats[mask] = _partition_1d_l1(z_all[mask], k=k, seed=SEED)

    out = pairs[["outlet_id", "sku_id"]].copy()
    out["category"] = cats
    return out


# Чем мерить потенциал стоящих пар при разбиении: "model" (прогноз модели для всех пар) или колонка истории
# из cleaning.pair_stats ("q_janfeb" / "q"). Выбор — по честному прокси S2: eda/s2_proxy.py -> reports/s2_proxy.json.
# Отрицательный результат: история для стоящих пар не лучше (прокси 0.4891 против 0.4888 у модели) — оставлена модель.
STOCKED_Z = "model"


def potential_z(d: Data, model, stats: pd.DataFrame | None = None, stocked: str = STOCKED_Z) -> np.ndarray:
    """log1p потенциала для всех пар (порядок all_pairs): белые пятна — модель, стоящие — модель или история."""
    pairs = all_pairs(d)
    z = np.log1p(np.clip(np.asarray(model.predict(pairs), dtype=float), 0.0, None))
    if stocked == "model":
        return z
    if stats is None:
        from . import cleaning
        stats = cleaning.pair_stats(d)
    hist = stats.set_index(["outlet_id", "sku_id"])[stocked].clip(lower=0.0)
    h = hist.reindex(pd.MultiIndex.from_frame(pairs)).to_numpy(dtype=float)
    have = np.isfinite(h)
    z[have] = np.log1p(h[have])
    return z


def build(d: Data, model, stats: pd.DataFrame | None = None) -> pd.DataFrame:
    """КОНТРАКТ для solve.py: build(d, model) -> DataFrame[outlet_id, sku_id, category]."""
    return assign_categories_z(d, potential_z(d, model, stats), k=N_CATEGORIES)


def build_business_tree_categories(
    d: Data,
    stats: pd.DataFrame,
    model,
    k: int = N_CATEGORIES,
) -> pd.DataFrame:
    """Alternative purely feature-based shallow tree categories (for method.md comparison)."""
    pairs = all_pairs(d)
    preds = np.clip(np.asarray(model.predict(pairs), dtype=float), 0.0, None)
    z_all = np.log1p(preds)

    # Compact outlet business features (deterministic, interpretable)
    o = d.outlets.copy()
    grp_sales = (
        stats.groupby(["outlet_id", "group"])["q"].sum().unstack(fill_value=0.0)
    )
    tot_sales = stats.groupby("outlet_id")["q"].sum().rename("total_q")
    o_feat = o[["outlet_id", "type", "locality", "area_m2", "checkouts", "is_key_account"]].copy()
    o_feat["area_m2"] = o_feat["area_m2"].fillna(o_feat.groupby("type")["area_m2"].transform("median")).fillna(50.0)
    o_feat["checkouts"] = o_feat["checkouts"].fillna(1.0)
    o_feat = o_feat.merge(tot_sales, on="outlet_id", how="left").fillna({"total_q": 0.0})
    o_feat = o_feat.merge(grp_sales, on="outlet_id", how="left").fillna(0.0)
    o_feat = pd.get_dummies(o_feat, columns=["type", "locality"], drop_first=False, dtype=float)
    o_feat = o_feat.set_index("outlet_id")

    is_ka = pairs["outlet_id"].map(o.set_index("outlet_id")["is_key_account"].eq(1)).to_numpy(dtype=bool)
    cats = np.empty(len(pairs), dtype=object)
    cats[is_ka] = "KA"

    sku_to_grp = d.skus.set_index("sku_id")["group"].to_dict()
    base_cols = [c for c in o_feat.columns if c != "is_key_account" and c not in grp_sales.columns]

    sku_vals = pairs["sku_id"].to_numpy()
    out_vals = pairs["outlet_id"].to_numpy()
    for sku_id in d.skus["sku_id"].tolist():
        mask = (sku_vals == sku_id) & (~is_ka)
        grp = sku_to_grp[sku_id]
        cols = base_cols + ([grp] if grp in o_feat.columns else [])
        X = o_feat.loc[out_vals[mask], cols].to_numpy(dtype=float)
        y = z_all[mask]
        tree = DecisionTreeRegressor(
            criterion="absolute_error",
            max_leaf_nodes=k,
            min_samples_leaf=max(30, len(y) // (k * 6)),
            random_state=SEED,
        )
        tree.fit(X, y)
        leaf_ids = tree.apply(X)
        meds = {lid: float(np.median(y[leaf_ids == lid])) for lid in np.unique(leaf_ids)}
        ordered = sorted(meds.keys(), key=lambda lid: (meds[lid], lid))
        lmap = {lid: f"C{idx + 1}" for idx, lid in enumerate(ordered)}
        cats[mask] = [lmap[lid] for lid in leaf_ids]

    out = pairs[["outlet_id", "sku_id"]].copy()
    out["category"] = cats
    return out


def evaluate_s2_proxy(d: Data, cats: pd.DataFrame, n_splits: int = 5) -> dict[str, float]:
    """Evaluate S2 category homogeneity on val_pairs (both in-sample true-median & OOF GroupKFold)."""
    vp = d.val_pairs.merge(cats, on=["outlet_id", "sku_id"], how="left")
    y = vp["units_per_month"].to_numpy(dtype=float)

    # 1. In-sample category median (mirrors hidden S2 definition where generator knows true median)
    sku_med = vp.groupby("sku_id")["units_per_month"].transform("median")
    cat_med = vp.groupby(["sku_id", "category"])["units_per_month"].transform("median")
    insample = self_check(cat_med.fillna(sku_med).to_numpy(), y)

    # 2. Honest out-of-fold median via GroupKFold(outlet_id)
    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.zeros(len(vp), dtype=float)
    for tr_idx, va_idx in gkf.split(vp, y, groups=vp["outlet_id"]):
        tr = vp.iloc[tr_idx]
        va = vp.iloc[va_idx]
        tr_cat = tr.groupby(["sku_id", "category"])["units_per_month"].median().rename("cm")
        tr_sku = tr.groupby("sku_id")["units_per_month"].median().rename("sm")
        m = (
            va[["sku_id", "category"]]
            .merge(tr_cat, on=["sku_id", "category"], how="left")
            .merge(tr_sku, on="sku_id", how="left")
        )
        oof_pred[va_idx] = m["cm"].fillna(m["sm"]).fillna(float(np.median(tr["units_per_month"]))).to_numpy()
    oof = self_check(oof_pred, y)

    non_ka_max = int(cats[cats["category"] != "KA"].groupby("sku_id")["category"].nunique().max())
    return {
        "max_non_ka_cats": non_ka_max,
        "s2_insample_log_mae": insample["log_mae"],
        "s2_insample_x_error": insample["x_error"],
        "s2_oof_log_mae": oof["log_mae"],
        "s2_oof_x_error": oof["x_error"],
        "s2_oof_wape": oof["wape"],
    }


def evaluate_k_curve(
    d: Data,
    stats: pd.DataFrame,
    model,
    ks: tuple[int, ...] = (3, 4, 5, 6),
) -> pd.DataFrame:
    """Compute S2 proxy curve for K = 3, 4, 5, 6 vs baseline type categories & direct business tree."""
    rows = []

    # Baseline categories (type + KA)
    pairs = all_pairs(d)
    o = d.outlets.set_index("outlet_id")
    base_cats = pairs.copy()
    base_cats["category"] = base_cats["outlet_id"].map(
        pd.Series(np.where(o["is_key_account"] == 1, "KA", o["type"]), index=o.index)
    )
    r_base = evaluate_s2_proxy(d, base_cats)
    r_base.update({"method": "baseline_type", "k": 6})
    rows.append(r_base)

    for k in ks:
        c_1d = assign_categories(d, model, k=k)
        r1 = evaluate_s2_proxy(d, c_1d)
        r1.update({"method": "1d_l1_log_pred", "k": k})
        rows.append(r1)

        c_bt = build_business_tree_categories(d, stats, model, k=k)
        r2 = evaluate_s2_proxy(d, c_bt)
        r2.update({"method": "business_tree", "k": k})
        rows.append(r2)

    return pd.DataFrame(rows)


def describe_sku_categories(
    d: Data,
    stats: pd.DataFrame,
    cats: pd.DataFrame,
    model,
    sku_id: str = "S19",
) -> tuple[pd.DataFrame, list[str]]:
    """Build business portrait, decision-tree rules, and 1 concrete example outlet per category for 1 SKU."""
    sku_row = d.skus[d.skus["sku_id"] == sku_id].iloc[0]
    grp = sku_row["group"]

    sub = cats[cats["sku_id"] == sku_id].copy()
    sub["pred"] = model.predict(sub[["outlet_id", "sku_id"]])
    sub = sub.merge(d.outlets, on="outlet_id", how="left")

    # Add outlet-level sales context
    tot_q = stats.groupby("outlet_id")["q"].sum().rename("outlet_total_q")
    grp_q = stats[stats["group"] == grp].groupby("outlet_id")["q"].sum().rename("outlet_group_q")
    grp_n = stats[stats["group"] == grp].groupby("outlet_id")["sku_id"].nunique().rename("outlet_group_skus")
    sub = (
        sub.merge(tot_q, on="outlet_id", how="left")
        .merge(grp_q, on="outlet_id", how="left")
        .merge(grp_n, on="outlet_id", how="left")
        .fillna({"outlet_total_q": 0.0, "outlet_group_q": 0.0, "outlet_group_skus": 0})
    )

    # Fit shallow DecisionTreeClassifier on business features to explain non-KA categories
    non_ka = sub[sub["category"] != "KA"].copy()
    feat_df = pd.DataFrame({
        "area_m2": non_ka["area_m2"].fillna(non_ka["area_m2"].median()),
        "checkouts": non_ka["checkouts"].fillna(1.0),
        "outlet_total_q": non_ka["outlet_total_q"],
        "outlet_group_q": non_ka["outlet_group_q"],
        "outlet_group_skus": non_ka["outlet_group_skus"],
    }, index=non_ka.index)
    for t in sorted(non_ka["type"].unique()):
        feat_df[f"тип={t}"] = (non_ka["type"] == t).astype(float)

    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=25, random_state=SEED)
    clf.fit(feat_df, non_ka["category"])
    tree_acc = float((clf.predict(feat_df) == non_ka["category"]).mean())

    # Build human-readable summary & pick representative example outlet closest to category median pred
    rows = []
    rules_text = [f"SKU {sku_id} ({sku_row['name']}, группа «{grp}») — точность объяснения мелким деревом (depth<=3): {tree_acc:.1%}"]
    cat_order = sorted([c for c in sub["category"].unique() if c != "KA"]) + (["KA"] if "KA" in sub["category"].values else [])

    for c in cat_order:
        g = sub[sub["category"] == c]
        top_types = g["type"].value_counts(normalize=True).head(2)
        type_str = ", ".join(f"{t} ({p:.0%})" for t, p in top_types.items())
        med_pred = float(g["pred"].median())
        med_area = float(g["area_m2"].median()) if g["area_m2"].notna().any() else np.nan
        med_grp_q = float(g["outlet_group_q"].median())
        med_tot_q = float(g["outlet_total_q"].median())

        # Pick example outlet closest to median prediction (preferring one with known area)
        cand = g.copy()
        cand["dist"] = (cand["pred"] - med_pred).abs() + cand["area_m2"].isna().astype(float) * 100.0
        ex = cand.sort_values(["dist", "outlet_id"]).iloc[0]

        if c == "KA":
            portrait = f"Ключевые клиенты (сети, {len(g)} точек): отдельный масштаб, медиана {med_pred:.1f} шт/мес"
        else:
            portrait = (
                f"{type_str}; медиана площади {med_area:.0f} м², "
                f"оборот группы {med_grp_q:.0f} шт/мес → прогноз {med_pred:.1f} шт/мес"
            )

        rows.append({
            "sku_id": sku_id,
            "category": c,
            "n_outlets": int(len(g)),
            "median_pred_units": round(med_pred, 2),
            "median_area_m2": round(med_area, 1) if np.isfinite(med_area) else None,
            "median_group_q": round(med_grp_q, 1),
            "median_total_q": round(med_tot_q, 1),
            "top_types": type_str,
            "example_outlet_id": ex["outlet_id"],
            "example_outlet_info": (
                f"{ex['outlet_id']} ({ex['type']}, {ex['district']}, "
                f"{ex['area_m2']:.0f} м², прогноз {ex['pred']:.1f} шт/мес)"
                if pd.notna(ex["area_m2"])
                else f"{ex['outlet_id']} ({ex['type']}, {ex['district']}, прогноз {ex['pred']:.1f} шт/мес)"
            ),
            "portrait": portrait,
        })
        rules_text.append(f"  - {c} (n={len(g)}): {portrait}. Пример: {rows[-1]['example_outlet_info']}")

    return pd.DataFrame(rows), rules_text


def stability_without_last_month(
    d: Data,
    fit_fn,
    clean_ship: pd.DataFrame,
    compute_pair_stats_fn,
    cats_full: pd.DataFrame,
    cutoff: str = "2026-10-31",
) -> dict:
    """Bonus from case.md: recompute categories without Nov 2026 and measure shift rate & causes."""
    past_ship = clean_ship[clean_ship["date"] <= cutoff].copy()
    past_res = compute_pair_stats_fn(past_ship, d.skus, d.outlets, hist_end=cutoff)
    past_stats = past_res.pair_stats.copy()
    past_stats["units"] = past_stats["net_units"]

    past_data = Data(
        outlets=d.outlets,
        skus=d.skus,
        reps=d.reps,
        ship=d.ship[d.ship["date"] <= cutoff].copy(),
        val_pairs=d.val_pairs,
        test_pairs=d.test_pairs,
    )
    model_past = fit_fn(past_data, past_stats)
    cats_past = build(past_data, model_past)

    cmp = cats_full.merge(cats_past, on=["outlet_id", "sku_id"], suffixes=("_full", "_no_nov"))
    cmp["changed"] = cmp["category_full"] != cmp["category_no_nov"]
    cmp = cmp.merge(d.outlets[["outlet_id", "type", "opened_at", "is_key_account"]], on="outlet_id")
    cmp["is_new"] = cmp["opened_at"].notna()

    changed_outlets = cmp.groupby("outlet_id")["changed"].any()
    return {
        "cutoff": cutoff,
        "pairs_total": int(len(cmp)),
        "pairs_changed": int(cmp["changed"].sum()),
        "pairs_changed_pct": round(float(cmp["changed"].mean() * 100), 2),
        "outlets_changed_any_sku": int(changed_outlets.sum()),
        "outlets_changed_pct": round(float(changed_outlets.mean() * 100), 2),
        "changed_pct_old_outlets": round(float(cmp.loc[~cmp["is_new"], "changed"].mean() * 100), 2),
        "changed_pct_new_outlets": round(float(cmp.loc[cmp["is_new"], "changed"].mean() * 100), 2),
        "changed_pct_ka": round(float(cmp.loc[cmp["is_key_account"] == 1, "changed"].mean() * 100), 2),
    }
