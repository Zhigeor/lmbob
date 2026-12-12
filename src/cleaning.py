"""Phase 2: Deterministic cleaning of shipments and computation of sales velocity (q) & order rhythm."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import HIST_END

# Empirically observed uniform discount range in clean shipments is [0.93, 1.00], midpoint 0.965
EXPECTED_DISCOUNT_FACTOR = 0.965


@dataclass
class CleaningResult:
    shipments: pd.DataFrame
    pair_stats: pd.DataFrame
    seasonality_group: pd.Series
    seasonality_sku: pd.Series
    stats: dict[str, Any]


def clean_shipments(
    ship_raw: pd.DataFrame,
    skus: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean duplicates, empty returns, and all 3 classes of quantity errors in shipments.csv.

    Discovered data corruption classes (verified 100% against price_kzt and min_pack):
      1. Exact duplicate rows on (doc_id, sku_id, units, doc_type): ~2,854 rows.
      2. Empty returns (doc_type=='возврат', units==0, amount_kzt==0): ~6 rows.
      3. Extra trailing digit on units (price_ratio < 0.5, e.g. 24 -> 242): ~3,437 rows.
         100% satisfy (abs(units) // 10) % min_pack == 0; amount_kzt is uncorrupted.
      4. Zeroed-out units on shipments (doc_type=='отгрузка', units==0, amount_kzt > 0): ~747 rows.
         True units recovered from amount_kzt / (price_kzt * 0.965), rounded to min_pack.
      5. Truncated units to ±1/±2 (price_ratio > 1.5, amount_kzt uncorrupted): ~1,504 rows.
         True units recovered from amount_kzt / (price_kzt * 0.965), rounded to min_pack.
    """
    n_raw = len(ship_raw)
    df = ship_raw.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"]).copy()
    n_dupes_removed = n_raw - len(df)

    # Drop empty zero-value return rows
    m_empty_ret = (df["doc_type"] == "возврат") & (df["units"] == 0) & (df["amount_kzt"] == 0)
    n_empty_ret = int(m_empty_ret.sum())
    df = df.loc[~m_empty_ret].copy()

    df = df.merge(
        skus[["sku_id", "group", "price_kzt", "weight_kg", "min_pack"]],
        on="sku_id",
        how="left",
        validate="many_to_one",
    )

    units_raw = df["units"].to_numpy(dtype=np.int64)
    amount = df["amount_kzt"].to_numpy(dtype=np.float64)
    price = df["price_kzt"].to_numpy(dtype=np.float64)
    min_pack = df["min_pack"].to_numpy(dtype=np.int64)
    is_sale = (df["doc_type"] == "отгрузка").to_numpy()
    is_ret = (df["doc_type"] == "возврат").to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        pr = (amount / np.where(units_raw != 0, units_raw, np.nan)) / price

    units_clean = units_raw.copy()
    fix_type = np.full(len(df), "clean", dtype=object)

    # Class 3: Extra trailing digit (units ~ 10x true units, price_ratio < 0.5)
    m_extra_digit = (units_raw != 0) & np.isfinite(pr) & (pr < 0.5)
    units_clean[m_extra_digit] = np.sign(units_raw[m_extra_digit]) * (np.abs(units_raw[m_extra_digit]) // 10)
    fix_type[m_extra_digit] = "extra_digit_div10"

    # Class 4: Zeroed-out units on positive shipment
    m_zero_sale = is_sale & (units_raw == 0) & (amount > 0)
    if m_zero_sale.any():
        est_packs = np.maximum(
            1,
            np.rint(amount[m_zero_sale] / (price[m_zero_sale] * EXPECTED_DISCOUNT_FACTOR * min_pack[m_zero_sale])).astype(np.int64),
        )
        units_clean[m_zero_sale] = est_packs * min_pack[m_zero_sale]
        fix_type[m_zero_sale] = "zero_units_recovered"

    # Class 5: Truncated units (±1 or ±2, price_ratio > 1.5)
    m_trunc = (units_raw != 0) & np.isfinite(pr) & (pr > 1.5)
    if m_trunc.any():
        signs = np.where(is_ret[m_trunc], -1, 1)
        est_packs = np.maximum(
            1,
            np.rint(np.abs(amount[m_trunc]) / (price[m_trunc] * EXPECTED_DISCOUNT_FACTOR * min_pack[m_trunc])).astype(np.int64),
        )
        units_clean[m_trunc] = signs * est_packs * min_pack[m_trunc]
        fix_type[m_trunc] = "truncated_units_recovered"

    df["units_raw"] = units_raw
    df["units"] = units_clean
    df["fix_type"] = fix_type
    df["date_dt"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].str.slice(0, 7)

    # Post-cleaning verification
    with np.errstate(divide="ignore", invalid="ignore"):
        pr_clean = (amount / np.where(units_clean != 0, units_clean, np.nan)) / price
    df["price_ratio_clean"] = pr_clean

    sales_mask = is_sale
    bad_pack_after = int((np.abs(units_clean[sales_mask]) % min_pack[sales_mask] != 0).sum())
    bad_pr_after = int(((pr_clean[sales_mask] < 0.80) | (pr_clean[sales_mask] > 1.20) | ~np.isfinite(pr_clean[sales_mask])).sum())
    nonpos_sales_after = int((units_clean[sales_mask] <= 0).sum())

    stats = {
        "n_raw_rows": int(n_raw),
        "n_dupes_removed": int(n_dupes_removed),
        "n_empty_returns_removed": int(n_empty_ret),
        "n_clean_rows": int(len(df)),
        "n_extra_digit_fixed": int(m_extra_digit.sum()),
        "n_zero_units_fixed": int(m_zero_sale.sum()),
        "n_truncated_units_fixed": int(m_trunc.sum()),
        "total_quantity_errors_fixed": int(m_extra_digit.sum() + m_zero_sale.sum() + m_trunc.sum()),
        "raw_total_units": int(ship_raw["units"].sum()),
        "dedup_total_units": int(units_raw.sum()),
        "clean_total_units": int(units_clean.sum()),
        "units_diff_vs_dedup_pct": round(float((units_clean.sum() - units_raw.sum()) / max(units_raw.sum(), 1) * 100), 3),
        "post_check_bad_pack_sales": bad_pack_after,
        "post_check_bad_price_ratio_sales": bad_pr_after,
        "post_check_nonpos_sales": nonpos_sales_after,
    }
    return df, stats


def compute_seasonality(
    clean_ship: pd.DataFrame,
    outlets: pd.DataFrame,
    shrink_k: float = 5.0,
) -> tuple[pd.Series, pd.Series]:
    """Compute Jan-Feb seasonality multiplier relative to full-year monthly average on mature outlets."""
    old_ids = set(outlets.loc[outlets["opened_at"].isna(), "outlet_id"])
    sales_old = clean_ship[(clean_ship["doc_type"] == "отгрузка") & (clean_ship["outlet_id"].isin(old_ids))]

    grp_m = sales_old.pivot_table(index="month", columns="group", values="units", aggfunc="sum")
    grp_norm = grp_m.div(grp_m.mean(axis=0), axis=1)
    seas_group = grp_norm.loc[["2026-01", "2026-02"]].mean(axis=0).rename("seas_janfeb_group")

    sku_m = sales_old.pivot_table(index="month", columns="sku_id", values="units", aggfunc="sum")
    sku_norm = sku_m.div(sku_m.mean(axis=0), axis=1)
    raw_sku = sku_norm.loc[["2026-01", "2026-02"]].mean(axis=0)
    sku_to_grp = clean_ship[["sku_id", "group"]].drop_duplicates().set_index("sku_id")["group"]
    sku_cnt = sales_old.groupby("sku_id")["outlet_id"].nunique()

    # Shrink SKU-level seasonality gently toward group seasonality
    grp_prior = sku_to_grp.map(seas_group)
    w = sku_cnt / (sku_cnt + shrink_k)
    seas_sku = (w * raw_sku + (1.0 - w) * grp_prior).rename("seas_janfeb_sku")
    return seas_group, seas_sku


def compute_pair_stats(
    clean_ship: pd.DataFrame,
    skus: pd.DataFrame,
    outlets: pd.DataFrame,
    hist_end: str = HIST_END,
) -> CleaningResult:
    """Compute cleaned pair-level velocity (q), recency, and individual order rhythm."""
    hist_end_ts = pd.Timestamp(hist_end)
    seas_group, seas_sku = compute_seasonality(clean_ship, outlets)

    sales = clean_ship[clean_ship["doc_type"] == "отгрузка"].copy()
    returns = clean_ship[clean_ship["doc_type"] == "возврат"].copy()

    # Sort sales by date to compute exact inter-order gaps per (outlet_id, sku_id)
    s_sorted = sales[["outlet_id", "sku_id", "date_dt", "units", "amount_kzt"]].sort_values(
        ["outlet_id", "sku_id", "date_dt"]
    )
    s_sorted["gap_days"] = s_sorted.groupby(["outlet_id", "sku_id"])["date_dt"].diff().dt.days

    g = s_sorted.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({
        "first_dt": g["date_dt"].min(),
        "last_dt": g["date_dt"].max(),
        "n_ship": g["units"].size(),
        "gross_units": g["units"].sum(),
        "gross_amount_kzt": g["amount_kzt"].sum(),
        "median_order_units": g["units"].median(),
        "mean_order_units": g["units"].mean(),
        "med_gap_days": g["gap_days"].median(),
        "mean_gap_days": g["gap_days"].mean(),
        "max_gap_days": g["gap_days"].max(),
    })

    # Recent window (last 90 days: Sep-Nov 2026) and Jan-Feb 2026 window
    recent_cut = hist_end_ts - pd.Timedelta(days=90)
    rec_sales = s_sorted[s_sorted["date_dt"] > recent_cut].groupby(["outlet_id", "sku_id"])["units"].sum()
    jf_sales = sales[sales["month"].isin(["2026-01", "2026-02"])].groupby(["outlet_id", "sku_id"])["units"].sum()

    # Net returns
    ret_agg = returns.groupby(["outlet_id", "sku_id"]).agg(
        n_returns=("units", "size"),
        return_units=("units", "sum"),       # negative
        return_amount_kzt=("amount_kzt", "sum"),
    )
    st = st.join(ret_agg, how="left")
    st["n_returns"] = st["n_returns"].fillna(0).astype(int)
    st["return_units"] = st["return_units"].fillna(0.0)
    st["return_amount_kzt"] = st["return_amount_kzt"].fillna(0.0)
    st["net_units"] = (st["gross_units"] + st["return_units"]).clip(lower=0.0)
    st["net_amount_kzt"] = (st["gross_amount_kzt"] + st["return_amount_kzt"]).clip(lower=0.0)
    st["return_rate"] = (-st["return_units"]) / st["gross_units"].clip(lower=1.0)

    st["recent_90d_units"] = rec_sales.reindex(st.index).fillna(0.0)
    st["janfeb_units"] = jf_sales.reindex(st.index).fillna(0.0)

    # Calendar months (as in starter) vs exact active span in months
    st["months_calendar"] = (
        (hist_end_ts.year - st["first_dt"].dt.year) * 12
        + (hist_end_ts.month - st["first_dt"].dt.month)
        + 1
    ).clip(lower=1)
    st["days_active"] = (hist_end_ts - st["first_dt"]).dt.days + 1
    st["months_exact"] = (st["days_active"] / 30.4375).clip(lower=1.0)
    st["days_since_last"] = (hist_end_ts - st["last_dt"]).dt.days

    # Two velocity definitions:
    # 1. q_cal: calendar-month denominator (naturally pads start-boundary cycle bias; empirically best on holdout)
    # 2. q_exact_span: exact day-span denominator (kept for diagnostics)
    # 3. q: primary velocity = q_cal (verified superior on Oct-Nov holdout and val_pairs)
    st["q_cal"] = st["net_units"] / st["months_calendar"]
    st["q_exact_span"] = st["net_units"] / st["months_exact"]
    st["q"] = st["q_cal"]
    st["q_recent_90d"] = st["recent_90d_units"] / np.minimum(st["months_exact"], 90.0 / 30.4375)

    st["gap_ratio"] = st["days_since_last"] / st["med_gap_days"]
    st["is_stocked"] = st["n_ship"] >= 2

    st = st.reset_index()
    st = st.merge(skus[["sku_id", "group", "price_kzt", "weight_kg", "min_pack"]], on="sku_id", how="left")
    st["seas_janfeb"] = st["sku_id"].map(seas_sku)
    st["q_janfeb"] = st["q"] * st["seas_janfeb"]
    st["first"] = st["first_dt"].dt.strftime("%Y-%m-%d")
    st["last"] = st["last_dt"].dt.strftime("%Y-%m-%d")

    return CleaningResult(
        shipments=clean_ship,
        pair_stats=st,
        seasonality_group=seas_group,
        seasonality_sku=seas_sku,
        stats={},
    )


def load_and_clean(data_dir, hist_end: str = HIST_END) -> tuple[dict[str, pd.DataFrame], CleaningResult]:
    """Convenience loader returning raw reference tables and cleaned shipments + pair stats."""
    data_dir = pd.io.common.stringify_path(data_dir)
    from pathlib import Path

    d = Path(data_dir)
    tables = {
        "outlets": pd.read_csv(d / "outlets.csv"),
        "skus": pd.read_csv(d / "skus.csv"),
        "reps": pd.read_csv(d / "reps.csv"),
        "shipments_raw": pd.read_csv(d / "shipments.csv"),
        "val_pairs": pd.read_csv(d / "val_pairs.csv"),
        "test_pairs": pd.read_csv(d / "test_pairs.csv"),
    }
    clean_ship, clean_stats = clean_shipments(tables["shipments_raw"], tables["skus"])
    res = compute_pair_stats(clean_ship, tables["skus"], tables["outlets"], hist_end=hist_end)
    res.stats = clean_stats
    return tables, res


def pair_stats(d) -> pd.DataFrame:
    """КОНТРАКТ для solve.py / modeling / planning: pair_stats(d: src.data.Data) -> DataFrame.

    Гарантированные колонки: outlet_id, sku_id, first, last, n_ship, units (= net_units), q
    (+ всё из compute_pair_stats: med_gap_days, gap_ratio, q_janfeb, seas_janfeb, ...).
    """
    clean_ship, clean_stats = clean_shipments(d.ship, d.skus)
    res = compute_pair_stats(clean_ship, d.skus, d.outlets)
    st = res.pair_stats
    st["units"] = st["net_units"]
    st.attrs["cleaning_stats"] = clean_stats
    return st
