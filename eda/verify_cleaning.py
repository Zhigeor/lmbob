"""Phase 2 verification: invariants, cleaning audit, and impact on val_pairs & historical holdout."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning import clean_shipments, compute_pair_stats, load_and_clean
from src.config import DATA, EDA_OUT, HIST_END


def eval_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, None)
    mae_log = float(np.mean(np.abs(np.log1p(pred) - np.log1p(y))))
    m = y > 0
    return {
        "mae_log1p": round(mae_log, 4),
        "err_ratio": round(float(np.exp(mae_log)), 3),
        "WAPE": round(float(np.abs(pred - y).sum() / max(y.sum(), 1e-9)), 3),
        "within_30pct": round(float((np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()), 3) if m.any() else 0.0,
        "pred_over_actual": round(float(pred.sum() / max(y.sum(), 1e-9)), 3),
    }


def eval_baseline_with_st(
    stocked: pd.DataFrame,
    q_col: str,
    outlets: pd.DataFrame,
    skus: pd.DataFrame,
    val_pairs: pd.DataFrame,
) -> dict[str, float]:
    cat_of = dict(zip(outlets["outlet_id"], np.where(outlets["is_key_account"] == 1, "KA", outlets["type"])))
    st_c = stocked[["outlet_id", "sku_id", q_col]].copy()
    st_c["category"] = st_c["outlet_id"].map(cat_of)
    rate = st_c.groupby(["sku_id", "category"])[q_col].median().rename("rate").reset_index()
    sku_med = st_c.groupby("sku_id")[q_col].median().rename("sku_med").reset_index()

    v = val_pairs[["outlet_id", "sku_id"]].copy()
    v["category"] = v["outlet_id"].map(cat_of)
    v = v.merge(rate, on=["sku_id", "category"], how="left").merge(sku_med, on="sku_id", how="left")
    pred = v["rate"].fillna(v["sku_med"]).fillna(0.0).to_numpy()
    return eval_metrics(pred, val_pairs["units_per_month"].to_numpy())


def main() -> None:
    tables, res = load_and_clean(DATA, hist_end=HIST_END)
    outlets = tables["outlets"]
    skus = tables["skus"]
    ship_raw = tables["shipments_raw"]
    val_pairs = tables["val_pairs"]

    print("=" * 80)
    print("1. CLEANING AUDIT & INVARIANTS")
    print("=" * 80)
    for k, v in res.stats.items():
        print(f"  {k:36s}: {v}")

    # Hard assertions on cleaned shipments
    assert res.stats["post_check_bad_pack_sales"] == 0, "Found cleaned sales not divisible by min_pack!"
    assert res.stats["post_check_bad_price_ratio_sales"] == 0, "Found cleaned sales with bad price_ratio!"
    assert res.stats["post_check_nonpos_sales"] == 0, "Found non-positive cleaned sales!"
    assert res.shipments.duplicated(["doc_id", "sku_id", "doc_type"]).sum() == 0, "Residual doc dupes!"
    print("  [ALL POST-CLEANING INVARIANTS PASSED 100%]")

    print("\nClean Jan-Feb seasonality by group:")
    print(res.seasonality_group.round(4).to_string())

    # =========================================================================
    # 2. IMPACT ON PAIR VELOCITY (RAW vs CLEANED)
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. PAIR VELOCITY IMPACT (STARTER RAW vs CLEANED)")
    print("=" * 80)
    hist_end = pd.Timestamp(HIST_END)
    d_starter = ship_raw.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"])
    s_starter = d_starter[(d_starter["doc_type"] == "отгрузка") & (d_starter["units"] > 0)]
    g = s_starter.groupby(["outlet_id", "sku_id"])
    st_raw = pd.DataFrame({"first": g["date"].min(), "n_ship": g.size()})
    st_raw["units"] = d_starter.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st_raw.index).clip(lower=0)
    fdt = pd.to_datetime(st_raw["first"])
    st_raw["months"] = (hist_end.year - fdt.dt.year) * 12 + (hist_end.month - fdt.dt.month) + 1
    st_raw["q"] = st_raw["units"] / st_raw["months"].clip(lower=1)
    st_raw = st_raw.reset_index()
    stocked_raw = st_raw[st_raw["n_ship"] >= 2]

    st_clean = res.pair_stats
    stocked_clean = st_clean[st_clean["is_stocked"]]

    cmp = st_raw[["outlet_id", "sku_id", "q"]].merge(
        st_clean[["outlet_id", "sku_id", "q", "q_cal"]],
        on=["outlet_id", "sku_id"],
        suffixes=("_raw", "_clean"),
    )
    rel_diff = (cmp["q_cal"] - cmp["q_raw"]).abs() / cmp["q_raw"].clip(lower=1e-6)
    print(f"Pairs affected by >10% change in q_cal after fixing qty errors: {(rel_diff > 0.10).sum():,} ({(rel_diff > 0.10).mean():.2%})")
    print(f"Pairs affected by >50% change in q_cal after fixing qty errors: {(rel_diff > 0.50).sum():,} ({(rel_diff > 0.50).mean():.2%})")
    print(f"Total clean pairs: {len(st_clean):,} (vs raw {len(st_raw):,}) | stocked: {len(stocked_clean):,} (vs raw {len(stocked_raw):,})")

    # =========================================================================
    # 3. HISTORICAL HOLDOUT TEST: PREDICTING OCT-NOV 2026 ACTUAL CLEAN RATE
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. HISTORICAL HOLDOUT (DEC 2025–SEP 2026 -> OCT–NOV 2026 CLEAN UNITS/MO)")
    print("=" * 80)
    cutoff = "2026-09-29"
    # Ground truth: actual cleaned monthly units in Oct-Nov 2026 (2.0 months: 2026-09-30..2026-11-29 = 61 days)
    fut = res.shipments[res.shipments["date"] > cutoff]
    fut_net = fut.groupby(["outlet_id", "sku_id"])["units"].sum().clip(lower=0) / (61.0 / 30.4375)

    # Past raw (starter logic up to cutoff)
    d_past_raw = d_starter[d_starter["date"] <= cutoff]
    s_pr = d_past_raw[(d_past_raw["doc_type"] == "отгрузка") & (d_past_raw["units"] > 0)]
    gp = s_pr.groupby(["outlet_id", "sku_id"])
    stp_raw = pd.DataFrame({"first": gp["date"].min(), "n_ship": gp.size()})
    stp_raw["units"] = d_past_raw.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(stp_raw.index).clip(lower=0)
    fdt_p = pd.to_datetime(stp_raw["first"])
    c_ts = pd.Timestamp(cutoff)
    stp_raw["q_raw"] = stp_raw["units"] / ((c_ts.year - fdt_p.dt.year) * 12 + (c_ts.month - fdt_p.dt.month) + 1).clip(lower=1)

    # Past clean
    past_clean_df = res.shipments[res.shipments["date"] <= cutoff].copy()
    past_res = compute_pair_stats(past_clean_df, skus, outlets, hist_end=cutoff)
    stp_clean = past_res.pair_stats.set_index(["outlet_id", "sku_id"])

    # Evaluate on active stocked pairs that also had activity in Oct-Nov
    common_idx = stp_raw[stp_raw["n_ship"] >= 2].index.intersection(fut_net[fut_net > 0].index)
    y_fut = fut_net.reindex(common_idx).to_numpy()
    m_raw_h = eval_metrics(stp_raw.reindex(common_idx)["q_raw"].to_numpy(), y_fut)
    m_clean_cal_h = eval_metrics(stp_clean.reindex(common_idx)["q"].to_numpy(), y_fut)
    m_clean_ex_h = eval_metrics(stp_clean.reindex(common_idx)["q_exact_span"].to_numpy(), y_fut)
    print(f"  Holdout pairs evaluated: {len(common_idx):,}")
    print(f"  Starter raw q         -> {m_raw_h}")
    print(f"  Cleaned q (primary)   -> {m_clean_cal_h}")
    print(f"  Cleaned q_exact_span  -> {m_clean_ex_h}")

    # =========================================================================
    # 4. IMPACT ON VAL_PAIRS (USING SAME BASELINE CATEGORY MODEL)
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. IMPACT ON VAL_PAIRS (SAME BASELINE CATEGORY MODEL, CHANGING ONLY q)")
    print("=" * 80)
    r_starter = eval_baseline_with_st(stocked_raw, "q", outlets, skus, val_pairs)
    r_clean_cal = eval_baseline_with_st(stocked_clean, "q", outlets, skus, val_pairs)
    r_clean_ex = eval_baseline_with_st(stocked_clean, "q_exact_span", outlets, skus, val_pairs)
    r_clean_jf = eval_baseline_with_st(stocked_clean, "q_janfeb", outlets, skus, val_pairs)
    print(f"  [Baseline] starter raw q           -> {r_starter}")
    print(f"  [Clean]    cleaned q (primary)     -> {r_clean_cal}")
    print(f"  [Clean]    cleaned q_exact_span    -> {r_clean_ex}")
    print(f"  [Clean+S]  cleaned q * seas_janfeb -> {r_clean_jf}")

    # Save audit report
    out = {
        "cleaning_stats": res.stats,
        "seasonality_group": res.seasonality_group.round(4).to_dict(),
        "holdout_oct_nov": {
            "raw_q": m_raw_h,
            "clean_q_cal": m_clean_cal_h,
            "clean_q_exact": m_clean_ex_h,
        },
        "val_pairs_baseline_cats": {
            "starter_raw_q": r_starter,
            "clean_q_cal": r_clean_cal,
            "clean_q_exact": r_clean_ex,
            "clean_q_janfeb": r_clean_jf,
        },
    }
    (EDA_OUT / "cleaning_verification.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved verification report to {EDA_OUT / 'cleaning_verification.json'}")


if __name__ == "__main__":
    main()
