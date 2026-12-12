"""Phase 1: Baseline reproduction and deep EDA for XCELERATE metrix case."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.config import DATA, EDA_OUT, HIST_END


def self_check(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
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
        "n": int(len(y)),
    }


def main() -> None:
    EDA_OUT.mkdir(parents=True, exist_ok=True)
    hist_end = pd.Timestamp(HIST_END)

    outlets = pd.read_csv(DATA / "outlets.csv")
    skus = pd.read_csv(DATA / "skus.csv")
    reps = pd.read_csv(DATA / "reps.csv")
    ship = pd.read_csv(DATA / "shipments.csv")
    ship_m = pd.read_csv(DATA / "shipments_monthly.csv")
    val_pairs = pd.read_csv(DATA / "val_pairs.csv")
    test_pairs = pd.read_csv(DATA / "test_pairs.csv")

    print("=" * 80)
    print("1. BASIC SHAPES & MISSINGNESS")
    print("=" * 80)
    print(f"outlets: {outlets.shape}, skus: {skus.shape}, reps: {reps.shape}")
    print(f"shipments: {ship.shape}, shipments_monthly: {ship_m.shape}")
    print(f"val_pairs: {val_pairs.shape}, test_pairs: {test_pairs.shape}")
    print("\noutlets nulls:\n", outlets.isna().sum())
    print("\noutlets types:\n", outlets["type"].value_counts())
    print("\noutlets locality:\n", outlets["locality"].value_counts())
    print("\nKA count:", int((outlets["is_key_account"] == 1).sum()),
          "types of KA:", outlets.loc[outlets["is_key_account"] == 1, "type"].value_counts().to_dict())
    print("opened_at non-null:", int(outlets["opened_at"].notna().sum()),
          "min/max:", outlets["opened_at"].dropna().min(), "->", outlets["opened_at"].dropna().max())
    print("ship date min/max:", ship["date"].min(), "->", ship["date"].max())
    print("doc_type counts:\n", ship["doc_type"].value_counts(dropna=False))

    # =========================================================================
    # 2. ANOMALY AUDIT IN SHIPMENTS.CSV
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. ANOMALY AUDIT IN SHIPMENTS.CSV")
    print("=" * 80)
    n_raw = len(ship)
    print("Raw rows:", n_raw)
    print("Full exact duplicate rows:", int(ship.duplicated().sum()))
    print("Dupes on (doc_id, sku_id, units, doc_type):",
          int(ship.duplicated(["doc_id", "sku_id", "units", "doc_type"]).sum()))
    print("Dupes on (doc_id, sku_id, doc_type):",
          int(ship.duplicated(["doc_id", "sku_id", "doc_type"]).sum()))
    print("Dupes on (doc_id, sku_id):",
          int(ship.duplicated(["doc_id", "sku_id"]).sum()))
    print("Dupes on (date, outlet_id, sku_id, units, doc_type) [diff doc_id?]:",
          int(ship.duplicated(["date", "outlet_id", "sku_id", "units", "doc_type"]).sum()))
    print("Dupes on (date, outlet_id, sku_id, doc_type):",
          int(ship.duplicated(["date", "outlet_id", "sku_id", "doc_type"]).sum()))

    # Inspect cases where same (date, outlet_id, sku_id, doc_type) has different doc_id
    d_nodup = ship.drop_duplicates(["doc_id", "sku_id", "units", "doc_type"]).copy()
    same_day_dupes = d_nodup[d_nodup.duplicated(["date", "outlet_id", "sku_id", "doc_type"], keep=False)]
    print("After starter dedup, rows sharing (date, outlet_id, sku_id, doc_type):", len(same_day_dupes))
    if len(same_day_dupes) > 0:
        print("Sample same-day dupes:\n", same_day_dupes.sort_values(["outlet_id", "sku_id", "date"]).head(10))

    # Inspect sign anomalies
    print("\nSign checks:")
    print("отгрузка with units <= 0:", int(((d_nodup["doc_type"] == "отгрузка") & (d_nodup["units"] <= 0)).sum()))
    print("отгрузка with amount_kzt <= 0:", int(((d_nodup["doc_type"] == "отгрузка") & (d_nodup["amount_kzt"] <= 0)).sum()))
    print("возврат with units >= 0:", int(((d_nodup["doc_type"] == "возврат") & (d_nodup["units"] >= 0)).sum()))
    print("возврат with amount_kzt >= 0:", int(((d_nodup["doc_type"] == "возврат") & (d_nodup["amount_kzt"] >= 0)).sum()))

    # Price ratio & min_pack checks (QUANTITY ERRORS!)
    d_sk = d_nodup.merge(skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id", how="left")
    d_sk["unit_price"] = d_sk["amount_kzt"] / d_sk["units"].replace(0, np.nan)
    d_sk["price_ratio"] = d_sk["unit_price"] / d_sk["price_kzt"]
    d_sk["mod_pack"] = d_sk["units"].abs() % d_sk["min_pack"]

    sales_sk = d_sk[d_sk["doc_type"] == "отгрузка"].copy()
    print("\nPrice ratio quantiles (отгрузка):")
    print(sales_sk["price_ratio"].quantile([0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995, 0.999, 1.0]))
    print("Rows with price_ratio < 0.5:", int((sales_sk["price_ratio"] < 0.5).sum()))
    print("Rows with price_ratio > 1.5:", int((sales_sk["price_ratio"] > 1.5).sum()))
    print("Rows with price_ratio between 0.05 and 0.2 (10x units?):",
          int(((sales_sk["price_ratio"] >= 0.05) & (sales_sk["price_ratio"] <= 0.2)).sum()))
    print("Rows with mod_pack != 0 (отгрузка):", int((sales_sk["mod_pack"] != 0).sum()),
          f"({(sales_sk['mod_pack'] != 0).mean():.4%})")
    if (sales_sk["price_ratio"] < 0.5).any():
        print("\nSample price_ratio < 0.5:\n",
              sales_sk[sales_sk["price_ratio"] < 0.5][
                  ["doc_id", "date", "outlet_id", "sku_id", "units", "amount_kzt", "price_kzt", "min_pack", "price_ratio"]
              ].head(10))
    if (sales_sk["price_ratio"] > 1.5).any():
        print("\nSample price_ratio > 1.5:\n",
              sales_sk[sales_sk["price_ratio"] > 1.5][
                  ["doc_id", "date", "outlet_id", "sku_id", "units", "amount_kzt", "price_kzt", "min_pack", "price_ratio"]
              ].head(10))

    # Also check outlier units even when price_ratio is ~1 (e.g., BOTH units & amount multiplied by 10!)
    pair_med = sales_sk.groupby(["outlet_id", "sku_id"])["units"].transform("median")
    pair_cnt = sales_sk.groupby(["outlet_id", "sku_id"])["units"].transform("count")
    sales_sk["units_over_pair_med"] = sales_sk["units"] / pair_med.replace(0, np.nan)
    print("\nunits / pair_median quantiles (pairs with >= 4 shipments):")
    s4 = sales_sk[pair_cnt >= 4]
    print(s4["units_over_pair_med"].quantile([0.5, 0.9, 0.95, 0.99, 0.995, 0.998, 0.999, 1.0]))
    big_spikes = s4[s4["units_over_pair_med"] >= 5.0]
    print(f"Rows with units >= 5x pair median (cnt>=4): {len(big_spikes)} ({len(big_spikes)/len(s4):.4%})")
    if len(big_spikes) > 0:
        print("Sample big spikes (>=5x pair median):\n",
              big_spikes[["doc_id", "date", "outlet_id", "sku_id", "units", "amount_kzt", "price_ratio", "units_over_pair_med"]].head(12))

    # Compare shipments.csv vs shipments_monthly.csv
    ship["month"] = ship["date"].str.slice(0, 7)
    raw_agg = ship.groupby(["month", "outlet_id", "sku_id"])[["units", "amount_kzt"]].sum().reset_index()
    dedup_agg = d_nodup.assign(month=d_nodup["date"].str.slice(0, 7)).groupby(["month", "outlet_id", "sku_id"])[["units", "amount_kzt"]].sum().reset_index()
    cmp_raw = ship_m.merge(raw_agg, on=["month", "outlet_id", "sku_id"], how="outer", suffixes=("_m", "_raw"))
    cmp_ded = ship_m.merge(dedup_agg, on=["month", "outlet_id", "sku_id"], how="outer", suffixes=("_m", "_ded"))
    print("\nshipments_monthly vs raw shipments units exact match:",
          f"{(cmp_raw['units_m'].fillna(-999999) == cmp_raw['units_raw'].fillna(-999999)).mean():.4%}")
    print("shipments_monthly vs dedup shipments units exact match:",
          f"{(cmp_ded['units_m'].fillna(-999999) == cmp_ded['units_ded'].fillna(-999999)).mean():.4%}")
    print("shipments_monthly total units:", ship_m["units"].sum(),
          "| raw total:", ship["units"].sum(),
          "| dedup total:", d_nodup["units"].sum())

    # =========================================================================
    # 3. BASELINE REPRODUCTION (STARTER.IPYNB) & SLICES
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. BASELINE METRICS (EXACT STARTER.IPYNB REPRODUCTION)")
    print("=" * 80)
    sales = d_nodup[(d_nodup["doc_type"] == "отгрузка") & (d_nodup["units"] > 0)]
    g = sales.groupby(["outlet_id", "sku_id"])
    st = pd.DataFrame({"first": g["date"].min(), "last": g["date"].max(), "n_ship": g.size()})
    st["units"] = d_nodup.groupby(["outlet_id", "sku_id"])["units"].sum().reindex(st.index).clip(lower=0)
    first_dt = pd.to_datetime(st["first"])
    months = (hist_end.year - first_dt.dt.year) * 12 + (hist_end.month - first_dt.dt.month) + 1
    st["q"] = st["units"] / months.clip(lower=1)
    st = st.reset_index()
    stocked = st[st["n_ship"] >= 2]
    print(f"Pairs with shipments: {len(st):,}, stocked (n_ship>=2): {len(stocked):,}")

    cat_of = dict(zip(outlets["outlet_id"], np.where(outlets["is_key_account"] == 1, "KA", outlets["type"])))
    all_pairs = pd.MultiIndex.from_product([outlets["outlet_id"], skus["sku_id"]], names=["outlet_id", "sku_id"]).to_frame(index=False)
    all_pairs["category"] = all_pairs["outlet_id"].map(cat_of)

    rate = (stocked.merge(all_pairs, on=["outlet_id", "sku_id"])
            .groupby(["sku_id", "category"])["q"].median().rename("rate").reset_index())
    sku_median = stocked.groupby("sku_id")["q"].median().rename("sku_median").reset_index()

    def baseline_predict(pairs: pd.DataFrame) -> np.ndarray:
        f = (pairs[["outlet_id", "sku_id"]]
             .merge(all_pairs, on=["outlet_id", "sku_id"], how="left")
             .merge(rate, on=["sku_id", "category"], how="left")
             .merge(sku_median, on="sku_id", how="left"))
        return f["rate"].fillna(f["sku_median"]).fillna(0).to_numpy()

    val_df = (val_pairs
              .merge(skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id")
              .merge(outlets, on="outlet_id"))
    val_df["base_pred"] = baseline_predict(val_df)
    val_df["is_new_outlet"] = val_df["opened_at"].notna().astype(int)

    overall = self_check(val_df["base_pred"], val_df["units_per_month"])
    print("\nOverall baseline on val_pairs:", overall)

    print("\nBaseline by SKU group:")
    grp_tbl = pd.DataFrame({k: self_check(d["base_pred"], d["units_per_month"])
                            for k, d in val_df.groupby("group")}).T
    print(grp_tbl)

    print("\nBaseline by outlet type:")
    type_tbl = pd.DataFrame({k: self_check(d["base_pred"], d["units_per_month"])
                             for k, d in val_df.groupby("type")}).T
    print(type_tbl)

    print("\nBaseline by is_new_outlet (0=old, 1=opened recently):")
    new_tbl = pd.DataFrame({k: self_check(d["base_pred"], d["units_per_month"])
                            for k, d in val_df.groupby("is_new_outlet")}).T
    print(new_tbl)

    print("\nBaseline by is_key_account:")
    ka_tbl = pd.DataFrame({k: self_check(d["base_pred"], d["units_per_month"])
                           for k, d in val_df.groupby("is_key_account")}).T
    print(ka_tbl)

    # S2 baseline proxy on val_pairs: median of true val_pairs units within (sku_id, category)
    val_df["base_cat"] = val_df["outlet_id"].map(cat_of)
    # Use Leave-One-Out median or in-sample median proxy
    cat_med = val_df.groupby(["sku_id", "base_cat"])["units_per_month"].transform("median")
    print("\nS2 proxy on val_pairs (in-sample cat median, baseline cats):",
          self_check(cat_med, val_df["units_per_month"]))

    # =========================================================================
    # 4. VAL_PAIRS & TEST_PAIRS DISTRIBUTIONS & SELECTION BIAS
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. VAL_PAIRS vs TEST_PAIRS & SELECTION BIAS")
    print("=" * 80)
    y_val = val_df["units_per_month"]
    print("val_pairs units_per_month quantiles:")
    print(y_val.quantile([0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]))
    print("val_pairs == 0:", int((y_val == 0).sum()), f"({(y_val == 0).mean():.2%})")
    print("val_pairs with 2*y < min_pack (fail S3):",
          int((2 * y_val < val_df["min_pack"]).sum()),
          f"({(2 * y_val < val_df['min_pack']).mean():.2%})")

    # Check if val/test overlap with shipments or with each other
    have_set = set(zip(st["outlet_id"], st["sku_id"]))
    val_set = set(zip(val_pairs["outlet_id"], val_pairs["sku_id"]))
    test_set = set(zip(test_pairs["outlet_id"], test_pairs["sku_id"]))
    print("val ∩ shipments:", len(val_set & have_set),
          "| test ∩ shipments:", len(test_set & have_set),
          "| val ∩ test:", len(val_set & test_set))
    print("val unique outlets:", val_pairs["outlet_id"].nunique(),
          "| test unique outlets:", test_pairs["outlet_id"].nunique(),
          "| overlap outlets:", len(set(val_pairs["outlet_id"]) & set(test_pairs["outlet_id"])))
    print("val unique skus:", val_pairs["sku_id"].nunique(),
          "| test unique skus:", test_pairs["sku_id"].nunique())

    test_df = test_pairs.merge(skus[["sku_id", "group"]], on="sku_id").merge(outlets, on="outlet_id")
    print("\nGroup share val vs test:")
    print(pd.DataFrame({
        "val_share": val_df["group"].value_counts(normalize=True).round(3),
        "test_share": test_df["group"].value_counts(normalize=True).round(3),
    }))
    print("\nOutlet type share val vs test:")
    print(pd.DataFrame({
        "val_share": val_df["type"].value_counts(normalize=True).round(3),
        "test_share": test_df["type"].value_counts(normalize=True).round(3),
    }))
    print("New outlet share val vs test:",
          round(val_df["opened_at"].notna().mean(), 3), "vs",
          round(test_df["opened_at"].notna().mean(), 3))
    print("KA share val vs test:",
          round((val_df["is_key_account"] == 1).mean(), 3), "vs",
          round((test_df["is_key_account"] == 1).mean(), 3))

    # =========================================================================
    # 5. SEASONALITY (MONTHLY BY GROUP)
    # =========================================================================
    print("\n" + "=" * 80)
    print("5. SEASONALITY (MONTHLY UNITS BY GROUP, JAN-FEB vs YEAR MEAN)")
    print("=" * 80)
    d_m = sales_sk.copy()
    d_m["month"] = d_m["date"].str.slice(0, 7)
    # Restrict to outlets that existed before 2025-12 to avoid growth confounding seasonality
    old_outlets = set(outlets.loc[outlets["opened_at"].isna(), "outlet_id"])
    d_m_old = d_m[d_m["outlet_id"].isin(old_outlets)]
    piv = d_m_old.pivot_table(index="month", columns="group", values="units", aggfunc="sum")
    piv_norm = piv.div(piv.mean(axis=0), axis=1).round(3)
    print("Normalized monthly units (old outlets only, 1.0 = annual monthly average):")
    print(piv_norm)
    jf_idx = piv_norm.loc[["2026-01", "2026-02"]].mean(axis=0).round(3)
    print("\nJan-Feb 2026 seasonality index vs full year mean:\n", jf_idx)

    # =========================================================================
    # 6. ORDER RHYTHM & DO_NOT_SELL BACKTEST BASELINE
    # =========================================================================
    print("\n" + "=" * 80)
    print("6. ORDER RHYTHM & OUTLET ACTIVITY")
    print("=" * 80)
    outlets_with_ship = set(sales["outlet_id"].unique())
    print("Outlets with 0 shipments:", len(outlets) - len(outlets_with_ship))
    s_sorted = sales[["outlet_id", "sku_id", "date"]].drop_duplicates().copy()
    s_sorted["dt"] = pd.to_datetime(s_sorted["date"])
    s_sorted = s_sorted.sort_values(["outlet_id", "sku_id", "dt"])
    s_sorted["gap_days"] = s_sorted.groupby(["outlet_id", "sku_id"])["dt"].diff().dt.days
    print("Inter-order gap (days) quantiles across all pairs:")
    print(s_sorted["gap_days"].dropna().quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
    pair_med_gap = s_sorted.groupby(["outlet_id", "sku_id"])["gap_days"].median().dropna()
    print("Per-pair median gap (days) quantiles:")
    print(pair_med_gap.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

    # Quick backtest of starter's 10-week rule at cutoff 2026-09-29
    cutoff = pd.Timestamp("2026-09-29")
    before = s_sorted[s_sorted["dt"] <= cutoff]
    after = s_sorted[s_sorted["dt"] > cutoff]
    after_pairs = set(zip(after["outlet_id"], after["sku_id"]))
    last_before = before.groupby(["outlet_id", "sku_id"])["dt"].agg(["max", "count"]).reset_index()
    stale_cut = cutoff - pd.Timedelta(weeks=10)
    flagged = last_before[last_before["max"] < stale_cut]
    false_pos = flagged.apply(lambda r: (r["outlet_id"], r["sku_id"]) in after_pairs, axis=1).mean()
    print(f"\nBacktest starter 10-week rule (cutoff 2026-09-29): flagged={len(flagged)}, "
          f"false positive rate (re-ordered in Oct-Nov)={false_pos:.2%}")

    # Save JSON summary for later reference
    summary = {
        "overall_baseline": overall,
        "group_baseline": grp_tbl.to_dict(orient="index"),
        "type_baseline": type_tbl.to_dict(orient="index"),
        "new_outlet_baseline": new_tbl.to_dict(orient="index"),
        "jan_feb_seasonality_old_outlets": jf_idx.to_dict(),
    }
    (EDA_OUT / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {EDA_OUT / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
