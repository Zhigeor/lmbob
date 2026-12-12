"""Diagnostic backtests for Phase 4 (categories) & Phase 5 (do_not_sell + EV risk)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import cleaning, modeling
from src.config import DATA, HIST_END
from src.data import load


def backtest_do_not_sell(d, cutoff: str = "2026-09-29") -> None:
    print("=" * 80)
    print(f"DO_NOT_SELL BACKTEST AT CUTOFF {cutoff} (EVALUATING RE-ORDERS IN OCT-NOV 2026)")
    print("=" * 80)
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    past = clean_ship[clean_ship["date"] <= cutoff].copy()
    fut = clean_ship[(clean_ship["date"] > cutoff) & (clean_ship["doc_type"] == "отгрузка")].copy()
    fut_pairs = set(zip(fut["outlet_id"], fut["sku_id"]))

    past_res = cleaning.compute_pair_stats(past, d.skus, d.outlets, hist_end=cutoff)
    st = past_res.pair_stats.copy()
    st["reordered"] = [
        (a, b) in fut_pairs for a, b in zip(st["outlet_id"], st["sku_id"])
    ]
    total_dead = (~st["reordered"]).sum()
    print(f"Total pairs before cutoff: {len(st):,} | did NOT reorder in Oct-Nov: {total_dead:,} ({total_dead/len(st):.1%})")
    print(f"  n_ship == 1: {(st['n_ship']==1).sum():,} | did NOT reorder: {(~st.loc[st['n_ship']==1,'reordered']).mean():.1%}")
    print(f"  n_ship >= 2: {(st['n_ship']>=2).sum():,} | did NOT reorder: {(~st.loc[st['n_ship']>=2,'reordered']).mean():.1%}")

    # Starter baseline rule: last < cutoff - 10 weeks (days_since_last > 70)
    rules = [
        ("Starter: days_since_last > 70", st["days_since_last"] > 70),
        ("n1>=56d OR (n>=2 & gap>=3.0 & d>=60)", ((st["n_ship"] == 1) & (st["days_since_last"] >= 56)) | ((st["n_ship"] >= 2) & (st["days_since_last"] >= 60) & (st["gap_ratio"] >= 3.0))),
        ("n1>=70d OR (n>=2 & gap>=3.5 & d>=70)", ((st["n_ship"] == 1) & (st["days_since_last"] >= 70)) | ((st["n_ship"] >= 2) & (st["days_since_last"] >= 70) & (st["gap_ratio"] >= 3.5))),
        ("n1>=70d OR (n>=2 & gap>=4.0 & d>=75)", ((st["n_ship"] == 1) & (st["days_since_last"] >= 70)) | ((st["n_ship"] >= 2) & (st["days_since_last"] >= 75) & (st["gap_ratio"] >= 4.0))),
        ("n1>=84d OR (n>=2 & gap>=4.0 & d>=84)", ((st["n_ship"] == 1) & (st["days_since_last"] >= 84)) | ((st["n_ship"] >= 2) & (st["days_since_last"] >= 84) & (st["gap_ratio"] >= 4.0))),
        ("n1>=90d OR (n>=2 & gap>=4.5 & d>=90)", ((st["n_ship"] == 1) & (st["days_since_last"] >= 90)) | ((st["n_ship"] >= 2) & (st["days_since_last"] >= 90) & (st["gap_ratio"] >= 4.5))),
        ("n1>=60d & no_repeat ONLY", (st["n_ship"] == 1) & (st["days_since_last"] >= 60)),
        ("n1>=75d & no_repeat ONLY", (st["n_ship"] == 1) & (st["days_since_last"] >= 75)),
    ]
    print(f"\n{'Rule':42s} | {'Flagged':>7s} | {'FP rate':>7s} | {'Dead recall':>11s} | {'n1_flag':>7s} | {'n2_flag':>7s}")
    print("-" * 96)
    for name, mask in rules:
        sub = st[mask]
        fp = sub["reordered"].mean() if len(sub) else 0.0
        rec = (~sub["reordered"]).sum() / max(total_dead, 1)
        n1 = int((sub["n_ship"] == 1).sum())
        n2 = int((sub["n_ship"] >= 2).sum())
        print(f"{name:42s} | {len(sub):7,d} | {fp:6.2%} | {rec:10.1%} | {n1:7,d} | {n2:7,d}")


def check_s3_risk_calibration(d, stats, model) -> None:
    print("\n" + "=" * 80)
    print("S3 RISK CALIBRATION ON VAL_PAIRS: P(2*y < min_pack) BY LOG-MARGIN BINS")
    print("=" * 80)
    vp = d.val_pairs.merge(d.skus[["sku_id", "group", "price_kzt", "min_pack"]], on="sku_id").copy()
    vp["pred"] = model.predict(vp)
    vp["fail"] = (2.0 * vp["units_per_month"] < vp["min_pack"]).astype(float)
    vp["margin"] = np.log1p(2.0 * vp["pred"]) - np.log1p(vp["min_pack"])
    vp["bin"] = pd.qcut(vp["margin"], q=8, duplicates="drop")
    tbl = vp.groupby("bin", observed=False).agg(
        n=("fail", "size"),
        med_pred=("pred", "median"),
        med_y=("units_per_month", "median"),
        fail_rate=("fail", "mean"),
    )
    print(tbl.round(3).to_string())


def main() -> None:
    d = load(DATA)
    stats = cleaning.pair_stats(d)
    model = modeling.fit(d, stats)
    backtest_do_not_sell(d)
    check_s3_risk_calibration(d, stats, model)


if __name__ == "__main__":
    main()
