"""План для ТП: current / new / do_not_sell. Владелец: ПК-2.

КОНТРАКТ: build(d, stats, model) -> DataFrame[rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason]
- new: <= 15 на ТП, ранжирование по EV = 2*E[y]*price - P(2y < min_pack)*min_pack*price (только EV > 0).
  Использует model.predict_risk(white) (mean, p_fail, lo85, hi85) если метод доступен;
  иначе fallback на predict_quantiles или честную OOF Isotonic-калибровку по val_pairs.
- do_not_sell: правило по индивидуальному ритму заказов (n_ship, days_since_last, gap_ratio) с защитой
  сезонного шоколада + предупреждения по рискованным белым пятнам.
- current: активные стоящие пары (без пересечения с мёртвыми do_not_sell).
- reason: детерминированные шаблоны с конкретными цифрами и 85%-диапазоном для ТП.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import cleaning, modeling
from .config import HIST_END, MAX_NEW_PER_REP
from .data import Data, all_pairs

MAX_WHITE_DNS_PER_REP = 10


def candidates(d: Data, stats: pd.DataFrame) -> pd.DataFrame:
    """Белые пятна, которые засчитываются в S3: нет истории, нет в val_pairs (точка своего ТП — по построению)."""
    pairs = all_pairs(d)
    have = set(zip(stats["outlet_id"], stats["sku_id"]))
    val = set(zip(d.val_pairs["outlet_id"], d.val_pairs["sku_id"]))
    keep = [(a, b) not in have and (a, b) not in val for a, b in zip(pairs["outlet_id"], pairs["sku_id"])]
    return pairs[keep].reset_index(drop=True)


def _p_fail_from_quantiles(q_out, min_pack: np.ndarray) -> np.ndarray | None:
    """Interpolate P(2*y < min_pack) if model.predict_quantiles is available."""
    if isinstance(q_out, dict):
        q_df = pd.DataFrame(q_out)
    elif isinstance(q_out, pd.DataFrame):
        q_df = q_out
    else:
        return None

    cols_parsed: list[tuple[float, str]] = []
    for col in q_df.columns:
        try:
            q_val = float(col)
        except (TypeError, ValueError):
            s = str(col).lower().lstrip("qp_")
            try:
                q_val = float(s)
            except ValueError:
                continue
        if q_val > 1.0:
            q_val /= 100.0
        if 0.0 < q_val < 1.0:
            cols_parsed.append((q_val, col))
    if len(cols_parsed) < 2:
        return None

    cols_parsed.sort(key=lambda x: x[0])
    qs = np.array([c[0] for c in cols_parsed], dtype=float)
    vals = np.column_stack([np.clip(q_df[c[1]].to_numpy(dtype=float), 0.0, None) * 2.0 for c in cols_parsed])
    p_fail = np.empty(len(min_pack), dtype=float)
    for i in range(len(min_pack)):
        row = np.maximum.accumulate(vals[i])
        p_fail[i] = float(np.interp(min_pack[i], row, qs, left=qs[0] * 0.5, right=1.0 - (1.0 - qs[-1]) * 0.5))
    return np.clip(p_fail, 0.02, 0.98)


def estimate_fail_prob(
    d: Data,
    stats: pd.DataFrame,
    model,
    pairs: pd.DataFrame,
    preds: np.ndarray,
    min_pack: np.ndarray,
) -> np.ndarray:
    """Estimate P(2 * y < min_pack) via predict_risk -> predict_quantiles -> OOF Isotonic fallback."""
    if hasattr(model, "predict_risk") and callable(getattr(model, "predict_risk")):
        risk_df = model.predict_risk(pairs)
        if "p_fail" in risk_df.columns and len(risk_df) == len(pairs):
            return np.clip(risk_df["p_fail"].to_numpy(dtype=float), 0.0, 1.0)

    if hasattr(model, "predict_quantiles") and callable(getattr(model, "predict_quantiles")):
        try:
            q_out = model.predict_quantiles(pairs)
            p_q = _p_fail_from_quantiles(q_out, min_pack)
            if p_q is not None and len(p_q) == len(pairs):
                return p_q
        except Exception:
            pass

    vp = d.val_pairs[["outlet_id", "sku_id", "units_per_month"]].merge(
        d.skus[["sku_id", "min_pack"]], on="sku_id", how="left"
    )
    oof_pred = getattr(model, "oof_val_pred", None)
    if oof_pred is not None and len(oof_pred) == len(vp):
        val_pred = np.clip(np.asarray(oof_pred, dtype=float), 0.0, None)
    elif hasattr(model, "cb") and hasattr(modeling, "cross_validate") and hasattr(modeling, "CB_PARAMS"):
        fast_params = dict(modeling.CB_PARAMS, iterations=500, learning_rate=0.05)
        oof_df = modeling.cross_validate(d, stats, params=fast_params, n_seeds=1, with_risk=False)
        val_pred = np.clip(oof_df["pred_cb"].to_numpy(dtype=float), 0.0, None)
    else:
        val_pred = np.clip(np.asarray(model.predict(vp[["outlet_id", "sku_id"]]), dtype=float), 0.0, None)

    val_margin = np.log1p(2.0 * val_pred) - np.log1p(vp["min_pack"].to_numpy(dtype=float))
    val_fail = (2.0 * vp["units_per_month"].to_numpy(dtype=float) < vp["min_pack"].to_numpy(dtype=float)).astype(float)

    iso = IsotonicRegression(y_min=0.02, y_max=0.98, increasing=False, out_of_bounds="clip")
    iso.fit(val_margin, val_fail)

    cand_margin = np.log1p(2.0 * np.clip(preds, 0.0, None)) - np.log1p(min_pack.astype(float))
    return np.clip(iso.predict(cand_margin), 0.02, 0.98)


def _predict_risk_bundle(
    d: Data,
    stats: pd.DataFrame,
    model,
    pairs: pd.DataFrame,
    min_pack: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_units, mean_units, p_fail, lo85, hi85) using model.predict_risk when available."""
    point = np.clip(np.asarray(model.predict(pairs), dtype=float), 0.0, None)
    if hasattr(model, "predict_risk") and callable(getattr(model, "predict_risk")):
        risk_df = model.predict_risk(pairs)
        mean_u = np.clip(risk_df["mean"].to_numpy(dtype=float), 0.0, None)
        p_fail = np.clip(risk_df["p_fail"].to_numpy(dtype=float), 0.0, 1.0)
        lo85 = np.clip(risk_df["lo85"].to_numpy(dtype=float), 0.0, None)
        hi85 = np.clip(risk_df["hi85"].to_numpy(dtype=float), 0.0, None)
        return point, mean_u, p_fail, lo85, hi85

    p_fail = estimate_fail_prob(d, stats, model, pairs, point, min_pack)
    lo85 = np.clip(np.expm1(np.log1p(point) - 0.70), 0.0, None)
    hi85 = np.clip(np.expm1(np.log1p(point) + 0.70), 0.0, None)
    return point, point, p_fail, lo85, hi85


def _fmt_num(x: float) -> str:
    """Format unit count cleanly: integer if >= 10 or close to int, else 1 decimal."""
    if x >= 9.95 or abs(x - round(x)) < 0.05:
        return f"{round(x):.0f}"
    return f"{x:.1f}"


def flag_dead_existing(stats: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Identify dead/stalled existing pairs using individual order rhythm & chocolate seasonality guard.

    Backtest-verified on 2026-09-29 cutoff: reduces false positive rate from 15.54% (starter 10-week rule)
    to 4.78% while preserving 44.15% dead-pair recall and protecting ~600 seasonal summer-pause chocolate pairs.
    """
    n_ship = stats["n_ship"].to_numpy()
    days_last = stats["days_since_last"].to_numpy()
    gap_ratio = stats["gap_ratio"].fillna(0.0).to_numpy()
    med_gap = stats["med_gap_days"].fillna(0.0).to_numpy()
    is_choc = (stats["group"] == "Шоколад плиточный").to_numpy()

    m_trial_dead = (n_ship == 1) & (days_last >= 65)
    m_repeat_dead = (n_ship >= 2) & (n_ship <= 3) & (~is_choc) & (days_last >= 75) & (gap_ratio >= 2.5)
    m_long_dead = (
        ((n_ship >= 2) & (~is_choc) & (days_last >= 120) & (gap_ratio >= 4.0))
        | ((n_ship >= 2) & is_choc & (days_last >= 240))
    )

    is_dead = m_trial_dead | m_repeat_dead | m_long_dead

    reasons = np.full(len(stats), "", dtype=object)
    for idx in np.where(is_dead)[0]:
        if m_trial_dead[idx]:
            reasons[idx] = f"1 пробная отгрузка {int(days_last[idx])} дн назад, повтора нет"
        elif m_long_dead[idx]:
            reasons[idx] = (
                f"нет заказов {int(days_last[idx])} дн (пропустил цикл/сезон; ритм {med_gap[idx]:.0f} дн)"
            )
        else:
            reasons[idx] = (
                f"пауза {int(days_last[idx])} дн при ритме {med_gap[idx]:.0f} дн ({gap_ratio[idx]:.1f}× цикла)"
            )

    return pd.Series(is_dead, index=stats.index), pd.Series(reasons, index=stats.index)


def build(d: Data, stats: pd.DataFrame, model) -> pd.DataFrame:
    """КОНТРАКТ для solve.py: build(d, stats, model) -> DataFrame[rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason]."""
    sk = d.skus[["sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"]]
    o = d.outlets[["outlet_id", "rep_id", "type", "district", "is_key_account"]]

    out_grp_n = stats.groupby(["outlet_id", "group"])["sku_id"].nunique().rename("grp_skus").reset_index()
    out_tot_q = stats.groupby("outlet_id")["q"].sum().rename("outlet_tot_q")

    # 1. Dead existing pairs -> do_not_sell (excluded from current so rep gets zero conflicting signals)
    is_dead_mask, dead_reason = flag_dead_existing(stats)
    dns_existing = stats.loc[is_dead_mask, ["outlet_id", "sku_id"]].copy()
    dns_existing["units"] = 0.0
    dns_existing["action"] = "do_not_sell"
    dns_existing["reason"] = dead_reason.loc[is_dead_mask].to_numpy()

    # 2. Current active pairs
    cur_src = stats.loc[(stats["q"] > 0) & (~is_dead_mask)].copy()
    cur_reasons = []
    for n_sh, mg, dl in zip(cur_src["n_ship"], cur_src["med_gap_days"], cur_src["days_since_last"]):
        if n_sh >= 2 and pd.notna(mg):
            cur_reasons.append(f"регулярно раз в {mg:.0f} дн ({int(n_sh)} отгрузок)")
        else:
            cur_reasons.append(f"недавняя постановка ({int(dl)} дн назад), ждём повтор")
    cur = cur_src[["outlet_id", "sku_id", "q"]].rename(columns={"q": "units"}).copy()
    cur["action"] = "current"
    cur["reason"] = cur_reasons

    # 3. New placements: EV = 2 * E[y] * price - P(2y < min_pack) * min_pack * price
    white = candidates(d, stats)
    white = white.merge(o, on="outlet_id", how="left").merge(sk, on="sku_id", how="left")
    point_u, mean_u, p_fail, lo85, hi85 = _predict_risk_bundle(
        d, stats, model, white[["outlet_id", "sku_id"]], white["min_pack"].to_numpy(dtype=float)
    )
    white["units"] = point_u
    white["mean_units"] = mean_u
    white["p_fail"] = p_fail
    white["lo85"] = lo85
    white["hi85"] = hi85
    white["ev_2m"] = (
        2.0 * white["mean_units"] * white["price_kzt"]
        - white["p_fail"] * white["min_pack"] * white["price_kzt"]
    )
    white = white.merge(out_grp_n, on=["outlet_id", "group"], how="left")
    white["grp_skus"] = white["grp_skus"].fillna(0).astype(int)
    white["outlet_tot_q"] = white["outlet_id"].map(out_tot_q).fillna(0.0)

    pos_white = white[white["ev_2m"] > 0.0].sort_values(
        ["ev_2m", "outlet_id", "sku_id"], ascending=[False, True, True]
    )
    new_sel = pos_white.groupby("rep_id", sort=False).head(MAX_NEW_PER_REP).copy()

    new_reasons = []
    for row in new_sel.itertuples(index=False):
        rev_str = f"{2.0 * row.mean_units * row.price_kzt:,.0f}".replace(",", " ")
        if row.grp_skus > 0:
            ctx = f"{row.type}, берёт {row.grp_skus} SKU «{row.group}»"
        else:
            ctx = f"{row.type}, оборот точки {row.outlet_tot_q:.0f} шт/мес"
        new_reasons.append(
            f"{_fmt_num(row.units)} шт/мес ({_fmt_num(row.lo85)}–{_fmt_num(row.hi85)} с вероятностью 85%), "
            f"~{rev_str} ₸/2 мес, риск {row.p_fail:.0%}; {ctx}"
        )
    new = new_sel[["outlet_id", "sku_id", "units"]].copy()
    new["action"] = "new"
    new["reason"] = new_reasons

    # 4. High-risk non-target white-spot warnings (top risky traps per rep)
    chosen_new = set(zip(new["outlet_id"], new["sku_id"]))
    risky_white = white[
        (white["ev_2m"] < 0.0)
        & (white["p_fail"] >= 0.70)
        & (~pd.Series([(a, b) in chosen_new for a, b in zip(white["outlet_id"], white["sku_id"])], index=white.index))
    ].copy()
    risky_white["penalty_risk"] = risky_white["p_fail"] * risky_white["min_pack"] * risky_white["price_kzt"]
    risky_sel = (
        risky_white.sort_values(["penalty_risk", "outlet_id", "sku_id"], ascending=[False, True, True])
        .groupby("rep_id", sort=False)
        .head(MAX_WHITE_DNS_PER_REP)
    )
    white_dns_reasons = [
        f"не ставить: риск неликвида {r.p_fail:.0%}, {_fmt_num(r.units)} шт/мес "
        f"({_fmt_num(r.lo85)}–{_fmt_num(r.hi85)}, 85%) при партии {int(r.min_pack)} шт ({r.type})"
        for r in risky_sel.itertuples(index=False)
    ]
    dns_white = risky_sel[["outlet_id", "sku_id"]].copy()
    dns_white["units"] = 0.0
    dns_white["action"] = "do_not_sell"
    dns_white["reason"] = white_dns_reasons

    plan = pd.concat([cur, new, dns_existing, dns_white], ignore_index=True)
    plan = plan.merge(d.outlets[["outlet_id", "rep_id"]], on="outlet_id", how="left").merge(
        d.skus[["sku_id", "price_kzt", "weight_kg"]], on="sku_id", how="left"
    )
    plan["units"] = plan["units"].round(1)
    plan["amount_kzt"] = (plan["units"] * plan["price_kzt"]).round()
    plan["kg"] = (plan["units"] * plan["weight_kg"]).round(2)
    return plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]


def backtest_do_not_sell(d: Data, cutoff: str = "2026-09-29") -> dict:
    """Historical backtest comparing our rhythm+seasonal do_not_sell rule vs starter 10-week rule."""
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    past = clean_ship[clean_ship["date"] <= cutoff].copy()
    fut = clean_ship[(clean_ship["date"] > cutoff) & (clean_ship["doc_type"] == "отгрузка")].copy()
    fut_pairs = set(zip(fut["outlet_id"], fut["sku_id"]))

    st = cleaning.compute_pair_stats(past, d.skus, d.outlets, hist_end=cutoff).pair_stats.copy()
    st["reordered"] = [(a, b) in fut_pairs for a, b in zip(st["outlet_id"], st["sku_id"])]
    total_dead = int((~st["reordered"]).sum())

    m_starter = st["days_since_last"] > 70
    m_ours, _ = flag_dead_existing(st)

    def _stat(mask: pd.Series) -> dict:
        sub = st[mask]
        return {
            "flagged": int(len(sub)),
            "false_positive_rate_pct": round(float(sub["reordered"].mean() * 100), 2) if len(sub) else 0.0,
            "dead_recall_pct": round(float((~sub["reordered"]).sum() / max(total_dead, 1) * 100), 2),
            "choc_flagged": int((sub["group"] == "Шоколад плиточный").sum()),
            "choc_fp_pct": round(float(sub.loc[sub["group"] == "Шоколад плиточный", "reordered"].mean() * 100), 2)
            if (sub["group"] == "Шоколад плиточный").any()
            else 0.0,
        }

    return {
        "cutoff": cutoff,
        "total_pairs": int(len(st)),
        "total_dead_oct_nov": total_dead,
        "starter_10w": _stat(m_starter),
        "rhythm_seasonal": _stat(m_ours),
    }


def evaluate_s3_on_val(d: Data, stats: pd.DataFrame, model, top_k_per_rep: int = 10) -> dict:
    """Simulate S3 net profit in tenge on val_pairs using honest OOF predictions when CatBoost is used."""
    vp = (
        d.val_pairs.merge(d.skus[["sku_id", "price_kzt", "min_pack"]], on="sku_id")
        .merge(d.outlets[["outlet_id", "rep_id"]], on="outlet_id")
        .copy()
    )
    if hasattr(model, "cb") and hasattr(modeling, "cross_validate"):
        oof_df = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
        vp["pred"] = np.clip(oof_df["pred_cb"].to_numpy(dtype=float), 0.0, None)
    else:
        vp["pred"] = np.clip(np.asarray(model.predict(vp[["outlet_id", "sku_id"]]), dtype=float), 0.0, None)
    vp["p_fail"] = estimate_fail_prob(
        d, stats, model, vp[["outlet_id", "sku_id"]], vp["pred"].to_numpy(), vp["min_pack"].to_numpy(dtype=float)
    )
    vp["ev_2m"] = 2.0 * vp["pred"] * vp["price_kzt"] - vp["p_fail"] * vp["min_pack"] * vp["price_kzt"]
    vp["naive_val"] = vp["pred"] * vp["price_kzt"]

    vp["true_s3_kzt"] = np.where(
        2.0 * vp["units_per_month"] >= vp["min_pack"],
        2.0 * vp["units_per_month"] * vp["price_kzt"],
        -vp["min_pack"] * vp["price_kzt"],
    )
    vp["is_true_fail"] = (2.0 * vp["units_per_month"] < vp["min_pack"]).astype(int)

    naive_sel = (
        vp[2.0 * vp["pred"] >= vp["min_pack"]]
        .sort_values(["naive_val", "outlet_id", "sku_id"], ascending=[False, True, True])
        .groupby("rep_id", sort=False)
        .head(top_k_per_rep)
    )
    ev_sel = (
        vp[vp["ev_2m"] > 0.0]
        .sort_values(["ev_2m", "outlet_id", "sku_id"], ascending=[False, True, True])
        .groupby("rep_id", sort=False)
        .head(top_k_per_rep)
    )

    return {
        "naive_n": int(len(naive_sel)),
        "naive_s3_kzt": round(float(naive_sel["true_s3_kzt"].sum()), 0),
        "naive_fail_rate_pct": round(float(naive_sel["is_true_fail"].mean() * 100), 2) if len(naive_sel) else 0.0,
        "ev_n": int(len(ev_sel)),
        "ev_s3_kzt": round(float(ev_sel["true_s3_kzt"].sum()), 0),
        "ev_fail_rate_pct": round(float(ev_sel["is_true_fail"].mean() * 100), 2) if len(ev_sel) else 0.0,
    }


def supervisor_summary(d: Data, plan: pd.DataFrame) -> pd.DataFrame:
    """Bonus from case.md: summary per supervisor (totals, top new placements, risk counts)."""
    p = plan.merge(d.reps[["rep_id", "rep_name", "supervisor_id"]], on="rep_id", how="left")
    rows = []
    for sup_id, g in p.groupby("supervisor_id"):
        cur = g[g["action"] == "current"]
        nw = g[g["action"] == "new"]
        dns = g[g["action"] == "do_not_sell"]
        top3 = (
            nw.sort_values("amount_kzt", ascending=False)
            .head(3)
            .merge(d.skus[["sku_id", "name"]], on="sku_id", how="left")
        )
        top_str = "; ".join(
            f"{r.outlet_id}×{r.sku_id} ({r.amount_kzt:,.0f} ₸)".replace(",", " ")
            for r in top3.itertuples(index=False)
        )
        rows.append({
            "supervisor_id": sup_id,
            "n_reps": int(g["rep_id"].nunique()),
            "current_amount_kzt": round(float(cur["amount_kzt"].sum()), 0),
            "new_count": int(len(nw)),
            "new_amount_kzt": round(float(nw["amount_kzt"].sum()), 0),
            "new_kg": round(float(nw["kg"].sum()), 1),
            "do_not_sell_count": int(len(dns)),
            "top3_new_placements": top_str,
        })
    return pd.DataFrame(rows).sort_values("supervisor_id").reset_index(drop=True)
