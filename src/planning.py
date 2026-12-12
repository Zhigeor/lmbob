"""План для ТП: current / new / do_not_sell. Владелец: ПК-2.

КОНТРАКТ: build(d, stats, model) -> DataFrame[rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason]
Сейчас — бейзлайн starter.ipynb. TODO ПК-2: EV = 2*E[y]*price - P(2y<min_pack)*min_pack*price, бэктест do_not_sell.
"""
import pandas as pd

from .config import HIST_END, MAX_NEW_PER_REP
from .data import Data, all_pairs


def candidates(d: Data, stats: pd.DataFrame) -> pd.DataFrame:
    """Белые пятна, которые засчитываются в S3: нет истории, нет в val_pairs (точка своего ТП — по построению)."""
    pairs = all_pairs(d)
    have = set(zip(stats["outlet_id"], stats["sku_id"]))
    val = set(zip(d.val_pairs["outlet_id"], d.val_pairs["sku_id"]))
    keep = [(a, b) not in have and (a, b) not in val for a, b in zip(pairs["outlet_id"], pairs["sku_id"])]
    return pairs[keep].reset_index(drop=True)


def build(d: Data, stats: pd.DataFrame, model) -> pd.DataFrame:
    sk = d.skus[["sku_id", "price_kzt", "weight_kg", "min_pack"]]
    o = d.outlets[["outlet_id", "rep_id"]]

    cur = stats[stats["q"] > 0][["outlet_id", "sku_id", "q"]].rename(columns={"q": "units"})
    cur["action"], cur["reason"] = "current", "уже берёт"

    white = candidates(d, stats)
    white["units"] = model.predict(white)
    white = white.merge(o, on="outlet_id").merge(sk, on="sku_id")
    white = white[2 * white["units"] >= white["min_pack"]]
    white["value"] = white["units"] * white["price_kzt"]
    new = white.sort_values("value", ascending=False).groupby("rep_id").head(MAX_NEW_PER_REP)[["outlet_id", "sku_id", "units"]]
    new["action"], new["reason"] = "new", "высокий ожидаемый оборот"

    stale = (pd.Timestamp(HIST_END) - pd.Timedelta(weeks=10)).strftime("%Y-%m-%d")
    dns = stats[stats["last"] < stale][["outlet_id", "sku_id"]].copy()
    dns["units"], dns["action"], dns["reason"] = 0.0, "do_not_sell", "нет отгрузок больше 10 недель"

    plan = pd.concat([cur, new, dns]).merge(o, on="outlet_id").merge(sk, on="sku_id")
    plan["units"] = plan["units"].round(1)
    plan["amount_kzt"] = (plan["units"] * plan["price_kzt"]).round()
    plan["kg"] = (plan["units"] * plan["weight_kg"]).round(2)
    return plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]
