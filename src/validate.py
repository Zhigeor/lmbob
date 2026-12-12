"""Автопроверки формата и ограничений. Владелец: ПК-2."""
import pandas as pd

from .config import MAX_NEW_PER_REP, N_CATEGORIES
from .data import Data


def check(d: Data, stats: pd.DataFrame, cats: pd.DataFrame, fc: pd.DataFrame, plan: pd.DataFrame) -> None:
    assert len(fc) == len(d.test_pairs) and fc["units_per_month"].notna().all() and fc["units_per_month"].ge(0).all()
    assert fc[["outlet_id", "sku_id"]].equals(d.test_pairs[["outlet_id", "sku_id"]])
    assert len(cats) == len(d.outlets) * len(d.skus) and cats["category"].notna().all()
    non_ka = cats[cats["category"] != "KA"].groupby("sku_id")["category"].nunique()
    assert non_ka.max() <= N_CATEGORIES + 1, f"категорий на SKU: {non_ka.max()}"  # +1 пока бейзлайн = 7 типов без сетей
    assert plan["action"].isin(["current", "new", "do_not_sell"]).all()
    new = plan[plan["action"] == "new"]
    assert new.groupby("rep_id").size().max() <= MAX_NEW_PER_REP
    rep_of = d.outlets.set_index("outlet_id")["rep_id"]
    assert (new["outlet_id"].map(rep_of) == new["rep_id"]).all(), "new в чужой точке"
    keys = set(zip(new["outlet_id"], new["sku_id"]))
    assert not keys & set(zip(stats["outlet_id"], stats["sku_id"])), "new с историей"
    assert not keys & set(zip(d.val_pairs["outlet_id"], d.val_pairs["sku_id"])), "new из val_pairs"
