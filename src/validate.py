"""Автопроверки формата и ограничений. Владелец: ПК-2."""
import numpy as np
import pandas as pd

from .config import N_CATEGORIES
from .data import Data
from .planning import MAX_NEW, NEW_LIMIT_BY


def check(d: Data, stats: pd.DataFrame, cats: pd.DataFrame, fc: pd.DataFrame, plan: pd.DataFrame) -> None:
    # forecast
    assert len(fc) == len(d.test_pairs) and fc["units_per_month"].notna().all() and fc["units_per_month"].ge(0).all()
    assert fc[["outlet_id", "sku_id"]].equals(d.test_pairs[["outlet_id", "sku_id"]])

    # categories: все 120 000 пар, <= 6 категорий + KA (<= 7 значений) на товар, KA только у сетей
    assert len(cats) == len(d.outlets) * len(d.skus) and cats["category"].notna().all()
    assert not cats.duplicated(["outlet_id", "sku_id"]).any()
    non_ka = cats[cats["category"] != "KA"].groupby("sku_id")["category"].nunique()
    assert non_ka.max() <= N_CATEGORIES, f"категорий на SKU: {non_ka.max()} > {N_CATEGORIES}"
    assert cats.groupby("sku_id")["category"].nunique().max() <= N_CATEGORIES + 1
    ka = set(d.outlets.loc[d.outlets["is_key_account"] == 1, "outlet_id"])
    assert cats.loc[cats["category"] == "KA", "outlet_id"].isin(ka).all(), "KA у не-сети"

    # plan
    assert plan["action"].isin(["current", "new", "do_not_sell"]).all()
    assert not plan.duplicated(["outlet_id", "sku_id"]).any(), "пара в плане дважды"
    rep_of = d.outlets.set_index("outlet_id")["rep_id"]
    assert (plan["outlet_id"].map(rep_of) == plan["rep_id"]).all(), "строка в чужой точке"
    new = plan[plan["action"] == "new"]
    assert new.groupby(NEW_LIMIT_BY).size().max() <= MAX_NEW, f"new > {MAX_NEW} на {NEW_LIMIT_BY}"
    assert (new["units"] > 0).all()
    keys = set(zip(new["outlet_id"], new["sku_id"]))
    assert not keys & set(zip(stats["outlet_id"], stats["sku_id"])), "new с историей"
    assert not keys & set(zip(d.val_pairs["outlet_id"], d.val_pairs["sku_id"])), "new из val_pairs"

    # amount_kzt = units * price_kzt, kg = units * weight_kg (жюри проверяет равенства)
    sk = d.skus.set_index("sku_id")
    price = plan["sku_id"].map(sk["price_kzt"]).to_numpy(float)
    weight = plan["sku_id"].map(sk["weight_kg"]).to_numpy(float)
    units = plan["units"].to_numpy(float)
    assert np.isclose(plan["amount_kzt"].to_numpy(float), units * price, rtol=0, atol=1e-6).all(), "amount != units*price"
    assert np.isclose(plan["kg"].to_numpy(float), units * weight, rtol=0, atol=1e-9).all(), "kg != units*weight"
    assert plan[["units", "amount_kzt", "kg"]].ge(0).all().all()
