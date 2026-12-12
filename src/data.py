"""Загрузка сырых таблиц. Владелец: ПК-1."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Data:
    outlets: pd.DataFrame
    skus: pd.DataFrame
    reps: pd.DataFrame
    ship: pd.DataFrame
    val_pairs: pd.DataFrame
    test_pairs: pd.DataFrame


def load(data_dir: Path) -> Data:
    r = lambda name: pd.read_csv(Path(data_dir) / name)
    return Data(r("outlets.csv"), r("skus.csv"), r("reps.csv"), r("shipments.csv"),
                r("val_pairs.csv"), r("test_pairs.csv"))


def all_pairs(d: Data) -> pd.DataFrame:
    """Все 3000 x 40 пар точка x SKU."""
    return pd.MultiIndex.from_product(
        [d.outlets["outlet_id"], d.skus["sku_id"]], names=["outlet_id", "sku_id"]
    ).to_frame(index=False)
