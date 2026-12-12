"""Честный прокси S2: как разбивать стоящие пары — по модели (старое) или по истории продаж (новое).

S2 организаторов: пара test_pairs прогнозируется медианой НАСТОЯЩЕГО потенциала её категории по всем точкам
этой категории (по этому товару), кроме пар test_pairs. Прокси на val_pairs (их факт известен, они белые
пятна и не входят в test):
  прогноз(val-пары) = медиана «потенциала» по точкам той же (SKU, категории), без test_pairs и без самой пары;
  потенциал: стоящая пара -> история (q_janfeb | q), другая val-пара -> её факт y, прочее белое пятно -> прогноз модели.
Категории val-пар строятся по честному OOF-прогнозу (не по модели, обученной на них же).

Запуск: python eda/s2_proxy.py --oof ПУТЬ/oof_val.csv --pred artifacts/pred_all.csv
  pred_all.csv: outlet_id, sku_id, pred = model.predict для всех 120 000 пар. Если файла нет, скрипт обучит модель и создаст его.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import categories, cleaning  # noqa: E402
from src.config import ARTIFACTS, DATA, N_CATEGORIES  # noqa: E402
from src.data import all_pairs, load  # noqa: E402

REPORTS = REPO_ROOT / "reports"


def proxy(d, cats: pd.DataFrame, pot: pd.Series, val_y: pd.Series) -> dict:
    """log_mae прокси S2 на val_pairs. pot — потенциал всех пар (MultiIndex outlet, sku)."""
    test = set(zip(d.test_pairs["outlet_id"], d.test_pairs["sku_id"]))
    c = cats.set_index(["outlet_id", "sku_id"])["category"]
    df = pd.DataFrame({"category": c, "pot": pot.reindex(c.index)})
    keys = list(df.index)
    df["is_test"] = [k in test for k in keys]
    df["is_val"] = df.index.isin(val_y.index)
    pool = df[~df["is_test"]]
    preds, ys = [], []
    groups = {k: g["pot"].to_numpy() for k, g in pool.groupby([pool.index.get_level_values("sku_id"), "category"])}
    for (o, s), y in val_y.items():
        cat = df.at[(o, s), "category"]
        arr = groups[(s, cat)]
        # убрать саму пару (её потенциал = y) ровно один раз
        j = np.where(np.isclose(arr, y))[0]
        arr2 = np.delete(arr, j[0]) if len(j) else arr
        preds.append(float(np.median(arr2)) if len(arr2) else float(np.median(arr)))
        ys.append(y)
    p, yv = np.asarray(preds), np.asarray(ys)
    le = float(np.mean(np.abs(np.log1p(p) - np.log1p(yv))))
    return {"log_mae": round(le, 4), "x_error": round(float(np.exp(le)), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, default=ARTIFACTS / "oof_val.csv")
    ap.add_argument("--pred", type=Path, default=ARTIFACTS / "pred_all.csv")
    args = ap.parse_args()
    d = load(DATA)
    stats = cleaning.pair_stats(d)
    pairs = all_pairs(d)
    idx = pd.MultiIndex.from_frame(pairs)
    if not args.pred.exists():
        # Кэша нет: обучаем итоговую модель один раз и сохраняем прогноз по всем парам
        from src import modeling
        model = modeling.fit(d, stats)
        args.pred.parent.mkdir(parents=True, exist_ok=True)
        pairs.assign(pred=model.predict(pairs)).to_csv(args.pred, index=False)
    pred = pd.read_csv(args.pred).set_index(["outlet_id", "sku_id"])["pred"].reindex(idx)
    oof = pd.read_csv(args.oof).set_index(["outlet_id", "sku_id"])
    val_y = d.val_pairs.set_index(["outlet_id", "sku_id"])["units_per_month"]

    st = stats.set_index(["outlet_id", "sku_id"])
    # z белых пятен: прогноз модели; у val-пар — честный OOF
    z_model = np.log1p(pred.clip(lower=0))
    z_model.loc[oof.index] = np.log1p(oof["pred_cb"].clip(lower=0))

    variants = {
        "model_all (было)": z_model,
        "history_q_janfeb": z_model.copy(),
        "history_q": z_model.copy(),
    }
    variants["history_q_janfeb"].loc[st.index] = np.log1p(st["q_janfeb"].clip(lower=0))
    variants["history_q"].loc[st.index] = np.log1p(st["q"].clip(lower=0))

    pots = {}
    for hist_col in ("q_janfeb", "q"):
        pot = pred.clip(lower=0).copy()
        pot.loc[st.index] = st[hist_col].clip(lower=0)
        pot.loc[val_y.index] = val_y
        pots[hist_col] = pot

    res = {"note": __doc__.strip().splitlines()[0], "rows": []}
    for name, z in variants.items():
        cats = categories.assign_categories_z(d, z.to_numpy(), k=N_CATEGORIES)
        row = {"variant": name}
        for hist_col, pot in pots.items():
            row[f"proxy_pot_{hist_col}"] = proxy(d, cats, pot, val_y)
        row["max_values_per_sku"] = int(cats.groupby("sku_id")["category"].nunique().max())
        res["rows"].append(row)
        print(row)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "s2_proxy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
