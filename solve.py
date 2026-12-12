"""Полный ответ одной командой:  python solve.py [--data ПУТЬ]"""
import argparse
import time
from pathlib import Path

import numpy as np

from src import categories, cleaning, modeling, planning, validate
from src.config import DATA, OUT, SEED
from src.data import load
from src.metrics import self_check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    np.random.seed(SEED)
    t0 = time.time()

    d = load(args.data)
    stats = cleaning.pair_stats(d)
    model = modeling.fit(d, stats)
    print("val in-sample (честная оценка — experiments/run_cv.py):", self_check(model.predict(d.val_pairs), d.val_pairs["units_per_month"]))

    fc = d.test_pairs[["outlet_id", "sku_id"]].copy()
    fc["units_per_month"] = np.round(model.predict(fc), 2)
    cats = categories.build(d, model)
    plan = planning.build(d, stats, model)
    validate.check(d, stats, cats, fc, plan)

    args.out.mkdir(parents=True, exist_ok=True)
    cats.to_csv(args.out / "categories.csv", index=False)
    fc.to_csv(args.out / "forecast.csv", index=False)
    plan.to_csv(args.out / "plan.csv", index=False)
    print(f"готово за {time.time() - t0:.0f} c ->", args.out)


if __name__ == "__main__":
    main()
