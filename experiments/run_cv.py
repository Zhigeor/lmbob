"""OOF-проверка модели на val_pairs с разрезами (для method.md п.4 и п.9).

Запуск: python experiments/run_cv.py   -> печать + artifacts/cv_report.json + artifacts/oof_val.csv
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cleaning, modeling  # noqa: E402
from src.config import ARTIFACTS, DATA  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import self_check  # noqa: E402

PREDS = {"baseline_prior": "pred_prior", "simple_rule": "pred_rule", "catboost": "pred_cb"}


def slices(oof):
    yield "all", oof
    for col in ["group", "type"]:
        for k, part in oof.groupby(col):
            yield f"{col}={k}", part
    yield "new_outlets", oof[oof["is_new"] == 1]
    yield "old_outlets", oof[oof["is_new"] == 0]
    yield "key_accounts", oof[oof["is_key_account"] == 1]


def main():
    t0 = time.time()
    d = load(DATA)
    stats = cleaning.pair_stats(d)
    oof = modeling.cross_validate(d, stats)
    report = {}
    for name, part in slices(oof):
        report[name] = {"n": len(part), **{k: self_check(part[c], part["y"]) for k, c in PREDS.items()}}
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "cv_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    oof.to_csv(ARTIFACTS / "oof_val.csv", index=False)
    print(f"{'срез':38s} {'n':>5s} | " + " | ".join(f"{k:>14s}" for k in PREDS) + "   (log_mae; ниже = лучше)")
    for name, r in report.items():
        print(f"{name:38s} {r['n']:5d} | " + " | ".join(f"{r[k]['log_mae']:14.4f}" for k in PREDS))
    print("catboost all:", report["all"]["catboost"])
    print(f"{time.time() - t0:.0f} c")


if __name__ == "__main__":
    main()
