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


import pandas as pd  # noqa: E402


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


if __name__ == "__main__" and "--calibrate-only" not in sys.argv:
    main()


def risk_report(oof):
    """Калибровка интервалов и риска провала (для method.md и защиты)."""
    y, mp = oof["y"], oof["min_pack"]
    fail = (2 * y < mp).astype(float)
    out = {
        "cover85": float(((y >= oof.r_lo85) & (y <= oof.r_hi85)).mean()),
        "cover95": float(((y >= oof.r_lo95) & (y <= oof.r_hi95)).mean()),
        "fail_rate": float(fail.mean()),
        "p_fail_mean": float(oof.r_p_fail.mean()),
        "brier_p_fail": float(((oof.r_p_fail - fail) ** 2).mean()),
        "brier_const": float(((fail.mean() - fail) ** 2).mean()),
        "mean_over_fact": float(oof.r_mean.sum() / y.sum()),
        "median_over_fact": float(oof.pred_cb.sum() / y.sum()),
    }
    return {k: round(v, 4) for k, v in out.items()}


def fit_calibration(oof) -> dict:
    """Калибровка интервалов и среднего по OOF (сырые r_lo85/r_hi85 из cross_validate) -> src/calibration.json."""
    import numpy as np
    from src.modeling import ALPHAS, CALIBRATION
    mu = np.log1p(oof["pred_cb"])
    spread = np.maximum(np.log1p(oof["r_hi85"]) - np.log1p(oof["r_lo85"]), 0.05)
    z = (np.log1p(oof["y"]) - mu) / spread
    k = (oof.groupby("group")["y"].sum() / oof.groupby("group")["pred_cb"].sum()).round(4)
    cal = {"note": "сгенерировано experiments/run_cv.py по OOF val_pairs (5-fold GroupKFold)",
           "alphas": [float(a) for a in ALPHAS], "z": [round(float(v), 5) for v in np.quantile(z, ALPHAS)],
           "k_mean": k.to_dict(), "k_mean_all": round(float(oof["y"].sum() / oof["pred_cb"].sum()), 4)}
    CALIBRATION.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    return cal


def calibrated_report(oof) -> dict:
    """Честно: калибруем на половине точек, меряем на другой (и наоборот), усредняем."""
    import numpy as np
    from src.modeling import ALPHAS, calibrate_mean, risk_table
    outl = np.array(sorted(oof["outlet_id"].unique()))
    np.random.RandomState(42).shuffle(outl)
    half = oof["outlet_id"].isin(set(outl[: len(outl) // 2])).to_numpy()
    res = []
    for tr in (half, ~half):
        a, b = oof[tr], oof[~tr].reset_index(drop=True)
        mu_a = np.log1p(a["pred_cb"]); sp_a = np.maximum(np.log1p(a["r_hi85"]) - np.log1p(a["r_lo85"]), 0.05)
        cal = {"z": np.quantile((np.log1p(a["y"]) - mu_a) / sp_a, ALPHAS),
               "k_mean": (a.groupby("group")["y"].sum() / a.groupby("group")["pred_cb"].sum()).to_dict(),
               "k_mean_all": a["y"].sum() / a["pred_cb"].sum()}
        mu = np.log1p(b["pred_cb"]).to_numpy(); sp = np.maximum(np.log1p(b["r_hi85"]) - np.log1p(b["r_lo85"]), 0.05).to_numpy()
        qlog = mu[:, None] + sp[:, None] * np.asarray(cal["z"])[None, :]
        rt = risk_table(qlog, b["min_pack"].to_numpy(), calibrate_mean(mu, b["group"].to_numpy(), cal)).add_prefix("r_")
        res.append(risk_report(pd.concat([b.drop(columns=[c for c in b.columns if c.startswith("r_")]), rt], axis=1)))
    return {k: round(float(np.mean([r[k] for r in res])), 4) for k in res[0]}


if __name__ == "__main__":
    import pandas as pd
    oof = pd.read_csv(ARTIFACTS / "oof_val.csv")
    if "r_p_fail" in oof.columns:
        raw = risk_report(oof)
        cal_rep = calibrated_report(oof)
        fit_calibration(oof)
        (ARTIFACTS / "risk_report.json").write_text(json.dumps({"raw": raw, "calibrated_crosshalf": cal_rep}, indent=1), encoding="utf-8")
        print("risk raw:       ", raw)
        print("risk calibrated:", cal_rep)
