"""Честная симуляция S3 на OOF и точность do_not_sell -> reports/s3_sim.json (+ ключи в reports/biz_summary.json).

Запуск (из корня репо):  python eda/s3_sim.py [--oof ПУТЬ_К_oof_val.csv]
Модель не обучается: берутся готовые OOF-прогнозы experiments/run_cv.py (по умолчанию ARTIFACTS/oof_val.csv).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import planning  # noqa: E402
from src.config import ARTIFACTS, DATA  # noqa: E402
from src.data import load  # noqa: E402

REPORTS = REPO_ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, default=ARTIFACTS / "oof_val.csv")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args()
    d = load(args.data)
    sim = planning.evaluate_s3_on_val(d, args.oof)
    sim["do_not_sell_backtest"] = planning.backtest_do_not_sell(d, cutoff="2026-09-29")
    sim["do_not_sell_backtest_cutoffs"] = {
        c: {k: v for k, v in planning.backtest_do_not_sell(d, cutoff=c).items() if k in ("rhythm_seasonal", "by_subrule", "window_end")}
        for c in planning.DNS_BACKTEST_CUTOFFS}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "s3_sim.json").write_text(json.dumps(sim, ensure_ascii=False, indent=1), encoding="utf-8")

    biz_path = REPORTS / "biz_summary.json"
    biz = json.loads(biz_path.read_text(encoding="utf-8")) if biz_path.exists() else {}
    biz.pop("s3_val_simulation_top15", None)          # старая оптимистичная симуляция (2*mean, in-sample p_fail)
    biz["do_not_sell_backtest"] = sim["do_not_sell_backtest"]
    biz["do_not_sell_backtest_cutoffs"] = sim["do_not_sell_backtest_cutoffs"]
    biz["s3_val_simulation"] = {"top15": sim["by_k"]["15"], "calibration": sim["calibration"]}
    biz["white_dns_curve"] = sim["white_dns_curve"]
    biz["white_dns_threshold"] = sim["white_dns_threshold"]
    biz_path.write_text(json.dumps(biz, ensure_ascii=False, indent=2), encoding="utf-8")
    k15 = sim["by_k"]["15"]
    print("S3 топ-15/ТП:", {k: v["s3_kzt"] if isinstance(v, dict) else v for k, v in k15["matched_count"].items()})
    print("own filter:", {k: v["s3_kzt"] for k, v in k15["own_filter"].items()})
    print("calibration:", sim["calibration"])
    print("white dns:", sim["white_dns_curve"])
    print("dns backtest:", {c: v["rhythm_seasonal"]["precision_no_pack_2m"] for c, v in sim["do_not_sell_backtest_cutoffs"].items()})


if __name__ == "__main__":
    main()
