"""Быстрая OOF-проверка (1 сид, без квантилей) текущих признаков -> artifacts/cv_quick_<tag>.json

Запуск: python experiments/cv_quick.py TAG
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

tag = sys.argv[1] if len(sys.argv) > 1 else "quick"
t = time.time()
d = load(DATA)
stats = cleaning.pair_stats(d)
oof = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
rep = {"all": self_check(oof["pred_cb"], oof["y"])}
for name, part in [("ka", oof[oof.is_key_account == 1]), ("new", oof[oof.is_new == 1])] + \
        [(g, p) for g, p in oof.groupby("group")]:
    rep[name] = self_check(part["pred_cb"], part["y"])["log_mae"]
rep["sec"] = round(time.time() - t)
ARTIFACTS.mkdir(exist_ok=True)
(ARTIFACTS / f"cv_quick_{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
oof[["outlet_id", "sku_id", "y", "pred_cb"]].to_csv(ARTIFACTS / f"oof_quick_{tag}.csv", index=False)
print(tag, json.dumps(rep, ensure_ascii=False))
