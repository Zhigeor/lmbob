"""Ансамбль рангов (4+8+16) — 1 сид, OOF."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import cleaning, collab, modeling  # noqa: E402
from src.config import DATA  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import self_check  # noqa: E402
d = load(DATA); stats = cleaning.pair_stats(d)
for name, kv in {"ranks_4_8_16": dict(MF_EXTRA_RANKS=(4, 16))}.items():
    for k, v in kv.items(): setattr(collab, k, v)
    oof = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
    r = {"all": self_check(oof["pred_cb"], oof["y"])["log_mae"]}
    for g, p in oof.groupby("group"): r[g] = self_check(p["pred_cb"], p["y"])["log_mae"]
    r["new"] = self_check(oof[oof.is_new == 1]["pred_cb"], oof[oof.is_new == 1]["y"])["log_mae"]
    print(name, json.dumps(r, ensure_ascii=False), flush=True)
