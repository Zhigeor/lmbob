"""Перебор настроек коллаборативных признаков (1 сид, OOF) -> artifacts/collab_sweep.json"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import cleaning, collab, modeling  # noqa: E402
from src.config import ARTIFACTS, DATA  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import self_check  # noqa: E402

d = load(DATA); stats = cleaning.pair_stats(d)
variants = {
    "rank4": dict(MF_RANK=4), "rank16": dict(MF_RANK=16),
    "lam10": dict(MF_LAMBDA=10.0), "no_icf": dict(ICF_TOP=0),
}
orig = {k: getattr(collab, k) for k in ["MF_RANK", "MF_LAMBDA", "ICF_TOP"]}
out = {}
for name, kv in variants.items():
    for k, v in orig.items(): setattr(collab, k, v)
    for k, v in kv.items(): setattr(collab, k, v)
    t = time.time()
    oof = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
    r = {"all": self_check(oof["pred_cb"], oof["y"])["log_mae"]}
    for g, p in oof.groupby("group"): r[g] = self_check(p["pred_cb"], p["y"])["log_mae"]
    r["new"] = self_check(oof[oof.is_new == 1]["pred_cb"], oof[oof.is_new == 1]["y"])["log_mae"]
    r["sec"] = round(time.time() - t); out[name] = r
    print(name, json.dumps(r, ensure_ascii=False), flush=True)
(ARTIFACTS / "collab_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
