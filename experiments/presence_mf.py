"""Эксперимент: разложение матрицы «что точка вообще держит» (0/1 ассортимент), 1 сид, OOF.
src не меняет: подменяет collab.fit_collab на лету (чтобы не мешать идущим прогонам solve.py)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import cleaning, collab, modeling  # noqa: E402
from src.config import DATA  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import self_check  # noqa: E402

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 8
orig = collab.fit_collab

def with_presence(stats, outlets, skus):
    base = orig(stats, outlets, skus)
    s = stats[stats["is_stocked"]]
    p = pd.crosstab(s["outlet_id"], s["sku_id"]).reindex(index=outlets, columns=skus).fillna(0).clip(upper=1).to_numpy(float)
    mu_o = p.mean(axis=1, keepdims=True); mu_s = p.mean(axis=0, keepdims=True)
    c = p - mu_o - mu_s + p.mean()                    # двойное центрирование
    u, sv, vt = np.linalg.svd(c, full_matrices=False)  # детерминировано
    rec = (u[:, :RANK] * sv[:RANK]) @ vt[:RANK]
    n, m = p.shape
    base["pres_score"] = rec.ravel()                  # «насколько товар вписывается в ассортимент точки»
    base["pres_full"] = (rec + mu_o + mu_s - p.mean()).ravel()
    return base

collab.fit_collab = with_presence
d = load(DATA); stats = cleaning.pair_stats(d)
oof = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
r = {"all": self_check(oof["pred_cb"], oof["y"])["log_mae"]}
for g, q in oof.groupby("group"): r[g] = self_check(q["pred_cb"], q["y"])["log_mae"]
r["new"] = self_check(oof[oof.is_new == 1]["pred_cb"], oof[oof.is_new == 1]["y"])["log_mae"]
print(f"presence_r{RANK}", json.dumps(r, ensure_ascii=False), flush=True)
