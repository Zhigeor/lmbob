"""Отбор признаков: OOF log_mae (1 сид, без квантилей) при выкидывании групп признаков.

Запуск: python experiments/feature_select.py  -> artifacts/feature_select.json
Пишет только в artifacts/ (не трогает submission/ и oof_val.csv).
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

GROUPS = {
    "placements": lambda c: c.startswith("pl_"),
    "knn": lambda c: "knn" in c,
    "prior_district": lambda c: "pr_district" in c,
    "prior_locality": lambda c: "pr_locality" in c or "pr_type_loc" in c,
    "group_shares": lambda c: c.startswith("share::"),
    "group_affinity": lambda c: c in {"district_group_share", "type_group_share", "group_over_index", "district_over_index"},
    "raw_dups_of_logs": lambda c: c in {"tot_q", "tot_kzt", "own_group_q", "pr_type_median", "pr_district_median",
                                         "pr_locality_median", "pr_type_loc_median", "pr_sku_median", "knn_q", "area_m2",
                                         "pl_type_median", "pl_sku_median"},
    "outlet_misc": lambda c: c in {"checkouts", "med_gap", "age_days"},
    "district_cat": lambda c: c == "district",
}


def main():
    d = load(DATA)
    stats = cleaning.pair_stats(d)
    cols = modeling.build_features(modeling.build_context(d, stats), d.val_pairs.head(5)).columns
    base_drop = list(modeling.DROP)
    out = {}
    for name, rule in [("all", lambda c: False)] + list(GROUPS.items()):
        drop = [c for c in cols if rule(c)]
        if name != "all" and not drop:
            continue
        modeling.DROP = base_drop + drop
        modeling.CAT_COLS[:] = [c for c in ["sku_id", "group", "type", "locality", "district"] if c not in drop]
        t = time.time()
        oof = modeling.cross_validate(d, stats, n_seeds=1, with_risk=False)
        ka = oof[oof["is_key_account"] == 1]
        out[name] = {"dropped": len(drop), "log_mae": self_check(oof["pred_cb"], oof["y"])["log_mae"],
                     "ka": self_check(ka["pred_cb"], ka["y"])["log_mae"],
                     "korma": self_check(oof.loc[oof.group == "Корма для животных", "pred_cb"],
                                         oof.loc[oof.group == "Корма для животных", "y"])["log_mae"],
                     "sec": round(time.time() - t)}
        print(name, out[name], flush=True)
        ARTIFACTS.mkdir(exist_ok=True)
        (ARTIFACTS / "feature_select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    modeling.DROP = base_drop


if __name__ == "__main__":
    main()
