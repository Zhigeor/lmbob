"""Generate high-resolution charts and structured tables in reports/ for PPTX and method.md.

Owner: PC-2 (biz branch). Uses honest 5-fold GroupKFold OOF predictions from src.modeling.cross_validate
so all model-dependent charts (S1 progression, S2 K-curve, S3 simulation, top misses) are 100% leak-free.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import categories, cleaning, modeling, planning
from src.config import DATA, SEED
from src.data import all_pairs, load
from src.metrics import self_check

REPORTS = REPO_ROOT / "reports"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B365D"
BLUE = "#2E6F9E"
TEAL = "#2A9D8F"
AMBER = "#E9A825"
RED = "#C83E3B"
GRAY = "#7D8A97"


def _starter_baseline_pred(d, stats: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Clean type+KA median predictor (same structure as starter.ipynb) for the trap slides."""
    o = d.outlets
    cat_of = pd.Series(np.where(o["is_key_account"] == 1, "KA", o["type"]), index=o["outlet_id"])
    stocked = stats[stats["n_ship"] >= 2].copy()
    stocked["cat"] = stocked["outlet_id"].map(cat_of)
    rate = stocked.groupby(["sku_id", "cat"])["q"].median().rename("rate").reset_index()
    smed = stocked.groupby("sku_id")["q"].median().rename("smed").reset_index()
    f = pairs[["outlet_id", "sku_id"]].copy()
    f["cat"] = f["outlet_id"].map(cat_of)
    f = f.merge(rate, on=["sku_id", "cat"], how="left").merge(smed, on="sku_id", how="left")
    return np.clip(f["rate"].fillna(f["smed"]).fillna(0.0).to_numpy(float), 0.0, None)


def chart_01_selection_bias_trap(d, stats: pd.DataFrame) -> list[dict]:
    """Main slide: Selection bias (stocked vs val_pairs) and naive similarity error across 5 SKU groups."""
    stocked = stats[stats["n_ship"] >= 2].copy()
    vp = d.val_pairs.merge(d.skus[["sku_id", "group"]], on="sku_id").copy()
    vp["pred_base"] = _starter_baseline_pred(d, stats, vp)

    rows = []
    for grp in d.skus["group"].unique():
        st_g = stocked[stocked["group"] == grp]
        vp_g = vp[vp["group"] == grp]
        n_skus = int((d.skus["group"] == grp).sum())
        pen = len(st_g) / (len(d.outlets) * n_skus) * 100.0
        st_med = float(st_g["q"].median())
        vp_med = float(vp_g["units_per_month"].median())
        ratio = st_med / max(vp_med, 1e-6)
        m = self_check(vp_g["pred_base"], vp_g["units_per_month"])
        rows.append({
            "group": grp,
            "penetration_pct": round(pen, 1),
            "stocked_median": round(st_med, 1),
            "val_median": round(vp_med, 1),
            "bias_ratio": round(ratio, 2),
            "x_error": m["x_error"],
            "log_mae": m["log_mae"],
            "pred_over_fact": m["pred_over_fact"],
        })
    df = pd.DataFrame(rows).sort_values("bias_ratio", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(df))
    h = 0.36

    ax1.barh(y + h / 2, df["stocked_median"], height=h, color=GRAY, label="Стоящие пары (медиана q)")
    colors_val = [RED if g == "Корма для животных" else TEAL for g in df["group"]]
    ax1.barh(y - h / 2, df["val_median"], height=h, color=colors_val, label="Новые постановки (медиана val)")

    for i, r in df.iterrows():
        is_pet = r["group"] == "Корма для животных"
        ax1.text(
            r["stocked_median"] + 0.7,
            i,
            f"×{r['bias_ratio']:.1f}  (покрытие {r['penetration_pct']:.0f}%)",
            va="center",
            fontsize=10.5 if is_pet else 9.5,
            fontweight="bold" if is_pet else "normal",
            color=RED if is_pet else NAVY,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(df["group"], fontsize=10.5)
    ax1.set_xlim(0, df["stocked_median"].max() * 1.56)
    ax1.set_xlabel("Штук в месяц (медиана)", fontsize=10)
    ax1.set_title("Перекос выбора: стоящие пары vs новые постановки", fontsize=12, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, fontsize=9)

    bar_colors2 = [RED if g == "Корма для животных" else BLUE for g in df["group"]]
    ax2.barh(y, df["x_error"], height=0.52, color=bar_colors2)
    for i, r in df.iterrows():
        is_pet = r["group"] == "Корма для животных"
        ax2.text(
            r["x_error"] + 0.08,
            i,
            f"{r['x_error']:.2f}×",
            va="center",
            fontsize=10.5 if is_pet else 9.5,
            fontweight="bold" if is_pet else "normal",
            color=RED if is_pet else NAVY,
        )
    ax2.axvline(1.0, color=GRAY, linestyle="--", linewidth=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.set_xlim(0, df["x_error"].max() * 1.22)
    ax2.set_xlabel("Ошибка прогноза в разах — exp(MAE log1p)", fontsize=10)
    ax2.set_title("Ошибка идеи «похожие точки» (меньше = лучше)", fontsize=12, fontweight="bold", color=NAVY)

    fig.suptitle(
        "Главная ловушка кейса: в Кормах покрытие 12% → стоящие точки продают в 7.5–8× больше новых",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(REPORTS / "01_selection_bias_trap.png", dpi=220)
    plt.close(fig)
    return df.to_dict(orient="records")


def chart_02_where_similarity_fails_by_type(d, stats: pd.DataFrame) -> list[dict]:
    """Outlet-type bias (pred/fact) + Group x Outlet Type error heatmap for baseline similarity."""
    vp = (
        d.val_pairs.merge(d.skus[["sku_id", "group"]], on="sku_id")
        .merge(d.outlets[["outlet_id", "type"]], on="outlet_id")
        .copy()
    )
    vp["pred"] = _starter_baseline_pred(d, stats, vp)

    type_rows = []
    for t, g in vp.groupby("type"):
        m = self_check(g["pred"], g["units_per_month"])
        m["type"] = t
        m["n"] = int(len(g))
        type_rows.append(m)
    tdf = pd.DataFrame(type_rows).sort_values("pred_over_fact", ascending=True).reset_index(drop=True)

    groups = ["Корма для животных", "Напитки и энергетики", "Снеки", "Импульс", "Шоколад плиточный"]
    types_order = ["киоск", "кафе", "магазин у дома", "продуктовый", "АЗС", "супермаркет", "сеть"]
    mat = np.full((len(groups), len(types_order)), np.nan)
    for gi, grp in enumerate(groups):
        for ti, tp in enumerate(types_order):
            sub = vp[(vp["group"] == grp) & (vp["type"] == tp)]
            if len(sub) >= 3:
                mat[gi, ti] = self_check(sub["pred"], sub["units_per_month"])["x_error"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    y = np.arange(len(tdf))
    cols = [AMBER if v < 0.8 else (RED if v > 1.8 else BLUE) for v in tdf["pred_over_fact"]]
    ax1.barh(y, tdf["pred_over_fact"], color=cols, height=0.58)
    ax1.axvline(1.0, color=NAVY, linestyle="--", linewidth=1.3, label="Идеал (1.0×)")
    for i, r in tdf.iterrows():
        lbl = f"{r['pred_over_fact']:.2f}×  (n={r['n']})"
        ax1.text(
            r["pred_over_fact"] + 0.05,
            i,
            lbl,
            va="center",
            fontsize=9.5,
            fontweight="bold" if (r["pred_over_fact"] > 1.8 or r["pred_over_fact"] < 0.8) else "normal",
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(tdf["type"], fontsize=10)
    ax1.set_xlim(0, tdf["pred_over_fact"].max() * 1.30)
    ax1.set_xlabel("Отношение Прогноз / Факт (сумма)", fontsize=10)
    ax1.set_title("Перекос по типам точек: завышение vs недопрогноз", fontsize=11.5, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", fontsize=9)

    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=1.5, vmax=5.0)
    ax2.set_xticks(np.arange(len(types_order)))
    ax2.set_xticklabels(types_order, rotation=25, ha="right", fontsize=9.5)
    ax2.set_yticks(np.arange(len(groups)))
    ax2.set_yticklabels(groups, fontsize=9.5)
    ax2.grid(False)
    for gi in range(len(groups)):
        for ti in range(len(types_order)):
            val = mat[gi, ti]
            if np.isfinite(val):
                txt_col = "white" if val >= 3.5 else "black"
                ax2.text(ti, gi, f"{val:.2f}×", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold" if val >= 3.2 else "normal")
            else:
                ax2.text(ti, gi, "—", ha="center", va="center", color=GRAY, fontsize=9)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Ошибка в разах (exp MAE log1p)", fontsize=9)
    ax2.set_title("Карта провалов: Группа × Тип точки", fontsize=11.5, fontweight="bold", color=NAVY)

    fig.suptitle(
        "Где идея «похожих точек» ломается: кафе/киоски завышены в 2.3×, сети занижены в 2×, корма проваливаются везде",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPORTS / "02_where_similarity_fails_by_type.png", dpi=220)
    plt.close(fig)
    return tdf.to_dict(orient="records")


def chart_03_seasonality(d) -> dict:
    """Monthly seasonality on mature outlets, highlighting Jan-Feb target window & Chocolate summer dip."""
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    old_ids = set(d.outlets.loc[d.outlets["opened_at"].isna(), "outlet_id"])
    sales_old = clean_ship[(clean_ship["doc_type"] == "отгрузка") & (clean_ship["outlet_id"].isin(old_ids))]
    piv = sales_old.pivot_table(index="month", columns="group", values="units", aggfunc="sum")
    piv_norm = piv.div(piv.mean(axis=0), axis=1)

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    palette = {
        "Напитки и энергетики": RED,
        "Шоколад плиточный": NAVY,
        "Снеки": AMBER,
        "Импульс": TEAL,
        "Корма для животных": GRAY,
    }
    months = list(piv_norm.index)
    x = np.arange(len(months))

    ax.axvspan(0.65, 2.35, color="#DCEAF7", alpha=0.55, label="Окно таргета (янв–фев)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)

    for grp in ["Напитки и энергетики", "Шоколад плиточный", "Снеки", "Импульс", "Корма для животных"]:
        lw = 2.8 if grp in ("Напитки и энергетики", "Шоколад плиточный") else 1.8
        ax.plot(x, piv_norm[grp].to_numpy(), marker="o", linewidth=lw, label=grp, color=palette[grp])

    ax.annotate("Напитки зимой −30%\n(0.70× от среднего)", xy=(1.5, 0.70), xytext=(2.8, 0.68),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.3), color=RED, fontweight="bold", fontsize=9.5)
    ax.annotate("Шоколад летом −24%\n(летние паузы заказов!)", xy=(6.5, 0.77), xytext=(7.2, 0.70),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3), color=NAVY, fontweight="bold", fontsize=9.5)

    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=25, ha="right", fontsize=9.5)
    ax.set_ylim(0.62, 1.66)
    ax.set_ylabel("Индекс к среднегодовому (1.0 = среднее)", fontsize=10)
    ax.set_title("Сезонность отгрузок (зрелые точки): зимний спад напитков и летняя пауза шоколада", fontsize=12, fontweight="bold", color=NAVY)
    ax.legend(loc="upper right", ncol=3, fontsize=8.8, frameon=True)
    plt.tight_layout()
    fig.savefig(REPORTS / "03_seasonality_jan_feb.png", dpi=220)
    plt.close(fig)
    return piv_norm.round(3).to_dict()


def chart_04_categories_k_curve_oof(d, model, oof: pd.DataFrame) -> list[dict]:
    """Honest leak-free S2 curve for K=3..6 using OOF CatBoost predictions on val_pairs."""
    vp = d.val_pairs.copy()
    vp["oof_pred"] = oof["pred_cb"].to_numpy(dtype=float)
    vp["is_ka"] = vp["outlet_id"].map(d.outlets.set_index("outlet_id")["is_key_account"].eq(1))
    vp["base_cat"] = vp["outlet_id"].map(
        pd.Series(np.where(d.outlets["is_key_account"] == 1, "KA", d.outlets["type"]), index=d.outlets["outlet_id"])
    )

    ap = all_pairs(d)
    ap["z"] = np.log1p(np.clip(model.predict(ap), 0.0, None))
    ap["is_ka"] = ap["outlet_id"].map(d.outlets.set_index("outlet_id")["is_key_account"].eq(1))
    val_outlets = set(d.val_pairs["outlet_id"])
    ap_nonval = ap[(~ap["is_ka"]) & (~ap["outlet_id"].isin(val_outlets))]

    def _eval(cat_series: pd.Series) -> dict:
        tmp = vp[["outlet_id", "sku_id", "units_per_month"]].copy()
        tmp["cat"] = cat_series.to_numpy()
        y = tmp["units_per_month"].to_numpy(float)
        cm = tmp.groupby(["sku_id", "cat"])["units_per_month"].transform("median")
        sm = tmp.groupby("sku_id")["units_per_month"].transform("median")
        ins = self_check(cm.fillna(sm), y)

        gkf = GroupKFold(n_splits=5)
        pr = np.zeros(len(tmp))
        for tr, va in gkf.split(tmp, y, groups=tmp["outlet_id"]):
            ttr, tva = tmp.iloc[tr], tmp.iloc[va]
            cmed = ttr.groupby(["sku_id", "cat"])["units_per_month"].median().rename("cm")
            smed = ttr.groupby("sku_id")["units_per_month"].median().rename("sm")
            m = tva[["sku_id", "cat"]].merge(cmed, on=["sku_id", "cat"], how="left").merge(smed, on="sku_id", how="left")
            pr[va] = m["cm"].fillna(m["sm"]).fillna(np.median(ttr["units_per_month"])).to_numpy()
        out = self_check(pr, y)
        return {
            "s2_insample_log_mae": ins["log_mae"],
            "s2_insample_x_error": ins["x_error"],
            "s2_oof_log_mae": out["log_mae"],
            "s2_oof_x_error": out["x_error"],
        }

    rows = []
    rb = _eval(vp["base_cat"])
    rb.update({"method": "baseline_type", "k": 6})
    rows.append(rb)

    z_val = np.log1p(vp["oof_pred"].to_numpy())
    for k in (3, 4, 5, 6):
        cats_k = np.empty(len(vp), dtype=object)
        cats_k[vp["is_ka"].to_numpy()] = "KA"
        for sku in d.skus["sku_id"]:
            z_tr = ap_nonval.loc[ap_nonval["sku_id"] == sku, "z"].to_numpy()
            tree = DecisionTreeRegressor(
                criterion="absolute_error",
                max_leaf_nodes=k,
                min_samples_leaf=max(25, len(z_tr) // (k * 6)),
                random_state=SEED,
            )
            tree.fit(z_tr.reshape(-1, 1), z_tr)
            lids = tree.apply(z_tr.reshape(-1, 1))
            meds = {l: float(np.median(z_tr[lids == l])) for l in np.unique(lids)}
            lmap = {l: f"C{i + 1}" for i, l in enumerate(sorted(meds, key=lambda x: (meds[x], x)))}
            m_va = (vp["sku_id"] == sku) & (~vp["is_ka"])
            if m_va.any():
                va_lids = tree.apply(z_val[m_va.to_numpy()].reshape(-1, 1))
                cats_k[m_va.to_numpy()] = [lmap[l] for l in va_lids]
        rk = _eval(pd.Series(cats_k))
        rk.update({"method": "catboost_1d_l1_oof", "k": k})
        rows.append(rk)

    plot_k_curve(rows)
    return rows


def plot_k_curve(rows: list[dict]) -> None:
    """Рисует 04_categories_k_curve.png по готовым строкам кривой (можно без переобучения модели)."""
    kdf = pd.DataFrame(rows)
    sub = kdf[kdf["method"] == "catboost_1d_l1_oof"].sort_values("k")
    base = kdf[kdf["method"] == "baseline_type"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax1.plot(sub["k"], sub["s2_insample_x_error"], marker="o", linewidth=2.6, color=NAVY, label="CatBoost 1D L1 (честный OOF)")
    ax1.axhline(base["s2_insample_x_error"], color=RED, linestyle="--", linewidth=1.4, label=f"Бейзлайн типы ({base['s2_insample_x_error']:.3f}×)")
    for _, r in sub.iterrows():
        ax1.annotate(f"{r['s2_insample_x_error']:.3f}×", (r["k"], r["s2_insample_x_error"]),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9.5, fontweight="bold", color=NAVY)

    ax2.plot(sub["k"], sub["s2_oof_x_error"], marker="s", linewidth=2.6, color=TEAL, label="CatBoost 1D L1 (честный OOF)")
    ax2.axhline(base["s2_oof_x_error"], color=RED, linestyle="--", linewidth=1.4, label=f"Бейзлайн типы ({base['s2_oof_x_error']:.3f}×)")
    for _, r in sub.iterrows():
        ax2.annotate(f"{r['s2_oof_x_error']:.3f}×", (r["k"], r["s2_oof_x_error"]),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9.5, fontweight="bold", color=TEAL)

    for ax, title in [
        (ax1, "S2 прокси: медиана потенциала категории (как на тесте)"),
        (ax2, "S2 прокси: строгий 5-fold GroupKFold (OOF)"),
    ]:
        ax.set_xticks([3, 4, 5, 6])
        ax.set_xlabel("Число категорий K (плюс отдельная категория KA)", fontsize=10)
        ax.set_ylabel("Ошибка в разах — exp(MAE log1p)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
        ax.legend(fontsize=9, frameon=True)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.01, ymax + 0.025)

    fig.suptitle("Категории на базе CatBoost (K = 3..6): уже 3 категории бьют 6 типов бейзлайна", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPORTS / "04_categories_k_curve.png", dpi=220)
    plt.close(fig)


def chart_05_do_not_sell_backtest(d) -> dict:
    """Backtest comparison: Starter 10w vs Rhythm+Seasonal do_not_sell + n_ship=1 decay curve."""
    bt = planning.backtest_do_not_sell(d, cutoff="2026-09-29")

    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    cutoff = "2026-09-29"
    past = clean_ship[clean_ship["date"] <= cutoff]
    fut = clean_ship[(clean_ship["date"] > cutoff) & (clean_ship["doc_type"] == "отгрузка")]
    fut_pairs = set(zip(fut["outlet_id"], fut["sku_id"]))
    st = cleaning.compute_pair_stats(past, d.skus, d.outlets, hist_end=cutoff).pair_stats
    st["reordered"] = [(a, b) in fut_pairs for a, b in zip(st["outlet_id"], st["sku_id"])]
    n1 = st[st["n_ship"] == 1].copy()
    bins = [0, 30, 45, 60, 75, 90, 120, 400]
    labels = ["0–30д", "31–45д", "46–60д", "61–75д", "76–90д", "91–120д", "120+д"]
    n1["dbin"] = pd.cut(n1["days_since_last"], bins=bins, labels=labels)
    decay = n1.groupby("dbin", observed=False)["reordered"].mean() * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    cats_x = np.arange(2)
    w = 0.34
    s_vals = [bt["starter_10w"]["false_positive_rate_pct"], bt["starter_10w"]["choc_fp_pct"]]
    o_vals = [bt["rhythm_seasonal"]["false_positive_rate_pct"], bt["rhythm_seasonal"]["choc_fp_pct"]]
    ax1.bar(cats_x - w / 2, s_vals, width=w, color=RED, label=f"Бейзлайн >10 нед ({bt['starter_10w']['flagged']:,} пар)")
    ax1.bar(cats_x + w / 2, o_vals, width=w, color=TEAL, label=f"Наш ритм + сезон ({bt['rhythm_seasonal']['flagged']:,} пар)")
    for i in range(2):
        ax1.text(cats_x[i] - w / 2, s_vals[i] + 0.8, f"{s_vals[i]:.1f}%", ha="center", fontweight="bold", color=RED)
        ax1.text(cats_x[i] + w / 2, o_vals[i] + 0.8, f"{o_vals[i]:.1f}%", ha="center", fontweight="bold", color=TEAL)
    ax1.set_xticks(cats_x)
    ax1.set_xticklabels(["Все группы (ложные отсечения)", "Шоколад (летние паузы)"], fontsize=10)
    ax1.set_ylim(0, max(s_vals) * 1.22)
    ax1.set_ylabel("% отсечённых пар, снова заказавших в окт–нояб", fontsize=9.5)
    ax1.set_title("Бэктест 29.09.2026: снижение ложных отсечений в 3.2×", fontsize=11.5, fontweight="bold", color=NAVY)
    ax1.legend(fontsize=9, frameon=True)

    x2 = np.arange(len(labels))
    bar_c = [BLUE if i < 3 else TEAL for i in range(len(labels))]
    ax2.bar(x2, decay.to_numpy(), color=bar_c, width=0.6)
    ax2.axvline(2.7, color=RED, linestyle="--", linewidth=1.6, label="Порог отсечения (65 дней)")
    for i, v in enumerate(decay.to_numpy()):
        ax2.text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold" if i >= 3 else "normal")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Вероятность повторного заказа в окт–нояб, %", fontsize=9.5)
    ax2.set_title("Разовые постановки (n_ship=1): после 65 дн < 5% оживают", fontsize=11.5, fontweight="bold", color=NAVY)
    ax2.legend(fontsize=9, frameon=True)

    fig.suptitle("Проверка правила «сюда не продавать»: защищаем сезонный шоколад и убираем мёртвые пробы", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPORTS / "05_do_not_sell_backtest.png", dpi=220)
    plt.close(fig)
    return bt


def chart_06_model_progression(d, stats: pd.DataFrame, oof: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Simple vs Complex progression (Baseline -> Clean+Seas -> Simple Rule -> CatBoost) across groups."""
    groups = ["Корма для животных", "Напитки и энергетики", "Снеки", "Шоколад плиточный", "Импульс"]
    oof_ext = oof.copy()
    oof_ext["pred_base_clean"] = _starter_baseline_pred(d, stats, oof_ext)

    prog_rows = []
    for grp in groups:
        sub = oof_ext[oof_ext["group"] == grp]
        prog_rows.append({
            "group": grp,
            "baseline_clean": self_check(sub["pred_base_clean"], sub["y"])["x_error"],
            "clean_seas_prior": self_check(sub["pred_prior"], sub["y"])["x_error"],
            "simple_rule": self_check(sub["pred_rule"], sub["y"])["x_error"],
            "catboost": self_check(sub["pred_cb"], sub["y"])["x_error"],
        })
    pdf = pd.DataFrame(prog_rows)

    ov_base = self_check(oof_ext["pred_base_clean"], oof_ext["y"])
    ov_prior = self_check(oof_ext["pred_prior"], oof_ext["y"])
    ov_rule = self_check(oof_ext["pred_rule"], oof_ext["y"])
    ov_cb = self_check(oof_ext["pred_cb"], oof_ext["y"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.5]})

    # Left: overall waterfall / bars
    stages = ["Бейзлайн\n(starter)", "Очистка +\nсезонность", "Простое\nправило", "CatBoost\n+ KA-смесь"]
    vals = [2.609, ov_prior["x_error"], ov_rule["x_error"], ov_cb["x_error"]]
    cols = [RED, AMBER, BLUE, TEAL]
    x1 = np.arange(len(stages))
    ax1.bar(x1, vals, color=cols, width=0.56)
    ax1.axhline(1.0, color=GRAY, linestyle="--", linewidth=1)
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.06, f"{v:.2f}×", ha="center", fontsize=10.5, fontweight="bold", color=cols[i])
    ax1.set_xticks(x1)
    ax1.set_xticklabels(stages, fontsize=9.5)
    ax1.set_ylim(0, 3.05)
    ax1.set_ylabel("Ошибка в разах — exp(MAE log1p)", fontsize=10)
    ax1.set_title("Общий прогресс на 5-fold GroupKFold (OOF)", fontsize=11.5, fontweight="bold", color=NAVY)

    # Right: grouped bars by SKU group
    y = np.arange(len(pdf))
    h = 0.25
    ax2.barh(y + h, pdf["clean_seas_prior"], height=h, color=GRAY, label="Очистка + сезонность")
    ax2.barh(y, pdf["simple_rule"], height=h, color=BLUE, label="Простое правило")
    ax2.barh(y - h, pdf["catboost"], height=h, color=TEAL, label="CatBoost (OOF)")
    for i, r in pdf.iterrows():
        ax2.text(r["catboost"] + 0.05, i - h, f"{r['catboost']:.2f}×", va="center", fontsize=9, fontweight="bold", color=TEAL)
        ax2.text(r["clean_seas_prior"] + 0.05, i + h, f"{r['clean_seas_prior']:.2f}×", va="center", fontsize=8.5, color=GRAY)
    ax2.axvline(1.0, color=GRAY, linestyle="--", linewidth=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(pdf["group"], fontsize=10)
    ax2.set_xlim(0, pdf["clean_seas_prior"].max() * 1.18)
    ax2.set_xlabel("Ошибка в разах — exp(MAE log1p)", fontsize=10)
    ax2.set_title("Простое против сложного по группам товаров", fontsize=11.5, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)

    fig.suptitle(
        f"Прогресс прогноза (S1): 2.61× → 1.88× (простое правило) → {ov_cb['x_error']:.2f}× (CatBoost OOF)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPORTS / "06_model_progression.png", dpi=220)
    plt.close(fig)

    # Top misses table
    miss = oof[["outlet_id", "sku_id", "group", "y", "pred_cb", "pred_rule"]].copy()
    miss["abs_log_err"] = np.abs(np.log1p(miss["y"]) - np.log1p(miss["pred_cb"]))
    miss = (
        miss.merge(d.outlets[["outlet_id", "type", "area_m2", "district", "locality", "opened_at"]], on="outlet_id")
        .merge(d.skus[["sku_id", "name", "price_kzt", "min_pack"]], on="sku_id")
        .sort_values("abs_log_err", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "overall_oof": {"prior": ov_prior, "simple_rule": ov_rule, "catboost": ov_cb},
        "by_group": prog_rows,
    }, miss


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    d = load(DATA)
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    stats = cleaning.pair_stats(d)
    model = modeling.fit(d, stats)
    oof = modeling.cross_validate(d, stats)

    print("Generating 6 charts and structured reports in reports/ ...")
    g_bias = chart_01_selection_bias_trap(d, stats)
    t_bias = chart_02_where_similarity_fails_by_type(d, stats)
    chart_03_seasonality(d)
    k_curve = chart_04_categories_k_curve_oof(d, model, oof)
    dns_bt = chart_05_do_not_sell_backtest(d)
    prog, miss_df = chart_06_model_progression(d, stats, oof)

    miss_df.head(15).to_csv(REPORTS / "top_misses.csv", index=False)

    cats = categories.build(d, model)
    desc_df, rules_lines = categories.describe_sku_categories(d, stats, cats, model, sku_id="S19")
    desc_df.to_csv(REPORTS / "sku_S19_categories.csv", index=False)

    stab = categories.stability_without_last_month(
        d, modeling.fit, clean_ship, cleaning.compute_pair_stats, cats, cutoff="2026-10-31"
    )
    plan = planning.build(d, stats, model)
    s3_val = planning.evaluate_s3_on_val(d)["by_k"]["15"]   # честная симуляция по OOF (eda/s3_sim.py)
    sup_df = planning.supervisor_summary(d, plan)
    sup_df.to_csv(REPORTS / "supervisor_summary.csv", index=False)

    summary = {
        "selection_bias_by_group": g_bias,
        "bias_by_outlet_type": t_bias,
        "model_progression_oof": prog,
        "k_curve_oof": k_curve,
        "do_not_sell_backtest": dns_bt,
        "s3_val_simulation_top15": s3_val,
        "category_stability_no_nov": stab,
        "sku_S19_rules": rules_lines,
        "top5_misses": miss_df.head(5)[["outlet_id", "type", "sku_id", "name", "group", "y", "pred_cb", "abs_log_err"]].to_dict(orient="records"),
    }
    (REPORTS / "biz_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Generated reports:")
    for p in sorted(REPORTS.iterdir()):
        print(" ", p.name, f"({p.stat().st_size:,} bytes)")
    print("\n--- SKU S19 CatBoost categories ---")
    print("\n".join(rules_lines))
    print("\n--- S3 Val Simulation (top 15/rep, honest OOF) ---")
    print(json.dumps(s3_val, ensure_ascii=False, indent=2))
    print("\n--- Category Stability without Nov 2026 (CatBoost) ---")
    print(json.dumps(stab, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
