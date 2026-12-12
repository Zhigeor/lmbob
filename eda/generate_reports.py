"""Generate high-resolution charts and structured tables in reports/ for PPTX and method.md.

Owner: PC-2 (biz branch). Re-run after PC-1 merges CatBoost to refresh all model-dependent charts automatically.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import categories, cleaning, modeling, planning
from src.config import DATA, HIST_END
from src.data import load
from src.metrics import self_check

REPORTS = REPO_ROOT / "reports"

# Clean executive styling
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


def chart_01_selection_bias_trap(d, stats: pd.DataFrame, model) -> dict:
    """Main slide: Selection bias (stocked vs val_pairs) and baseline error across 5 SKU groups."""
    stocked = stats[stats["n_ship"] >= 2].copy()
    vp = d.val_pairs.merge(d.skus[["sku_id", "group"]], on="sku_id").copy()
    vp["pred"] = model.predict(vp[["outlet_id", "sku_id"]])

    rows = []
    for grp in d.skus["group"].unique():
        st_g = stocked[stocked["group"] == grp]
        vp_g = vp[vp["group"] == grp]
        n_skus = int((d.skus["group"] == grp).sum())
        pen = len(st_g) / (len(d.outlets) * n_skus) * 100.0
        st_med = float(st_g["q"].median())
        vp_med = float(vp_g["units_per_month"].median())
        ratio = st_med / max(vp_med, 1e-6)
        m = self_check(vp_g["pred"], vp_g["units_per_month"])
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(df))
    h = 0.36

    bars_st = ax1.barh(y + h / 2, df["stocked_median"], height=h, color=GRAY, label="Стоящие пары (медиана q)")
    colors_val = [RED if g == "Корма для животных" else TEAL for g in df["group"]]
    bars_va = ax1.barh(y - h / 2, df["val_median"], height=h, color=colors_val, label="Новые постановки (медиана val)")

    for i, r in df.iterrows():
        is_pet = r["group"] == "Корма для животных"
        badge_color = RED if is_pet else NAVY
        ax1.text(
            r["stocked_median"] + 0.7,
            i,
            f"×{r['bias_ratio']:.1f}  (покрытие {r['penetration_pct']:.0f}%)",
            va="center",
            fontsize=10.5 if is_pet else 9.5,
            fontweight="bold" if is_pet else "normal",
            color=badge_color,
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
        ax2.text(
            r["x_error"] + 0.08,
            i,
            f"{r['x_error']:.2f}×",
            va="center",
            fontsize=10.5 if r["group"] == "Корма для животных" else 9.5,
            fontweight="bold" if r["group"] == "Корма для животных" else "normal",
            color=RED if r["group"] == "Корма для животных" else NAVY,
        )
    ax2.axvline(1.0, color=GRAY, linestyle="--", linewidth=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.set_xlim(0, df["x_error"].max() * 1.22)
    ax2.set_xlabel("Ошибка прогноза в разах — exp(MAE log1p)", fontsize=10)
    ax2.set_title("Ошибка идеи «похожие точки» (меньше = лучше)", fontsize=12, fontweight="bold", color=NAVY)

    fig.suptitle(
        "Главная ловушка кейса: в Кормах покрытие 12% → стоящие точки продают почти в 8× больше новых",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = REPORTS / "01_selection_bias_trap.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return df.to_dict(orient="records")


def chart_02_where_similarity_fails_by_type(d, model) -> dict:
    """Outlet-type bias (pred/fact) + Group x Outlet Type error heatmap."""
    vp = (
        d.val_pairs.merge(d.skus[["sku_id", "group"]], on="sku_id")
        .merge(d.outlets[["outlet_id", "type"]], on="outlet_id")
        .copy()
    )
    vp["pred"] = model.predict(vp[["outlet_id", "sku_id"]])

    type_rows = []
    for t, g in vp.groupby("type"):
        m = self_check(g["pred"], g["units_per_month"])
        m["type"] = t
        m["n"] = int(len(g))
        type_rows.append(m)
    tdf = pd.DataFrame(type_rows).sort_values("pred_over_fact", ascending=True).reset_index(drop=True)

    # Heatmap: Group x Outlet Type x_error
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
        ax1.text(r["pred_over_fact"] + 0.05, i, lbl, va="center", fontsize=9.5, fontweight="bold" if (r["pred_over_fact"] > 1.8 or r["pred_over_fact"] < 0.8) else "normal")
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
        "Где идея «похожих точек» ломается: кафе/киоски завышены в 2.4×, сети занижены в 2×, корма проваливаются везде",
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

    # Highlight Jan-Feb target seasonality window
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


def chart_04_categories_k_curve(d, stats: pd.DataFrame, model) -> list[dict]:
    """S2 proxy curve for K = 3, 4, 5, 6 categories."""
    kdf = categories.evaluate_k_curve(d, stats, model, ks=(3, 4, 5, 6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for method, label, col, marker in [
        ("1d_l1_log_pred", "1D L1-разбиение log1p(pred)", NAVY, "o"),
        ("business_tree", "Дерево по бизнес-признакам", TEAL, "s"),
    ]:
        sub = kdf[kdf["method"] == method].sort_values("k")
        ax1.plot(sub["k"], sub["s2_insample_x_error"], marker=marker, linewidth=2.4, color=col, label=label)
        ax2.plot(sub["k"], sub["s2_oof_x_error"], marker=marker, linewidth=2.4, color=col, label=label)

    base = kdf[kdf["method"] == "baseline_type"].iloc[0]
    ax1.axhline(base["s2_insample_x_error"], color=RED, linestyle="--", linewidth=1.3, label=f"Бейзлайн типы ({base['s2_insample_x_error']:.3f}×)")
    ax2.axhline(base["s2_oof_x_error"], color=RED, linestyle="--", linewidth=1.3, label=f"Бейзлайн типы ({base['s2_oof_x_error']:.3f}×)")

    for ax, title in [
        (ax1, "S2 прокси: медиана потенциала категории (in-sample)"),
        (ax2, "S2 прокси: честный 5-fold GroupKFold (OOF)"),
    ]:
        ax.set_xticks([3, 4, 5, 6])
        ax.set_xlabel("Число категорий K (плюс отдельная категория KA)", fontsize=10)
        ax.set_ylabel("Ошибка в разах — exp(MAE log1p)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
        ax.legend(fontsize=9, frameon=True)

    fig.suptitle("Выбор числа категорий (K = 3..6): точность однородности внутри категорий", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPORTS / "04_categories_k_curve.png", dpi=220)
    plt.close(fig)
    return kdf.to_dict(orient="records")


def chart_05_do_not_sell_backtest(d) -> dict:
    """Backtest comparison: Starter 10w vs Rhythm+Seasonal do_not_sell + n_ship=1 decay curve."""
    bt = planning.backtest_do_not_sell(d, cutoff="2026-09-29")

    # Compute n_ship == 1 reorder rate by days_since_last bucket for right panel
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


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    d = load(DATA)
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    stats = cleaning.pair_stats(d)
    model = modeling.fit(d, stats)

    print("Generating charts in reports/ ...")
    g_bias = chart_01_selection_bias_trap(d, stats, model)
    t_bias = chart_02_where_similarity_fails_by_type(d, model)
    seas = chart_03_seasonality(d)
    k_curve = chart_04_categories_k_curve(d, stats, model)
    dns_bt = chart_05_do_not_sell_backtest(d)

    cats = categories.build(d, model)
    desc_df, rules_lines = categories.describe_sku_categories(d, stats, cats, model, sku_id="S19")
    desc_df.to_csv(REPORTS / "sku_S19_categories.csv", index=False)

    stab = categories.stability_without_last_month(
        d, modeling.fit, clean_ship, cleaning.compute_pair_stats, cats, cutoff="2026-10-31"
    )
    plan = planning.build(d, stats, model)
    s3_val = planning.evaluate_s3_on_val(d, model)
    sup_df = planning.supervisor_summary(d, plan)
    sup_df.to_csv(REPORTS / "supervisor_summary.csv", index=False)

    summary = {
        "selection_bias_by_group": g_bias,
        "bias_by_outlet_type": t_bias,
        "k_curve": k_curve,
        "do_not_sell_backtest": dns_bt,
        "s3_val_simulation": s3_val,
        "category_stability_no_nov": stab,
        "sku_S19_rules": rules_lines,
    }
    (REPORTS / "biz_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Generated reports:")
    for p in sorted(REPORTS.iterdir()):
        print(" ", p.name, f"({p.stat().st_size:,} bytes)")
    print("\n--- Updated do_not_sell backtest ---")
    print(json.dumps(dns_bt, ensure_ascii=False, indent=2))
    print("\n--- Category stability without Nov 2026 ---")
    print(json.dumps(stab, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
