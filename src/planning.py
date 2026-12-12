"""План для ТП: current / new / do_not_sell. Владелец: ПК-2.

КОНТРАКТ: build(d, stats, model) -> DataFrame[rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason]
- new: <= MAX_NEW на ТП (NEW_LIMIT_BY), ранжирование по месячной пользе S3 (правило организаторов):
      EV = price * E[y * 1(2y >= min_pack)] - P(2y < min_pack) * min_pack * price      (берём только EV > 0).
  E[y * 1(успех)] — по сетке калиброванных квантилей (predict_quantiles), отмасштабированной к калиброванному
  среднему (predict_risk.mean); выбор метода — честная симуляция на OOF (eda/s3_sim.py -> reports/s3_sim.json).
  Откаты: predict_risk -> predict_quantiles -> изотоника по val_pairs; без сетки квантилей — mean * (1 - p_fail).
- do_not_sell: стоящие «мёртвые» пары по индивидуальному ритму заказов (бэктест на срезе 2026-09-29)
  + белые пятна с калиброванным риском провала p_fail >= WHITE_DNS_P_FAIL (порог подобран по OOF).
- current: активные стоящие пары (без пересечения с мёртвыми do_not_sell).
- units / amount_kzt / kg — за месяц; amount_kzt = units * price_kzt, kg = units * weight_kg (точно, без округления).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import cleaning, modeling
from .config import ARTIFACTS, MAX_NEW_PER_REP, SEED
from .data import Data, all_pairs

# Лимит new. README кейса: «не больше 15 new на ТП». Если организаторы уточнят «на точку» —
# поменять ОДНУ константу на "outlet_id" (validate.py проверяет по ней же).
NEW_LIMIT_BY = "rep_id"
MAX_NEW = MAX_NEW_PER_REP

# Как считать E[y * 1(2y >= min_pack)]: mean_minus_fail | grid_scaled | grid | mean_x_success.
# OOF (reports/s3_sim.json, модель 0.4797): mean_minus_fail — сумма 23 734 шт против факта 23 403 (+1.4%); S3 на
# топ-15/ТП в пределах шума с grid_scaled (+5.5% к факту) и mean*(1-p_fail) (занижает на 12%); grid без масштаба +33%.
EV_METHOD = "mean_minus_fail"
N_FINE = 200                     # точек по alpha для интеграла по квантильной функции

# do_not_sell для белых пятен: порог калиброванного P(2y < min_pack). Точность на OOF — reports/s3_sim.json.
WHITE_DNS_P_FAIL = 0.90
MAX_WHITE_DNS_PER_REP = 10

# Точность правила по стоящим парам на бэктесте: доля помеченных пар, не взявших ни одной партии за следующие
# 2 месяца. Срез 2026-09-29: 95.3% (3 787 пар); срезы 05-31 / 07-31 / 08-31: 95.0% / 98.4% / 97.0%.
# Пересчёт: python eda/s3_sim.py -> reports/s3_sim.json["do_not_sell_backtest"]. В reason — одна цифра (без
# дробления по подправилам: у «repeat»/«long» на бэктесте всего 11–23 пары — слишком мало для своей цифры).
DEAD_RULE_PRECISION = 0.95
DEAD_TRIAL_DAYS = 90
DNS_BACKTEST_CUTOFFS = ("2026-05-31", "2026-07-31", "2026-08-31", "2026-09-29")


# ---------------------------------------------------------------- кандидаты и риск
def candidates(d: Data, stats: pd.DataFrame) -> pd.DataFrame:
    """Белые пятна, которые засчитываются в S3: товар не отгружался в точку за 12 мес и пары нет в val_pairs.

    Точка своего ТП — по построению (rep_id берём из outlets). Пары test_pairs разрешены.
    """
    pairs = all_pairs(d)
    have = set(zip(stats["outlet_id"], stats["sku_id"]))
    val = set(zip(d.val_pairs["outlet_id"], d.val_pairs["sku_id"]))
    keep = [(a, b) not in have and (a, b) not in val for a, b in zip(pairs["outlet_id"], pairs["sku_id"])]
    return pairs[keep].reset_index(drop=True)


def _alpha_columns(q_df) -> tuple[np.ndarray, list] | tuple[None, None]:
    """Разобрать колонки квантилей (0.025, 'q0.5', 'p50' ...) -> (alphas по возрастанию, колонки)."""
    if isinstance(q_df, dict):
        q_df = pd.DataFrame(q_df)
    if not isinstance(q_df, pd.DataFrame):
        return None, None
    parsed: list[tuple[float, object]] = []
    for col in q_df.columns:
        try:
            a = float(col)
        except (TypeError, ValueError):
            try:
                a = float(str(col).lower().lstrip("qp_"))
            except ValueError:
                continue
        if a > 1.0:
            a /= 100.0
        if 0.0 < a < 1.0:
            parsed.append((a, col))
    if len(parsed) < 2:
        return None, None
    parsed.sort(key=lambda x: x[0])
    return np.array([p[0] for p in parsed]), [p[1] for p in parsed]


def fine_quantiles(q_units: np.ndarray, alphas: np.ndarray, n_fine: int = N_FINE) -> np.ndarray:
    """Квантильная функция на сетке alpha_j = (j + 0.5) / n_fine.

    Интерполяция в log1p-пространстве (так устроены квантили модели и p_fail в modeling.risk_table);
    хвосты за крайними уровнями — крайним квантилем (как в modeling.risk_table).
    """
    a = np.asarray(alphas, float)
    ql = np.maximum.accumulate(np.log1p(np.clip(np.asarray(q_units, float), 0.0, None)), axis=1)
    af = np.clip((np.arange(n_fine) + 0.5) / n_fine, a[0], a[-1])
    idx = np.clip(np.searchsorted(a, af, side="right") - 1, 0, len(a) - 2)
    w = (af - a[idx]) / (a[idx + 1] - a[idx])
    return np.expm1(ql[:, idx] * (1.0 - w) + ql[:, idx + 1] * w)


def success_units(
    mean: np.ndarray,
    p_fail: np.ndarray,
    min_pack: np.ndarray,
    q_units: np.ndarray | None = None,
    alphas: np.ndarray | None = None,
    method: str = EV_METHOD,
) -> np.ndarray:
    """E[y * 1(2y >= min_pack)], шт/мес: средние продажи, которые засчитываются в S3 (провалы дают 0 выручки)."""
    mean = np.clip(np.asarray(mean, float), 0.0, None)
    p_fail = np.clip(np.asarray(p_fail, float), 0.0, 1.0)
    if q_units is None or alphas is None or method == "mean_x_success":
        return mean * (1.0 - p_fail)
    mp = np.asarray(min_pack, float)
    out = np.empty(len(mean), dtype=float)
    step = 20000                                    # по кускам: 76k x 200 float — без лишней памяти
    for s in range(0, len(mean), step):
        qf = fine_quantiles(q_units[s:s + step], alphas)
        ok = 2.0 * qf >= mp[s:s + step, None]
        succ = (qf * ok).mean(axis=1)
        if method == "grid":
            out[s:s + step] = succ
        elif method == "mean_minus_fail":
            out[s:s + step] = np.clip(mean[s:s + step] - (qf * ~ok).mean(axis=1), 0.0, None)
        elif method == "grid_scaled":
            gm = qf.mean(axis=1)
            share = np.divide(succ, gm, out=np.zeros_like(succ), where=gm > 0)
            out[s:s + step] = mean[s:s + step] * share
        else:
            raise ValueError(f"неизвестный EV_METHOD: {method}")
    return out


def ev_month(price: np.ndarray, min_pack: np.ndarray, succ_u: np.ndarray, p_fail: np.ndarray) -> np.ndarray:
    """Ожидаемый вклад строки new в S3, ₸: выручка за месяц при успехе минус стоимость партии при провале."""
    price = np.asarray(price, float)
    return price * np.asarray(succ_u, float) - np.asarray(p_fail, float) * np.asarray(min_pack, float) * price


def ev_old_2m(price, min_pack, mean, p_fail) -> np.ndarray:
    """Старое (неверное) правило: 2 * E[y] * price - P(fail) * min_pack * price. Только для сравнения."""
    price = np.asarray(price, float)
    return 2.0 * np.asarray(mean, float) * price - np.asarray(p_fail, float) * np.asarray(min_pack, float) * price


def s3_realized(y: np.ndarray, price: np.ndarray, min_pack: np.ndarray) -> np.ndarray:
    """Настоящий вклад строки new в S3 по факту y (правило организаторов)."""
    y, price, mp = (np.asarray(v, float) for v in (y, price, min_pack))
    return np.where(2.0 * y >= mp, y * price, -mp * price)


def select_new(df: pd.DataFrame, score: str, k: int = MAX_NEW, by: str = NEW_LIMIT_BY,
               positive_only: bool = True) -> pd.DataFrame:
    """Отбор new: score > 0 (если positive_only), топ-k по score в каждой группе `by`. Детерминированно."""
    src = df[df[score] > 0.0] if positive_only else df
    src = src.sort_values([score, "outlet_id", "sku_id"], ascending=[False, True, True], kind="mergesort")
    return src.groupby(by, sort=False).head(k)


def _isotonic_fail_prob(d: Data, stats: pd.DataFrame, model, preds: np.ndarray, min_pack: np.ndarray) -> np.ndarray:
    """Последний откат: P(2y < min_pack) изотоникой по марже log1p(2*pred) - log1p(min_pack) на val_pairs."""
    vp = d.val_pairs[["outlet_id", "sku_id", "units_per_month"]].merge(
        d.skus[["sku_id", "min_pack"]], on="sku_id", how="left"
    )
    oof_pred = getattr(model, "oof_val_pred", None)
    if oof_pred is not None and len(oof_pred) == len(vp):
        val_pred = np.clip(np.asarray(oof_pred, dtype=float), 0.0, None)
    else:   # в выборке: оптимистично, но это аварийный путь
        val_pred = np.clip(np.asarray(model.predict(vp[["outlet_id", "sku_id"]]), dtype=float), 0.0, None)
    mp_v = vp["min_pack"].to_numpy(dtype=float)
    val_margin = np.log1p(2.0 * val_pred) - np.log1p(mp_v)
    val_fail = (2.0 * vp["units_per_month"].to_numpy(dtype=float) < mp_v).astype(float)
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, increasing=False, out_of_bounds="clip")
    iso.fit(val_margin, val_fail)
    cand_margin = np.log1p(2.0 * np.clip(preds, 0.0, None)) - np.log1p(np.asarray(min_pack, float))
    return np.clip(iso.predict(cand_margin), 0.02, 0.98)


def _p_fail_from_grid(q_units: np.ndarray, alphas: np.ndarray, min_pack: np.ndarray) -> np.ndarray:
    """P(2y < min_pack) по сетке квантилей: интерполяция порога min_pack/2 в log1p-пространстве."""
    ql = np.maximum.accumulate(np.log1p(np.clip(q_units, 0.0, None)), axis=1)
    thr = np.log1p(np.asarray(min_pack, float) / 2.0)
    grid = np.r_[0.0, alphas, 1.0]
    return np.clip([np.interp(t, np.r_[r[0] - 1e-9, r, r[-1] + 1e-9], grid) for t, r in zip(thr, ql)], 0.0, 1.0)


def risk_bundle(d: Data, stats: pd.DataFrame, model, pairs: pd.DataFrame, min_pack: np.ndarray) -> dict:
    """Всё для EV: point (медиана), mean, p_fail, lo85, hi85, q_units (сетка квантилей или None), alphas, source.

    Порядок: predict_risk (+ predict_quantiles для сетки) -> только predict_quantiles -> изотоника.
    Любой сбой метода модели не роняет план — переходим к следующему источнику.
    """
    point = np.clip(np.asarray(model.predict(pairs), dtype=float), 0.0, None)
    n = len(pairs)

    q_units, alphas = None, None
    if callable(getattr(model, "predict_quantiles", None)):
        try:
            q_df = model.predict_quantiles(pairs)
            a, cols = _alpha_columns(q_df)
            if a is not None and len(q_df) == n:
                q_units, alphas = np.clip(pd.DataFrame(q_df)[cols].to_numpy(dtype=float), 0.0, None), a
        except Exception:
            q_units, alphas = None, None

    if callable(getattr(model, "predict_risk", None)):
        try:
            r = model.predict_risk(pairs)
            if len(r) == n and {"mean", "p_fail", "lo85", "hi85"} <= set(r.columns):
                return {
                    "point": point,
                    "mean": np.clip(r["mean"].to_numpy(dtype=float), 0.0, None),
                    "p_fail": np.clip(r["p_fail"].to_numpy(dtype=float), 0.0, 1.0),
                    "lo85": np.clip(r["lo85"].to_numpy(dtype=float), 0.0, None),
                    "hi85": np.clip(r["hi85"].to_numpy(dtype=float), 0.0, None),
                    "q_units": q_units, "alphas": alphas, "source": "predict_risk",
                }
        except Exception:
            pass

    mean = point
    if callable(getattr(model, "predict_mean", None)):
        try:
            m = np.asarray(model.predict_mean(pairs), dtype=float)
            if len(m) == n and np.isfinite(m).all():
                mean = np.clip(m, 0.0, None)
        except Exception:
            pass
    if q_units is not None:
        lo85 = np.array([np.interp(0.075, alphas, r) for r in q_units])
        hi85 = np.array([np.interp(0.925, alphas, r) for r in q_units])
        return {"point": point, "mean": mean, "p_fail": _p_fail_from_grid(q_units, alphas, min_pack),
                "lo85": lo85, "hi85": hi85, "q_units": q_units, "alphas": alphas, "source": "predict_quantiles"}

    return {
        "point": point, "mean": mean,
        "p_fail": _isotonic_fail_prob(d, stats, model, point, min_pack),
        "lo85": np.clip(np.expm1(np.log1p(point) - 0.70), 0.0, None),
        "hi85": np.clip(np.expm1(np.log1p(point) + 0.70), 0.0, None),
        "q_units": None, "alphas": None, "source": "isotonic",
    }


# ---------------------------------------------------------------- do_not_sell по стоящим парам
def _fmt_num(x: float) -> str:
    """Format unit count cleanly: integer if >= 10 or close to int, else 1 decimal."""
    if x >= 9.95 or abs(x - round(x)) < 0.05:
        return f"{round(x):.0f}"
    return f"{x:.1f}"


def _fmt_kzt(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def dead_rule_masks(stats: pd.DataFrame) -> dict[str, np.ndarray]:
    """Подправила «товар стоит, но не продаётся» по индивидуальному ритму (защита сезонного шоколада)."""
    n_ship = stats["n_ship"].to_numpy()
    days_last = stats["days_since_last"].to_numpy()
    gap_ratio = stats["gap_ratio"].fillna(0.0).to_numpy()
    is_choc = (stats["group"] == "Шоколад плиточный").to_numpy()
    # 90 дн (было 65): на 4 срезах бэктеста точность 95.0–98.4% против 94.2–97.2%, строк на ~12% меньше
    trial = (n_ship == 1) & (days_last >= DEAD_TRIAL_DAYS)
    repeat = (n_ship >= 2) & (n_ship <= 3) & (~is_choc) & (days_last >= 75) & (gap_ratio >= 2.5)
    long = ((n_ship >= 2) & (~is_choc) & (days_last >= 120) & (gap_ratio >= 4.0)) | (
        (n_ship >= 2) & is_choc & (days_last >= 240))
    long = long & ~trial
    return {"trial": trial, "long": long, "repeat": repeat & ~trial & ~long}


def flag_dead_existing(stats: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Мёртвые стоящие пары и фраза для ТП (с точностью подправила на бэктесте)."""
    masks = dead_rule_masks(stats)
    days_last = stats["days_since_last"].to_numpy()
    gap_ratio = stats["gap_ratio"].fillna(0.0).to_numpy()
    med_gap = stats["med_gap_days"].fillna(0.0).to_numpy()
    is_dead = masks["trial"] | masks["repeat"] | masks["long"]

    reasons = np.full(len(stats), "", dtype=object)
    for idx in np.where(is_dead)[0]:
        if masks["trial"][idx]:
            txt = f"1 пробная отгрузка {int(days_last[idx])} дн назад, повтора нет"
        elif masks["long"][idx]:
            txt = f"нет заказов {int(days_last[idx])} дн (пропустил цикл/сезон; ритм {med_gap[idx]:.0f} дн)"
        else:
            txt = f"пауза {int(days_last[idx])} дн при ритме {med_gap[idx]:.0f} дн ({gap_ratio[idx]:.1f}× цикла)"
        reasons[idx] = f"риск провала {DEAD_RULE_PRECISION:.0%} (бэктест): {txt}"
    return pd.Series(is_dead, index=stats.index), pd.Series(reasons, index=stats.index)


# ---------------------------------------------------------------- план
def build(d: Data, stats: pd.DataFrame, model) -> pd.DataFrame:
    """КОНТРАКТ для solve.py: build(d, stats, model) -> DataFrame[rep_id, outlet_id, sku_id, action, units, amount_kzt, kg, reason]."""
    sk = d.skus[["sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"]]
    o = d.outlets[["outlet_id", "rep_id", "type", "district", "is_key_account"]]

    out_grp_n = stats.groupby(["outlet_id", "group"])["sku_id"].nunique().rename("grp_skus").reset_index()
    out_tot_q = stats.groupby("outlet_id")["q"].sum().rename("outlet_tot_q")

    # 1. Мёртвые стоящие пары -> do_not_sell (и не попадают в current: у ТП нет противоречивых сигналов)
    is_dead_mask, dead_reason = flag_dead_existing(stats)
    dns_existing = stats.loc[is_dead_mask, ["outlet_id", "sku_id"]].copy()
    dns_existing["units"] = 0.0
    dns_existing["action"] = "do_not_sell"
    dns_existing["reason"] = dead_reason.loc[is_dead_mask].to_numpy()

    # 2. Текущие активные пары
    cur_src = stats.loc[(stats["q"] > 0) & (~is_dead_mask)].copy()
    cur_reasons = []
    for n_sh, mg, dl in zip(cur_src["n_ship"], cur_src["med_gap_days"], cur_src["days_since_last"]):
        if n_sh >= 2 and pd.notna(mg):
            cur_reasons.append(f"регулярно раз в {mg:.0f} дн ({int(n_sh)} отгрузок)")
        else:
            cur_reasons.append(f"недавняя постановка ({int(dl)} дн назад), ждём повтор")
    cur = cur_src[["outlet_id", "sku_id", "q"]].rename(columns={"q": "units"}).copy()
    cur["action"] = "current"
    cur["reason"] = cur_reasons

    # 3. Новые постановки: EV = price * E[y * 1(2y >= min_pack)] - P(fail) * min_pack * price (за месяц)
    white = candidates(d, stats)
    white = white.merge(o, on="outlet_id", how="left").merge(sk, on="sku_id", how="left")
    mp = white["min_pack"].to_numpy(dtype=float)
    rb = risk_bundle(d, stats, model, white[["outlet_id", "sku_id"]], mp)
    white["units"] = rb["point"]
    white["mean_units"] = rb["mean"]
    white["p_fail"] = rb["p_fail"]
    white["lo85"] = rb["lo85"]
    white["hi85"] = rb["hi85"]
    white["succ_units"] = success_units(rb["mean"], rb["p_fail"], mp, rb["q_units"], rb["alphas"])
    white["ev"] = ev_month(white["price_kzt"], mp, white["succ_units"], white["p_fail"])
    white = white.merge(out_grp_n, on=["outlet_id", "group"], how="left")
    white["grp_skus"] = white["grp_skus"].fillna(0).astype(int)
    white["outlet_tot_q"] = white["outlet_id"].map(out_tot_q).fillna(0.0)

    new_sel = select_new(white, "ev").copy()
    new_reasons = []
    for row in new_sel.itertuples(index=False):
        if row.grp_skus > 0:
            ctx = f"{row.type}, берёт {row.grp_skus} SKU «{row.group}»"
        else:
            ctx = f"{row.type}, оборот точки {row.outlet_tot_q:.0f} шт/мес"
        new_reasons.append(
            f"{_fmt_num(row.units)} шт/мес ({_fmt_num(row.lo85)}–{_fmt_num(row.hi85)} с вероятностью 85%), "
            f"ожидаемо ~{_fmt_kzt(row.ev)} ₸/мес с учётом риска {row.p_fail:.0%} не продать партию; {ctx}"
        )
    new = new_sel[["outlet_id", "sku_id", "units"]].copy()
    new["action"] = "new"
    new["reason"] = new_reasons

    # 4. Белые пятна, куда ставить не стоит: калиброванный риск провала >= WHITE_DNS_P_FAIL
    chosen_new = set(zip(new["outlet_id"], new["sku_id"]))
    not_new = np.array([(a, b) not in chosen_new for a, b in zip(white["outlet_id"], white["sku_id"])], dtype=bool)
    risky_white = white[(white["ev"] < 0.0) & (white["p_fail"] >= WHITE_DNS_P_FAIL) & not_new].copy()
    risky_white["penalty_risk"] = risky_white["p_fail"] * risky_white["min_pack"] * risky_white["price_kzt"]
    risky_sel = (
        risky_white.sort_values(["penalty_risk", "outlet_id", "sku_id"], ascending=[False, True, True], kind="mergesort")
        .groupby("rep_id", sort=False)
        .head(MAX_WHITE_DNS_PER_REP)
    )
    white_dns_reasons = [
        f"риск провала {r.p_fail:.0%}: {_fmt_num(r.units)} шт/мес ({_fmt_num(r.lo85)}–{_fmt_num(r.hi85)}, 85%) — "
        f"за 2 мес не продаст партию {int(r.min_pack)} шт, заморозит {_fmt_kzt(r.min_pack * r.price_kzt)} ₸ ({r.type})"
        for r in risky_sel.itertuples(index=False)
    ]
    dns_white = risky_sel[["outlet_id", "sku_id"]].copy()
    dns_white["units"] = 0.0
    dns_white["action"] = "do_not_sell"
    dns_white["reason"] = white_dns_reasons

    plan = pd.concat([cur, new, dns_existing, dns_white], ignore_index=True)
    plan = plan.merge(d.outlets[["outlet_id", "rep_id"]], on="outlet_id", how="left").merge(
        d.skus[["sku_id", "price_kzt", "weight_kg"]], on="sku_id", how="left"
    )
    # Месячные значения; суммы выводятся из уже округлённых units, поэтому равенства точные:
    # units (0.1 шт) * price (целые ₸) -> 0.1 ₸;  units (0.1) * weight (0.001 кг) -> 0.0001 кг.
    plan["units"] = plan["units"].round(1)
    plan["amount_kzt"] = (plan["units"] * plan["price_kzt"]).round(2)
    plan["kg"] = (plan["units"] * plan["weight_kg"]).round(4)
    return plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]


# ---------------------------------------------------------------- честные проверки
def backtest_do_not_sell(d: Data, cutoff: str = "2026-09-29", months: int = 2) -> dict:
    """Бэктест правила по стоящим парам: срез cutoff, «факт» — была ли отгрузка за следующие `months` месяца.

    precision = доля помеченных пар без единой отгрузки в окне (любая отгрузка >= min_pack, т.е. «не продала
    партию»); это то, что жюри меряет для do_not_sell. Плюс полнота и сравнение с правилом стартера (> 10 нед).
    """
    clean_ship, _ = cleaning.clean_shipments(d.ship, d.skus)
    past = clean_ship[clean_ship["date"] <= cutoff].copy()
    end = (pd.Timestamp(cutoff) + pd.DateOffset(months=months)).strftime("%Y-%m-%d")
    fut = clean_ship[(clean_ship["date"] > cutoff) & (clean_ship["date"] <= end)
                     & (clean_ship["doc_type"] == "отгрузка")].copy()
    fut_units = fut.groupby(["outlet_id", "sku_id"])["units"].sum()

    st = cleaning.compute_pair_stats(past, d.skus, d.outlets, hist_end=cutoff).pair_stats.copy()
    fu = fut_units.reindex(pd.MultiIndex.from_frame(st[["outlet_id", "sku_id"]])).fillna(0.0).to_numpy()
    st["reordered"] = fu > 0
    st["sold_pack"] = fu >= st["min_pack"].to_numpy()
    total_dead = int((~st["reordered"]).sum())
    masks = dead_rule_masks(st)

    def _stat(mask) -> dict:
        mask = np.asarray(mask, dtype=bool)
        sub = st[mask]
        choc = sub["group"] == "Шоколад плиточный"
        return {
            "flagged": int(len(sub)),
            "precision_no_pack_2m": round(float((~sub["sold_pack"]).mean()), 4) if len(sub) else 0.0,
            "false_positive_rate_pct": round(float(sub["reordered"].mean() * 100), 2) if len(sub) else 0.0,
            "dead_recall_pct": round(float((~sub["reordered"]).sum() / max(total_dead, 1) * 100), 2),
            "choc_flagged": int(choc.sum()),
            "choc_fp_pct": round(float(sub.loc[choc, "reordered"].mean() * 100), 2) if choc.any() else 0.0,
        }

    ours = masks["trial"] | masks["repeat"] | masks["long"]
    return {
        "cutoff": cutoff,
        "window_end": end,
        "total_pairs": int(len(st)),
        "total_dead_oct_nov": total_dead,
        "starter_10w": _stat(st["days_since_last"] > 70),
        "rhythm_seasonal": _stat(ours),
        "by_subrule": {k: _stat(m) for k, m in masks.items()},
    }


def oof_risk_crosshalf(oof: pd.DataFrame) -> dict:
    """Калиброванные (как в модели) mean, p_fail, lo85, hi85 и сетка квантилей для OOF-строк — честно.

    oof_val.csv содержит СЫРЫЕ r_* (по ним учится калибровка). Калибровку учим на половине точек
    и применяем к другой половине (и наоборот) — как experiments/run_cv.calibrated_report (тот же сид).
    """
    alphas = np.asarray(modeling.ALPHAS, float)
    outl = np.array(sorted(oof["outlet_id"].unique()))
    np.random.RandomState(SEED).shuffle(outl)
    half = oof["outlet_id"].isin(set(outl[: len(outl) // 2])).to_numpy()
    n = len(oof)
    res = {"mean": np.zeros(n), "p_fail": np.zeros(n), "lo85": np.zeros(n), "hi85": np.zeros(n),
           "q_units": np.zeros((n, len(alphas)))}
    for tr in (half, ~half):
        a, b = oof[tr], oof[~tr]
        mu_a = np.log1p(a["pred_cb"])
        sp_a = np.maximum(np.log1p(a["r_hi85"]) - np.log1p(a["r_lo85"]), 0.05)
        cal = {"z": np.quantile((np.log1p(a["y"]) - mu_a) / sp_a, alphas),
               "k_mean": (a.groupby("group")["y"].sum() / a.groupby("group")["pred_cb"].sum()).to_dict(),
               "k_mean_all": a["y"].sum() / a["pred_cb"].sum()}
        mu = np.log1p(b["pred_cb"]).to_numpy()
        sp = np.maximum(np.log1p(b["r_hi85"]) - np.log1p(b["r_lo85"]), 0.05).to_numpy()
        qlog = mu[:, None] + sp[:, None] * np.asarray(cal["z"])[None, :]
        rt = modeling.risk_table(qlog, b["min_pack"].to_numpy(),
                                 modeling.calibrate_mean(mu, b["group"].to_numpy(), cal))
        idx = np.where(~tr)[0]
        for k in ("mean", "p_fail", "lo85", "hi85"):
            res[k][idx] = rt[k].to_numpy()
        res["q_units"][idx] = np.clip(np.expm1(qlog), 0.0, None)
    res["alphas"] = alphas
    return res


def _sum_s3(sel: pd.DataFrame) -> dict:
    return {
        "n": int(len(sel)),
        "s3_kzt": round(float(sel["s3_true"].sum()), 0),
        "fail_rate": round(float(sel["is_fail"].mean()), 4) if len(sel) else 0.0,
        "revenue_kzt": round(float(sel.loc[sel["is_fail"] == 0, "s3_true"].sum()), 0),
        "penalty_kzt": round(float(-sel.loc[sel["is_fail"] == 1, "s3_true"].sum()), 0),
    }


def _matched_top(df: pd.DataFrame, score: str, quota: pd.Series) -> pd.DataFrame:
    """В каждой группе NEW_LIMIT_BY — ровно quota[группа] лучших по score (без фильтра score > 0)."""
    s = df.sort_values([score, "outlet_id", "sku_id"], ascending=[False, True, True], kind="mergesort")
    s = s.assign(_rk=s.groupby(NEW_LIMIT_BY, sort=False).cumcount())
    return s[s["_rk"] < s[NEW_LIMIT_BY].map(quota).fillna(0).to_numpy()]


def evaluate_s3_on_val(d: Data, oof_path: str | Path | None = None, ks: tuple[int, ...] = (5, 10, 15),
                       n_random: int = 50) -> dict:
    """Честная симуляция S3 на val_pairs по OOF-прогнозам (5-fold GroupKFold по точкам, 5 сидов).

    Ранжирование — той же функцией EV, что в build(). Факт — y из val_pairs, правило S3 организаторов.
    Точки val_pairs принадлежат ТП (outlets.rep_id): отбор топ-k на ТП ровно как в плане.
    Сравнение: (а) старое 2*mean, (б) новое EV, (в) по объёму прогноза, (г) по приору / случайно, (д) оракул.
    """
    oof = pd.read_csv(Path(oof_path) if oof_path is not None else ARTIFACTS / "oof_val.csv")
    oof = oof.merge(d.outlets[["outlet_id", "rep_id"]], on="outlet_id", how="left")
    rk = oof_risk_crosshalf(oof)
    price, mp, y = (oof[c].to_numpy(dtype=float) for c in ("price_kzt", "min_pack", "y"))
    oof["mean_cal"], oof["p_fail_cal"] = rk["mean"], rk["p_fail"]
    oof["s3_true"] = s3_realized(y, price, mp)
    oof["is_fail"] = (2.0 * y < mp).astype(int)
    oof["succ_true"] = np.where(oof["is_fail"] == 0, y, 0.0)

    succ = {m: success_units(rk["mean"], rk["p_fail"], mp, rk["q_units"], rk["alphas"], method=m)
            for m in ("grid_scaled", "grid", "mean_minus_fail", "mean_x_success")}
    for m, su in succ.items():
        oof[f"ev_{m}"] = ev_month(price, mp, su, rk["p_fail"])
    oof["ev_old"] = ev_old_2m(price, mp, rk["mean"], rk["p_fail"])
    oof["ev_new"] = oof[f"ev_{EV_METHOD}"]
    oof["vol_pred"] = oof["pred_cb"] * price          # «по объёму прогноза», ₸/мес
    oof["vol_prior"] = oof["pred_prior"] * price      # приор «как продаётся там, где стоит»
    oof["oracle"] = oof["s3_true"]

    fail = oof["is_fail"].to_numpy()
    calib = {
        "succ_units_sum_fact": round(float(oof["succ_true"].sum()), 1),
        **{f"succ_units_sum_{m}": round(float(su.sum()), 1) for m, su in succ.items()},
        "mean_sum": round(float(rk["mean"].sum()), 1), "y_sum": round(float(y.sum()), 1),
        "brier_p_fail_cal": round(float(((rk["p_fail"] - fail) ** 2).mean()), 4),
        "brier_const": round(float(((fail.mean() - fail) ** 2).mean()), 4),
        "corr_ev_new_vs_s3_true": round(float(np.corrcoef(oof["ev_new"], oof["s3_true"])[0, 1]), 4),
        "corr_ev_old_vs_s3_true": round(float(np.corrcoef(oof["ev_old"], oof["s3_true"])[0, 1]), 4),
    }

    out: dict = {
        "source": "OOF val_pairs (5-fold GroupKFold по outlet_id, 5 сидов), калибровка cross-half по точкам",
        "s3_rule": "успех 2y >= min_pack: +y*price (за месяц); провал: -min_pack*price",
        "limit_by": NEW_LIMIT_BY, "ev_method": EV_METHOD,
        "n_val_pairs": int(len(oof)), "n_reps": int(oof["rep_id"].nunique()),
        "val_pairs_per_rep_median": float(oof.groupby("rep_id").size().median()),
        "all_val_pairs_s3_kzt": round(float(oof["s3_true"].sum()), 0),
        "calibration": calib, "by_k": {},
    }
    rng = np.random.RandomState(SEED)
    for k in ks:
        new_sel = select_new(oof, "ev_new", k=k)
        quota = new_sel.groupby(NEW_LIMIT_BY).size()
        res = {
            "own_filter": {
                "new_ev_month": _sum_s3(new_sel),
                "old_ev_2x": _sum_s3(select_new(oof, "ev_old", k=k)),
                **{f"ev_{m}": _sum_s3(select_new(oof, f"ev_{m}", k=k)) for m in succ},
                "naive_volume_no_filter": _sum_s3(select_new(oof, "vol_pred", k=k, positive_only=False)),
                "naive_volume_2pred_ge_pack": _sum_s3(select_new(
                    oof[2.0 * oof["pred_cb"] >= oof["min_pack"]], "vol_pred", k=k)),
            },
            "matched_count": {
                "new_ev_month": _sum_s3(new_sel),
                "old_ev_2x": _sum_s3(_matched_top(oof, "ev_old", quota)),
                "naive_volume": _sum_s3(_matched_top(oof, "vol_pred", quota)),
                "prior_volume": _sum_s3(_matched_top(oof, "vol_prior", quota)),
                "oracle": _sum_s3(_matched_top(oof, "oracle", quota)),
            },
        }
        rnd = []
        for _ in range(n_random):
            oof["_r"] = rng.rand(len(oof))
            rnd.append(float(_matched_top(oof, "_r", quota)["s3_true"].sum()))
        res["matched_count"]["random_mean_s3_kzt"] = round(float(np.mean(rnd)), 0)
        res["matched_count"]["random_std_s3_kzt"] = round(float(np.std(rnd)), 0)
        out["by_k"][str(k)] = res
    oof.drop(columns=["_r"], inplace=True, errors="ignore")

    # do_not_sell для белых пятен: точность = доля факт 2y < min_pack среди пар с p_fail >= t
    curve = []
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95):
        m = rk["p_fail"] >= t
        curve.append({"t": t, "n": int(m.sum()), "share_of_val": round(float(m.mean()), 4),
                      "precision_fail": round(float(fail[m].mean()), 4) if m.any() else None})
    out["white_dns_curve"] = curve
    out["white_dns_threshold"] = WHITE_DNS_P_FAIL
    return out


def supervisor_summary(d: Data, plan: pd.DataFrame) -> pd.DataFrame:
    """Bonus from case.md: summary per supervisor (totals, top new placements, risk counts)."""
    p = plan.merge(d.reps[["rep_id", "rep_name", "supervisor_id"]], on="rep_id", how="left")
    rows = []
    for sup_id, g in p.groupby("supervisor_id"):
        cur = g[g["action"] == "current"]
        nw = g[g["action"] == "new"]
        dns = g[g["action"] == "do_not_sell"]
        top3 = (
            nw.sort_values("amount_kzt", ascending=False)
            .head(3)
            .merge(d.skus[["sku_id", "name"]], on="sku_id", how="left")
        )
        top_str = "; ".join(
            f"{r.outlet_id}×{r.sku_id} ({r.amount_kzt:,.0f} ₸)".replace(",", " ")
            for r in top3.itertuples(index=False)
        )
        rows.append({
            "supervisor_id": sup_id,
            "n_reps": int(g["rep_id"].nunique()),
            "current_amount_kzt": round(float(cur["amount_kzt"].sum()), 0),
            "new_count": int(len(nw)),
            "new_amount_kzt": round(float(nw["amount_kzt"].sum()), 0),
            "new_kg": round(float(nw["kg"].sum()), 1),
            "do_not_sell_count": int(len(dns)),
            "top3_new_placements": top_str,
        })
    return pd.DataFrame(rows).sort_values("supervisor_id").reset_index(drop=True)
