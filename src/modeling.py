"""Прогноз units_per_month для пар. Владелец: ПК-1.

КОНТРАКТ (не менять сигнатуры — на них пишет ПК-2):
  fit(d, stats) -> Model
  Model.predict(pairs: DataFrame[outlet_id, sku_id]) -> np.ndarray (>= 0, штук в месяц)
Работает для ЛЮБЫХ пар: test, val, все белые пятна.

Схема:
  Stage 1 (приоры из истории)   — медианы q_janfeb стоящих пар по SKU x тип/район/местность, «похожие точки» (kNN).
                                   Это «как продаётся там, где уже стоит» — завышено перекосом выбора.
  Stage 2 (финальная модель)    — CatBoost на val_pairs, таргет log1p(y), loss MAE (= метрика S1).
                                   Сам учит поправку на перекос и сезон янв–фев.
  Простое правило (для method.md п.9) — prior(SKU x тип) * поправка по группе.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import GroupKFold

from .config import N_SEEDS, N_THREADS, SEED
from .data import Data
from .features import CAT_COLS, Context, build_context, build_features

N_FOLDS = 5
# Отбор признаков (experiments/feature_select.py, OOF 1 сид, база 0.5122): эти группы не помогали или мешали.
#   «любовь к группе» -0.0033, доли групп -0.0020, приоры по местности -0.0015, дубли логарифмов -0.0014,
#   постановки внутри истории -0.0004. Оставлены: kNN (+0.0047 если убрать), приоры района (+0.0095), ритм/возраст/кассы (+0.0125).
_RAW_DUPS = {"tot_q", "tot_kzt", "own_group_q", "pr_type_median", "pr_district_median", "pr_locality_median",
             "pr_type_loc_median", "pr_sku_median", "knn_q", "area_m2", "pl_type_median", "pl_sku_median"}
_AFFINITY = {"district_group_share", "type_group_share", "group_over_index", "district_over_index"}


def _dropped(c: str) -> bool:
    return (c == "outlet_id" or c in _RAW_DUPS or c in _AFFINITY or c.startswith("share::") or c.startswith("pl_")
            or "pr_locality" in c or "pr_type_loc" in c)


DROP = ["outlet_id"]   # плюс всё, что отбирает _dropped (см. _xy)
CB_PARAMS = dict(loss_function="MAE", iterations=1500, learning_rate=0.03, depth=6,
                 l2_leaf_reg=5, random_seed=SEED, thread_count=N_THREADS, verbose=0,
                 allow_writing_files=False)


# ---------- простое правило ----------
def _rule_prior(f: pd.DataFrame) -> np.ndarray:
    return np.log1p(f["pr_type_median"].fillna(f["pr_sku_median"]).fillna(0).to_numpy(float))


class SimpleRule:
    """log1p(pred) = log1p(медиана q_janfeb по SKU x тип точки) + сдвиг группы (медиана остатка)."""

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "SimpleRule":
        resid = np.log1p(y) - _rule_prior(f)
        self.shift = pd.Series(resid).groupby(f["group"].to_numpy()).median()
        return self

    def predict_log(self, f: pd.DataFrame) -> np.ndarray:
        return _rule_prior(f) + f["group"].map(self.shift).fillna(0).to_numpy(float)


# ---------- сети (KA): своя шкала ----------
KA_W_CB = 0.0   # доля CatBoost в прогнозе для KA (LOO на 18 KA-парах: 0 -> 0.565, 0.15 -> 0.597, 0.3 -> 0.629)


class KAAdjust:
    """У сетей перекоса выбора почти нет, а примеров в val всего ~18 — CatBoost их не выучивает.

    Сеть продаёт пропорционально своему обороту (эластичность 1):
      log1p(pred) = log1p(prior SKU x тип) + [log1p(оборот точки) - медиана по KA] + медианный сдвиг.
    LOO на KA: 0.828 (смесь с CatBoost) -> 0.565.
    """

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "KAAdjust":
        m = (f["is_key_account"] == 1).to_numpy()
        x = np.log1p(f.loc[m, "tot_q"].to_numpy(float))
        self.ref = float(np.median(x)) if m.any() else 0.0
        self.shift = float(np.median(np.log1p(y[m]) - (_rule_prior(f[m]) + x - self.ref))) if m.any() else 0.0
        return self

    def apply(self, f: pd.DataFrame, log_cb: np.ndarray) -> np.ndarray:
        # сеть без своей истории (tot_q = 0) масштабировать не по чему -> остаётся прогноз CatBoost
        m = ((f["is_key_account"] == 1) & (f["tot_q"].fillna(0) > 0)).to_numpy()
        out = log_cb.copy()
        scaled = _rule_prior(f[m]) + np.log1p(f.loc[m, "tot_q"].to_numpy(float)) - self.ref + self.shift
        out[m] = KA_W_CB * log_cb[m] + (1 - KA_W_CB) * scaled
        return out


# ---------- CatBoost ----------
def _xy(f: pd.DataFrame) -> pd.DataFrame:
    return f.drop(columns=[c for c in f.columns if c in DROP or _dropped(c)])


class SeedBag:
    """N_SEEDS одинаковых CatBoost с разными сидами; прогноз = среднее log-прогнозов (меньше разброс)."""

    def __init__(self, models: list[CatBoostRegressor]):
        self.models = models

    def predict(self, pool: Pool) -> np.ndarray:
        return np.mean([m.predict(pool) for m in self.models], axis=0)


def _fit_cb(f: pd.DataFrame, y: np.ndarray, params: dict | None = None, n_seeds: int = N_SEEDS) -> SeedBag:
    pool = Pool(_xy(f), np.log1p(y), cat_features=CAT_COLS)
    base = params or CB_PARAMS
    models = []
    for i in range(n_seeds):
        m = CatBoostRegressor(**{**base, "random_seed": base["random_seed"] + i})
        m.fit(pool)
        models.append(m)
    return SeedBag(models)


def _pred_cb(m: SeedBag, f: pd.DataFrame) -> np.ndarray:
    return m.predict(Pool(_xy(f), cat_features=CAT_COLS))


# ---------- неопределённость: квантили, риск провала, среднее ----------
ALPHAS = np.round(np.r_[0.025, 0.05, 0.075, np.arange(0.1, 0.901, 0.05), 0.925, 0.95, 0.975], 3)  # 23 квантиля
QPARAMS = {**CB_PARAMS, "loss_function": "MultiQuantile:alpha=" + ",".join(map(str, ALPHAS)),
           "iterations": 800, "learning_rate": 0.05}


def _fit_q(f: pd.DataFrame, y: np.ndarray) -> CatBoostRegressor:
    m = CatBoostRegressor(**QPARAMS)
    m.fit(Pool(_xy(f), np.log1p(y), cat_features=CAT_COLS))
    return m


def _pred_q(m: CatBoostRegressor, f: pd.DataFrame) -> np.ndarray:
    """(n, 23) квантилей log1p(y), отсортированы по строке (без пересечений)."""
    return np.sort(np.asarray(m.predict(Pool(_xy(f), cat_features=CAT_COLS))), axis=1)


CALIBRATION = Path(__file__).with_name("calibration.json")   # пишет experiments/run_cv.py по OOF


def load_calibration() -> dict | None:
    return json.loads(CALIBRATION.read_text(encoding="utf-8")) if CALIBRATION.exists() else None


def calibrate_qlog(point: np.ndarray, qlog_raw: np.ndarray, cal: dict | None) -> np.ndarray:
    """Калибровка интервалов (сырые квантили CatBoost слишком узкие: 85% накрывал 49%).

    log1p(y)_alpha = point + spread * Z_alpha, где spread = ширина сырого 85%-интервала,
    Z_alpha — эмпирические квантили (log1p(y) - point) / spread на OOF val_pairs.
    """
    a = list(ALPHAS)
    if cal is None:
        return qlog_raw + (point - qlog_raw[:, a.index(0.5)])[:, None]
    spread = np.maximum(qlog_raw[:, a.index(0.925)] - qlog_raw[:, a.index(0.075)], 0.05)
    return point[:, None] + spread[:, None] * np.asarray(cal["z"])[None, :]


def calibrate_mean(point: np.ndarray, groups: np.ndarray, cal: dict | None) -> np.ndarray | None:
    """E[y] = медиана * k_группы (k = sum(y) / sum(медианы) на OOF; ~1.4: медиана ниже среднего)."""
    if cal is None:
        return None
    k = pd.Series(groups).map(cal["k_mean"]).fillna(cal["k_mean_all"]).to_numpy(float)
    return np.clip(np.expm1(point), 0, None) * k


def risk_table(qlog: np.ndarray, min_pack: np.ndarray, mean: np.ndarray | None = None) -> pd.DataFrame:
    """Из квантилей: интервалы 85% и 95%, среднее E[y] и P(2y < min_pack) — риск «не продаст партию за 2 мес»."""
    q = np.clip(np.expm1(qlog), 0, None)
    a = list(ALPHAS)
    thr = np.log1p(np.asarray(min_pack, float) / 2)
    grid = np.r_[0.0, ALPHAS, 1.0]
    p_fail = np.array([np.interp(t, np.r_[row[0] - 1e-9, row, row[-1] + 1e-9], grid) for t, row in zip(thr, qlog)])
    return pd.DataFrame({
        "lo95": q[:, a.index(0.025)], "lo85": q[:, a.index(0.075)], "q50": q[:, a.index(0.5)],
        "hi85": q[:, a.index(0.925)], "hi95": q[:, a.index(0.975)],
        # E[y] = интеграл квантильной функции по alpha (трапеции; хвосты — крайним квантилем)
        "mean": mean if mean is not None else np.trapezoid(np.c_[q[:, :1], q, q[:, -1:]], np.r_[0.0, ALPHAS, 1.0], axis=1),
        "p_fail": np.clip(p_fail, 0, 1),
    })


class Model:
    def __init__(self, ctx: Context, cb: SeedBag, rule: SimpleRule, ka: KAAdjust, qm: CatBoostRegressor):
        self.ctx, self.cb, self.rule, self.ka, self.qm = ctx, cb, rule, ka, qm
        self.cal = load_calibration()
        self._cache: pd.DataFrame | None = None

    def _all(self) -> pd.DataFrame:
        """Кэш: точечный log-прогноз и сырые квантили для всех 3000 x 40 пар — считаются один раз.

        Планирование и категории зовут predict* много раз на 120k пар; без кэша — минуты.
        """
        if self._cache is None:
            pairs = pd.MultiIndex.from_product([self.ctx.outlet.index, self.ctx.sku.index],
                                               names=["outlet_id", "sku_id"]).to_frame(index=False)
            f = build_features(self.ctx, pairs)
            point = self.ka.apply(f, _pred_cb(self.cb, f))
            qraw = _pred_q(self.qm, f)
            c = pd.DataFrame(qraw, columns=[f"q{i}" for i in range(qraw.shape[1])])
            c.insert(0, "point", point)
            c["group"], c["min_pack"] = f["group"].to_numpy(), f["min_pack"].to_numpy()
            c.index = pd.MultiIndex.from_frame(pairs)
            self._cache = c
        return self._cache

    def _lookup(self, pairs: pd.DataFrame) -> pd.DataFrame:
        idx = pd.MultiIndex.from_frame(pairs[["outlet_id", "sku_id"]])
        r = self._all().reindex(idx)
        if r["point"].isna().any():
            raise KeyError("пары вне справочников outlets x skus")
        return r.reset_index(drop=True)

    def features(self, pairs: pd.DataFrame) -> pd.DataFrame:
        return build_features(self.ctx, pairs)

    def predict_log(self, pairs: pd.DataFrame) -> np.ndarray:
        return self._lookup(pairs)["point"].to_numpy(float)

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.predict_log(pairs)), 0, None)

    def _qlog(self, pairs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        r = self._lookup(pairs)
        point = r["point"].to_numpy(float)
        qraw = r[[f"q{i}" for i in range(len(ALPHAS))]].to_numpy(float)
        return r, calibrate_qlog(point, qraw, self.cal), point

    def predict_quantiles(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """Квантили шт/мес; колонки = уровни ALPHAS (float: 0.025 … 0.975). Медиана = predict()."""
        _, qlog, _ = self._qlog(pairs)
        return pd.DataFrame(np.clip(np.expm1(qlog), 0, None), columns=list(ALPHAS))

    def predict_mean(self, pairs: pd.DataFrame) -> np.ndarray:
        """Ожидаемое E[y] шт/мес (для денег: EV, суммы по ТП). predict() — медиана, она ниже (~в 1.4 раза)."""
        r = self._lookup(pairs)
        point = r["point"].to_numpy(float)
        m = calibrate_mean(point, r["group"].to_numpy(), self.cal)
        return m if m is not None else np.clip(np.expm1(point), 0, None)

    def predict_risk(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """Для плана (S3): lo95, lo85, q50, hi85, hi95, mean (шт/мес) и p_fail = P(2y < min_pack).

        Квантили сдвинуты так, чтобы их медиана совпала с точечным прогнозом predict() (вкл. KA-поправку).
        EV в тенге за 2 мес: 2 * mean * price - p_fail * min_pack * price.
        """
        f, qlog, point = self._qlog(pairs)
        return risk_table(qlog, f["min_pack"].to_numpy(), calibrate_mean(point, f["group"].to_numpy(), self.cal))

    def predict_rule(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.rule.predict_log(self.features(pairs))), 0, None)


def fit(d: Data, stats: pd.DataFrame) -> Model:
    ctx = build_context(d, stats)
    f = build_features(ctx, d.val_pairs)
    y = d.val_pairs["units_per_month"].to_numpy(float)
    return Model(ctx, _fit_cb(f, y), SimpleRule().fit(f, y), KAAdjust().fit(f, y), _fit_q(f, y))


# ---------- честная проверка (OOF по точкам) ----------
def _cv_fold(f: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, params, n_seeds: int, with_risk: bool):
    """Один фолд OOF. Фолды независимы, поэтому результат не зависит от того, параллельно ли они считаются."""
    ftr, fte = f.iloc[tr].reset_index(drop=True), f.iloc[te].reset_index(drop=True)
    cb = KAAdjust().fit(ftr, y[tr]).apply(fte, _pred_cb(_fit_cb(ftr, y[tr], params, n_seeds), fte))
    rt = None
    if with_risk:
        qlog = calibrate_qlog(cb, _pred_q(_fit_q(ftr, y[tr]), fte), None)   # сырые: по ним учится калибровка
        rt = risk_table(qlog, fte["min_pack"].to_numpy())
    return te, cb, SimpleRule().fit(ftr, y[tr]).predict_log(fte), rt


def cross_validate(d: Data, stats: pd.DataFrame, params: dict | None = None,
                   n_seeds: int = N_SEEDS, with_risk: bool = True, n_jobs: int = N_FOLDS) -> pd.DataFrame:
    """OOF-прогнозы на val_pairs: GroupKFold по outlet_id (точки val и test не пересекаются).

    Фолды считаются параллельно (потоки: CatBoost отпускает GIL), каждый со своими N_THREADS —
    ответ тот же, что при последовательном счёте, но в ~n_jobs раз быстрее на многоядерном ПК.
    Возвращает val_pairs + признаки + колонки pred_cb, pred_rule, pred_prior (+ r_* при with_risk).
    """
    from joblib import Parallel, delayed

    ctx = build_context(d, stats)
    f = build_features(ctx, d.val_pairs)
    y = d.val_pairs["units_per_month"].to_numpy(float)
    oof_cb, oof_rule = np.zeros(len(f)), np.zeros(len(f))
    risk = [None] * len(f)
    folds = list(GroupKFold(n_splits=N_FOLDS).split(f, y, groups=f["outlet_id"]))
    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_cv_fold)(f, y, tr, te, params, n_seeds, with_risk) for tr, te in folds)
    for te, cb, rule, rt in results:
        oof_cb[te], oof_rule[te] = cb, rule
        if rt is not None:
            for j, i in enumerate(te):
                risk[i] = rt.iloc[j]
    out = f.copy()
    out["y"] = y
    out["pred_cb"] = np.clip(np.expm1(oof_cb), 0, None)
    out["pred_rule"] = np.clip(np.expm1(oof_rule), 0, None)
    out["pred_prior"] = np.expm1(_rule_prior(f))
    if with_risk:
        out = pd.concat([out, pd.DataFrame(risk).reset_index(drop=True).add_prefix("r_")], axis=1)
    return out
