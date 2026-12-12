"""Самопроверка как в starter.ipynb (S1). Общий модуль."""
import numpy as np


def self_check(pred, y) -> dict:
    y = np.asarray(y, float)
    pred = np.clip(np.asarray(pred, float), 0, None)
    le = np.mean(np.abs(np.log1p(pred) - np.log1p(y)))
    m = y > 0
    return {"log_mae": round(float(le), 4),
            "x_error": round(float(np.exp(le)), 3),
            "wape": round(float(np.abs(pred - y).sum() / y.sum()), 3),
            "within_30pct": round(float((np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()), 3),
            "pred_over_fact": round(float(pred.sum() / y.sum()), 3)}
