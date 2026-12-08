import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from . import config as C


def relative_residual(y, pred):
    """(actual - expected) / expected. نسبي عشان الأحمال الكبيرة تتحمل خطأ أكبر بالكيلوواط."""
    pred = pred.where(pred > 1e-6)
    return (y - pred) / pred


def fit_threshold(y_val, pred_val):
    """إحصائيات الخطأ على الـ validation (out-of-sample): median و MAD المعدّل (robust)."""
    r = relative_residual(y_val, pred_val).dropna()
    med = float(r.median())
    scale = float((r - med).abs().median() * 1.4826)
    return med, max(scale, 1e-6)


def _persist(raw, k):
    grp = (raw != raw.shift()).cumsum()
    run_len = raw.groupby(grp).transform("sum")
    return raw & (run_len >= k)


def flag_series(y, pred, med, scale):
    r = relative_residual(y, pred)
    z = (r - med) / scale
    raw = ((z >= C.Z_THRESHOLD) & (r * 100 >= C.MIN_DEV_PCT)).fillna(False)
    flag = _persist(raw, C.MIN_CONSECUTIVE)
    return pd.DataFrame({"rel_resid": r, "z": z, "raw": raw, "flag": flag})


def severity(dev_pct):
    if dev_pct >= C.SEV_HIGH_PCT:
        return "High"
    if dev_pct >= C.SEV_MEDIUM_PCT:
        return "Medium"
    return "Low"


def isolation_forest_check(df, res, i1, i2, contamination=0.01):
    """طريقة تانية للمقارنة: Isolation Forest على [الخطأ النسبي، الساعة، اليوم، الحرارة]، متدرّبة على val."""
    feats = pd.DataFrame({"r": res["rel_resid"], "hour": df["hour"], "dow": df["dayofweek"], "temp": df["temp"]})
    ok = feats.notna().all(axis=1)
    iso = IsolationForest(contamination=contamination, random_state=C.RANDOM_STATE)
    pos = np.arange(len(df))
    iso.fit(feats[ok & (pos >= i1) & (pos < i2)])            # تدريب على val بس
    out = pd.Series(False, index=df.index)
    sel = ok & (pos >= i1)
    out[sel] = iso.predict(feats[sel]) == -1
    return out
