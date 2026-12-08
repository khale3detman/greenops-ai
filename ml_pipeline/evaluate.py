import numpy as np
import pandas as pd
from . import anomaly as A
from . import config as C


def regression_metrics(y, yhat):
    mask = y.notna() & yhat.notna()
    y, yhat = y[mask], yhat[mask]
    err = yhat - y
    nz = y > 1e-6
    return {
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE_%": float((err[nz].abs() / y[nz]).mean() * 100) if nz.any() else np.nan,
        "CV_RMSE_%": float(np.sqrt((err ** 2).mean()) / y.mean() * 100),
        "n": int(mask.sum()),
    }


def compare_models(df, preds, i1, i2):
    """مقارنة عادلة: نفس الصفوف لكل الموديلات داخل كل split."""
    rows = []
    for split, sl in {"val": slice(i1, i2), "test": slice(i2, None)}.items():
        y = df["y"].iloc[sl]
        common = y.notna()
        for p in preds.values():
            common &= p.iloc[sl].notna()
        for name, p in preds.items():
            m = regression_metrics(y[common], p.iloc[sl][common])
            rows.append({"model": name, "split": split, **m})
    return pd.DataFrame(rows)


def injection_test(y, pred, med, scale, magnitudes=(0.2, 0.3, 0.5, 1.0), window=3, n_events=30, seed=0):
    """
    تقييم بدون labels: بنحقن ارتفاعات صناعية معروفة في الـ test ونشوف الموديل بيلقطها ولا لأ.
    بنرجع كمان false-alarm rate على الـ test الأصلي (بافتراض إنه في الغالب طبيعي).
    """
    rng = np.random.default_rng(seed)
    valid = (y.notna() & pred.notna()).values
    starts = [i for i in range(len(y) - window) if valid[i:i + window].all()]
    rng.shuffle(starts)
    chosen = []
    for s in starts:
        if all(abs(s - t) >= 24 for t in chosen):
            chosen.append(s)
        if len(chosen) >= n_events:
            break

    clean = A.flag_series(y, pred, med, scale)
    fp_rate = float(clean["flag"][valid].mean() * 100)
    rows = []
    for m in magnitudes:
        y2 = y.copy()
        for s in chosen:
            y2.iloc[s:s + window] = y2.iloc[s:s + window] * (1 + m)
        fl = A.flag_series(y2, pred, med, scale)["flag"].values
        hit_hours = np.mean([fl[s:s + window].mean() for s in chosen]) if chosen else np.nan
        hit_events = np.mean([fl[s:s + window].any() for s in chosen]) if chosen else np.nan
        rows.append({"injected_increase_%": int(m * 100), "events": len(chosen),
                     "event_recall_%": round(hit_events * 100, 1), "hour_recall_%": round(hit_hours * 100, 1)})
    return pd.DataFrame(rows), fp_rate


def heat_check(df_test, flags):
    """هل الإنذارات بتتكدس في أسخن الساعات؟ (مؤشر على إنذارات كاذبة سببها الطقس)."""
    t = df_test["temp"]
    hot = t >= t.quantile(0.90)
    ok = t.notna() & flags.notna()
    return {
        "flag_rate_hot_hours_%": round(float(flags[hot & ok].mean() * 100), 2),
        "flag_rate_other_hours_%": round(float(flags[~hot & ok].mean() * 100), 2),
        "hot_threshold_C": round(float(t.quantile(0.90)), 1),
    }
