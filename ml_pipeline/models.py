import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C

try:
    from xgboost import XGBRegressor
except Exception:           # xgboost اختياري
    XGBRegressor = None

BASELINES_FOR_REFERENCE = ["baseline_seasonal_naive_168h"]   # للمقارنة بس، مش بنستخدمه كـ expected


def split_indices(n):
    i1 = int(n * C.TRAIN_FRAC)
    i2 = int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
    return i1, i2


def make_models():
    models = {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                                               random_state=C.RANDOM_STATE),
    }
    if XGBRegressor is not None:
        models["xgboost"] = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                                         colsample_bytree=0.8, random_state=C.RANDOM_STATE, n_jobs=-1)
    return models


def get_predictions(df, feats, i1):
    """بيرجع dict: اسم الموديل -> Series بالتوقع على كل الـ index. التدريب على أول i1 صف بس."""
    train = df.iloc[:i1]
    preds = {}
    preds["baseline_seasonal_naive_168h"] = df["y"].shift(168)          # نفس الساعة الأسبوع اللي فات
    how = train.dropna(subset=["y"]).groupby(["dayofweek", "hour"])["y"].mean()
    key = pd.MultiIndex.from_arrays([df["dayofweek"], df["hour"]])
    preds["baseline_hour_of_week_mean"] = pd.Series(how.reindex(key).values, index=df.index)

    tr = train.dropna(subset=["y"] + feats)
    ok = df[feats].notna().all(axis=1)
    for name, model in make_models().items():
        model.fit(tr[feats], tr["y"])
        p = pd.Series(np.nan, index=df.index)
        p[ok] = model.predict(df.loc[ok, feats])
        preds[name] = p.clip(lower=0)
    return preds
