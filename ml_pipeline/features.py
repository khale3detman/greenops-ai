import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from . import config as C


def build_features(y: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """y: سلسلة الاستهلاك الساعية لمبنى واحد. بنعمل index ساعي كامل عشان الفجوات تبان NaN."""
    idx = pd.date_range(y.index.min(), y.index.max(), freq="h")
    df = pd.DataFrame({"y": y.reindex(idx)})
    df["temp"] = weather["temp"].reindex(idx).interpolate(limit=6).ffill(limit=6).bfill(limit=6)

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df.dayofweek >= 5).astype(int)
    hol = USFederalHolidayCalendar().holidays(df.index.min(), df.index.max())
    df["is_holiday"] = df.index.normalize().isin(hol).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    df["temp_24h_mean"] = df["temp"].rolling(24, min_periods=12).mean()
    df["cooling_deg"] = (df["temp"] - 18).clip(lower=0)
    df["heating_deg"] = (18 - df["temp"]).clip(lower=0)
    if C.USE_LAGS:
        df["y_lag_24"] = df["y"].shift(24)
        df["y_lag_168"] = df["y"].shift(168)
    return df


def feature_columns():
    cols = ["hour", "dayofweek", "month", "is_weekend", "is_holiday", "hour_sin", "hour_cos",
            "dow_sin", "dow_cos", "month_sin", "month_cos", "temp", "temp_24h_mean",
            "cooling_deg", "heating_deg"]
    if C.USE_LAGS:
        cols += ["y_lag_24", "y_lag_168"]
    return cols
