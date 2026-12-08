"""
داتا صناعية بنفس شكل BDG2 لتجربة الكود فقط (smoke test). النتائج عليها ملهاش أي قيمة علمية.
  python -m ml_pipeline.tests.make_synthetic_data     ثم     set GREENOPS_DATA_DIR=data_synth
"""
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "data_synth"
(root / "metadata").mkdir(parents=True, exist_ok=True)
(root / "weather").mkdir(parents=True, exist_ok=True)
(root / "meters" / "cleaned").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
temp = 15 + 12 * np.sin(2 * np.pi * (idx.dayofyear - 110) / 365) + 5 * np.sin(2 * np.pi * (idx.hour - 9) / 24) + rng.normal(0, 2, len(idx))
weather = pd.DataFrame({"timestamp": idx, "site_id": "SiteA", "airTemperature": temp})
names = [f"SiteA_education_{n}" for n in ["Ann", "Bob", "Cy", "Di"]]
cols = {}
for k, n in enumerate(names):
    occ = ((idx.hour >= 8) & (idx.hour <= 18) & (idx.dayofweek < 5)).astype(float)
    load = 100 + 20 * k + 120 * occ + 4 * np.clip(temp - 20, 0, None) * (0.4 + occ) + rng.normal(0, 6, len(idx))
    s = pd.Series(load, index=idx)
    for st in rng.choice(len(idx) - 10, 6, replace=False):          # شذوذ حقيقي مدفون
        s.iloc[st:st + 4] *= 1.6
    s.iloc[3000:3200] = np.nan                                      # فجوة
    cols[n] = s.values
elec = pd.DataFrame(cols, index=idx); elec.index.name = "timestamp"
elec.to_csv(root / "meters" / "cleaned" / "electricity_cleaned.csv")
weather.to_csv(root / "weather" / "weather.csv", index=False)
pd.DataFrame({"building_id": names, "site_id": "SiteA", "primaryspaceusage": "Education",
              "sub_primaryspaceusage": "College Laboratory", "sqm": [4500, 4300, 4650, 5000]}
             ).to_csv(root / "metadata" / "metadata.csv", index=False)
print("written to", root)
