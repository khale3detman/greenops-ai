"""كل الإعدادات في مكان واحد. لو أسماء الأعمدة عندك مختلفة عدّلها هنا بس."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent            # فولدر الريبو
DATA_DIR = Path(os.environ.get("GREENOPS_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GREENOPS_OUT_DIR", Path(__file__).resolve().parent / "outputs"))

# أسماء الملفات (بنبحث عنها داخل DATA_DIR في كل الفولدرات)
METADATA_FILE = "metadata.csv"
ELECTRICITY_FILE = "electricity_cleaned.csv"
WEATHER_FILE = "weather.csv"

# أسماء الأعمدة المتوقعة (الكود بيتحقق منها ويطبعلك الأعمدة الفعلية لو في اختلاف)
COL = {
    "ts": "timestamp",
    "building": "building_id",
    "site": "site_id",
    "usage": "primaryspaceusage",
    "subusage": "sub_primaryspaceusage",
    "sqm": "sqm",
    "temp": "airTemperature",
}

PRIMARY_USAGE = "Education"     # نوع المباني اللي بنركز عليها
MIN_COMPLETENESS = 0.90         # أقل نسبة قراءات موجودة عشان المبنى يُعتبر صالح
N_PEERS = 2                     # عدد المباني المثيلة اللي نشغّل عليها الموديل برضه

# تقسيم زمني (مفيش random split)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20                 # الباقي (20%) test
USE_LAGS = False                # True = يضيف lag_24 و lag_168 للـ features (انظر الشرح)

# الكشف عن الشذوذ
Z_THRESHOLD = 3.5               # robust z-score على الخطأ النسبي
MIN_DEV_PCT = 15.0              # لازم الانحراف يعدي 15% كمان
MIN_CONSECUTIVE = 2             # ساعتين ورا بعض على الأقل
# severity (حسب deviation_percentage) - قرار الفريق
SEV_HIGH_PCT = 50.0
SEV_MEDIUM_PCT = 30.0

RANDOM_STATE = 42
