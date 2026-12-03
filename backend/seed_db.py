import sqlite3
from pathlib import Path

# تحديد مسار الداتابيز داخل فولدر shared أياً كان المكان اللي بتشغل منه السكريبت
BASE_DIR = Path(__file__).resolve().parent.parent
SHARED_DIR = BASE_DIR / "shared"
SHARED_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = SHARED_DIR / "greenops.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 1. جدول بيانات المباني الوصفية (مطابق لـ metadata.csv في BDG2)
cursor.execute("""
CREATE TABLE IF NOT EXISTS buildings_meta (
    building_id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL,
    industry TEXT NOT NULL,
    sub_primaryspaceusage TEXT NOT NULL,
    sqm REAL NOT NULL
)
""")

# 2. جدول قراءات العدادات بالساعة
cursor.execute("""
CREATE TABLE IF NOT EXISTS meter_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    actual_kwh REAL NOT NULL,
    expected_kwh REAL NOT NULL
)
""")

# 3. جدول بيانات الطقس للموقع
cursor.execute("""
CREATE TABLE IF NOT EXISTS weather_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    site_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    air_temperature REAL NOT NULL
)
""")

# تنظيف البيانات القديمة لو السكريبت اشتغل أكتر من مرة
cursor.execute("DELETE FROM meter_readings")
cursor.execute("DELETE FROM weather_data")

# إدخال 3 مبانٍ مثيلة في نفس الموقع (Rat) لتجربة Peer Benchmarking فوراً
buildings = [
    ("Rat_education_Denise", "Rat", "Education", "College Laboratory", 4500.0),
    ("Rat_education_Colin", "Rat", "Education", "College Laboratory", 4300.0),
    ("Rat_education_Eileen", "Rat", "Education", "College Laboratory", 4650.0),
]
cursor.executemany(
    "INSERT OR REPLACE INTO buildings_meta VALUES (?, ?, ?, ?, ?)", buildings
)

# إدخال قراءات تجريبية لسيناريو الشذوذ الليلي (2017-07-15 02:00:00)
readings = [
    ("Rat_education_Denise", "2017-07-14 23:00:00", 290.0, 285.0),
    ("Rat_education_Denise", "2017-07-15 00:00:00", 282.0, 280.0),
    ("Rat_education_Denise", "2017-07-15 01:00:00", 285.0, 280.0),
    ("Rat_education_Denise", "2017-07-15 02:00:00", 450.0, 280.0),  # Anomaly (+60.7%)
    ("Rat_education_Denise", "2017-07-15 03:00:00", 440.0, 278.0),
    ("Rat_education_Colin",  "2017-07-15 02:00:00", 275.0, 270.0),  # Peer طبيعي
    ("Rat_education_Eileen", "2017-07-15 02:00:00", 295.0, 290.0),  # Peer طبيعي
]
cursor.executemany(
    "INSERT INTO meter_readings (building_id, timestamp, actual_kwh, expected_kwh) VALUES (?, ?, ?, ?)",
    readings,
)

# إدخال بيانات طقس مطابقة للتوقيت
weather = [
    ("Rat", "2017-07-15 01:00:00", 22.5),
    ("Rat", "2017-07-15 02:00:00", 21.8),  # جو معتدل ليلاً
    ("Rat", "2017-07-15 03:00:00", 21.2),
]
cursor.executemany(
    "INSERT INTO weather_data (site_id, timestamp, air_temperature) VALUES (?, ?, ?)",
    weather,
)

conn.commit()
conn.close()
print(f"Database created successfully at: {DB_PATH}")