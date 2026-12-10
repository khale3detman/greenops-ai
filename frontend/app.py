import csv
import io
import os
import threading
from datetime import datetime, timedelta

import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

# 1) عنوان الـ backend (على جهازك دلوقتي، وبعدين هيبقى رابط Render)
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# 2) إعدادات الصفحة (لازم تكون أول أمر Streamlit)
st.set_page_config(page_title="GreenOps AI", page_icon="⚡", layout="wide")

# 3) إعدادات الواجهة: اللغة والثيم من أعلى الصفحة
if "ui_language" not in st.session_state:
    st.session_state["ui_language"] = "en"
if "light_mode" not in st.session_state:
    st.session_state["light_mode"] = False

with st.container(key="top_right_controls"):
    lang_col, theme_col = st.columns([1, 1], gap="small")
    with lang_col:
        language = st.radio(
            "Language",
            ["EN", "AR"],
            index=0 if st.session_state["ui_language"] == "en" else 1,
            horizontal=True,
            label_visibility="collapsed",
            key="language_picker",
        )
        st.session_state["ui_language"] = "ar" if language == "AR" else "en"
    with theme_col:
        light_mode = st.toggle(
            "Light",
            value=st.session_state["light_mode"],
            key="light_mode_toggle",
        )
        st.session_state["light_mode"] = light_mode

lang = st.session_state["ui_language"]


def tr(en, ar):
    """يرجع النص حسب اللغة المختارة."""
    return ar if lang == "ar" else en


# 4) تنسيق الواجهة والثيم والاتجاه
theme_css = """
<style>
:root {
  --go-bg: #0b1420;
  --go-panel: #142334;
  --go-panel-2: #192d40;
  --go-border: rgba(112, 177, 220, .22);
  --go-text: #edf6ff;
  --go-muted: #a9bdcf;
  --go-blue: #38bdf8;
  --go-green: #34d399;
}
.stApp {
  background:
    radial-gradient(ellipse at 82% 7%, rgba(14, 165, 233, .13), transparent 31%),
    radial-gradient(ellipse at 8% 28%, rgba(16, 185, 129, .06), transparent 28%),
    var(--go-bg);
  color: var(--go-text);
}
[data-testid="stHeader"] { background: var(--go-bg) !important; border-bottom: 1px solid var(--go-border); }
.st-key-top_right_controls [role="radiogroup"] { flex-direction: row !important; flex-wrap: nowrap !important; }
.st-key-top_right_controls { width: 270px !important; }
.st-key-top_right_controls label, .st-key-top_right_controls p { white-space: nowrap !important; }
[data-testid="stMain"] { color: var(--go-text); }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] { }
h1, h2, h3 { letter-spacing: -.025em; }
.go-hook {
  width: 100%;
  text-align: center;
  color: #c7d9e8;
  font-size: clamp(.92rem, 1.25vw, 1.08rem);
  font-weight: 500;
  letter-spacing: .01em;
  margin: -10px auto 16px;
  text-shadow: 0 0 12px rgba(56,189,248,.12);
}
.go-brand {
  width: 100%;
  text-align: center;
  font-size: clamp(2rem, 3.2vw, 2.8rem);
  line-height: 1.2;
  font-weight: 850;
  letter-spacing: -.04em;
  color: #7dd3fc;
  text-shadow: 0 0 12px rgba(56,189,248,.68), 0 0 30px rgba(56,189,248,.3);
  margin: 0 auto 18px;
  padding-top: 2px;
}
h1 {
  color: #eaf7ff !important;
  text-shadow: 0 0 18px rgba(56,189,248,.38), 0 0 38px rgba(56,189,248,.14);
}
[data-testid="stCaptionContainer"] { color: var(--go-muted); }

/* Compact controls aligned with Streamlit's top toolbar */
.st-key-top_right_controls {
  position: absolute !important;
  top: .18rem !important;
  right: 11.2rem !important;
  width: 220px !important;
  z-index: 1000000 !important;
  background: transparent !important;
  font-family: inherit !important;
  font-size: .875rem !important;
}
.st-key-top_right_controls [data-testid="stHorizontalBlock"] {
  align-items: center;
  gap: .35rem !important;
}
.st-key-top_right_controls [data-testid="stRadio"] > label,
.st-key-top_right_controls [data-testid="stToggle"] > label {
  display: none !important;
}
.st-key-top_right_controls [data-testid="stRadio"] [role="radiogroup"] {
  gap: .25rem;
}
.st-key-top_right_controls [data-testid="stRadio"] label {
  padding: .15rem .42rem !important;
  font-size: .82rem !important;
  color: #e5e7eb !important;
}
.st-key-top_right_controls [data-testid="stToggle"] {
  margin-top: 0 !important;
}
.st-key-top_right_controls [data-testid="stToggle"] p {
  font-size: .82rem !important;
  color: #e5e7eb !important;
}
@media (max-width: 850px) {
  .st-key-top_right_controls {
    top: 3.2rem !important;
    right: .8rem !important;
    width: 210px !important;
  }
}

/* Scenario cards: subtle energy-green tint and lift on hover */
.st-key-scenario_card_0,
.st-key-scenario_card_1,
.st-key-scenario_card_2,
.st-key-scenario_card_3,
[class*="st-key-scenario_card_"] {
  background: linear-gradient(145deg, rgba(12, 75, 57, .48), rgba(16, 48, 47, .82)) !important;
  border: 1px solid rgba(52, 211, 153, .42) !important;
  border-radius: 16px !important;
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease !important;
}
[class*="st-key-scenario_card_"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: transparent !important;
  border-color: rgba(52, 211, 153, .42) !important;
  border-radius: 16px !important;
}
[class*="st-key-scenario_card_"]:hover {
  transform: translateY(-4px);
  border-color: rgba(110, 231, 183, .9) !important;
  box-shadow: 0 10px 30px rgba(16, 185, 129, .2), 0 0 15px rgba(52, 211, 153, .12) !important;
}

/* Investigation steps: warm orange like the lightning brand mark */
[class*="st-key-investigation_step_"] {
  background: linear-gradient(145deg, rgba(255, 183, 115, .19), rgba(133, 75, 35, .34)) !important;
  border: 1px solid rgba(255, 177, 105, .68) !important;
  border-radius: 15px !important;
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease !important;
}
[class*="st-key-investigation_step_"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: transparent !important;
  border-color: rgba(255, 177, 105, .68) !important;
  border-radius: 15px !important;
}
[class*="st-key-investigation_step_"]:hover {
  transform: translateY(-3px);
  border-color: rgba(255, 205, 158, 1) !important;
  box-shadow: 0 9px 26px rgba(249, 145, 65, .22), 0 0 15px rgba(255, 177, 105, .2) !important;
}

/* Green simulator result tiles */
[class*="st-key-simulator_metric_"] {
  background: linear-gradient(145deg, rgba(10, 91, 62, .55), rgba(13, 57, 48, .88)) !important;
  border: 1px solid rgba(52, 211, 153, .5) !important;
  border-radius: 15px !important;
  padding: .45rem .7rem !important;
  transition: transform .2s ease, box-shadow .2s ease !important;
}
[class*="st-key-simulator_metric_"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: transparent !important;
  border-color: rgba(52, 211, 153, .5) !important;
  border-radius: 15px !important;
}
[class*="st-key-simulator_metric_"]:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 24px rgba(16, 185, 129, .18) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(145deg, rgba(23,42,61,.96), rgba(15,29,44,.96));
  border: 1px solid var(--go-border);
  border-radius: 16px;
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  transform: translateY(-3px);
  border-color: rgba(56,189,248,.62);
  box-shadow: 0 9px 28px rgba(2,132,199,.12);
}
.stButton > button, .stDownloadButton > button {
  border: 1px solid rgba(56,189,248,.45);
  border-radius: 10px;
  color: #f4fbff;
  background: linear-gradient(105deg, #087eb5, #1764a0);
  transition: all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #7dd3fc;
  background: linear-gradient(105deg, #0891b2, #2563a8);
  box-shadow: 0 0 18px rgba(56,189,248,.22);
  transform: translateY(-1px);
}
button[data-baseweb="tab"] { font-weight: 650; }
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--go-blue) !important;
}
[data-baseweb="tab-highlight"] {
  background-color: var(--go-blue) !important;
  box-shadow: 0 0 10px rgba(56,189,248,.55);
}
[data-testid="stFileUploader"] section {
  border: 1px dashed rgba(56,189,248,.55);
  border-radius: 14px;
  background: rgba(20,42,61,.48);
}
.go-hero {
  position: relative; overflow: hidden; min-height: 150px;
  padding: 24px 30px; margin: 8px 0 22px;
  border: 1px solid rgba(56,189,248,.2); border-radius: 20px;
  background: linear-gradient(110deg, rgba(17,38,57,.95), rgba(13,28,44,.78));
}
.go-hero:before, .go-hero:after {
  content: ""; position: absolute; border-radius: 50%; pointer-events: none;
  filter: blur(22px); animation: go-pulse 4.5s ease-in-out infinite;
}
.go-hero:before {
  width: 190px; height: 190px; right: 11%; top: -80px;
  background: rgba(14,165,233,.22);
}
.go-hero:after {
  width: 130px; height: 130px; right: 25%; bottom: -85px;
  background: rgba(16,185,129,.13); animation-delay: 1.2s;
}
.go-hero-inner {
  position: relative; z-index: 1; display: flex;
  align-items: center; justify-content: space-between; gap: 20px;
}
.go-hero-copy { max-width: 760px; }
.go-hero-kicker {
  color: #7dd3fc; font-size: .78rem; font-weight: 700;
  letter-spacing: .14em; text-transform: uppercase; margin-bottom: 8px;
}
.go-hero-title { color: #f0f9ff; font-size: clamp(1.25rem, 2.4vw, 2rem); font-weight: 750; }
.go-hero-sub { color: #b6c9d9; margin-top: 7px; font-size: .96rem; }
.go-bolt {
  color: #7dd3fc; font-size: 5rem; line-height: 1;
  text-shadow: 0 0 9px #38bdf8, 0 0 24px rgba(56,189,248,.9), 0 0 52px rgba(14,165,233,.55);
  animation: go-bolt-pulse 2.8s ease-in-out infinite;
}
.go-particles {
  position: absolute; inset: 0; pointer-events: none; opacity: .55;
  background-image:
    radial-gradient(2px 2px at 72% 28%, #7dd3fc 55%, transparent 60%),
    radial-gradient(2px 2px at 82% 70%, #38bdf8 55%, transparent 60%),
    radial-gradient(1.5px 1.5px at 92% 42%, #a5f3fc 55%, transparent 60%),
    radial-gradient(2px 2px at 62% 78%, #34d399 55%, transparent 60%);
  animation: go-drift 8s linear infinite alternate;
}
.go-status {
  display: inline-flex; align-items: center; gap: 8px;
  color: #a7f3d0; font-size: .78rem; margin-top: 13px;
}
.go-status-dot {
  width: 7px; height: 7px; border-radius: 50%; background: #34d399;
  box-shadow: 0 0 10px #34d399; animation: go-status-pulse 1.8s infinite;
}
@keyframes go-pulse { 0%,100% { transform: scale(.92); opacity:.65; } 50% { transform:scale(1.08); opacity:1; } }
@keyframes go-bolt-pulse { 0%,100% { transform:scale(1); opacity:.82; } 50% { transform:scale(1.07); opacity:1; } }
@keyframes go-drift { from { transform:translateX(-7px); } to { transform:translateX(9px); } }
@keyframes go-status-pulse { 0%,100% { opacity:1; } 50% { opacity:.42; } }
</style>
"""

if st.session_state["light_mode"]:
    theme_css = theme_css.replace(
        "background: linear-gradient(145deg, rgba(12, 75, 57, .48), rgba(16, 48, 47, .82)) !important;",
        "background: linear-gradient(145deg, rgba(220, 252, 231, .96), rgba(236, 253, 245, .98)) !important;"
    ).replace(
        "background: linear-gradient(145deg, rgba(112, 57, 18, .38), rgba(65, 39, 25, .82)) !important;",
        "background: linear-gradient(145deg, rgba(255, 237, 213, .96), rgba(255, 247, 237, .98)) !important;"
    ).replace(
        "background: linear-gradient(145deg, rgba(10, 91, 62, .55), rgba(13, 57, 48, .88)) !important;",
        "background: linear-gradient(145deg, rgba(220, 252, 231, .98), rgba(236, 253, 245, .98)) !important;"
    ).replace(
        "--go-bg: #0b1420;", "--go-bg: #eef5fa;"
    ).replace(
        "--go-panel: #142334;", "--go-panel: #ffffff;"
    ).replace(
        "--go-panel-2: #192d40;", "--go-panel-2: #f5f9fc;"
    ).replace(
        "--go-border: rgba(112, 177, 220, .22);", "--go-border: rgba(45, 105, 145, .22);"
    ).replace(
        "--go-text: #edf6ff;", "--go-text: #172b3d;"
    ).replace(
        "--go-muted: #a9bdcf;", "--go-muted: #526b80;"
    ).replace(
        ".stApp {", ".stApp {"
    ).replace(
        "background:\n    radial-gradient(ellipse at 82% 7%, rgba(14, 165, 233, .13), transparent 31%),\n    radial-gradient(ellipse at 8% 28%, rgba(16, 185, 129, .06), transparent 28%),\n    var(--go-bg);",
        "background: radial-gradient(ellipse at 82% 7%, rgba(14,165,233,.09), transparent 31%), var(--go-bg);"
    ).replace(
        "color: #eaf7ff !important;", "color: #12334a !important;"
    ).replace(
        "background: linear-gradient(145deg, rgba(23,42,61,.96), rgba(15,29,44,.96));",
        "background: linear-gradient(145deg, rgba(255,255,255,.98), rgba(241,248,252,.98));"
    ).replace(
        "color: #f4fbff;", "color: #ffffff;"
    ).replace(
        "background: linear-gradient(110deg, rgba(17,38,57,.95), rgba(13,28,44,.78));",
        "background: linear-gradient(110deg, #e3f3fb, #f2f8fc);"
    ).replace(
        "color: #f0f9ff;", "color: #12334a;"
    ).replace(
        "color: #b6c9d9;", "color: #486477;"
    )

st.markdown(theme_css, unsafe_allow_html=True)

if lang == "ar":
    st.markdown(
        "<style>[data-testid='stMain'] {direction: rtl; text-align: right;}"
        "[data-testid='stPlotlyChart'], [data-testid='stSlider'] {direction: ltr;}"
        "[data-testid='stMetricValue'] {direction: ltr; text-align: right;}</style>",
        unsafe_allow_html=True,
    )


# تصحية السيرفر: طلب /health في الخلفية مرة واحدة أول ما الصفحة تفتح
def wake_server():
    try:
        requests.get(f"{API_URL}/health", timeout=90)
    except requests.RequestException:
        pass  # لو فشل، الرسالة هتظهر تحت وإحنا بنجيب السيناريوهات


if "woke_server" not in st.session_state:
    st.session_state["woke_server"] = True
    threading.Thread(target=wake_server, daemon=True).start()


# 5) دوال الكلام مع الـ backend
def get_scenarios():
    response = requests.get(f"{API_URL}/scenarios", timeout=90)
    response.raise_for_status()
    return response.json()["scenarios"]


def analyze(payload):
    response = requests.post(f"{API_URL}/analyze", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def run_analysis(payload, file_rows=None):
    # file_rows = صفوف الملف المرفوع (None لو سيناريو جاهز)
    """يشغّل التحليل ويحفظ النتيجة عشان متتمسحش لما اللغة تتغير."""
    st.session_state.pop("result", None)
    st.session_state["waste_toast_shown"] = False
    st.session_state["file_rows"] = file_rows
    st.session_state["play_waste_alarm"] = False
    try:
        with st.spinner(tr("Analyzing...", "جاري التحليل...")):
            st.session_state["result"] = analyze(payload)
        analyzed_result = st.session_state["result"]
        summary_en = analyzed_result.get("executive_summary_en", "")
        summary_ar = analyzed_result.get("executive_summary_ar", "")
        preliminary = (
            summary_en.startswith("PRELIMINARY ASSESSMENT")
            or summary_ar.startswith(("تقييم أولي", "تقييم مبدئي"))
        )
        if (
            analyzed_result.get("anomaly_type") == "TRUE_OPERATIONAL_OUTLIER"
            and not preliminary
        ):
            st.session_state["play_waste_alarm"] = True
    except requests.RequestException:
        st.error(tr("Analysis failed. Check the data and try again.",
                    "التحليل فشل. راجع البيانات وجرّب تاني."))


def get_timeseries(building_id):
    response = requests.get(f"{API_URL}/buildings/{building_id}/timeseries", timeout=90)
    if response.status_code == 404:  # مبنى جديد ملوش قراءات متخزنة
        return []
    response.raise_for_status()
    return response.json()["readings"]


def short_time(timestamp):
    """يحول 2017-07-15 02:00:00 إلى 15/07 02:00"""
    return datetime.fromisoformat(timestamp).strftime("%d/%m %H:%M")


# أعمدة ملف CSV (نفس حقول MLAnomalyOutput في shared/schemas.py)
TEXT_COLUMNS = ["building_id", "site_id", "sub_primaryspaceusage", "timestamp", "severity"]
NUMBER_COLUMNS = ["sqm", "actual_kwh", "expected_kwh", "excess_kwh", "deviation_percentage"]
SAMPLE_CSV = (
    "building_id,site_id,sub_primaryspaceusage,sqm,timestamp,actual_kwh,"
    "expected_kwh,excess_kwh,deviation_percentage,severity\n"
    "Rat_education_Lee,Rat,K-12 School,26291.5,2017-09-30 18:00:00,593.64,318.68,274.96,86.3,High\n"
)


def read_csv_rows(file):
    """يقرا الملف ويرجع الصفوف، أو يرمي ValueError لو فيه مشكلة."""
    reader = csv.DictReader(io.StringIO(file.getvalue().decode("utf-8-sig")))
    missing = set(TEXT_COLUMNS + NUMBER_COLUMNS) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(", ".join(sorted(missing)))
    rows = []
    for line, row in enumerate(reader, start=2):
        try:
            item = {name: row[name].strip() for name in TEXT_COLUMNS}
            item.update({name: float(row[name]) for name in NUMBER_COLUMNS})
            datetime.fromisoformat(item["timestamp"])
            item["severity"] = item["severity"].capitalize()
        except (AttributeError, TypeError, ValueError):
            raise ValueError(f"line {line}")
        # الزيادة والنسبة لازم يطابقوا الفعلي والمتوقع
        actual, expected = item["actual_kwh"], item["expected_kwh"]
        if (expected <= 0
                or abs(item["excess_kwh"] - (actual - expected)) > 0.5
                or abs(item["deviation_percentage"] - (actual / expected - 1) * 100) > 0.5):
            raise ValueError(f"line {line}: excess_kwh / deviation_percentage")
        rows.append(item)
    if not rows:
        raise ValueError("empty file")
    return rows


# 6) العنوان والواجهة الرئيسية
st.markdown(
    '<div class="go-brand">⚡ GreenOps AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="go-hook">{tr("Discover energy waste before it becomes a cost.","اكتشف هدر الطاقة قبل أن يتحول إلى تكلفة.")}</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <section class="go-hero">
      <div class="go-particles"></div>
      <div class="go-hero-inner">
        <div class="go-hero-copy">
          <div class="go-hero-kicker">BUILDING ENERGY INTELLIGENCE</div>
          <div class="go-hero-title">{tr("Smarter energy decisions start with better evidence",
                                         "قرارات طاقة أذكى تبدأ بفهم أدق للاستهلاك")}</div>
          <div class="go-hero-sub">{tr("AI-powered insights to detect unusual building energy consumption.",
                                       "رؤى ذكية لاكتشاف أنماط استهلاك الطاقة غير المعتادة في المباني.")}</div>
          <div class="go-status"><span class="go-status-dot"></span>{tr("AI analysis workspace", "مساحة تحليل الطاقة بالذكاء الاصطناعي")}</div>
        </div>
        <div class="go-bolt" aria-hidden="true">⚡</div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption(tr("Evidence-based building energy intelligence",
              "نظام ذكي لتحليل استهلاك الطاقة في المباني بالأدلة"))

# 7) هات السيناريوهات
try:
    with st.spinner(tr("Connecting to the server...", "جاري الاتصال بالسيرفر...")):
        scenarios = get_scenarios()
except requests.RequestException:
    st.error(tr("Cannot reach the server. Make sure the backend is running, then refresh.",
                "مش قادر أوصل للسيرفر. اتأكد إن الـ backend شغال وبعدين اعمل Refresh."))
    st.stop()

# 8) تبويبين: سيناريوهات جاهزة، أو رفع ملف CSV
scenarios_tab, upload_tab = st.tabs([
    tr("📊 Ready Scenarios", "📊 السيناريوهات الجاهزة"),
    tr("📁 Upload Dataset", "📁 رفع البيانات"),
])

with scenarios_tab:
    st.subheader(tr("Energy Anomaly Scenarios", "سيناريوهات استهلاك الطاقة"))
    st.caption(tr("Explore real examples and understand what is happening in each building.",
                  "استكشف أمثلة واقعية وافهم نمط استهلاك الطاقة في كل مبنى."))
    columns = st.columns(2)
    for index, scenario in enumerate(scenarios):
        with columns[index % 2]:
            with st.container(border=True, key=f"scenario_card_{index}"):
                st.markdown(
                    f"<div style='display:inline-block;padding:4px 10px;border-radius:20px;"
                    f"background:rgba(56,189,248,.12);color:#7dd3fc;font-size:.76rem;"
                    f"font-weight:700;margin-bottom:9px;'>"
                    f"{tr('SCENARIO', 'السيناريو')} {index + 1:02d}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"### {scenario[f'title_{lang}']}")
                st.write(scenario[f"description_{lang}"])
                if st.button(
                    tr("⚡ Analyze scenario", "⚡ تحليل السيناريو"),
                    key=scenario["scenario_id"],
                    use_container_width=True,
                ):
                    run_analysis({"scenario_id": scenario["scenario_id"]})

with upload_tab:
    st.subheader(tr("Upload your energy data", "ارفع بيانات استهلاك الطاقة"))
    st.write(tr("Upload a CSV file to investigate energy readings. You can use the sample file to see the required format.",
                "ارفع ملف CSV لفحص قراءات استهلاك الطاقة. تقدر تبدأ بالملف النموذجي لمعرفة شكل البيانات المطلوبة."))
    st.download_button(
        tr("⬇ Download sample CSV", "⬇ تحميل ملف CSV نموذجي"),
        SAMPLE_CSV, file_name="greenops_sample.csv", mime="text/csv",
    )
    uploaded = st.file_uploader(
        tr("Drop your CSV file here or browse", "اسحب ملف CSV هنا أو اختره من جهازك"),
        type="csv",
        help=tr("Use a CSV file with the required energy-reading columns.",
                "استخدم ملف CSV يحتوي على أعمدة قراءات الطاقة المطلوبة."),
    )
    # لو الملف اتغير أو اتشال، نمسح أي نتيجة قديمة
    file_id = uploaded.getvalue() if uploaded else None
    if file_id != st.session_state.get("file_id"):
        st.session_state["file_id"] = file_id
        st.session_state.pop("result", None)
        st.session_state.pop("file_rows", None)
    if uploaded:
        try:
            rows = read_csv_rows(uploaded)
        except ValueError as problem:
            st.error(tr("Problem in the file: ", "فيه مشكلة في الملف: ") + str(problem))
        else:
            choice = st.selectbox(
                tr("Choose a reading", "اختار القراءة"), range(len(rows)),
                format_func=lambda i: f"{rows[i]['building_id']} | {rows[i]['timestamp']}",
            )
            if st.button(tr("Analyze this reading", "حلّل القراءة دي")):
                run_analysis({"ml_data": rows[choice]}, file_rows=rows)

# 9) اعرض ملخص النتيجة
result = st.session_state.get("result")

if result:
    st.divider()

    summary_en = result.get("executive_summary_en", "")
    summary_ar = result.get("executive_summary_ar", "")
    is_preliminary = summary_en.startswith("PRELIMINARY ASSESSMENT") or summary_ar.startswith(("تقييم أولي", "تقييم مبدئي"))
    if is_preliminary:
        st.warning(tr("🟡 Preliminary assessment — verify missing evidence.", "🟡 تقييم مبدئي — يجب التحقق من الأدلة الناقصة."))
    elif result["anomaly_type"] == "TRUE_OPERATIONAL_OUTLIER":
        st.error(tr("🔴 Operational waste detected", "🔴 تم اكتشاف هدر في استهلاك الطاقة"))
        if st.session_state.pop("play_waste_alarm", False):
            alarm_html = """
            <div style="font-family:inherit;color:#dce7f5;font-size:13px;">
              <button id="go-waste-alert"
                style="border:1px solid #ffb169;border-radius:8px;padding:7px 12px;
                       background:#392516;color:#ffe0c2;cursor:pointer;">
                🔊 Play alert
              </button>
              <span id="go-waste-alert-status" style="margin-left:8px;">
                Operational waste alert
              </span>
            </div>
            <script>
            (() => {
              let alreadyPlayed = false;
              function playAlert() {
                if (alreadyPlayed) return;
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                alreadyPlayed = true;
                const ctx = new AudioCtx();
                const notes = [660, 880, 660];
                const start = ctx.currentTime + 0.05;
                notes.forEach((frequency, index) => {
                  const oscillator = ctx.createOscillator();
                  const gain = ctx.createGain();
                  const begin = start + index * 0.55;
                  oscillator.type = "sine";
                  oscillator.frequency.setValueAtTime(frequency, begin);
                  gain.gain.setValueAtTime(0.0001, begin);
                  gain.gain.exponentialRampToValueAtTime(0.13, begin + 0.025);
                  gain.gain.setValueAtTime(0.13, begin + 0.25);
                  gain.gain.exponentialRampToValueAtTime(0.0001, begin + 0.38);
                  oscillator.connect(gain);
                  gain.connect(ctx.destination);
                  oscillator.start(begin);
                  oscillator.stop(begin + 0.4);
                });
                window.setTimeout(() => ctx.close(), 2300);
              }
              const button = document.getElementById("go-waste-alert");
              const status = document.getElementById("go-waste-alert-status");
              button.addEventListener("click", () => {
                try {
                  alreadyPlayed = false;
                  playAlert();
                  status.textContent = "Alert played.";
                } catch (error) {
                  status.textContent = "Sound is unavailable in this browser.";
                }
              });
              try {
                playAlert();
                status.textContent = "If autoplay is blocked, click Play alert.";
              } catch (error) {
                status.textContent = "Click Play alert to enable sound.";
              }
            })();
            </script>
            """
            components.html(alarm_html, height=48)
        if not st.session_state.get("waste_toast_shown", False):
            st.toast(tr("Energy waste detected", "تنبيه: تم اكتشاف هدر في استهلاك الطاقة"), icon="⚡")
            st.session_state["waste_toast_shown"] = True
    else:
        st.success(tr("🟢 Justified seasonal peak (no false alarm)",
                      "🟢 ذروة موسمية مبررة (مفيش إنذار كاذب)"))

    st.write(result[f"executive_summary_{lang}"])

    detection = result["ml_detection"]
    col1, col2, col3 = st.columns(3)
    col1.metric(tr("Actual", "الاستهلاك الفعلي"), f"{detection['actual_kwh']} kWh")
    col2.metric(tr("Expected", "الاستهلاك المتوقع"), f"{detection['expected_kwh']} kWh")
    col3.metric(tr("Deviation", "نسبة الانحراف"), f"{detection['deviation_percentage']}%")

    # 10) الرسم البياني: الفعلي مقابل المتوقع
    st.subheader(tr("📈 Consumption: actual vs expected", "📈 الاستهلاك: الفعلي مقابل المتوقع"))
    file_rows = st.session_state.get("file_rows")
    if file_rows:
        # ملف مرفوع: الرسم من صفوف الملف نفسه بس، من غير أي قراءات متخزنة
        readings = [r for r in file_rows if r["building_id"] == detection["building_id"]]
        stored_count = len(readings)
    else:
        try:
            readings = get_timeseries(detection["building_id"])
        except requests.RequestException:
            readings = []
            st.warning(tr("Could not load the readings history.", "مقدرناش نحمّل القراءات السابقة."))
        stored_count = len(readings)
        # الداتا الحقيقية فيها آلاف القراءات، فنعرض بس يومين قبل الشذوذ ويوم بعده
        if len(readings) > 100:
            center = datetime.fromisoformat(detection["timestamp"])
            start, end = center - timedelta(hours=48), center + timedelta(hours=24)
            readings = [r for r in readings if start <= datetime.fromisoformat(r["timestamp"]) <= end]
        if all(r["timestamp"] != detection["timestamp"] for r in readings):
            readings.append({key: detection[key] for key in ("timestamp", "actual_kwh", "expected_kwh")})

    # التاريخ مكتوب سنة-شهر-يوم ساعة، فالترتيب الأبجدي هو نفسه الترتيب الزمني
    readings.sort(key=lambda r: r["timestamp"])
    labels = [short_time(r["timestamp"]) for r in readings]
    actual = [r["actual_kwh"] for r in readings]
    expected = [r["expected_kwh"] for r in readings]

    chart = go.Figure()
    # نفس نوع الرسم الخطي في السيناريوهات الجاهزة والملفات المرفوعة.
    # تمييز القراءة محل التحليل يظل واضحًا دون تغيير أي قيمة من البيانات.
    chart.add_trace(go.Scatter(
        x=labels, y=actual, mode="lines+markers",
        name=tr("Actual consumption", "الاستهلاك الفعلي"),
        line=dict(width=3, color="#38bdf8"),
        marker=dict(size=7),
    ))
    chart.add_trace(go.Scatter(
        x=labels, y=expected, mode="lines+markers",
        name=tr("Expected consumption", "الاستهلاك المتوقع"),
        line=dict(width=2, dash="dash", color="#34d399"),
        marker=dict(size=6),
    ))
    is_waste = result["anomaly_type"] == "TRUE_OPERATIONAL_OUTLIER"
    point_name = (
        tr("Preliminary point", "نقطة مبدئية") if is_preliminary
        else (tr("Anomaly", "نقطة الهدر") if is_waste else tr("Checked point", "النقطة المفحوصة"))
    )
    point_color = "orange" if is_preliminary else ("#fb7185" if is_waste else "#34d399")
    chart.add_trace(go.Scatter(
        x=[short_time(detection["timestamp"])],
        y=[detection["actual_kwh"]],
        mode="markers",
        name=point_name,
        marker=dict(size=17, color=point_color, symbol="circle-open",
                    line=dict(width=4)),
    ))
    chart.update_layout(
        yaxis_title="kWh",
        xaxis_type="category",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dceaf5" if not st.session_state["light_mode"] else "#20384b"),
        margin=dict(l=18, r=18, t=35, b=18),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,.16)", zeroline=False),
    )
    st.plotly_chart(chart, use_container_width=True)
    if file_rows:
        st.caption(tr("Chart drawn from the uploaded file only. Weather and peer comparison come from the system database.",
                      "الرسم من الملف المرفوع بس. الطقس ومقارنة المباني المثيلة جايين من داتابيز النظام."))
    elif stored_count < 24:
        st.caption(tr(f"Limited sample data: only {stored_count} stored reading(s) for this building.",
                      f"داتا تجريبية محدودة: عدد القراءات المتخزنة للمبنى ده {stored_count} بس."))

    # 11) خطوات التحقيق
    st.subheader(tr("🔎 Investigation steps", "🔎 خطوات التحقيق"))
    for step_index, step in enumerate(result["investigation_steps"]):
        with st.container(border=True, key=f"investigation_step_{step_index}"):
            st.markdown(f"**{step['step_number']}. {step['step_name']}**  `{step['tool_used']}`")
            st.write(step[f"summary_{lang}"])

    # 12) المقارنة بالمباني المثيلة
    st.subheader(tr("🏢 Peer benchmarking", "🏢 المقارنة بالمباني المثيلة"))
    peers = result["peer_benchmark"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(tr("This building", "المبنى ده"), f"{peers['target_deviation_pct']}%")
    col2.metric(tr("Peers average", "متوسط المثائل"), f"{peers['peers_avg_deviation_pct']}%")
    col3.metric(tr("Peer buildings", "عدد المباني"), peers["compared_buildings_count"])
    col4.metric(tr("Evidence strength", "قوة الدليل"), peers["evidence_strength"])
    st.write(peers[f"summary_{lang}"])

    # 13) الحقائق المؤكدة مقابل التفسيرات المحتملة
    evidence = result["evidence"]
    left, right = st.columns(2)
    with left:
        st.subheader(tr("✅ Confirmed findings", "✅ حقائق مؤكدة"))
        for item in evidence[f"confirmed_findings_{lang}"]:
            st.info(item)
    with right:
        st.subheader(tr("❓ Possible explanations", "❓ تفسيرات محتملة"))
        for item in evidence[f"possible_explanations_{lang}"]:
            st.warning(item)

    # 14) التوصيات حسب الأولوية
    st.subheader(tr("🛠️ Recommended actions", "🛠️ الإجراءات المقترحة"))
    for rec in sorted(result["recommendations"], key=lambda r: r["priority"]):
        with st.container(border=True):
            st.markdown(f"**{rec['priority']}. {rec[f'action_{lang}']}**")
            st.caption(rec[f"expected_impact_{lang}"])

    # 15) محاكي التوفير: الحساب هنا في الواجهة من غير طلب للسيرفر
    st.subheader(tr("🎛️ What-if simulator", "🎛️ محاكي التوفير"))
    if is_preliminary:
        st.info(tr(
            "Simulated savings below are conditional on confirming actual operational waste once missing evidence is verified.",
            "الأرقام المعروضة في المحاكي افتراضية ومشروطة بتأكيد وجود هدر فعلي بعد استكمال الأدلة."
        ))
    params = result["simulator_params"]
    if params["excess_kwh"] <= 0:
        st.success(tr("No excess consumption to reduce in this case.",
                      "مفيش استهلاك زائد محتاج تقليل في الحالة دي."))
    else:
        percent = st.slider(
            tr("Reduce the excess by (%)", "نسبة تقليل الاستهلاك الزائد (%)"),
            10, 50, int(round(params["default_reduction_rate"] * 100)),
        )
        saved_kwh = params["excess_kwh"] * percent / 100
        col1, col2, col3 = st.columns(3)
        with col1:
            with st.container(border=True, key="simulator_metric_energy"):
                st.metric(tr("Energy saved", "الطاقة الموفرة"), f"{saved_kwh:.1f} kWh")
        with col2:
            with st.container(border=True, key="simulator_metric_cost"):
                st.metric(tr("Cost saved", "التكلفة الموفرة"), f"{saved_kwh * params['tariff_rate']:.2f}")
        with col3:
            with st.container(border=True, key="simulator_metric_co2"):
                st.metric(tr("CO2 avoided", "انبعاثات تم تجنبها"),
                          f"{saved_kwh * params['co2_factor']:.1f} kg")
        st.caption(params[f"disclaimer_{lang}"])
        st.caption(tr(
            f"Assumed tariff {params['tariff_rate']} per kWh and {params['co2_factor']} kg CO2 per kWh "
            "(scenario inputs, not official Egyptian values).",
            f"التعريفة المفترضة {params['tariff_rate']} للكيلوواط/ساعة ومعامل الانبعاثات "
            f"{params['co2_factor']} كجم (مدخلات للسيناريو، مش قيم رسمية لمصر).",
        ))


# رسالة الاستدامة: توضيح ارتباط هدف المشروع بكفاءة الطاقة ورؤية مصر 2030
st.divider()
st.caption(tr(
    "GreenOps AI supports more informed energy use and operational efficiency — goals aligned with Egypt Vision 2030.",
    "يساعد GreenOps AI على رفع كفاءة استخدام الطاقة واتخاذ قرارات تشغيلية أفضل، بما يتماشى مع توجهات رؤية مصر 2030 للاستدامة وكفاءة الموارد."
))
