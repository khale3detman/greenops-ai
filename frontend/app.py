import csv
import io
import os
import threading
from datetime import datetime, timedelta

import plotly.graph_objects as go
import requests
import streamlit as st

try:
    from frontend.alerts import render_alert, render_alert_sidebar
except ImportError:
    from alerts import render_alert, render_alert_sidebar

# 1) عنوان الـ backend (على جهازك دلوقتي، وبعدين هيبقى رابط Render)
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# 2) إعدادات الصفحة (لازم تكون أول أمر Streamlit)
st.set_page_config(page_title="GreenOps AI", page_icon="⚡", layout="wide")

# 3) ?????? ????? ?? ??????? ???????? (????? ?????? ?? ?????? ???? ?? ????)
language = st.sidebar.radio(
    "Language / اللغة",
    ["العربية", "English"],
    horizontal=True,
    key="fixed_lang_toggle",
)
lang = "ar" if language == "العربية" else "en"


def tr(en, ar):
    """???? ???? ??? ????? ????????."""
    return ar if lang == "ar" else en


# 4) ????? ???? ??????? ?? ??? DOM ?????? ???? ???? ?????? ??? ????? ?????
_direction_css = (
    "[data-testid='stMain'] {direction: rtl; text-align: right;}"
    "[data-testid='stPlotlyChart'], [data-testid='stSlider'] {direction: ltr;}"
    "[data-testid='stMetricValue'] {direction: ltr; text-align: right;}"
    if lang == "ar"
    else "[data-testid='stMain'] {direction: ltr; text-align: left;}"
)
_style_tag = (
    "<style>"
    "[data-testid='stSidebar'] {direction: ltr; text-align: left;}"
    "[data-testid='stSidebar'] [data-testid='stRadio'] > div {flex-direction: row; gap: 1rem;}"
    f"{_direction_css}"
    "</style>"
)
if hasattr(st, "html"):
    st.html(_style_tag)
else:
    st.markdown(_style_tag, unsafe_allow_html=True)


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
    st.session_state["file_rows"] = file_rows
    try:
        with st.spinner(tr("Analyzing...", "جاري التحليل...")):
            st.session_state["result"] = analyze(payload)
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


# 6) العنوان
st.title("⚡ GreenOps AI")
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
scenarios_tab, upload_tab = st.tabs([tr("Ready scenarios", "سيناريوهات جاهزة"),
                                     tr("Upload CSV", "رفع ملف CSV")])

with scenarios_tab:
    st.subheader(tr("Choose a scenario", "اختار سيناريو"))
    columns = st.columns(2)
    for index, scenario in enumerate(scenarios):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{scenario[f'title_{lang}']}**")
                st.write(scenario[f"description_{lang}"])
                if st.button(tr("Analyze", "حلّل"), key=scenario["scenario_id"]):
                    run_analysis({"scenario_id": scenario["scenario_id"]})

with upload_tab:
    st.write(tr("Each row is one reading to investigate. The expected value is taken from the file "
                "(it should come from the ML model). Start from the sample file.",
                "كل صف في الملف هو قراءة محتاجة تحقيق. القيمة المتوقعة بتتاخد من الملف "
                "(المفروض تكون طالعة من موديل ML). ابدأ من الملف النموذجي."))
    st.download_button(tr("Download sample file", "حمّل ملف نموذجي"), SAMPLE_CSV,
                       file_name="greenops_sample.csv", mime="text/csv")
    uploaded = st.file_uploader(tr("Choose a CSV file", "اختار ملف CSV"), type="csv")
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

    render_alert(result, lang=lang)
    summary_en = result.get("executive_summary_en", "")
    summary_ar = result.get("executive_summary_ar", "")
    is_preliminary = summary_en.startswith("PRELIMINARY ASSESSMENT") or summary_ar.startswith(("تقييم مبدئي", "تقييم أولي"))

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
    if file_rows:
        # قراءات الملف ممكن تكون في أيام متباعدة، فالأعمدة أوضح من الخط
        fade = [1.0 if r["timestamp"] == detection["timestamp"] else 0.35 for r in readings]
        chart.add_trace(go.Bar(x=labels, y=actual, name=tr("Actual", "الفعلي"),
                               marker=dict(opacity=fade), text=actual, textposition="outside"))
        chart.add_trace(go.Bar(x=labels, y=expected, name=tr("Expected", "المتوقع"),
                               marker=dict(opacity=fade), text=expected, textposition="outside"))
    else:
        chart.add_trace(go.Scatter(x=labels, y=actual, mode="lines+markers",
                                   name=tr("Actual", "الفعلي")))
        chart.add_trace(go.Scatter(x=labels, y=expected, mode="lines+markers",
                                   name=tr("Expected", "المتوقع"), line=dict(dash="dash")))
        is_waste = result["anomaly_type"] == "TRUE_OPERATIONAL_OUTLIER"
        point_name = (
            tr("Preliminary point", "نقطة مبدئية") if is_preliminary
            else (tr("Anomaly", "نقطة الشذوذ") if is_waste else tr("Checked point", "النقطة المفحوصة"))
        )
        point_color = "orange" if is_preliminary else ("red" if is_waste else "green")
        chart.add_trace(go.Scatter(
            x=[short_time(detection["timestamp"])],
            y=[detection["actual_kwh"]],
            mode="markers",
            name=point_name,
            marker=dict(size=18, color=point_color, symbol="circle-open",
                        line=dict(width=4)),
        ))
    chart.update_layout(yaxis_title="kWh", xaxis_type="category",
                        legend=dict(orientation="h", y=1.15))
    st.plotly_chart(chart)
    if file_rows:
        st.caption(tr("Chart drawn from the uploaded file only. Weather and peer comparison come from the system database.",
                      "الرسم من الملف المرفوع بس. الطقس ومقارنة المباني المثيلة جايين من داتابيز النظام."))
    elif stored_count < 24:
        st.caption(tr(f"Limited sample data: only {stored_count} stored reading(s) for this building.",
                      f"داتا تجريبية محدودة: عدد القراءات المتخزنة للمبنى ده {stored_count} بس."))

    # 11) خطوات التحقيق
    st.subheader(tr("🔎 Investigation steps", "🔎 خطوات التحقيق"))
    for step in result["investigation_steps"]:
        with st.container(border=True):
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
        col1.metric(tr("Energy saved", "الطاقة الموفرة"), f"{saved_kwh:.1f} kWh")
        col2.metric(tr("Cost saved", "التكلفة الموفرة"), f"{saved_kwh * params['tariff_rate']:.2f}")
        col3.metric(tr("CO2 avoided", "انبعاثات تم تجنبها"),
                    f"{saved_kwh * params['co2_factor']:.1f} kg")
        st.caption(params[f"disclaimer_{lang}"])
        st.caption(tr(
            f"Assumed tariff {params['tariff_rate']} per kWh and {params['co2_factor']} kg CO2 per kWh "
            "(scenario inputs, not official Egyptian values).",
            f"التعريفة المفترضة {params['tariff_rate']} للكيلوواط/ساعة ومعامل الانبعاثات "
            f"{params['co2_factor']} كجم (مدخلات للسيناريو، مش قيم رسمية لمصر).",
        ))

render_alert_sidebar(lang=lang)
