import os
from datetime import datetime

import plotly.graph_objects as go
import requests
import streamlit as st

# 1) عنوان الـ backend (على جهازك دلوقتي، وبعدين هيبقى رابط Render)
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# 2) إعدادات الصفحة (لازم تكون أول أمر Streamlit)
st.set_page_config(page_title="GreenOps AI", page_icon="⚡", layout="wide")

# 3) اختيار اللغة من القائمة الجانبية
language = st.sidebar.radio("Language / اللغة", ["العربية", "English"])
lang = "ar" if language == "العربية" else "en"


def tr(en, ar):
    """يرجع النص حسب اللغة المختارة."""
    return ar if lang == "ar" else en


# 4) العربي يتكتب من اليمين للشمال
if lang == "ar":
    st.markdown(
        "<style>[data-testid='stMain'] {direction: rtl; text-align: right;}"
        "[data-testid='stPlotlyChart'], [data-testid='stSlider'] {direction: ltr;}"
        "[data-testid='stMetricValue'] {direction: ltr; text-align: right;}</style>",
        unsafe_allow_html=True,
    )


# 5) دوال الكلام مع الـ backend
def get_scenarios():
    response = requests.get(f"{API_URL}/scenarios", timeout=90)
    response.raise_for_status()
    return response.json()["scenarios"]


def analyze(scenario_id):
    response = requests.post(
        f"{API_URL}/analyze", json={"scenario_id": scenario_id}, timeout=90
    )
    response.raise_for_status()
    return response.json()


def get_timeseries(building_id):
    response = requests.get(f"{API_URL}/buildings/{building_id}/timeseries", timeout=90)
    response.raise_for_status()
    return response.json()["readings"]


def short_time(timestamp):
    """يحول 2017-07-15 02:00:00 إلى 15/07 02:00"""
    return datetime.fromisoformat(timestamp).strftime("%d/%m %H:%M")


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

# 8) اعرض كل سيناريو في كارت
st.subheader(tr("Choose a scenario", "اختار سيناريو"))
columns = st.columns(2)

for index, scenario in enumerate(scenarios):
    with columns[index % 2]:
        with st.container(border=True):
            st.markdown(f"**{scenario[f'title_{lang}']}**")
            st.write(scenario[f"description_{lang}"])
            if st.button(tr("Analyze", "حلّل"), key=scenario["scenario_id"]):
                try:
                    # بنحفظ النتيجة عشان متتمسحش لما اللغة تتغير
                    st.session_state["result"] = analyze(scenario["scenario_id"])
                except requests.RequestException:
                    st.error(tr("Analysis failed, try again.", "التحليل فشل، جرّب تاني."))

# 9) اعرض ملخص النتيجة
result = st.session_state.get("result")

if result:
    st.divider()

    if result["anomaly_type"] == "TRUE_OPERATIONAL_OUTLIER":
        st.error(tr("🔴 Operational waste detected", "🔴 هدر تشغيلي شاذ"))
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
    try:
        readings = get_timeseries(detection["building_id"])
    except requests.RequestException:
        readings = []
        st.warning(tr("Could not load the readings history.", "مقدرناش نحمّل القراءات السابقة."))

    stored_count = len(readings)
    # لو نقطة الشذوذ مش موجودة في القراءات، نضيفها من نتيجة التحليل
    if all(r["timestamp"] != detection["timestamp"] for r in readings):
        readings.append({key: detection[key] for key in ("timestamp", "actual_kwh", "expected_kwh")})

    # التاريخ مكتوب سنة-شهر-يوم ساعة، فالترتيب الأبجدي هو نفسه الترتيب الزمني
    readings.sort(key=lambda r: r["timestamp"])
    labels = [short_time(r["timestamp"]) for r in readings]
    actual = [r["actual_kwh"] for r in readings]
    expected = [r["expected_kwh"] for r in readings]

    chart = go.Figure()
    chart.add_trace(go.Scatter(x=labels, y=actual, mode="lines+markers",
                               name=tr("Actual", "الفعلي")))
    chart.add_trace(go.Scatter(x=labels, y=expected, mode="lines+markers",
                               name=tr("Expected", "المتوقع"), line=dict(dash="dash")))
    is_waste = result["anomaly_type"] == "TRUE_OPERATIONAL_OUTLIER"
    chart.add_trace(go.Scatter(
        x=[short_time(detection["timestamp"])],
        y=[detection["actual_kwh"]],
        mode="markers",
        name=tr("Anomaly", "نقطة الشذوذ") if is_waste else tr("Checked point", "النقطة المفحوصة"),
        marker=dict(size=18, color="red" if is_waste else "green", symbol="circle-open",
                    line=dict(width=4)),
    ))
    chart.update_layout(yaxis_title="kWh", xaxis_type="category",
                        legend=dict(orientation="h", y=1.15))
    st.plotly_chart(chart)
    if stored_count < 24:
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
