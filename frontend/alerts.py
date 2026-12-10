import html
"""
Standalone Alert System for GreenOps AI.
Reads Backend & Agent verdicts directly without recalculating or altering numbers.
"""
from datetime import datetime
import streamlit as st


def _format_timestamp(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%b %d, %Y — %I:%M %p")
    except ValueError:
        return ts


def _short_building_name(building_id: str) -> str:
    parts = building_id.split("_")
    return f"{parts[-1]} ({building_id})" if len(parts) > 1 else building_id


def classify_alert(analysis_result: dict) -> dict:
    """يحدد مستوى التنبيه بناءً على مخرجات الـ Backend والـ Agent فقط."""
    summary_en = analysis_result.get("executive_summary_en", "")
    summary_ar = analysis_result.get("executive_summary_ar", "")
    anomaly_type = analysis_result.get("anomaly_type", "")
    detection = analysis_result.get("ml_detection", {})
    deviation = detection.get("deviation_percentage", 0)

    is_preliminary = summary_en.startswith("PRELIMINARY ASSESSMENT") or summary_ar.startswith(
        ("تقييم أولي", "تقييم مبدئي")
    )

    if is_preliminary:
        return {
            "level": "PRELIMINARY",
            "icon": "🟡",
            "priority_en": "Caution — Preliminary Assessment",
            "priority_ar": "تنبيه للمراجعة — تقييم مبدئي",
            "headline_en": "🟡 Preliminary Assessment — Missing Evidence",
            "headline_ar": "🟡 تقييم مبدئي — أدلة غير مكتملة",
            "core_msg_en": "Insufficient evidence to issue a conclusive classification.",
            "core_msg_ar": "الأدلة غير كافية لإصدار تصنيف مؤكد.",
            "border_color": "#eab308",
            "bg_color": "rgba(234, 179, 8, 0.12)",
            "badge_bg": "#ca8a04",
        }

    if anomaly_type == "TRUE_OPERATIONAL_OUTLIER":
        return {
            "level": "HIGH_PRIORITY",
            "icon": "🔴",
            "priority_en": "High Priority — Investigation Needed",
            "priority_ar": "أولوية عالية — يتطلب التحقيق",
            "headline_en": "🔴 Potential Operational Waste Detected",
            "headline_ar": "🔴 تم اكتشاف انحراف تشغيلي محتمل",
            "core_msg_en": "Potential operational deviation detected requiring investigation (strong indicator, not final proof of fault).",
            "core_msg_ar": "تم اكتشاف انحراف تشغيلي محتمل يحتاج إلى التحقيق (مؤشر قوي يستحق الفحص وليس إثباتاً نهائياً لعطل).",
            "border_color": "#ef4444",
            "bg_color": "rgba(239, 68, 68, 0.12)",
            "badge_bg": "#dc2626",
        }

    if anomaly_type == "SEASONAL_PEAK":
        return {
            "level": "INFORMATIONAL",
            "icon": "🟢",
            "priority_en": "Informational — Justified Peak",
            "priority_ar": "معلوماتي — ذروة موسمية مبررة",
            "headline_en": "🟢 Justified Seasonal Peak (No False Alarm)",
            "headline_ar": "🟢 ذروة موسمية مبررة (لا يوجد إنذار هدر)",
            "core_msg_en": "Consumption aligns with weather conditions and peer buildings; no evidence to issue an operational waste alert.",
            "core_msg_ar": "الزيادة متوافقة مع الظروف الجوية وسلوك المباني النظيرة؛ لا يوجد ما يدعم إصدار إنذار هدر تشغيلي.",
            "border_color": "#22c55e",
            "bg_color": "rgba(34, 197, 94, 0.12)",
            "badge_bg": "#16a34a",
        }

    return {
        "level": "NEUTRAL",
        "icon": "⚪",
        "priority_en": "Neutral — Normal Operation",
        "priority_ar": "محايد — حالة طبيعية",
        "headline_en": "⚪ Normal Consumption Status",
        "headline_ar": "⚪ حالة استهلاك طبيعية",
        "core_msg_en": f"No deviation detected requiring an alert ({deviation:+}%).",
        "core_msg_ar": f"لم يتم اكتشاف انحراف يستدعي التنبيه ({deviation:+}%).",
        "border_color": "#94a3b8",
        "bg_color": "rgba(148, 163, 184, 0.12)",
        "badge_bg": "#64748b",
    }


def _trigger_toast_once(analysis_result: dict, state: dict, lang: str) -> None:
    """يعرض إشعار Toast منبثق مرة واحدة لكل نتيجة تحليل جديدة."""
    det = analysis_result.get("ml_detection", {})
    event_id = f"{det.get('building_id')}|{det.get('timestamp')}|{state['level']}"
    if st.session_state.get("_last_toasted_alert") == event_id:
        return
    st.session_state["_last_toasted_alert"] = event_id

    building = det.get("building_id", "")
    dev = det.get("deviation_percentage", 0)
    if state["level"] == "HIGH_PRIORITY":
        st.toast(
            f"🚨 {building}: Potential operational waste ({dev:+}%)"
            if lang == "en"
            else f"🚨 {building}: انحراف تشغيلي محتمل ({dev:+}%)",
            icon="🔴",
        )
        if "alerts_history" not in st.session_state:
            st.session_state["alerts_history"] = []
        if all(a["id"] != event_id for a in st.session_state["alerts_history"]):
            st.session_state["alerts_history"].insert(
                0,
                {
                    "id": event_id,
                    "building_id": building,
                    "timestamp": det.get("timestamp", ""),
                    "deviation_pct": dev,
                    "excess_kwh": det.get("excess_kwh", 0),
                },
            )
    elif state["level"] == "PRELIMINARY":
        st.toast(
            f"🟡 {building}: Preliminary assessment — verify missing evidence"
            if lang == "en"
            else f"🟡 {building}: تقييم مبدئي — يرجى استكمال الأدلة الناقصة",
            icon="🟡",
        )
    elif state["level"] == "INFORMATIONAL":
        st.toast(
            f"🟢 {building}: Justified seasonal peak — no waste alert"
            if lang == "en"
            else f"🟢 {building}: ذروة موسمية مبررة — لا يوجد إنذار هدر",
            icon="🟢",
        )


def render_alert_sidebar(lang: str = "en") -> None:
    """يعرض سجل التنبيهات عالية الأولوية في القائمة الجانبية بشكل مستقل."""
    st.sidebar.divider()
    history = st.session_state.get("alerts_history", [])
    title = f"🔔 Active Alerts ({len(history)})" if lang == "en" else f"🔔 سجل التنبيهات ({len(history)})"
    st.sidebar.subheader(title)
    if not history:
        st.sidebar.caption(
            "No high-priority alerts triggered yet."
            if lang == "en"
            else "لم يتم تسجيل تنبيهات عالية الأولوية بعد."
        )
        return

    for item in history:
        st.sidebar.error(
            f"🔴 **{item['building_id']}**\n\n"
            f"🕒 {_format_timestamp(item['timestamp'])}\n\n"
            f"📈 Deviation: **+{item['deviation_pct']}%** (+{item['excess_kwh']} kWh)"
            if lang == "en"
            else f"🔴 **{item['building_id']}**\n\n"
            f"🕒 {_format_timestamp(item['timestamp'])}\n\n"
            f"📈 الانحراف: **+{item['deviation_pct']}%** (+{item['excess_kwh']} ك.و.س)"
        )
    if st.sidebar.button("Clear alerts" if lang == "en" else "مسح التنبيهات", key="clear_alerts_history"):
        st.session_state["alerts_history"] = []
        st.rerun()


def render_alert(analysis_result: dict, lang: str = "en") -> None:
    """
    الدالة المستقلة المسؤولة عن عرض بطاقة التنبيه (Alert Card) كاملة
    من واقع مخرجات الـ Backend والـ Agent.
    """
    if not analysis_result:
        return

    state = classify_alert(analysis_result)
    _trigger_toast_once(analysis_result, state, lang)

    det = analysis_result.get("ml_detection", {})
    evidence = analysis_result.get("evidence", {})
    findings = evidence.get(f"confirmed_findings_{lang}", [])[:3]
    explanations = evidence.get(f"possible_explanations_{lang}", [])
    recs = sorted(analysis_result.get("recommendations", []), key=lambda r: r.get("priority", 1))
    top_action = html.escape(str(recs[0].get(f"action_{lang}", ""))) if recs else ""

    building_label = html.escape(str(_short_building_name(det.get("building_id", "Unknown"))))
    time_label = html.escape(str(_format_timestamp(det.get("timestamp", ""))))
    dev_val = det.get("deviation_percentage", 0)
    dev_label = html.escape(f"{dev_val:+}%")

    why_raw = explanations[0] if explanations else analysis_result.get(f"executive_summary_{lang}", "")
    why_text = html.escape(str(why_raw))
    evidence_bullets = "".join(f"<li>{html.escape(str(item))}</li>" for item in findings)

    if lang == "ar":
        labels = {
            "status": "مستوى التنبيه",
            "building": "المبنى",
            "time": "وقت الاكتشاف",
            "deviation": "نسبة الانحراف",
            "evidence": "أهم الأدلة الداعمة",
            "why": "لماذا ظهر هذا التنبيه؟",
            "action": "الإجراء المقترح للمسؤول",
        }
    else:
        labels = {
            "status": "Alert Status",
            "building": "Building",
            "time": "Timestamp",
            "deviation": "Detected Deviation",
            "evidence": "Key Supporting Evidence",
            "why": "Why was this flagged?",
            "action": "Recommended Action",
        }

    st.markdown(
        f"""
        <div style="
            border: 2px solid {state['border_color']};
            background: {state['bg_color']};
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin: 0.75rem 0 1.1rem 0;
        ">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.6rem;">
                <span style="font-size:1.25rem; font-weight:800;">{state[f'headline_{lang}']}</span>
                <span style="background:{state['badge_bg']}; color:#ffffff; padding:0.25rem 0.75rem; border-radius:999px; font-size:0.85rem; font-weight:700;">
                    {labels['status']}: {state[f'priority_{lang}']}
                </span>
            </div>
            <p style="margin:0 0 0.85rem 0; font-size:0.98rem; opacity:0.95;">
                {state[f'core_msg_{lang}']}
            </p>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:0.6rem; margin-bottom:0.85rem;">
                <div><strong>🏢 {labels['building']}:</strong> {building_label}</div>
                <div><strong>🕒 {labels['time']}:</strong> {time_label}</div>
                <div><strong>📈 {labels['deviation']}:</strong> {dev_label}</div>
            </div>
            <div style="margin-bottom:0.65rem;">
                <strong>🔎 {labels['evidence']}:</strong>
                <ul style="margin:0.3rem 0 0.3rem 1.2rem; padding:0;">{evidence_bullets}</ul>
            </div>
            <div style="margin-bottom:0.55rem;">
                <strong>❓ {labels['why']}:</strong> {why_text}
            </div>
            <div>
                <strong>🛠️ {labels['action']}:</strong> {top_action}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
