import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from shared.schemas import (
    ActionRecommendation,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

SCENARIOS_CATALOG = [
    {
        "scenario_id": "scenario_01",
        "title_en": "Scenario 01: Nighttime Base-Load Spike (True Outlier)",
        "title_ar": "السيناريو 01: ارتفاع استهلاك الكهرباء أثناء الليل (هدر شاذ)",
        "description_en": "Unexplained 60.7% surge at 02:00 AM in a College Laboratory despite mild outdoor weather.",
        "description_ar": "قفزة غير مبررة بنسبة 60.7% الساعة 2 فجراً في مبنى معامل جامعي رغم اعتدال الطقس.",
    },
    {
        "scenario_id": "scenario_02",
        "title_en": "Scenario 02: Weekend High Occupancy Pattern (True Outlier)",
        "title_ar": "السيناريو 02: استهلاك مرتفع خلال عطلة نهاية الأسبوع (هدر شاذ)",
        "description_en": "Building operating at near-weekday load on Sunday afternoon compared to peer campus buildings.",
        "description_ar": "تشغيل المبنى بحمل يقارب أيام الدراسة يوم الأحد ظهراً مقارنة بالمباني المثيلة.",
    },
    {
        "scenario_id": "scenario_03",
        "title_en": "Scenario 03: Sudden Historical Jump (True Outlier)",
        "title_ar": "السيناريو 03: ارتفاع مفاجئ مقارنة بالاستهلاك التاريخي (هدر شاذ)",
        "description_en": "Abrupt 48.5% jump above 30-day rolling baseline during standard afternoon hours.",
        "description_ar": "ارتفاع مفاجئ بنسبة 48.5% فوق المتوسط التاريخي لآخر 30 يوماً خلال ساعات الظهيرة.",
    },
    {
        "scenario_id": "scenario_04",
        "title_en": "Scenario 04: Summer Heatwave Peak (No False Alarm)",
        "title_ar": "السيناريو 04: ذروة موجة الحر الصيفية (استهلاك مبرر بدون إنذار كاذب)",
        "description_en": "High load (460 kWh) correctly identified as a justified seasonal peak via weather & peer data.",
        "description_ar": "استهلاك مرتفع (460 كيلوواط/ساعة) تميّز النظام بذكاء أنه ذروة موسمية مبررة دون إصدار إنذار كاذب.",
    },
]

PRECOMPUTED_RESPONSES: dict[str, GreenOpsAnalysisResponse] = {
    "scenario_01": GreenOpsAnalysisResponse(
        scenario_id="scenario_01",
        from_cache=True,
        anomaly_type="TRUE_OPERATIONAL_OUTLIER",
        ml_detection=MLAnomalyOutput(
            building_id="Rat_education_Denise",
            site_id="Rat",
            sub_primaryspaceusage="College Laboratory",
            sqm=4500.0,
            timestamp="2017-07-15 02:00:00",
            actual_kwh=450.0,
            expected_kwh=280.0,
            excess_kwh=170.0,
            deviation_percentage=60.7,
            severity="High",
        ),
        investigation_steps=[
            InvestigationStep(
                step_number=1,
                step_name="Anomaly Detected",
                tool_used="ml_anomaly_detector",
                summary_en="Detected 450.0 kWh actual usage vs 280.0 kWh expected (+60.7% deviation).",
                summary_ar="تم رصد استهلاك فعلي 450.0 كيلوواط/ساعة مقابل 280.0 متوقع (انحراف +60.7%).",
            ),
            InvestigationStep(
                step_number=2,
                step_name="Historical Data Retrieved",
                tool_used="get_meter_history",
                summary_en="Usage jumped sharply between 01:00 AM (285 kWh) and 02:00 AM (450 kWh) outside operating hours.",
                summary_ar="قفز الاستهلاك بشكل حاد بين 1:00 فجراً (285) و2:00 فجراً (450) خارج ساعات العمل الرسمية.",
            ),
            InvestigationStep(
                step_number=3,
                step_name="Weather Conditions Analyzed",
                tool_used="get_weather_context",
                summary_en="Outdoor temperature at site 'Rat' was 21.8°C, ruling out extreme heatwave cooling demand.",
                summary_ar="درجة الحرارة الخارجية في الموقع كانت 21.8 درجة مئوية، مما ينفي ارتباط الزيادة بموجة حر.",
            ),
            InvestigationStep(
                step_number=4,
                step_name="Peer Building Benchmarking",
                tool_used="compare_peer_buildings",
                summary_en="2 peer College Laboratories on the same campus showed normal deviations (+1.8% avg).",
                summary_ar="مبنيان مثيلان من نفس التصنيف في نفس الحرم الجامعي سجلا استهلاكاً طبيعياً (متوسط انحراف +1.8%).",
            ),
        ],
        peer_benchmark=PeerBenchmarkResult(
            site_id="Rat",
            building_type="College Laboratory",
            compared_buildings_count=2,
            target_deviation_pct=60.7,
            peers_avg_deviation_pct=1.79,
            evidence_strength="HIGH",
            summary_en="Isolated building-level surge (+60.7%) while peer buildings in site 'Rat' remained normal (+1.8%).",
            summary_ar="ارتفاع معزول داخل هذا المبنى فقط (+60.7%) بينما ظلت المباني المثيلة في نفس الموقع طبيعية (+1.8%).",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=[
                "Electricity consumption exceeded the expected nighttime baseline by 170.0 kWh (+60.7%).",
                "Ambient temperature was mild (21.8°C) and peer laboratories showed no simultaneous surge.",
            ],
            confirmed_findings_ar=[
                "تجاوز استهلاك الكهرباء المعدل الليلي المتوقع بمقدار 170.0 كيلوواط/ساعة (+60.7%).",
                "درجة الحرارة الخارجية كانت معتدلة (21.8°م) ولم تسجل المعامل المثيلة أي زيادة متزامنة.",
            ],
            possible_explanations_en=[
                "HVAC scheduling override or chiller left running in active daytime mode overnight.",
                "Unscheduled overnight laboratory equipment operation or lighting circuits left active.",
            ],
            possible_explanations_ar=[
                "بقاء نظام التكييف المركزي يعمل بوضع النهار الكامل طوال الليل نتيجة تجاوز الجدول الزمني.",
                "تشغيل أجهزة معملية أو دوائر إضاءة غير مجدولة خلال ساعات الليل.",
            ],
        ),
        executive_summary_en=(
            "TRUE OPERATIONAL OUTLIER: Building Rat_education_Denise experienced an isolated 60.7% electricity surge "
            "(170 kWh excess) at 02:00 AM. Mild weather (21.8°C) and normal peer baselines confirm internal waste."
        ),
        executive_summary_ar=(
            "هدر تشغيلي شاذ: شهد مبنى Rat_education_Denise ارتفاعاً معزولاً في استهلاك الكهرباء بنسبة 60.7% "
            "(هدر 170 كيلوواط/ساعة) الساعة 2:00 فجراً. اعتدال الطقس واستقرار المباني المثيلة يؤكدان وجود هدر داخلي."
        ),
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="Audit BMS night-setback schedules for HVAC and exhaust fans after 11:00 PM.",
                action_ar="مراجعة جداول الإيقاف الليلي (Night-Setback) لأنظمة التكييف والتهوية بعد الساعة 11 مساءً.",
                expected_impact_en="Eliminates 60%–80% of recurring nighttime base-load waste.",
                expected_impact_ar="يقضي على 60% إلى 80% من هدر الحمل الأساسي الليلي المتكرر.",
            ),
            ActionRecommendation(
                priority=2,
                action_en="Deploy automated midnight load alerts for laboratory power circuits.",
                action_ar="تفعيل تنبيهات آلية عند منتصف الليل لدوائر الطاقة في المعامل.",
                expected_impact_en="Enables rapid facility response within 1 hour of abnormal draw.",
                expected_impact_ar="يتيح استجابة سريعة لفريق الصيانة خلال ساعة واحدة من بدء الاستهلاك غير الطبيعي.",
            ),
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=170.0,
            tariff_rate=0.15,
            co2_factor=0.42,
            default_reduction_rate=0.20,
            potential_energy_savings_kwh=34.0,
            potential_cost_savings=5.10,
            potential_co2_reduction_kg=14.28,
        ),
    ),
    "scenario_02": GreenOpsAnalysisResponse(
        scenario_id="scenario_02",
        from_cache=True,
        anomaly_type="TRUE_OPERATIONAL_OUTLIER",
        ml_detection=MLAnomalyOutput(
            building_id="Rat_education_Colin",
            site_id="Rat",
            sub_primaryspaceusage="College Laboratory",
            sqm=4300.0,
            timestamp="2017-07-16 14:00:00",
            actual_kwh=390.0,
            expected_kwh=250.0,
            excess_kwh=140.0,
            deviation_percentage=56.0,
            severity="High",
        ),
        investigation_steps=[
            InvestigationStep(
                step_number=1,
                step_name="Anomaly Detected",
                tool_used="ml_anomaly_detector",
                summary_en="Detected 390.0 kWh weekend usage vs 250.0 kWh expected (+56.0% deviation).",
                summary_ar="تم رصد استهلاك عطلة أسبوعية 390.0 كيلوواط/ساعة مقابل 250.0 متوقع (+56.0%).",
            ),
            InvestigationStep(
                step_number=2,
                step_name="Calendar & Occupancy Check",
                tool_used="get_building_profile",
                summary_en="Timestamp falls on Sunday afternoon compared to peer campus buildings.",
                summary_ar="التوقيت يوافق يوم الأحد ظهراً مقارنة بالمباني المثيلة في نفس الموقع.",
            ),
            InvestigationStep(
                step_number=3,
                step_name="Peer Building Benchmarking",
                tool_used="compare_peer_buildings",
                summary_en="Peer campus buildings maintained low weekend profiles (+4.2% avg deviation).",
                summary_ar="حافظت المباني المثيلة في الحرم الجامعي على استهلاك عطلة منخفض (متوسط انحراف +4.2%).",
            ),
        ],
        peer_benchmark=PeerBenchmarkResult(
            site_id="Rat",
            building_type="College Laboratory",
            compared_buildings_count=2,
            target_deviation_pct=56.0,
            peers_avg_deviation_pct=4.2,
            evidence_strength="HIGH",
            summary_en="Building followed a weekday load curve on a weekend while peers stayed at weekend baselines.",
            summary_ar="اتبع المبنى منحنى استهلاك أيام الدراسة خلال العطلة بينما التزمت المباني المثيلة بمعدل العطلة.",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=[
                "Weekend consumption exceeded baseline by 140.0 kWh (+56.0%), matching weekday afternoon peaks.",
                "Peer laboratories at site 'Rat' did not exhibit elevated weekend loads.",
            ],
            confirmed_findings_ar=[
                "تجاوز استهلاك العطلة المعدل الطبيعي بمقدار 140.0 كيلوواط/ساعة (+56.0%) ليطابق ذروة أيام الدراسة.",
                "لم تسجل المعامل المثيلة في نفس الموقع أي ارتفاع مماثل خلال العطلة.",
            ],
            possible_explanations_en=[
                "Weekend calendar exception missing in Building Management System (BMS).",
                "Unregistered weekend workshop or maintenance activity without post-event shutdown.",
            ],
            possible_explanations_ar=[
                "عدم ضبط استثناءات عطلة نهاية الأسبوع في نظام إدارة المبنى (BMS).",
                "نشاط صيانة أو ورشة عمل غير مسجلة في العطلة دون إيقاف الأنظمة بعد انتهائها.",
            ],
        ),
        executive_summary_en=(
            "TRUE OPERATIONAL OUTLIER: Building Rat_education_Colin operated at weekday capacity on a Sunday "
            "(+56.0% excess, 140 kWh), indicating missing weekend BMS scheduling rules."
        ),
        executive_summary_ar=(
            "هدر تشغيلي شاذ: عمل مبنى Rat_education_Colin بطاقة أيام الدراسة الكاملة يوم الأحد "
            "(زيادة +56.0% بمقدار 140 كيلوواط/ساعة)، مما يشير لغياب قواعد جدولة العطلات في نظام إدارة المبنى."
        ),
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="Enforce automated weekend eco-mode profiles in the Building Management System.",
                action_ar="تفعيل وضع التوفير الآلي لعطلات نهاية الأسبوع في نظام إدارة المبنى.",
                expected_impact_en="Prevents recurring weekly energy waste across 104 weekend days per year.",
                expected_impact_ar="يمنع هدر الطاقة الأسبوعي المتكرر على مدار 104 أيام عطلة سنوياً.",
            ),
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=140.0,
            tariff_rate=0.15,
            co2_factor=0.42,
            default_reduction_rate=0.20,
            potential_energy_savings_kwh=28.0,
            potential_cost_savings=4.20,
            potential_co2_reduction_kg=11.76,
        ),
    ),
    "scenario_03": GreenOpsAnalysisResponse(
        scenario_id="scenario_03",
        from_cache=True,
        anomaly_type="TRUE_OPERATIONAL_OUTLIER",
        ml_detection=MLAnomalyOutput(
            building_id="Rat_education_Eileen",
            site_id="Rat",
            sub_primaryspaceusage="College Laboratory",
            sqm=4650.0,
            timestamp="2017-07-18 15:00:00",
            actual_kwh=490.0,
            expected_kwh=330.0,
            excess_kwh=160.0,
            deviation_percentage=48.5,
            severity="Medium",
        ),
        investigation_steps=[
            InvestigationStep(
                step_number=1,
                step_name="Anomaly Detected",
                tool_used="ml_anomaly_detector",
                summary_en="Detected 490.0 kWh consumption vs 330.0 kWh expected (+48.5% jump).",
                summary_ar="تم رصد استهلاك 490.0 كيلوواط/ساعة مقابل 330.0 متوقع (قفزة +48.5%).",
            ),
            InvestigationStep(
                step_number=2,
                step_name="Historical Baseline Comparison",
                tool_used="get_meter_history",
                summary_en="Consumption exceeded the 30-day rolling afternoon average by 160.0 kWh.",
                summary_ar="تجاوز الاستهلاك المتوسط التاريخي لفترة الظهيرة لآخر 30 يوماً بمقدار 160.0 كيلوواط/ساعة.",
            ),
            InvestigationStep(
                step_number=3,
                step_name="Peer Building Benchmarking",
                tool_used="compare_peer_buildings",
                summary_en="Peers showed minor afternoon rise (+12.0%) due to warm weather, leaving +36.5% unexplained gap.",
                summary_ar="أظهرت المباني المثيلة ارتفاعاً طفيفاً (+12.0%) بسبب الطقس، مما يترك فجوة +36.5% غير مبررة.",
            ),
        ],
        peer_benchmark=PeerBenchmarkResult(
            site_id="Rat",
            building_type="College Laboratory",
            compared_buildings_count=2,
            target_deviation_pct=48.5,
            peers_avg_deviation_pct=12.0,
            evidence_strength="HIGH",
            summary_en="Target exceeded peer weather-adjusted trend by +36.5%, pointing to simultaneous peak load overlap.",
            summary_ar="تجاوز المبنى اتجاه المباني المثيلة المعدل بالطقس بنسبة +36.5%، مما يشير لتداخل أحمال الذروة.",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=[
                "Afternoon peak jumped 48.5% above historical baseline (160.0 kWh excess).",
                "Peer buildings rose only 12.0%, confirming excess demand beyond weather effects.",
            ],
            confirmed_findings_ar=[
                "قفزت ذروة الظهيرة بنسبة 48.5% فوق المعدل التاريخي (هدر 160.0 كيلوواط/ساعة).",
                "ارتفعت المباني المثيلة بنسبة 12.0% فقط، مما يؤكد وجود حمل زائد يتجاوز تأثير الطقس.",
            ],
            possible_explanations_en=[
                "Simultaneous operation of high-draw equipment during peak afternoon hours.",
                "Degraded cooling efficiency or blocked air intake filters increasing compressor runtime.",
            ],
            possible_explanations_ar=[
                "تشغيل متزامن لمعدات عالية الاستهلاك خلال ساعات ذروة الظهيرة.",
                "انخفاض كفاءة التبريد أو انسداد فلاتر الهواء مما يطيل زمن عمل الضواغط.",
            ],
        ),
        executive_summary_en=(
            "TRUE OPERATIONAL OUTLIER: Building Rat_education_Eileen recorded a +48.5% afternoon surge (160 kWh excess), "
            "outpacing peer weather-driven increases by 36.5%."
        ),
        executive_summary_ar=(
            "هدر تشغيلي شاذ: سجل مبنى Rat_education_Eileen قفزة ظهيرة بنسبة +48.5% (هدر 160 كيلوواط/ساعة)، "
            "متجاوزاً زيادة المباني المثيلة الناتجة عن الطقس بنسبة 36.5%."
        ),
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="Stagger heavy equipment schedules outside 1:00 PM – 4:00 PM peak window.",
                action_ar="إعادة جدولة المعدات الثقيلة خارج نافذة الذروة من 1:00 إلى 4:00 عصراً.",
                expected_impact_en="Reduces afternoon base load and flattens load spikes.",
                expected_impact_ar="يقلل رسوم أحمال الذروة ويحد من القفزات المفاجئة في الاستهلاك.",
            ),
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=160.0,
            tariff_rate=0.15,
            co2_factor=0.42,
            default_reduction_rate=0.20,
            potential_energy_savings_kwh=32.0,
            potential_cost_savings=4.80,
            potential_co2_reduction_kg=13.44,
        ),
    ),
    "scenario_04": GreenOpsAnalysisResponse(
        scenario_id="scenario_04",
        from_cache=True,
        anomaly_type="SEASONAL_PEAK",
        ml_detection=MLAnomalyOutput(
            building_id="Rat_education_Denise",
            site_id="Rat",
            sub_primaryspaceusage="College Laboratory",
            sqm=4500.0,
            timestamp="2017-07-20 14:00:00",
            actual_kwh=460.0,
            expected_kwh=445.0,
            excess_kwh=15.0,
            deviation_percentage=3.4,
            severity="Low",
        ),
        investigation_steps=[
            InvestigationStep(
                step_number=1,
                step_name="Seasonal Baseline Evaluated",
                tool_used="ml_anomaly_detector",
                summary_en="High absolute load (460.0 kWh) aligns closely with season-adjusted expectation (445.0 kWh, +3.4%).",
                summary_ar="الاستهلاك المرتفع (460.0 كيلوواط/ساعة) يتطابق مع التوقع المعدل موسمياً (445.0، انحراف +3.4%).",
            ),
            InvestigationStep(
                step_number=2,
                step_name="Weather Conditions Analyzed",
                tool_used="get_weather_context",
                summary_en="Outdoor temperature reached 38.5°C (peak summer cooling load), explaining elevated HVAC draw.",
                summary_ar="وصلت درجة الحرارة الخارجية إلى 38.5 درجة مئوية، مما يفسر ارتفاع سحب التكييف الطبيعي.",
            ),
            InvestigationStep(
                step_number=3,
                step_name="Peer Building Benchmarking",
                tool_used="compare_peer_buildings",
                summary_en="All peer campus buildings showed a synchronized seasonal rise (+4.1% avg), confirming campus-wide demand.",
                summary_ar="أظهرت جميع المباني المثيلة في الحرم ارتفاعاً موسمياً متزامناً (+4.1%)، مما يؤكد طبيعية الحمل.",
            ),
        ],
        peer_benchmark=PeerBenchmarkResult(
            site_id="Rat",
            building_type="College Laboratory",
            compared_buildings_count=2,
            target_deviation_pct=3.4,
            peers_avg_deviation_pct=4.1,
            evidence_strength="LOW",
            summary_en="No isolated anomaly: target building (+3.4%) tracked peer buildings (+4.1%) during peak summer heat.",
            summary_ar="لا يوجد شذوذ معزول: المبنى (+3.4%) تحرك بنفس معدل المباني المثيلة (+4.1%) أثناء ذروة الصيف.",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=[
                "High electricity demand (460.0 kWh) is fully explained by extreme outdoor temperature (38.5°C) and synchronized peer building load.",
                "Peer laboratories exhibited identical consumption trends, consistent with a campus-wide weather response rather than an isolated anomaly.",
            ],
            confirmed_findings_ar=[
                "ارتفاع الاستهلاك (460.0 كيلوواط/ساعة) مبرر بالكامل بارتفاع الحرارة الخارجية (38.5°م) والنشاط الدراسي.",
                "المعامل المثيلة أظهرت نفس الاتجاه، مما ينفي وجود عطل أو هدر معزول داخل المبنى.",
            ],
            possible_explanations_en=[
                "Normal peak cooling demand during summer heatwave across peer campus buildings.",
            ],
            possible_explanations_ar=[
                "طلب تبريد طبيعي مرتفع خلال موجة الحر الصيفية بالتزامن مع المباني المثيلة.",
            ],
        ),
        executive_summary_en=(
            "JUSTIFIED SEASONAL PEAK (NO FALSE ALARM): Although consumption reached 460.0 kWh, weather context (38.5°C) "
            "and peer benchmarking (+4.1%) confirm normal seasonal operation rather than energy waste."
        ),
        executive_summary_ar=(
            "ذروة موسمية مبررة (بدون إنذار كاذب): رغم وصول الاستهلاك إلى 460.0 كيلوواط/ساعة، تؤكد بيانات الطقس (38.5°م) "
            "والمباني المثيلة (+4.1%) أن الاستهلاك طبيعي ومبرر موسمياً وليس هدراً."
        ),
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="No corrective maintenance required; continue standard peak-load monitoring.",
                action_ar="لا حاجة لأي إجراء صيانة تصحيحي؛ الاستمرار في المراقبة القياسية لأحمال الذروة.",
                expected_impact_en="Prevents unnecessary technician dispatch and eliminates false-positive alerts.",
                expected_impact_ar="يمنع إرسال فرق الصيانة دون داعٍ ويقضي على الإنذارات الكاذبة.",
            ),
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=0.0,
            tariff_rate=0.15,
            co2_factor=0.42,
            default_reduction_rate=0.20,
            potential_energy_savings_kwh=0.0,
            potential_cost_savings=0.0,
            potential_co2_reduction_kg=0.0,
        ),
    ),
}