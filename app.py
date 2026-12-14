from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo
from io import BytesIO
import hashlib
import html
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# 1. Configuration
# =========================================================

st.set_page_config(
    page_title="ระบบประเมินตัวอย่างน้ำ",
    page_icon="💧",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "best_model.pkl"
METRICS_PATH = BASE_DIR / "outputs" / "test_metrics.json"

MIN_FEATURES = 6

EXPECTED_FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

OPTIONAL_FEATURES = {"ph", "Sulfate", "Trihalomethanes"}
REQUIRED_FEATURES = [f for f in EXPECTED_FEATURES if f not in OPTIONAL_FEATURES]

LABELS = {
    "ph": "pH",
    "Hardness": "ความกระด้าง — Hardness",
    "Solids": "ของแข็งละลายน้ำ — Solids",
    "Chloramines": "คลอรามีน — Chloramines",
    "Sulfate": "ซัลเฟต — Sulfate",
    "Conductivity": "การนำไฟฟ้า — Conductivity",
    "Organic_carbon": "คาร์บอนอินทรีย์ — Organic carbon",
    "Trihalomethanes": "ไตรฮาโลมีเทน — Trihalomethanes",
    "Turbidity": "ความขุ่น — Turbidity",
}

SAFE_TEXT = "ดื่มได้"
UNSAFE_TEXT = "ดื่มไม่ได้"
PREDICTION_WARNING = "(ห้ามใช้ผลทำนายเพียงอย่างเดียวเพื่อตัดสินใจบริโภคน้ำ)"
MEDIAN_NOTE = "ระบบจะเติมค่าที่ขาดด้วยค่ามัธยฐาน (Median) ที่คำนวณจากชุดข้อมูลฝึกและบันทึกไว้ใน Pipeline ของโมเดล ไม่ใช่ค่าที่ตรวจวัดจริง"
INSUFFICIENT_TEXT = "ข้อมูลไม่เพียงพอ"
INVALID_TEXT = "ข้อมูลไม่ถูกต้อง"

RESULT_COLUMNS = [
    "ลำดับตัวอย่าง",
    "ผลประเมิน",
    "ค่าที่กรอก",
    "ค่าที่ระบบเติม",
    "หมายเหตุ",
]

DISCLAIMER = (
    "ระบบนี้เป็นการประเมินด้วยแบบจำลอง Machine Learning "
    "ไม่ใช่ผลตรวจจากห้องปฏิบัติการหรือการรับรองความปลอดภัย "
    "ห้ามใช้ผลทำนายเพียงอย่างเดียวเพื่อตัดสินใจบริโภคน้ำ"
)


# =========================================================
# 2. Load model
# =========================================================

@st.cache_resource
def load_artifact(path, modified_time):
    # โหลดเฉพาะไฟล์โมเดลที่สร้างเองหรือเชื่อถือได้
    artifact = joblib.load(path)

    if not isinstance(artifact, dict):
        raise ValueError("รูปแบบไฟล์โมเดลไม่ถูกต้อง")

    required = {"pipeline", "features", "threshold", "score_type"}
    missing = required - set(artifact)

    if missing:
        raise ValueError(f"ไฟล์โมเดลขาดข้อมูล: {sorted(missing)}")

    features = list(artifact["features"])

    if (
        len(features) != 9
        or set(features) != set(EXPECTED_FEATURES)
    ):
        raise ValueError("ฟีเจอร์ของโมเดลไม่ตรงกับฟีเจอร์น้ำทั้ง 9 ค่า")

    threshold = float(artifact["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("Threshold ไม่ถูกต้อง")

    if artifact["score_type"] not in {
        "predict_proba",
        "decision_function",
    }:
        raise ValueError("ไม่รองรับชนิดคะแนนของโมเดล")

    if list(artifact["pipeline"].classes_) != [0, 1]:
        raise ValueError("โมเดลต้องมี classes_ เป็น [0, 1]")

    return artifact


def load_test_metrics(artifact):
    """
    ตรวจชื่อโมเดล Threshold และชนิดคะแนนให้ตรงกันเบื้องต้น
    ควรเก็บ JSON และ PKL จากการฝึกครั้งเดียวกันเสมอ
    """
    if not METRICS_PATH.exists():
        return None

    try:
        metrics = json.loads(
            METRICS_PATH.read_text(encoding="utf-8")
        )

        if metrics.get("selected_model") != artifact.get("model_name"):
            return None

        if metrics.get("score_type") != artifact["score_type"]:
            return None

        if not np.isclose(
            float(metrics["threshold"]),
            float(artifact["threshold"]),
            rtol=0,
            atol=1e-12,
        ):
            return None

        accuracy = float(metrics["accuracy"])
        if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
            return None

        return metrics

    except (OSError, ValueError, KeyError, TypeError):
        return None


if not MODEL_PATH.exists():
    st.error("ไม่พบ outputs/best_model.pkl")
    st.stop()

try:
    model_version = MODEL_PATH.stat().st_mtime_ns
    artifact = load_artifact(str(MODEL_PATH), model_version)

except Exception as exc:
    st.error(f"โหลดโมเดลไม่สำเร็จ: {exc}")
    st.info("ใช้เวอร์ชันไลบรารีเดียวกับตอนฝึกโมเดล")
    st.stop()

pipeline = artifact["pipeline"]
features = list(artifact["features"])
threshold = float(artifact["threshold"])
score_type = artifact["score_type"]
test_metrics = load_test_metrics(artifact)

# ล้างผลเก่าเมื่อเปลี่ยนไฟล์โมเดล
if st.session_state.get("model_version") != model_version:
    st.session_state.pop("manual_result", None)
    st.session_state.pop("csv_result", None)
    st.session_state["model_version"] = model_version


# =========================================================
# 3. Prepare input and evaluate each record
# =========================================================

def evaluate_records(data):
    if data.empty:
        raise ValueError("ไม่มีตัวอย่างสำหรับประเมิน")

    if data.columns.duplicated().any():
        raise ValueError("พบชื่อคอลัมน์ซ้ำ")

    missing_columns = [f for f in features if f not in data.columns]
    if missing_columns:
        raise ValueError(
            "ไฟล์ขาดคอลัมน์: "
            + ", ".join(missing_columns)
            + " ต้องมีคอลัมน์ครบทั้ง 9 โดยเว้นว่างได้เฉพาะ pH, Sulfate และ Trihalomethanes"
        )

    reserved = set(RESULT_COLUMNS).intersection(data.columns)
    if reserved:
        raise ValueError(
            "ชื่อคอลัมน์ชนกับคอลัมน์ผลลัพธ์: "
            + ", ".join(sorted(reserved))
        )

    original = data.reset_index(drop=True).copy()
    raw = original[features].replace(
        r"^\s*$", np.nan, regex=True
    )
    numeric = raw.apply(pd.to_numeric, errors="coerce")

    # ข้อความที่ไม่ใช่ตัวเลขไม่ถือเป็น missing ที่เติมได้
    nonnumeric = raw.notna() & numeric.isna()
    infinite = pd.DataFrame(
        np.isinf(numeric.to_numpy(dtype=float)),
        index=numeric.index,
        columns=features,
    )
    negative = numeric.lt(0)

    invalid_cells = nonnumeric | infinite | negative
    valid_cells = numeric.notna() & ~invalid_cells

    entered_count = valid_cells.sum(axis=1).astype(int)
    invalid_rows = invalid_cells.any(axis=1)

    eligible = (
        ~invalid_rows
        & valid_cells[REQUIRED_FEATURES].all(axis=1)
    )

    result = original.copy()
    result.insert(
        0, "ลำดับตัวอย่าง", np.arange(1, len(result) + 1)
    )

    result["ผลประเมิน"] = INSUFFICIENT_TEXT
    result["ค่าที่กรอก"] = entered_count
    result["ค่าที่ระบบเติม"] = 0
    result["หมายเหตุ"] = ""

    for index in result.index:
        if invalid_rows.loc[index]:
            bad_columns = invalid_cells.columns[
                invalid_cells.loc[index]
            ].tolist()

            result.loc[index, "ผลประเมิน"] = INVALID_TEXT
            result.loc[index, "หมายเหตุ"] = (
                "ตรวจสอบค่าตัวเลขที่ไม่ติดลบใน: "
                + ", ".join(bad_columns)
            )

        elif not eligible.loc[index]:
            missing_required = [f for f in REQUIRED_FEATURES if not valid_cells.loc[index, f]]
            result.loc[index, "หมายเหตุ"] = (
                "ขาดฟีเจอร์ที่จำเป็น: " + ", ".join(missing_required)
                + " กรุณากรอกให้ครบก่อนประเมิน"
            )

    if eligible.any():
        # ส่ง NaN เข้า Imputer ที่ฝึกไว้แล้ว
        # ไม่ fit ใหม่ และไม่ทำ SMOTE ตอนทำนาย
        X = numeric.loc[eligible, features]

        if score_type == "predict_proba":
            scores = pipeline.predict_proba(X)[:, 1]
        else:
            scores = pipeline.decision_function(X)

        scores = np.asarray(scores, dtype=float)

        if (
            scores.ndim != 1
            or len(scores) != len(X)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("คะแนนจากโมเดลไม่ถูกต้อง")

        predictions = (scores >= threshold).astype(int)

        for index, prediction in zip(X.index, predictions):
            missing_features = numeric.columns[
                numeric.loc[index].isna()
            ].tolist()

            result.loc[index, "ผลประเมิน"] = (
                SAFE_TEXT if prediction == 1 else UNSAFE_TEXT
            )
            result.loc[index, "ค่าที่ระบบเติม"] = len(missing_features)

            notes = []

            if missing_features:
                notes.append(
                    "ระบบเติมค่าที่ขาด: "
                    + ", ".join(missing_features)
                    + " | " + MEDIAN_NOTE + " ควรตรวจวัดเพิ่มก่อนตีความผล"
                )
            else:
                notes.append("กรอกครบทั้ง 9 ฟีเจอร์")

            # แจ้งเตือน ไม่เปลี่ยนคำทำนายโมเดลแบบเงียบ ๆ
            ph = numeric.loc[index, "ph"]
            if pd.notna(ph) and not 0 <= ph <= 14:
                notes.append(
                    "pH อยู่นอกช่วง 0–14 ที่พบทั่วไป "
                    "โปรดตรวจสอบค่าและหน่วย"
                )

            notes.append(PREDICTION_WARNING)
            result.loc[index, "หมายเหตุ"] = " | ".join(notes)

    return result


# =========================================================
# 4. CSV reader
# =========================================================

def read_csv_file(file_bytes):
    data = None

    for encoding in ("utf-8-sig", "cp874"):
        try:
            data = pd.read_csv(
                BytesIO(file_bytes),
                encoding=encoding,
            )
            break
        except UnicodeDecodeError:
            continue

    if data is None:
        raise ValueError(
            "อ่านรหัสอักขระไม่ได้ กรุณาบันทึกเป็น CSV UTF-8"
        )

    data.columns = [str(c).strip() for c in data.columns]

    if data.columns.duplicated().any():
        raise ValueError("พบชื่อคอลัมน์ซ้ำหลังตัดช่องว่าง")

    return data


# =========================================================
# 5. Downloadable report
# =========================================================

def build_report(result, context):
    timestamp = datetime.now(
        ZoneInfo("Asia/Bangkok")
    ).strftime("%d/%m/%Y %H:%M:%S")

    def escape(value):
        return html.escape(str(value))

    accuracy_text = (
        f"{float(test_metrics['accuracy']):.2%}"
        if test_metrics
        else "ไม่มีผลประเมินที่ตรวจสอบความสอดคล้องได้"
    )

    counts = result["ผลประเมิน"].value_counts()

    summary = (
    f"ทั้งหมด {len(result)} ตัวอย่าง | "
    f"{SAFE_TEXT} {counts.get(SAFE_TEXT, 0)} | "
    f"{UNSAFE_TEXT} {counts.get(UNSAFE_TEXT, 0)} | "
    f"ข้อมูลไม่เพียงพอ {counts.get(INSUFFICIENT_TEXT, 0)} | "
    f"ข้อมูลไม่ถูกต้อง {counts.get(INVALID_TEXT, 0)}"
)

    table = result.to_html(
        index=False,
        escape=True,
        na_rep="—",
        border=0,
    )

    report = f"""
<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>รายงานผลการประเมินตัวอย่างน้ำ</title>
<style>
body {{
    font-family: Tahoma, Arial, sans-serif;
    color: #202b33;
    margin: 32px;
    line-height: 1.7;
}}
h1 {{ font-size: 24px; }}
h2 {{ font-size: 18px; margin-top: 28px; }}
.notice {{
    padding: 16px;
    background: #fff4dc;
    border-left: 4px solid #c98a12;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 11px;
}}
th, td {{
    border: 1px solid #ddd;
    padding: 7px;
    text-align: left;
    overflow-wrap: anywhere;
}}
th {{ background: #f0f4f5; }}
.table-wrapper {{ overflow-x: auto; }}
button {{ padding: 10px 16px; cursor: pointer; }}
@media print {{
    @page {{ size: A4 landscape; margin: 12mm; }}
    body {{ margin: 0; }}
    button {{ display: none; }}
    .table-wrapper {{ overflow: visible; }}
    thead {{ display: table-header-group; }}
}}
</style>
</head>
<body>
<button onclick="window.print()">พิมพ์ / บันทึกเป็น PDF</button>

<h1>รายงานผลการประเมินด้วยแบบจำลอง</h1>
<p>เพื่อประกอบการขอให้ตรวจสอบคุณภาพน้ำ</p>

<div class="notice">{escape(DISCLAIMER)}</div>

<h2>ข้อมูลประกอบ</h2>
<p>
ชื่อจุดเก็บตัวอย่าง: {escape(context.get("site") or "ไม่ระบุ")}<br>
วันเวลาเก็บตัวอย่าง: {escape(context.get("collected") or "ไม่ระบุ")}<br>
วันเวลาออกรายงาน: {escape(timestamp)} (ประเทศไทย)<br>
โมเดล: {escape(artifact.get("model_name", "ไม่ระบุ"))}<br>
Accuracy บนชุดทดสอบ: {escape(accuracy_text)}
</p>

<p>
Accuracy เป็นผลประเมินบนข้อมูลทดสอบ
ไม่ใช่ความมั่นใจของตัวอย่างแต่ละรายการ
</p>

<h2>สรุปผล</h2>
<p>{escape(summary)}</p>

<h2>ผลรายตัวอย่างและข้อมูลที่ใช้</h2>
<p>
ค่าว่างในฟีเจอร์ที่ไม่บังคับถูกเติมด้วย Median ที่คำนวณจากชุดข้อมูลฝึกและบันทึกไว้ใน Pipeline ของโมเดล ไม่ใช่ค่าที่ตรวจวัดจริง
ค่าฟีเจอร์ต้องใช้หน่วยเดียวกับชุดข้อมูลฝึก
</p>
<div class="table-wrapper">{table}</div>

<h2>ข้อเสนอแนะ</h2>
<p>
หากแบบจำลองทำนายว่าดื่มไม่ได้
เสนอให้หน่วยงานที่เกี่ยวข้องเก็บตัวอย่างและตรวจยืนยันด้วยวิธีมาตรฐาน
ผลดังกล่าวไม่ใช่ข้อยืนยันว่าตัวอย่างน้ำไม่ผ่านมาตรฐาน
</p>
<p>
หากแบบจำลองทำนายว่าดื่มได้
ยังไม่สามารถสรุปว่าปลอดภัยสำหรับบริโภค
หากข้อมูลไม่เพียงพอหรือไม่ถูกต้อง
ควรตรวจวัดหรือแก้ไขข้อมูลก่อนประเมินอีกครั้ง
</p>
<p>
การกำหนดฟีเจอร์ที่จำเป็น 6 ค่าเป็นกฎการใช้งานของเว็บ
ไม่ได้รับรองว่าข้อมูลจำนวนนี้เพียงพอสำหรับการประเมินทางวิทยาศาสตร์
</p>
</body>
</html>
"""
    return report.encode("utf-8")


# =========================================================
# 6. Results display
# =========================================================

def row_style(row):
    status = row["ผลประเมิน"]

    if status == SAFE_TEXT:
        style = "background-color: #dcfce7; color: #14532d;"
    elif status == UNSAFE_TEXT:
        style = "background-color: #fee2e2; color: #7f1d1d;"
    else:
        style = "background-color: #e5e7eb; color: #374151;"

    return [style] * len(row)


def show_results(result, context, key_prefix):
    st.subheader("ผลประเมินตัวอย่างน้ำ")

    counts = result["ผลประเมิน"].value_counts()
    safe = int(counts.get(SAFE_TEXT, 0))
    unsafe = int(counts.get(UNSAFE_TEXT, 0))
    not_evaluated = len(result) - safe - unsafe

    if len(result) == 1:
        status = result.iloc[0]["ผลประเมิน"]

        if status == SAFE_TEXT:
            st.success(f"ผลการทำนาย: {status} {PREDICTION_WARNING}")
        elif status == UNSAFE_TEXT:
            st.error(f"ผลการทำนาย: {status} {PREDICTION_WARNING}")
        else:
            st.warning(status)

        st.caption(str(result.iloc[0]["หมายเหตุ"]))

    cols = st.columns(4)
    cols[0].metric("ตัวอย่างทั้งหมด", len(result))
    cols[1].metric(SAFE_TEXT, safe)
    cols[2].metric(UNSAFE_TEXT, unsafe)
    cols[3].metric("ยังประเมินไม่ได้", not_evaluated)

    

    if len(result) > 1:
        chart_labels = [
            SAFE_TEXT,
            UNSAFE_TEXT,
            INSUFFICIENT_TEXT,
            INVALID_TEXT,
        ]
        chart_values = [
            int(counts.get(label, 0))
            for label in chart_labels
        ]
        chart_colors = [
            "#22c55e", "#ef4444", "#9ca3af", "#64748b"
        ]

        selected = [
            (label, value, color)
            for label, value, color in zip(
                chart_labels, chart_values, chart_colors
            )
            if value > 0
        ]

        fig = go.Figure(go.Pie(
            labels=[item[0] for item in selected],
            values=[item[1] for item in selected],
            marker={
                "colors": [item[2] for item in selected]
            },
            hole=0.65,
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>%{value} ตัวอย่าง"
                "<br>%{percent}<extra></extra>"
            ),
            sort=False,
        ))

        fig.update_layout(
            title="สัดส่วนผลประเมินของตัวอย่างที่อัปโหลด",
            annotations=[{
                "text": f"{len(result)}<br>ตัวอย่าง",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 22},
            }],
            height=360,
            margin={"t": 55, "b": 20, "l": 20, "r": 20},
            legend={"orientation": "h"},
        )

        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "เปอร์เซ็นต์ในกราฟคือสัดส่วนตัวอย่างแต่ละกลุ่ม "
            "ไม่ใช่ความมั่นใจหรือสัดส่วนน้ำที่ยืนยันว่าปลอดภัย"
        )

    if key_prefix == "manual":
        st.markdown(
            f"""<div style="display:flex;gap:24px;justify-content:center;align-items:center;margin:12px 0;flex-wrap:wrap;">
            <span style="display:inline-flex;align-items:center;gap:10px;"><span style="width:16px;height:16px;background:#22c55e;display:inline-block;"></span>{SAFE_TEXT}</span>
            <span style="display:inline-flex;align-items:center;gap:10px;"><span style="width:16px;height:16px;background:#ef4444;display:inline-block;"></span>{UNSAFE_TEXT}</span>
            </div>""",
            unsafe_allow_html=True,
        )

    summary_columns = [
        "ลำดับตัวอย่าง",
        "ผลประเมิน",
        "ค่าที่กรอก",
        "ค่าที่ระบบเติม",
        "หมายเหตุ",
    ]

    if "Sample_ID" in result.columns:
        summary_columns.insert(1, "Sample_ID")

    st.dataframe(
        result[summary_columns].style.apply(
            row_style, axis=1
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("ดูค่าฟีเจอร์และรายละเอียดทั้งหมด"):
        st.dataframe(
            result.style.apply(row_style, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown(
        '<p style="color:#ef4444;font-weight:700;font-size:16px;">'
        'หมายเหตุ: ผลการประเมินนี้เป็นเพียงผลการทำนายด้วยโมเดล '
        'Support Vector Classifier (SVC) เท่านั้น '
        'ไม่ใช่การรับรองความปลอดภัยของน้ำ '
        'โปรดตรวจสอบและยืนยันผลทางห้องปฏิบัติการอีกครั้งก่อนนำไปบริโภค'
        '</p>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "ดาวน์โหลดผล CSV",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="water_assessment_results.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )

    with col2:
        st.download_button(
            "ดาวน์โหลดรายงาน",
            data=build_report(result, context),
            file_name="water_assessment_report.html",
            mime="text/html",
            key=f"{key_prefix}_report",
        )

    st.caption(
        "เปิดไฟล์รายงาน HTML ในเบราว์เซอร์ "
        "แล้วกด “พิมพ์ / บันทึกเป็น PDF” "
        "เพื่อจัดเก็บหรือส่งต่อเพื่อขอให้ตรวจยืนยัน"
    )


# =========================================================
# 7. Main page
# =========================================================

st.title("💧 ระบบประเมินตัวอย่างน้ำ")
st.caption(
    "กรอกค่าที่ตรวจวัดหรืออัปโหลด CSV "
    "เพื่อดูผลจากแบบจำลองรายตัวอย่าง"
)

st.warning(DISCLAIMER)

accuracy_col, explanation_col = st.columns([1, 2])

with accuracy_col:
    if test_metrics:
        st.metric(
            "ความถูกต้องบนชุดทดสอบ",
            f"{float(test_metrics['accuracy']):.2%}",
        )
    else:
        st.metric("ความถูกต้องบนชุดทดสอบ", "ไม่พร้อมแสดง")

with explanation_col:
    st.info(
        "Accuracy คือสัดส่วนที่โมเดลทำนายถูกบนชุดทดสอบ "
        "ไม่ใช่เปอร์เซ็นต์ความมั่นใจของผลแต่ละรายการ"
    )


# วิธีใช้งานและข้อจำกัด / ข้อมูลโมเดลที่ใช้
guide_col, model_col = st.columns(2)

with guide_col:
    with st.expander("📖 วิธีใช้งานและข้อจำกัด"):
        st.markdown(f"""
**วิธีใช้งาน**
- กรอกฟีเจอร์ที่จำเป็นทั้ง 6 ค่า ส่วน pH, Sulfate และ Trihalomethanes ไม่บังคับ
- เลือกกรอกข้อมูลด้วยตนเอง หรืออัปโหลดไฟล์ CSV
- เว้นว่างได้เฉพาะ pH, Sulfate และ Trihalomethanes
- ใช้หน่วยและชื่อคอลัมน์ให้ตรงกับชุดข้อมูลที่ใช้ฝึกโมเดล

**ข้อจำกัด**
- ค่าที่ขาดหายจะถูกแทนด้วย Median Imputation ไม่ใช่ค่าที่ตรวจวัดจริง
- การกำหนดฟีเจอร์ที่จำเป็น 6 ค่าเป็นเงื่อนไขของระบบ ไม่ได้รับรองความแม่นยำสำหรับข้อมูลที่ขาดทุกรูปแบบ
- โมเดลไม่ได้ตรวจสอบสารปนเปื้อนหรือจุลชีพทุกชนิด
- ผลการทำนายเป็นการประเมินเบื้องต้น ไม่ใช่การรับรองความปลอดภัยของน้ำดื่ม
""")

with model_col:
    with st.expander("🧠 ข้อมูลโมเดลที่ใช้"):
        st.markdown("""
**Machine Learning Model**
- Model: Support Vector Classifier (SVC)
- Kernel: Radial Basis Function (RBF)
- Dataset: Kaggle Water Potability
- Input Features: 9 parameters

**Data Preprocessing**
- Missing Values: Median Imputation
- Feature Scaling: StandardScaler

**Model Training**
- Training / Testing: 70% / 30%
- Cross-Validation: Stratified 5-Fold
- Hyperparameter Tuning: GridSearchCV
- Final Configuration: Without SMOTE

**Model Selection**
- Cross-Validation Macro F1-score: 64.76%
""")

        if test_metrics:
            st.metric(
                "Test Accuracy",
                f"{float(test_metrics['accuracy']):.2%}"
            )

            if "macro_f1" in test_metrics:
                st.metric(
                    "Test Macro F1-score",
                    f"{float(test_metrics['macro_f1']):.2%}"
                )

        st.caption(
            "Model performance is based on evaluation data, "
            "not the confidence of an individual prediction."
        )


manual_tab, csv_tab = st.tabs([
    "กรอกข้อมูล",
    "อัปโหลด CSV",
])


# =========================================================
# 8. Manual input
# =========================================================

with manual_tab:
    st.subheader("ข้อมูลหนึ่งตัวอย่าง")
    st.caption(
        "เว้นว่างได้เฉพาะ pH, Sulfate และ Trihalomethanes ไม่ต้องใส่ศูนย์แทนค่าว่าง "
        "ใช้หน่วยเดียวกับข้อมูลฝึกโมเดล"
    )

    def clear_manual_result():
        st.session_state.pop("manual_result", None)

    
    # Sample information
    id_col, site_col = st.columns(2)

    with id_col:
        sample_id = st.text_input(
            "รหัสตัวอย่าง",
            key="manual_sample_id",
            on_change=clear_manual_result,
        )

    with site_col:
        site = st.text_input(
            "ชื่อจุดเก็บตัวอย่าง (ไม่บังคับ)",
            key="manual_site",
            on_change=clear_manual_result,
        )

    # Date and Time: separate row, same column widths
    
    # Date and Time: three aligned columns
    date_col, hour_col, minute_col = st.columns(3)

    with date_col:
        sample_date = st.date_input(
            "วันที่เก็บตัวอย่าง",
            value="today",
            format="DD/MM/YYYY",
            key="manual_sample_date",
            on_change=clear_manual_result,
        )

    with hour_col:
        sample_hour = st.selectbox(
            "ชั่วโมง",
            options=list(range(24)),
            index=9,
            format_func=lambda x: f"{x:02d}",
            filter_mode=None,
            key="manual_sample_hour",
            on_change=clear_manual_result,
        )

    with minute_col:
        sample_minute = st.selectbox(
            "นาที",
            options=list(range(60)),
            index=0,
            format_func=lambda x: f"{x:02d}",
            filter_mode=None,
            key="manual_sample_minute",
            on_change=clear_manual_result,
        )

    sample_time = time(sample_hour, sample_minute)

    collected = (
        f"{sample_date.strftime('%d/%m/%Y')} "
        f"{sample_time.strftime('%H:%M')}"
    )

    # The existing inputs = {} block continues below


    inputs = {}
    columns = st.columns(3)

    for index, feature in enumerate(features):
        with columns[index % 3]:
            inputs[feature] = st.number_input(
                LABELS[feature] + (" (ไม่บังคับ)" if feature in OPTIONAL_FEATURES else ""),
                min_value=0.0,
                value=None,
                step=0.01,
                format="%.4f",
                placeholder="กรอกค่าที่ตรวจวัด",
                key=f"manual_{feature}",
                on_change=clear_manual_result,
            )

    entered = sum(
        value is not None for value in inputs.values()
    )

    st.progress(entered / 9)
    st.caption(f"กรอกแล้ว {entered}/9 ฟีเจอร์")

    missing_features = [f for f in features if inputs[f] is None]
    missing_required = [f for f in REQUIRED_FEATURES if inputs[f] is None]
    missing_optional = [f for f in missing_features if f in OPTIONAL_FEATURES]
    if missing_required:
        st.info("กรุณากรอกฟีเจอร์ที่จำเป็น: " + ", ".join(LABELS[f] for f in missing_required))
    if missing_optional:
        st.warning(
            f"ขาด {len(missing_optional)} ฟีเจอร์ (ไม่บังคับ): "
            + ", ".join(LABELS[f] for f in missing_optional)
            + "\n\n" + MEDIAN_NOTE
        )

    if st.button(
        "ประเมินผล",
        type="primary",
        disabled=bool(missing_required),
        key="run_manual",
    ):
        try:
            row = {"Sample_ID": sample_id or "ตัวอย่าง 1"}
            row.update(inputs)

            with st.spinner("กำลังประเมิน..."):
                result = evaluate_records(pd.DataFrame([row]))

            st.session_state["manual_result"] = {
                "data": result,
                "context": {
                    "site": site,
                    "collected": collected,
                },
            }

        except Exception as exc:
            st.error(f"ประเมินไม่สำเร็จ: {exc}")

    if "manual_result" in st.session_state:
        saved = st.session_state["manual_result"]
        show_results(
            saved["data"],
            saved["context"],
            "manual",
        )


# =========================================================
# 9. CSV input
# =========================================================

with csv_tab:
    st.subheader("ประเมินหลายตัวอย่างจาก CSV")

    st.caption(
        "หนึ่งแถวแทนหนึ่งตัวอย่าง "
        "ต้องมีคอลัมน์ฟีเจอร์ครบทั้ง 9 คอลัมน์ "
        "แต่เว้นว่างได้เฉพาะ pH, Sulfate และ Trihalomethanes"
    )

    st.code(", ".join(features), language="text")

    template = pd.DataFrame(
        columns=["Sample_ID"] + features
    )

    st.download_button(
        "ดาวน์โหลดแม่แบบ CSV",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="water_input_template.csv",
        mime="text/csv",
        key="template_download",
    )

    def clear_csv_result():
        st.session_state.pop("csv_result", None)

    site = st.text_input(
        "ชื่อจุดเก็บตัวอย่าง / ชื่อชุดข้อมูล (ไม่บังคับ)",
        key="csv_site",
        on_change=clear_csv_result,
    )

    
    # Date and Time for CSV Upload
    date_col, time_col = st.columns(2)

    with time_col:
        st.markdown("**เวลาเก็บตัวอย่าง**")

            # วันที่และเวลาเก็บตัวอย่าง - CSV Upload
    date_col, hour_col, minute_col = st.columns(3)

    with date_col:
        csv_date = st.date_input(
            "วันที่เก็บตัวอย่าง",
            value="today",
            format="DD/MM/YYYY",
            key="csv_sample_date",
            on_change=clear_csv_result,
        )

    with hour_col:
        csv_hour = st.selectbox(
            "ชั่วโมง",
            options=list(range(24)),
            index=9,
            format_func=lambda x: f"{x:02d}",
            filter_mode=None,
            key="csv_sample_hour",
            on_change=clear_csv_result,
        )

    with minute_col:
        csv_minute = st.selectbox(
            "นาที",
            options=list(range(60)),
            index=0,
            format_func=lambda x: f"{x:02d}",
            filter_mode=None,
            key="csv_sample_minute",
            on_change=clear_csv_result,
        )

    csv_time = time(csv_hour, csv_minute)

    collected = (
        f"{csv_date.strftime('%d/%m/%Y')} "
        f"{csv_time.strftime('%H:%M')}"
    )

    uploaded = st.file_uploader(
        "เลือกไฟล์ CSV",
        type=["csv"],
        key="uploaded_csv",
        on_change=clear_csv_result,
    )

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        file_signature = hashlib.sha256(file_bytes).hexdigest()

        # ป้องกันแสดงผลจากไฟล์เก่า
        if (
            st.session_state.get("csv_file_signature")
            != file_signature
        ):
            clear_csv_result()
            st.session_state["csv_file_signature"] = file_signature

        try:
            data = read_csv_file(file_bytes)

            st.caption(f"ไฟล์นี้มี {len(data)} ตัวอย่าง")
            st.dataframe(
                data.head(10),
                use_container_width=True,
                hide_index=True,
            )

            st.info(
                "แต่ละแถวต้องกรอกฟีเจอร์ที่จำเป็นทั้ง 6 ค่า (เว้นว่างได้เฉพาะ pH, Sulfate และ Trihalomethanes) "
                "แถวที่ข้อมูลไม่พอหรือไม่ถูกต้องจะไม่ถูกทำนาย "
                "แต่ยังแสดงในตารางผล"
            )

            if st.button(
                "ประเมินทุกตัวอย่าง",
                type="primary",
                key="run_csv",
            ):
                clear_csv_result()

                with st.spinner("กำลังประเมินข้อมูล..."):
                    result = evaluate_records(data)

                st.session_state["csv_result"] = {
                    "data": result,
                    "context": {
                        "site": site,
                        "collected": collected,
                    },
                }

        except Exception as exc:
            st.error(f"ประมวลผลไฟล์ไม่สำเร็จ: {exc}")

    if "csv_result" in st.session_state:
        saved = st.session_state["csv_result"]
        show_results(
            saved["data"],
            saved["context"],
            "batch",
        )