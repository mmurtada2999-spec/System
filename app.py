import streamlit as st
import pandas as pd
import numpy as np
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# إعدادات الصفحة الرئيسية
st.set_page_config(
    page_title="نظام استضافة الطلبة الذكي | Student Hosting System",
    page_icon="🎓",
    layout="wide"
)

# ==============================================================================
# 1. إعداد زر تبديل اللغة في الشريط العلوي
# ==============================================================================
if "lang" not in st.session_state:
    st.session_state.lang = "ar"

top_col1, top_col2 = st.columns([5, 1])
with top_col2:
    selected_lang = st.radio(
        "Language / اللغة",
        options=["العربية", "English"],
        index=0 if st.session_state.lang == "ar" else 1,
        horizontal=True,
        label_visibility="collapsed"
    )
    st.session_state.lang = "ar" if selected_lang == "العربية" else "en"

lang = st.session_state.lang
is_ar = (lang == "ar")

# ==============================================================================
# 2. قاموس النصوص المنسّقة بدقة لكلتا اللغتين
# ==============================================================================
TEXTS = {
    "ar": {
        "title": "🎓 النظام الذكي لتصنيف وفرز طلبات الاستضافة (مسائي ⬅️ صباحي)",
        "subtitle": 'نظام يعتمد على خوارزميات تعلم الآلة (<span dir="ltr">Random Forest</span>) لتحليل معايير الطلبة واتخاذ قرار القبول أو الرفض مع تحديد نسبة الاستحقاق.',
        "sidebar_header": "⚙️ إعداد وتدريب النموذج",
        "download_sample_btn": "📥 تحميل ملف Excel تجريبي (قالب)",
        "upload_train_label": "📂 ارفع ملف Excel للتدريب (بيانات سابقة)",
        "train_success": "تم تحميل ملف التدريب بنجاح.",
        "train_default": "يتم حالياً استخدام البيانات التجريبية الافتراضية للتدريب.",
        "missing_cols_err": "يجب أن يحتوي ملف التدريب على الأعمدة التالية:",
        "metric_acc": "دقة النموذج (Accuracy)",
        "metric_count": "عدد السجلات المتدرب عليها",
        "metric_count_val": "{} طالب",
        "metric_algo": "الخوارزمية المعتمدة",
        "tab_single": "👤 فحص طلب طالب واحد",
        "tab_batch": "📊 فرز قائمة طلاب (ملف Excel)",
        "single_header": "أدخل بيانات الطالب المتقدم للاستضافة:",
        "gpa_label": "المعدل الدراسي (GPA)",
        "stage_label": "المرحلة الدراسية",
        "failed_label": "عدد مواد التحميل (العبور)",
        "reason_label": "سبب طلب الاستضافة",
        "reasons": {
            "ظرف صحي موثق (Medical)": "Medical",
            "عمل / وظيفة (Work)": "Work",
            "سكن بعيد / محافظة أخرى (Distance)": "Distance",
            "بدون عذر محدد (None)": "None"
        },
        "penalty_label": "هل توجد عقوبة انضباطية؟",
        "penalty_opts": ["لا يوجد", "يوجد"],
        "predict_btn": "🔍 تحليل الطلب وإصدار القرار",
        "result_header": "النتيجة:",
        "accepted_msg": "✅ **مقبول للاستضافة** — نسبة الاستحقاق: **{:.1f}%**.",
        "rejected_msg": "❌ **مرفوض** — نسبة الاستحقاق: **{:.1f}%**.",
        "batch_header": "رفع ملف Excel لطلبات الطلاب الجدد وفرزها دفعة واحدة:",
        "batch_note": "ملاحظة: يقرأ النظام ورقة (New_Requests) تلقائياً إن وجدت، أو يقرأ الورقة الأولى في الملف.",
        "batch_upload": "اختر ملف الطلبات الجديدة (.xlsx)",
        "preview_text": "معاينة البيانات المرفوعة (من ورقة: `{}`):",
        "batch_btn": "🚀 فرز جميع الطلبات الآن",
        "batch_done": "تم فرز {} طلب بنجاح.",
        "col_decision": "القرار_النهائي",
        "col_prob": "نسبة_الاستحقاق_%",
        "val_accepted": "مقبول",
        "val_rejected": "مرفوض",
        "download_res_btn": "💾 تحميل ملف النتائج النهائية (Excel)",
        "batch_missing_err": "الملف المرفوع يفتقد لبعض الأعمدة المطلوبة:"
    },
    "en": {
        "title": "🎓 Smart Student Hosting Classification System (Evening ➡️ Morning)",
        "subtitle": 'A machine learning system powered by <b>Random Forest</b> to evaluate student criteria, issue admission decisions, and calculate eligibility scores.',
        "sidebar_header": "⚙️ Model Setup & Training",
        "download_sample_btn": "📥 Download Sample Excel Template",
        "upload_train_label": "📂 Upload Training Excel File (Historical Data)",
        "train_success": "Training dataset uploaded successfully.",
        "train_default": "Currently using the built-in synthetic dataset for training.",
        "missing_cols_err": "The training file must contain the following columns:",
        "metric_acc": "Model Accuracy",
        "metric_count": "Training Records",
        "metric_count_val": "{} Students",
        "metric_algo": "Selected Algorithm",
        "tab_single": "👤 Single Student Evaluation",
        "tab_batch": "📊 Batch Evaluation (Excel File)",
        "single_header": "Enter Applicant Student Details:",
        "gpa_label": "Grade Point Average (GPA)",
        "stage_label": "Academic Stage",
        "failed_label": "Failed / Carryover Subjects",
        "reason_label": "Hosting Request Reason",
        "reasons": {
            "Documented Medical Condition (Medical)": "Medical",
            "Employment / Job (Work)": "Work",
            "Distant Residence / Another Governorate (Distance)": "Distance",
            "No Specific Excuse (None)": "None"
        },
        "penalty_label": "Any Disciplinary Penalty?",
        "penalty_opts": ["No", "Yes"],
        "predict_btn": "🔍 Analyze Request & Issue Decision",
        "result_header": "Decision Result:",
        "accepted_msg": "✅ **Accepted for Hosting** — Eligibility Score: **{:.1f}%**.",
        "rejected_msg": "❌ **Rejected** — Eligibility Score: **{:.1f}%**.",
        "batch_header": "Upload New Student Requests Excel File for Batch Sorting:",
        "batch_note": "Note: The system automatically reads the (New_Requests) sheet if available, or defaults to the first sheet.",
        "batch_upload": "Choose New Requests File (.xlsx)",
        "preview_text": "Uploaded Data Preview (Sheet: `{}`):",
        "batch_btn": "🚀 Sort All Requests Now",
        "batch_done": "Successfully evaluated and sorted {} requests.",
        "col_decision": "Final_Decision",
        "col_prob": "Eligibility_Score_%",
        "val_accepted": "Accepted",
        "val_rejected": "Rejected",
        "download_res_btn": "💾 Download Sorted Results (Excel)",
        "batch_missing_err": "The uploaded file is missing required columns:"
    }
}

t = TEXTS[lang]

# ==============================================================================
# 3. ضبط اتجاه الصفحة والتنسيق البصري حسب اللغة المختارة
# ==============================================================================
direction = "rtl" if is_ar else "ltr"
text_align = "right" if is_ar else "left"

st.markdown(f"""
    <style>
    .stApp {{
        direction: {direction};
        text-align: {text_align};
    }}
    [data-testid="stSidebar"] {{
        direction: {direction};
        text-align: {text_align};
    }}
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
        direction: {direction};
        text-align: {text_align};
    }}
    div.stButton > button:first-child {{
        width: 100%;
        font-weight: bold;
    }}
    p, h1, h2, h3, label, .stMarkdown {{
        direction: {direction};
        text-align: {text_align};
    }}
    </style>
""", unsafe_allow_html=True)

st.title(t["title"])
st.markdown(t["subtitle"], unsafe_allow_html=True)
st.divider()

# ==============================================================================
# 4. دالة مساعدة لتوليد ملف Excel تجريبي جاهز للتحميل (شاملة للمراحل 1، 2، 3، 4)
# ==============================================================================
@st.cache_data
def generate_sample_excel():
    np.random.seed(42)
    n = 300
    df = pd.DataFrame({
        'Student_Name': [f'طالب_{i}' for i in range(1, n + 1)],
        'GPA': np.round(np.random.uniform(55.0, 96.0, n), 2),
        'Stage': np.random.choice([1, 2, 3, 4], n),
        'Failed_Subjects': np.random.choice([0, 1, 2], n, p=[0.7, 0.2, 0.1]),
        'Reason': np.random.choice(['Medical', 'Work', 'Distance', 'None'], n),
        'Disciplinary_Penalty': np.random.choice([0, 1], n, p=[0.92, 0.08])
    })

    def rule(row):
        if row['Disciplinary_Penalty'] == 1 or row['Failed_Subjects'] >= 2:
            return 0
        if row['GPA'] >= 80 and row['Failed_Subjects'] == 0:
            return 1
        if row['Reason'] in ['Medical', 'Work'] and row['GPA'] >= 65 and row['Failed_Subjects'] == 0:
            return 1
        if row['Reason'] == 'Distance' and row['GPA'] >= 72 and row['Failed_Subjects'] == 0:
            return 1
        return 0

    df['Status'] = df.apply(rule, axis=1)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Training_Data')
    return output.getvalue(), df

def clean_reason_column(series):
    cleaned = series.fillna('None').astype(str).str.strip()
    cleaned = cleaned.replace({'': 'None', 'nan': 'None', 'NaN': 'None', 'None': 'None'})
    valid_reasons = ['Medical', 'Work', 'Distance', 'None']
    return cleaned.apply(lambda x: x if x in valid_reasons else 'None')

# ==============================================================================
# 5. القائمة الجانبية: تحميل القالب ورفع ملف التدريب
# ==============================================================================
with st.sidebar:
    st.header(t["sidebar_header"])

    sample_bytes, default_df = generate_sample_excel()
    st.download_button(
        label=t["download_sample_btn"],
        data=sample_bytes,
        file_name="sample_hosting_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.markdown("---")
    uploaded_train_file = st.file_uploader(t["upload_train_label"], type=['xlsx'])

    if uploaded_train_file is not None:
        excel_train = pd.ExcelFile(uploaded_train_file)
        sheet_train = 'Training_Data' if 'Training_Data' in excel_train.sheet_names else 0
        df_train = pd.read_excel(uploaded_train_file, sheet_name=sheet_train, keep_default_na=False)
        st.success(t["train_success"])
    else:
        df_train = default_df
        st.info(t["train_default"])

# ==============================================================================
# 6. تدريب النموذج في الخلفية
# ==============================================================================
required_cols = ['GPA', 'Stage', 'Failed_Subjects', 'Reason', 'Disciplinary_Penalty', 'Status']
if all(col in df_train.columns for col in required_cols):
    for col in ['GPA', 'Stage', 'Failed_Subjects', 'Disciplinary_Penalty', 'Status']:
        df_train[col] = pd.to_numeric(df_train[col], errors='coerce')
    df_train = df_train.dropna(subset=['GPA', 'Stage', 'Failed_Subjects', 'Disciplinary_Penalty', 'Status'])

    X = df_train[['GPA', 'Stage', 'Failed_Subjects', 'Reason', 'Disciplinary_Penalty']].copy()
    y = df_train['Status'].astype(int)

    encoder = LabelEncoder()
    encoder.fit(['Medical', 'Work', 'Distance', 'None'])

    X['Reason'] = clean_reason_column(X['Reason'])
    X['Reason'] = encoder.transform(X['Reason'])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
else:
    st.error(f"{t['missing_cols_err']} {required_cols}")
    st.stop()

# عرض مؤشرات الأداء في الأعلى
col1, col2, col3 = st.columns(3)
col1.metric(t["metric_acc"], f"{acc:.1f}%")
col2.metric(t["metric_count"], t["metric_count_val"].format(len(df_train)))
col3.metric(t["metric_algo"], "Random Forest")

st.divider()

# ==============================================================================
# 7. واجهة الاستخدام الرئيسية (تبويبين)
# ==============================================================================
tab1, tab2 = st.tabs([t["tab_single"], t["tab_batch"]])

# --- التبويب الأول: إدخال فردي ---
with tab1:
    st.subheader(t["single_header"])
    c1, c2 = st.columns(2)

    with c1:
        gpa = st.number_input(t["gpa_label"], min_value=50.0, max_value=100.0, value=78.5, step=0.5)
        stage = st.selectbox(t["stage_label"], options=[1, 2, 3, 4], index=0)
        failed = st.selectbox(t["failed_label"], options=[0, 1, 2], index=0)

    with c2:
        reason_map = t["reasons"]
        reason_selected = st.selectbox(t["reason_label"], list(reason_map.keys()))
        penalty_choice = st.radio(t["penalty_label"], t["penalty_opts"], horizontal=True)
        penalty = 1 if penalty_choice == t["penalty_opts"][1] else 0

    if st.button(t["predict_btn"]):
        input_data = pd.DataFrame([{
            'GPA': gpa,
            'Stage': stage,
            'Failed_Subjects': failed,
            'Reason': encoder.transform([reason_map[reason_selected]])[0],
            'Disciplinary_Penalty': penalty
        }])

        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1] * 100

        st.markdown(f"### {t['result_header']}")
        if pred == 1:
            st.success(t["accepted_msg"].format(prob))
        else:
            st.error(t["rejected_msg"].format(prob))
        st.progress(int(prob))

# --- التبويب الثاني: معالجة ملف Excel كامل ---
with tab2:
    st.subheader(t["batch_header"])
    st.caption(t["batch_note"])

    new_requests_file = st.file_uploader(t["batch_upload"], type=['xlsx'], key="batch")

    if new_requests_file is not None:
        excel_new = pd.ExcelFile(new_requests_file)
        sheet_new = 'New_Requests' if 'New_Requests' in excel_new.sheet_names else 0
        df_new = pd.read_excel(new_requests_file, sheet_name=sheet_new, keep_default_na=False)

        st.write(t["preview_text"].format(sheet_new), df_new.head())

        req_features = ['GPA', 'Stage', 'Failed_Subjects', 'Reason', 'Disciplinary_Penalty']
        if all(col in df_new.columns for col in req_features):
            if st.button(t["batch_btn"]):
                X_new = df_new[req_features].copy()

                for col in ['GPA', 'Stage', 'Failed_Subjects', 'Disciplinary_Penalty']:
                    X_new[col] = pd.to_numeric(X_new[col], errors='coerce').fillna(0)

                X_new['Reason'] = clean_reason_column(X_new['Reason'])
                X_new['Reason'] = encoder.transform(X_new['Reason'])

                preds = model.predict(X_new)
                probs = model.predict_proba(X_new)[:, 1] * 100

                df_result = df_new.copy()
                col_dec = t["col_decision"]
                col_prb = t["col_prob"]

                df_result[col_dec] = [t["val_accepted"] if p == 1 else t["val_rejected"] for p in preds]
                df_result[col_prb] = np.round(probs, 1)

                # ترتيب النتائج حسب الأكثر استحقاقاً
                df_result = df_result.sort_values(by=col_prb, ascending=False)

                st.success(t["batch_done"].format(len(df_result)))
                st.dataframe(df_result, use_container_width=True)

                # تجهيز الملف للتحميل
                out_excel = io.BytesIO()
                with pd.ExcelWriter(out_excel, engine='openpyxl') as writer:
                    df_result.to_excel(writer, index=False, sheet_name='Sorted_Results')

                st.download_button(
                    label=t["download_res_btn"],
                    data=out_excel.getvalue(),
                    file_name="sorted_hosting_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        else:
            st.error(f"{t['batch_missing_err']} {req_features}")