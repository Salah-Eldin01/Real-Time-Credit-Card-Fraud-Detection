import streamlit as st
import pandas as pd
import joblib
import time

# 1. إعدادات الصفحة والعنوان الرئيسي
st.set_page_config(page_title="FraudGuard AI - Real-Time Monitor", page_icon="🛡️", layout="wide")

st.title("🛡️ FraudGuard AI: Real-Time Credit Card Fraud Detection")
st.markdown("Live banking transaction monitoring powered by **Gradient Boosting** (Threshold = 0.25).")

# 2. تحميل الموديل وملفات التجهيز والداتا
@st.cache_resource
def load_assets():
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
    model_columns = joblib.load('model_columns.pkl')
    demo_data = pd.read_csv('live_transactions_demo.csv')
    return model, scaler, model_columns, demo_data

model, scaler, model_columns, demo_data = load_assets()

# دالة لتجهيز أي معاملة جديدة بنفس خطوات التدريب
def preprocess_input(df_input):
    df_proc = pd.get_dummies(df_input, columns=['category', 'gender'])
    df_proc = df_proc.reindex(columns=model_columns, fill_value=0)
    return scaler.transform(df_proc)

# 3. القائمة الجانبية: محاكي اختبار معاملة يدوياً (Manual Simulator)
st.sidebar.header("🧪 Test a Custom Transaction")
st.sidebar.markdown("Simulate a transaction manually to test the model:")

amt = st.sidebar.number_input("Amount ($)", min_value=1.0, max_value=5000.0, value=850.0)
category = st.sidebar.selectbox("Category", demo_data['category'].unique())
hour = st.sidebar.slider("Hour of Day (0-23)", 0, 23, 2)
day_of_week = st.sidebar.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 6)
age = st.sidebar.number_input("Customer Age", min_value=18, max_value=100, value=35)
distance_km = st.sidebar.number_input("Distance from Home (km)", min_value=0.0, max_value=2000.0, value=450.0)
gender = st.sidebar.radio("Gender", ["M", "F"])
city_pop = st.sidebar.number_input("City Population", min_value=100, max_value=3000000, value=50000)

if st.sidebar.button("🔍 Analyze Transaction"):
    custom_df = pd.DataFrame([{
        'category': category, 'amt': amt, 'gender': gender,
        'city_pop': city_pop, 'hour': hour, 'day_of_week': day_of_week,
        'age': age, 'distance_km': distance_km
    }])
    scaled_custom = preprocess_input(custom_df)
    fraud_prob = model.predict_proba(scaled_custom)[0][1]
    
    if fraud_prob >= 0.25:
        st.sidebar.error(f"🚨 FRAUD ALERT! Risk Score: {fraud_prob*100:.1f}%")
    else:
        st.sidebar.success(f"✅ LEGITIMATE. Risk Score: {fraud_prob*100:.1f}%")

# 4. قسم المراقبة الحية (Live Stream Simulation)
st.divider()
col_btn1, col_btn2 = st.columns([1, 4])
start_stream = col_btn1.button("▶️ Start Live Feed", type="primary")
num_tx = col_btn2.slider("Number of transactions to stream:", 10, 100, 30)

# تجهيز أماكن العدادات والجدول الحي
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
total_placeholder = kpi1.empty()
legit_placeholder = kpi2.empty()
fraud_placeholder = kpi3.empty()
saved_placeholder = kpi4.empty()

alert_placeholder = st.empty()
table_placeholder = st.empty()

if start_stream:
    total_count, legit_count, fraud_count, saved_money = 0, 0, 0, 0.0
    history = []

    for i in range(num_tx):
        row = demo_data.iloc[[i]].drop(columns=['is_fraud'])
        scaled_row = preprocess_input(row)
        prob = model.predict_proba(scaled_row)[0][1]
        is_fraud_pred = prob >= 0.25

        total_count += 1
        amount_val = row['amt'].values[0]
        cat_val = row['category'].values[0]
        hr_val = row['hour'].values[0]

        if is_fraud_pred:
            fraud_count += 1
            saved_money += amount_val
            status = "🚨 FRAUD BLOCKED"
            msg = (
                f"🚨 ALERT: Suspicious transaction of **${amount_val:.2f}** "
                f"at **{cat_val}** (Hour: {hr_val}:00) — "
                f"Fraud Probability: **{prob*100:.1f}%**"
            )
            alert_placeholder.error(msg)
        else:
            legit_count += 1
            status = "✅ Approved"

        # تحديث العدادات
        total_placeholder.metric("Total Scanned", total_count)
        legit_placeholder.metric("Legitimate", legit_count)
        fraud_placeholder.metric("Fraud Blocked", fraud_count)
        saved_placeholder.metric("Money Saved ($)", f"${saved_money:,.2f}")

        # إضافة العملية لأعلى الجدول
        history.insert(0, {
            "Status": status,
            "Risk (%)": f"{prob*100:.1f}%",
            "Amount ($)": f"${amount_val:.2f}",
            "Category": cat_val,
            "Hour": f"{hr_val}:00",
            "Distance (km)": f"{row['distance_km'].values[0]:.1f}",
            "Age": row['age'].values[0]
        })

        table_placeholder.dataframe(pd.DataFrame(history), use_container_width=True)
        time.sleep(0.4)
