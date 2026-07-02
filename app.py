import streamlit as st
import pandas as pd
import joblib

# 1. Load semua file .pkl yang sudah diekspor dari Google Colab
model = joblib.load('digital_health_best_model.pkl')
scaler = joblib.load('numerical_scaler.pkl')
encoders = joblib.load('categorical_encoders.pkl')
feature_columns = joblib.load('feature_columns.pkl')

st.set_page_config(page_title="Klasifikasi Risiko Kesehatan Mental", layout="wide")

st.title("Klasifikasi Risiko Kesehatan Mental Digital")
st.write("Proyek UAS Machine Learning (KBA1403) - Kelompok 3 (Dzakwan, Irsyad, Zami)")

st.header("Masukkan Data Pengguna")

# Membagi input ke dalam 3 kolom agar tampilan web lebih rapi
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Data Demografi & Profil")
    age = st.number_input("Age", min_value=0, max_value=100, value=25)
    # Mengambil pilihan kategori langsung dari encoder
    gender = st.selectbox("Gender", encoders['gender'].classes_)
    region = st.selectbox("Region", encoders['region'].classes_)
    income_level = st.selectbox("Income Level", encoders['income_level'].classes_)
    education_level = st.selectbox("Education Level", encoders['education_level'].classes_)
    daily_role = st.selectbox("Daily Role", encoders['daily_role'].classes_)
    device_type = st.selectbox("Device Type", encoders['device_type'].classes_)

with col2:
    st.subheader("Data Penggunaan Perangkat")
    device_hours_per_day = st.number_input("Device Hours per Day", min_value=0.0, value=5.0)
    phone_unlocks = st.number_input("Phone Unlocks", min_value=0, value=50)
    notifications_per_day = st.number_input("Notifications per Day", min_value=0, value=100)
    social_media_mins = st.number_input("Social Media (mins)", min_value=0, value=60)
    study_mins = st.number_input("Study (mins)", min_value=0, value=120)
    physical_activity_days = st.number_input("Physical Activity Days", min_value=0, max_value=7, value=3)
    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, value=7.0)

with col3:
    st.subheader("Kondisi Mental & Kesehatan")
    sleep_quality = st.number_input("Sleep Quality (1-5)", min_value=0.0, max_value=5.0, value=3.0)
    anxiety_score = st.number_input("Anxiety Score (0-10)", min_value=0.0, max_value=10.0, value=5.0)
    depression_score = st.number_input("Depression Score (0-10)", min_value=0.0, max_value=10.0, value=5.0)
    stress_level = st.number_input("Stress Level (0-10)", min_value=0.0, max_value=10.0, value=5.0)
    happiness_score = st.number_input("Happiness Score (0-10)", min_value=0.0, max_value=10.0, value=5.0)
    focus_score = st.number_input("Focus Score (0-100)", min_value=0.0, max_value=100.0, value=50.0)
    productivity_score = st.number_input("Productivity Score (0-100)", min_value=0.0, max_value=100.0, value=50.0)
    digital_dependence_score = st.number_input("Digital Dependence Score (0-100)", min_value=0.0, max_value=100.0, value=50.0)

# Tombol untuk melakukan prediksi
if st.button("Prediksi Risiko", type="primary"):
    # 2. Tampung semua input ke dalam dictionary
    input_data = {
        'age': [age],
        'gender': [gender],
        'region': [region],
        'income_level': [income_level],
        'education_level': [education_level],
        'daily_role': [daily_role],
        'device_hours_per_day': [device_hours_per_day],
        'phone_unlocks': [phone_unlocks],
        'notifications_per_day': [notifications_per_day],
        'social_media_mins': [social_media_mins],
        'study_mins': [study_mins],
        'physical_activity_days': [physical_activity_days],
        'sleep_hours': [sleep_hours],
        'sleep_quality': [sleep_quality],
        'anxiety_score': [anxiety_score],
        'depression_score': [depression_score],
        'stress_level': [stress_level],
        'happiness_score': [happiness_score],
        'focus_score': [focus_score],
        'device_type': [device_type],
        'productivity_score': [productivity_score],
        'digital_dependence_score': [digital_dependence_score]
    }
    
    # 3. Jadikan DataFrame
    df_input = pd.DataFrame(input_data)
    
    # Pastikan urutan kolom sesuai persis dengan saat training (menggunakan feature_columns.pkl)
    df_input = df_input[feature_columns]
    
    # 4. Lakukan Label Encoding untuk kolom teks
    categorical_features = ['gender', 'region', 'income_level', 'education_level', 'daily_role', 'device_type']
    for col in categorical_features:
        df_input[col] = encoders[col].transform(df_input[col])
            
    # 5. Lakukan Scaling (Normalisasi) menggunakan scaler
    df_input_scaled = scaler.transform(df_input)
    
    # 6. Lakukan Prediksi
    prediksi = model.predict(df_input_scaled)
    
    # 7. Tampilkan Hasil
    st.markdown("---")
    st.subheader("Hasil Prediksi:")
    if prediksi[0] == 1:
        st.error("⚠️ Pengguna Berisiko Tinggi Ketergantungan Digital (High Risk)")
    else:
        st.success("✅ Pengguna dalam Kondisi Normal / Sehat")