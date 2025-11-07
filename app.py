import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
import datetime
import json

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Prediksi Keterlambatan Penerbangan", layout="wide")
st.title('✈️ Prediktor Keterlambatan Penerbangan')
st.write("Aplikasi ini memprediksi apakah penerbangan Anda akan terlambat lebih dari 15 menit menggunakan LightGBM.")

# --- 2. Muat Model dan Data Pendukung (DIPERBARUI) ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('flight_delay_model.joblib')
        weather_daily = pd.read_csv('weather_daily_processed.csv')
        model_columns = joblib.load('model_columns.joblib')
        categorical_cols = joblib.load('categorical_features.joblib')
        
        with open('lookup_maps.json', 'r') as f:
            lookup_maps = json.load(f)
        
        holiday_dates = set(lookup_maps['holiday_dates'])
        holiday_window = set(lookup_maps['holiday_window'])
        
        weather_daily['merge_key_date'] = pd.to_datetime(weather_daily['merge_key_date']).dt.date
        
        return model, weather_daily, model_columns, categorical_cols, lookup_maps, holiday_dates, holiday_window
    
    except FileNotFoundError as e:
        st.error(f"ERROR: File aset tidak ditemukan: {e.filename}. Pastikan semua 5 file (.joblib, .csv, .json) sudah diunggah.")
        return None, None, None, None, None, None, None # Kembalikan 7 None
    except Exception as e:
        st.error(f"Terjadi error saat memuat aset: {e}")
        return None, None, None, None, None, None, None # Kembalikan 7 None

# --- (PERBAIKAN) Cara memuat dan mengecek aset ---
model, weather_daily, model_columns, categorical_cols, lookup_maps, holiday_dates, holiday_window = load_assets()

# Cek apakah 'model' (item pertama) berhasil dimuat. 
# Jika gagal, 'model' akan menjadi None.
if model is not None:
    assets_loaded = True
else:
    assets_loaded = False
# --- Akhir Perbaikan ---


# --- Fungsi Helper ---
def get_deptime_label(hour):
    if 5 <= hour < 12: return "Morning"
    elif 12 <= hour < 17: return "Afternoon"
    elif 17 <= hour < 21: return "Evening"
    else: return "Night"

# --- 3. Tampilkan UI HANYA JIKA aset berhasil dimuat ---
if assets_loaded:
    st.subheader("Masukkan Detail Penerbangan:")
    
    # Ambil kamus untuk mengisi dropdown
    airport_to_city_map = lookup_maps['airport_to_city_map']
    airline_map = lookup_maps['airline_map']
    default_values = lookup_maps['default_values']
    
    airline_list = sorted(airline_map.keys())
    airport_list = sorted(airport_to_city_map.keys())

    col1, col2 = st.columns(2)
    with col1:
        flight_date_input = st.date_input("Tanggal Penerbangan", datetime.date(2023, 1, 15))
        merge_key_date_str = flight_date_input.isoformat() # Diperlukan untuk backend
        time_input = st.time_input("Jam Keberangkatan Terjadwal", datetime.time(9, 30))
        
        default_airline = "Endeavor Air" if "Endeavor Air" in airline_list else airline_list[0]
        airline_input = st.selectbox("Maskapai (Airline)", airline_list, index=airline_list.index(default_airline))
        
        dep_delay_input = st.number_input("Keterlambatan Keberangkatan (Dep_Delay)", 
                                          min_value=-60, max_value=300, value=0,
                                          help="Masukkan 0 jika tepat waktu, atau angka negatif jika berangkat lebih awal.")

    with col2:
        default_dep = "ATL" if "ATL" in airport_list else airport_list[0]
        default_arr = "CVG" if "CVG" in airport_list else (airport_list[1] if len(airport_list) > 1 else airport_list[0])
        
        dep_airport_input = st.selectbox("Bandara Keberangkatan (Dep_Airport)", airport_list, index=airport_list.index(default_dep))
        arr_airport_input = st.selectbox("Bandara Tujuan (Arr_Airport)", airport_list, index=airport_list.index(default_arr))
        duration_input = st.number_input("Durasi Penerbangan (Menit)", min_value=30, max_value=600, value=120)

        delay_nas_input = st.number_input("Keterlambatan Lalu Lintas Udara (Delay_NAS)", 
                                          min_value=0, max_value=300, value=0,
                                          help="Jika diketahui ada delay NAS, masukkan di sini.")
        
        delay_last_input = st.number_input("Keterlambatan Pesawat Sblmnya (Delay_LastAircraft)", 
                                           min_value=0, max_value=300, value=0,
                                           help="Jika pesawat ini datang terlambat dari rute sebelumnya.")

    # --- 4. Tombol Prediksi dan Logika Backend ---
    if st.button('🚀 Prediksi Keterlambatan'):
        
        merge_key_date_obj = flight_date_input
        
        # --- 5. Lakukan Feature Engineering (Cuaca) ---
        origin_weather = weather_daily[
            (weather_daily['airport_id'] == dep_airport_input) & 
            (weather_daily['merge_key_date'] == merge_key_date_obj)
        ].copy()
        weather_cols_in_model = [col for col in model_columns if col.startswith('origin_') or col.startswith('dest_')]
        origin_rename = {col.replace('origin_', ''): col for col in weather_cols_in_model if col.startswith('origin_')}
        origin_weather = origin_weather.rename(columns=origin_rename)
        
        dest_weather = weather_daily[
            (weather_daily['airport_id'] == arr_airport_input) & 
            (weather_daily['merge_key_date'] == merge_key_date_obj)
        ].copy()
        dest_rename = {col.replace('dest_', ''): col for col in weather_cols_in_model if col.startswith('dest_')}
        dest_weather = dest_weather.rename(columns=dest_rename)

        # --- 6. Siapkan Input DataFrame untuk Model ---
        airline_info = airline_map.get(airline_input, {})
        departure_hour = time_input.hour
        
        is_holiday_flag = 1 if merge_key_date_str in holiday_dates else 0
        is_near_holiday_flag = 1 if merge_key_date_str in holiday_window else 0
        
        input_data = {
            'Airline': airline_input,
            'Dep_Airport': dep_airport_input,
            'Arr_Airport': arr_airport_input,
            'Dep_Delay': dep_delay_input,
            'Flight_Duration': duration_input,
            'Day_Of_Week': flight_date_input.weekday() + 1,
            'Delay_NAS': delay_nas_input,
            'Delay_LastAircraft': delay_last_input,
            'Dep_CityName': airport_to_city_map.get(dep_airport_input, default_values.get('Dep_CityName', 'Unknown')),
            'Arr_CityName': airport_to_city_map.get(arr_airport_input, default_values.get('Arr_CityName', 'Unknown')),
            'DepTime_label': get_deptime_label(departure_hour), 
            'Is_Holiday': is_holiday_flag,
            'Is_Near_Holiday': is_near_holiday_flag,
            'Distance_type': default_values.get('Distance_type', 'Unknown'),
            'Manufacturer': airline_info.get('Manufacturer', default_values.get('Manufacturer', 'Unknown')),
            'Model': airline_info.get('Model', default_values.get('Model', 'Unknown')),
            'Aicraft_age': airline_info.get('Aicraft_age', default_values.get('Aicraft_age', 0))
        }

        input_df = pd.DataFrame([input_data])
        input_df = pd.concat([
            input_df.reset_index(drop=True),
            origin_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore'),
            dest_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore')
        ], axis=1)
        
        input_df = input_df.fillna(0)
        input_df = input_df.reindex(columns=model_columns, fill_value=0)

        for col in categorical_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(str).astype('category')

        # --- 7. Lakukan Prediksi ---
        try:
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1] # Probabilitas delay

            st.subheader("Hasil Prediksi:")
            
            if is_near_holiday_flag == 1:
                st.warning("⚠️ **Catatan:** Prediksi ini memperhitungkan kepadatan bandara di sekitar hari libur.")

            if prediction == 1:
                st.error(f"**Penerbangan Diprediksi TERLAMBAT** (Probabilitas: {probability*100:.2f}%)")
            else:
                st.success(f"**Penerbangan Diprediksi TEPAT WAKTU** (Probabilitas Terlambat: {probability*100:.2f}%)")
                
            with st.expander("Lihat data yang digunakan untuk prediksi (setelah feature engineering)"):
                st.dataframe(input_df)

        except Exception as e:
            st.error(f"Error saat prediksi: {e}")

else:
    # Ini akan ditampilkan jika load_assets() gagal (karena 'model' adalah None)
    st.error("Gagal memuat aset model. Aplikasi tidak dapat dijalankan.")
    st.write("Pastikan semua 5 file aset (.joblib, .csv, .json) berada di folder yang sama dengan `app.py`.")