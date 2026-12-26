import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

@st.cache_resource
def muat():
    return keras.models.load_model("model.keras"), joblib.load("preprocess.joblib")

model, p = muat()
st.title("Prediksi Biaya Asuransi Kesehatan")
st.caption("ANN 8-16-8-1 | TA-11 | Adi Saepul Ramadan (301240056). Hanya untuk tugas kuliah.")
age = st.number_input("Usia", 18, 64, 30)
sex = st.selectbox("Jenis kelamin", ["female", "male"])
bmi = st.number_input("BMI", 15.0, 54.0, 25.0, 0.1)
children = st.number_input("Jumlah anak", 0, 5, 0)
smoker = st.selectbox("Perokok", ["no", "yes"])
region = st.selectbox("Wilayah (AS)", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Prediksi"):
    x = pd.DataFrame([{
        "age": age, "sex": int(sex == "male"), "bmi": bmi, "children": children,
        "smoker": int(smoker == "yes"),
        "region_northwest": int(region == "northwest"),
        "region_southeast": int(region == "southeast"),
        "region_southwest": int(region == "southwest"),
    }])[p["kolom"]].astype(float)
    x[p["num"]] = p["scaler_X"].transform(x[p["num"]])
    y = p["scaler_y"].inverse_transform(model.predict(x, verbose=0))[0, 0]
    st.success(f"Perkiraan biaya: USD {y:,.2f}")
