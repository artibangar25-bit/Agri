# app.py

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Green Agriculture Sustainability Predictor",
    page_icon="🌱",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
try:
    model = joblib.load("sustainability_model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    st.error("Model files not found!")
    st.stop()

# ---------------- PREMIUM AGRICULTURE GRADIENT ----------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #2e7d32, #66bb6a, #a5d6a7);
}

.title {
    font-size: 45px;
    font-weight: 900;
    color: white;
}

.subtitle {
    font-size: 20px;
    color: #e8f5e9;
}

.stButton>button {
    background: linear-gradient(to right, #1b5e20, #43a047);
    color: white;
    font-size: 18px;
    border-radius: 12px;
    height: 3em;
}

div[data-testid="stNumberInput"], div[data-testid="stSlider"] {
    background: rgba(255,255,255,0.85);
    padding: 10px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOGO + HEADER ----------------
col_logo, col_title = st.columns([1, 6])

with col_logo:
    st.image("logo.jpg", width=90)

with col_title:
    st.markdown("""
    <div class="title">GREEN AGRICULTURE SUSTAINABILITY</div>
    <div class="subtitle">AI Powered Smart Farming Dashboard</div>
    """, unsafe_allow_html=True)

# ---------------- LANGUAGE ----------------
lang = st.selectbox("🌍 Select Language / भाषा निवडा", ["English", "Marathi"])

# ---------------- INPUT ----------------
col1, col2, col3 = st.columns(3)

with col1:
    soil_health = st.slider("Soil Health" if lang=="English" else "मातीची गुणवत्ता", 0.0, 1.0, 0.5)
    fertilizer_use = st.number_input("Fertilizer (kg/ha)" if lang=="English" else "खत वापर", 0, 500, 150)

with col2:
    crop_yield = st.number_input("Crop Yield" if lang=="English" else "उत्पादन", 0, 10000, 5000)
    carbon_footprint = st.number_input("Carbon Footprint" if lang=="English" else "कार्बन उत्सर्जन", 0, 500, 150)

with col3:
    water_usage = st.number_input("Water Usage" if lang=="English" else "पाणी वापर", 0, 5000, 2000)
    predict_btn = st.button("Predict" if lang=="English" else "भविष्यवाणी करा")

# ---------------- PREDICTION ----------------
if predict_btn:

    input_data = pd.DataFrame({
        "soil_health":[soil_health],
        "crop_yield":[crop_yield],
        "water_usage":[water_usage],
        "carbon_footprint":[carbon_footprint],
        "fertilizer_use":[fertilizer_use]
    })

    scaled = scaler.transform(input_data)
    prediction = model.predict(scaled)
    prob = model.predict_proba(scaled)[0][1]

    # ---------------- SCORE ----------------
    st.markdown("## Sustainability Score")
    st.progress(int(prob*100))
    st.metric("Score", f"{prob*100:.2f}%")

    # ---------------- RESULT ----------------
    if prediction[0] == 1:
        st.success("Sustainable Farming 🌱" if lang=="English" else "शाश्वत शेती 🌱")
    else:
        st.error("Not Sustainable ❌" if lang=="English" else "अशाश्वत ❌")

    # ---------------- RADAR CENTER ----------------
    st.markdown("## Radar Analysis")

    labels = input_data.columns
    values = input_data.values[0]

    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
    values = np.concatenate((values, [values[0]]))
    angles = np.concatenate((angles, [angles[0]]))

    fig = plt.figure(figsize=(3.5,3.5))
    ax = fig.add_subplot(111, polar=True)

    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.2)

    ax.set_thetagrids(angles[:-1]*180/np.pi, labels, fontsize=8)
    ax.tick_params(labelsize=7)

    # CENTER ALIGNMENT
    c1, c2, c3 = st.columns([2,3,2])
    with c2:
        st.pyplot(fig)