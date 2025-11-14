import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 🧠 Charger le modèle et le scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Prédiction de carrière NBA", layout="centered")

st.title("🏀 Prédire la longévité de carrière d’un joueur de basket")

st.markdown("""
Entrez les statistiques d’un joueur pour savoir s’il aura une **carrière de plus ou moins de 5 ans**.
""")

# 📋 Liste des features (dans le même ordre que le modèle)
feature_names = [
    "games played",
    "minutes played",
    "points per game",
    "field goals made",
    "field goal attempts",
    "field goal percent",
    "3 point made",
    "3 point attempt",
    "3 point %",
    "free throw made",
    "free throw attempts",
    "free throw %",
    "offensive rebounds",
    "defensive rebounds",
    "rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers"
]

# 🧾 Formulaire d'entrée
with st.form("prediction_form"):
    user_input = []
    for feature in feature_names:
        value = st.number_input(f"{feature}", step=0.1, format="%.2f")
        user_input.append(value)

    submit = st.form_submit_button("Prédire")

if submit:
    # 🧪 Préparation des données
    input_array = np.array(user_input).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    # 🧠 Prédiction
    prediction = model.predict(input_scaled)[0]
    probas = model.predict_proba(input_scaled)[0]

    # ✅ Résultat
    if prediction == 1:
        st.success(f"✅ Ce joueur a une forte probabilité d’avoir une carrière de **plus de 5 ans** ({probas[1]*100:.1f}%)")
    else:
        st.error(f"❌ Ce joueur est peu probable d’avoir une carrière de plus de 5 ans ({probas[1]*100:.1f}%)")

    # 📊 Probabilités
    st.markdown("### 📈 Probabilités")
    st.write(f"Moins de 5 ans : {probas[0]*100:.1f}%")
    st.write(f"Plus de 5 ans : {probas[1]*100:.1f}%")
