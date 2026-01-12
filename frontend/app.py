"""
Application Streamlit Smart-Vitals
Dashboard temps réel + Chatbot médical
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import sys
import os

# Ajouter le chemin pour imports locaux
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from ai_engine.llm_agent import MedicalLLMAgent


# ---------- CONFIG STREAMLIT ----------

st.set_page_config(
    page_title="Smart-Vitals | Surveillance Médicale IA",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .alert-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .alert-critical {
        background-color: #fee;
        border-left: 4px solid #f00;
    }
    .alert-warning {
        background-color: #fef3cd;
        border-left: 4px solid #ff9800;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- SESSION STATE ----------

if "agent" not in st.session_state:
    try:
        st.session_state.agent = MedicalLLMAgent()
        st.session_state.agent_ready = True
    except Exception as e:
        st.session_state.agent_ready = False
        st.session_state.agent_error = str(e)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ---------- DATA LOADING ----------

def load_data():
    try:
        df_patient = pd.read_csv("data/synthetic/patient_vitals.csv")
        df_env = pd.read_csv("data/synthetic/environment.csv")
        df_equip = pd.read_csv("data/synthetic/equipment.csv")

        with open("data/synthetic/patient_profile.json", "r") as f:
            patient_info = json.load(f)

        return df_patient, df_env, df_equip, patient_info
    except FileNotFoundError:
        st.error("Données non trouvées. Exécutez d'abord: python simulators/data_generator.py")
        st.stop()


df_patient, df_env, df_equip, patient_info = load_data()


# ---------- FONCTIONS GRAPHIQUES / ALERTES ----------

def create_vitals_chart(df, time_range=-100):
    df_plot = df.iloc[time_range:]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Rythme Cardiaque", "SpO2", "Température", "Fréquence Respiratoire"),
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["heart_rate"],
            name="HR",
            line=dict(color="#e74c3c", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=100, line_dash="dash", line_color="orange", row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["spo2"],
            name="SpO2",
            line=dict(color="#3498db", width=2),
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=90, line_dash="dash", line_color="red", row=1, col=2)

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["body_temperature"],
            name="Temp",
            line=dict(color="#e67e22", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=38, line_dash="dash", line_color="orange", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["respiratory_rate"],
            name="RR",
            line=dict(color="#2ecc71", width=2),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(height=600, showlegend=False, hovermode="x unified")
    fig.update_xaxes(title_text="Échantillon", row=2, col=1)
    fig.update_xaxes(title_text="Échantillon", row=2, col=2)
    fig.update_yaxes(title_text="BPM", row=1, col=1)
    fig.update_yaxes(title_text="%", row=1, col=2)
    fig.update_yaxes(title_text="°C", row=2, col=1)
    fig.update_yaxes(title_text="/min", row=2, col=2)

    return fig


def create_environment_chart(df, time_range=-100):
    df_plot = df.iloc[time_range:]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Température Ambiante", "CO2", "Luminosité", "Bruit"),
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["room_temperature"],
            line=dict(color="#9b59b6", width=2),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["co2_level"],
            line=dict(color="#1abc9c", width=2),
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["light_intensity"],
            line=dict(color="#f39c12", width=2),
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["noise_level"],
            line=dict(color="#34495e", width=2),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(height=500, showlegend=False)
    fig.update_yaxes(title_text="°C", row=1, col=1)
    fig.update_yaxes(title_text="ppm", row=1, col=2)
    fig.update_yaxes(title_text="lux", row=2, col=1)
    fig.update_yaxes(title_text="dB", row=2, col=2)

    return fig


def detect_alerts(df_patient, df_env, index=-1):
    alerts = []
    row = df_patient.iloc[index]
    env_row = df_env.iloc[index]

    if row["spo2"] < 90:
        level = "CRITIQUE" if row["spo2"] < 85 else "ATTENTION"
        alerts.append(
            {
                "level": level,
                "message": f"SpO2 bas: {row['spo2']:.1f}%",
                "correlated": f"RR: {row['respiratory_rate']:.0f}/min, CO2: {env_row['co2_level']:.0f} ppm",
            }
        )

    if row["heart_rate"] > 100:
        alerts.append(
            {
                "level": "ATTENTION",
                "message": f"Tachycardie: {row['heart_rate']:.0f} BPM",
                "correlated": f"T_corp: {row['body_temperature']:.1f}°C, T_amb: {env_row['room_temperature']:.1f}°C",
            }
        )

    if row["body_temperature"] > 38.5:
        alerts.append(
            {
                "level": "ATTENTION",
                "message": f"Fièvre: {row['body_temperature']:.1f}°C",
                "correlated": f"HR: {row['heart_rate']:.0f} BPM",
            }
        )

    return alerts


# ---------- HEADER & SIDEBAR ----------

st.markdown(
    '<div class="main-header">Smart-Vitals | Assistant Médical IA</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Informations Patient")
    st.write(f"**ID:** {patient_info['patient_id']}")
    st.write(f"**Nom:** {patient_info['name']}")
    st.write(f"**Âge:** {patient_info['age']} ans")
    st.write(f"**Diagnostic:** {patient_info['diagnosis']}")

    st.divider()
    st.header("Paramètres")
    time_window = st.slider("Fenêtre temporelle", 50, 500, 100, 50)
    sample_index = st.slider("Position temporelle", 0, len(df_patient) - 1, len(df_patient) - 1)

    st.divider()
    if st.session_state.agent_ready:
        st.success("Agent IA connecté")
        st.info(f"Modèle: {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
    else:
        st.error("Agent IA non disponible")
        st.write(st.session_state.get("agent_error", "Erreur inconnue"))


# ---------- TABS (AFFICHAGE SEUL) ----------

tab1, tab2, tab3 = st.tabs(["Dashboard Temps Réel", "Chat Médical", "Corrélations"])

with tab1:
    st.subheader("Constantes Vitales en Temps Réel")

    col1, col2, col3, col4 = st.columns(4)
    current = df_patient.iloc[sample_index]

    with col1:
        st.metric("Rythme Cardiaque", f"{current['heart_rate']:.0f} BPM", delta=f"{current['heart_rate'] - 72:.0f}")
    with col2:
        st.metric("SpO2", f"{current['spo2']:.1f}%", delta=f"{current['spo2'] - 98:.1f}")
    with col3:
        st.metric("Température", f"{current['body_temperature']:.1f}°C", delta=f"{current['body_temperature'] - 37:.1f}")
    with col4:
        st.metric("FR", f"{current['respiratory_rate']:.0f}/min")

    alerts = detect_alerts(df_patient, df_env, sample_index)
    if alerts:
        st.subheader("Alertes Actives")
        for alert in alerts:
            alert_class = "alert-critical" if "CRITIQUE" in alert["level"] else "alert-warning"
            st.markdown(
                f"""
            <div class="alert-box {alert_class}">
                <strong>{alert['level']}</strong> {alert['message']}<br>
                <small>Corrélations: {alert['correlated']}</small>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.plotly_chart(create_vitals_chart(df_patient, -time_window), use_container_width=True)
    st.subheader("Capteurs Environnementaux")
    st.plotly_chart(create_environment_chart(df_env, -time_window), use_container_width=True)

with tab2:
    st.subheader("Assistant Médical IA (Groq + LangChain)")

    if not st.session_state.agent_ready:
        st.warning("L'agent IA n'est pas disponible. Vérifiez votre GROQ_API_KEY dans .env")
    else:
        # Ajouter les données actuelles au contexte
        sensor_data = {
            "patient": {
                "vitals": {
                    "heart_rate": float(df_patient.iloc[sample_index]["heart_rate"]),
                    "spo2": float(df_patient.iloc[sample_index]["spo2"]),
                    "body_temperature": float(df_patient.iloc[sample_index]["body_temperature"]),
                    "respiratory_rate": float(df_patient.iloc[sample_index]["respiratory_rate"]),
                }
            },
            "environment": {
                "sensors": {
                    "thermostat": {"temperature": float(df_env.iloc[sample_index]["room_temperature"])},
                    "air_quality": {"co2_ppm": float(df_env.iloc[sample_index]["co2_level"])},
                    "ambient": {"noise_db": float(df_env.iloc[sample_index]["noise_level"])},
                }
            },
        }
        st.session_state.agent.add_sensor_data(sensor_data)

        # Afficher l'historique de chat
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        st.write("Utilisez la zone de saisie en bas de la page pour poser une question médicale.")

with tab3:
    st.subheader("Analyse de Corrélations Multi-Capteurs")
    st.info("Cette section montre les corrélations entre capteurs patient et environnement")

    fig_corr = go.Figure()
    fig_corr.add_trace(
        go.Scatter(
            x=df_patient["body_temperature"],
            y=df_patient["heart_rate"],
            mode="markers",
            marker=dict(
                color=df_env["room_temperature"],
                colorscale="Viridis",
                size=8,
                colorbar=dict(title="T° Ambiante"),
            ),
            text=[f"T_amb: {t:.1f}°C" for t in df_env["room_temperature"]],
            hovertemplate="<b>T° Corps:</b> %{x:.1f}°C<br><b>HR:</b> %{y:.0f} BPM<br>%{text}",
        )
    )
    fig_corr.update_layout(
        title="Corrélation: Température Corporelle vs Rythme Cardiaque",
        xaxis_title="Température Corporelle (°C)",
        yaxis_title="Rythme Cardiaque (BPM)",
        height=500,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Matrice de Corrélations")
    df_combined = pd.DataFrame(
        {
            "HR": df_patient["heart_rate"],
            "SpO2": df_patient["spo2"],
            "T_corp": df_patient["body_temperature"],
            "RR": df_patient["respiratory_rate"],
            "T_amb": df_env["room_temperature"],
            "CO2": df_env["co2_level"],
            "Bruit": df_env["noise_level"],
        }
    )
    corr_matrix = df_combined.corr()

    fig_heatmap = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale="RdBu",
            zmid=0,
            text=corr_matrix.values,
            texttemplate="%{text:.2f}",
            textfont={"size": 10},
        )
    )
    fig_heatmap.update_layout(title="Matrice de Corrélations (Pearson)", height=500)
    st.plotly_chart(fig_heatmap, use_container_width=True)


# ---------- ZONE DE CHAT GLOBALE ----------

user_query = st.chat_input("Posez votre question médicale...")

if user_query and st.session_state.agent_ready:
    # Ajouter message utilisateur
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # Réponse IA
    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours..."):
            response = st.session_state.agent.chat(user_query)
        st.write(response)

    st.session_state.chat_history.append({"role": "assistant", "content": response})


# ---------- FOOTER ----------

st.divider()
st.markdown(
    """
<div style='text-align: center; color: gray; padding: 2rem;'>
    <p>Smart-Vitals - Système de Surveillance Médicale Intelligent</p>
    <p><small>Données simulées à des fins académiques | Ne pas utiliser pour diagnostic réel</small></p>
</div>
""",
    unsafe_allow_html=True,
)
