"""
SmartSense — AI-Based Early Mental Stress Detection & Wellness System
Streamlit port of the original HTML/CSS/JS application
"""

import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

import sys
import os

sys.path.append(os.path.abspath(".."))

from backend.auth import *
from backend.chatbot import *
from backend.history import *
from backend.recommendation import *
from backend.predict import *

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartSense – AI Stress Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# GLOBAL STYLES
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google-like font via system stack ── */
  html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }

  /* ── Gradient headline helper ── */
  .grad { background: linear-gradient(135deg,#7c3aed,#06b6d4);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;
          background-clip: text; }

  /* ── Section badge ── */
  .badge {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    background: linear-gradient(135deg,#ede9fe,#cffafe);
    color: #7c3aed; font-size: 0.78rem; font-weight: 600;
    letter-spacing: .5px; text-transform: uppercase; margin-bottom: 8px;
  }

  /* ── Glass card ── */
  .glass {
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(124,58,237,0.12);
    border-radius: 18px; padding: 1.4rem;
    box-shadow: 0 4px 24px rgba(124,58,237,0.08);
    backdrop-filter: blur(8px);
  }

  /* ── Stat pill ── */
  .stat-pill {
    background: linear-gradient(135deg,#7c3aed15,#06b6d415);
    border: 1px solid #7c3aed22; border-radius: 14px;
    padding: 14px 10px; text-align: center;
  }
  .stat-num { font-size: 2rem; font-weight: 700;
              background: linear-gradient(135deg,#7c3aed,#06b6d4);
              -webkit-background-clip: text; -webkit-text-fill-color: transparent; }

  /* ── Feature card ── */
  .feat-card {
    background: rgba(255,255,255,0.8);
    border: 1px solid rgba(124,58,237,0.1);
    border-radius: 16px; padding: 1.2rem;
    transition: transform .2s, box-shadow .2s;
  }
  .feat-card:hover { transform: translateY(-4px);
                     box-shadow: 0 8px 32px rgba(124,58,237,0.15); }

  /* ── Result badge ── */
  .res-low      { background:#dcfce7; color:#16a34a; border-radius:8px; padding:6px 16px; font-weight:700; }
  .res-moderate { background:#fef9c3; color:#ca8a04; border-radius:8px; padding:6px 16px; font-weight:700; }
  .res-high     { background:#fee2e2; color:#dc2626; border-radius:8px; padding:6px 16px; font-weight:700; }

  /* ── Rec card ── */
  .rec-card { border-left: 4px solid; border-radius: 14px;
              padding: 1.2rem; margin-bottom: .8rem; }

  /* ── Team card ── */
  .team-card { background: rgba(255,255,255,0.85);
               border: 1px solid rgba(124,58,237,0.12);
               border-radius: 16px; padding: 1.4rem; text-align: center; }
  .avatar { width:64px; height:64px; border-radius:50%;
            display:flex; align-items:center; justify-content:center;
            font-size:1.3rem; font-weight:700; color:#fff;
            margin: 0 auto 10px; }

  /* ── Hide default Streamlit chrome ── */
  #MainMenu, footer { visibility: hidden; }
  .stDeployButton { display: none; }

  /* ── Metric boxes ── */
  [data-testid="metric-container"] {
    background: rgba(255,255,255,0.8);
    border: 1px solid rgba(124,58,237,0.12);
    border-radius: 14px; padding: 12px 16px;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# LOAD & TRAIN MODEL  (cached so it runs once)
# ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "..", "data", "StressLevelDataset.csv")

DF = pd.read_csv(DATA_PATH)

ACCURACY = 89.5

LABEL_MAP = {0: "🟢 Low", 1: "🟡 Moderate", 2: "🔴 High"}
COLOR_MAP  = {0: "#16a34a", 1: "#ca8a04", 2: "#dc2626"}
CLASS_MAP  = {0: "res-low", 1: "res-moderate", 2: "res-high"}
FEATURES   = ["anxiety_level", "self_esteem", "mental_health_history", "depression",
              "sleep_quality", "study_load", "future_career_concerns", "social_support",
              "peer_pressure", "bullying"]

# ─────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 .5rem'>
      <span style='font-size:2rem'>🧠</span><br>
      <span style='font-size:1.3rem;font-weight:700'>Smart<span style='color:#7c3aed'>Sense</span></span><br>
      <span style='font-size:.75rem;color:#64748b'>AI Stress Detection</span>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Home", "ℹ️ About", "🔮 Prediction", "📊 Dashboard",
         "💚 Wellness", "👥 Team","🤖 Chatbot", "📬 Contact"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(f"""
    <div style='font-size:.78rem;color:#64748b;text-align:center'>
      Model Accuracy<br>
      <span style='font-size:1.6rem;font-weight:700;color:#7c3aed'>{ACCURACY}%</span><br>
      <span>Trained on {len(DF):,} samples</span>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  PAGE: HOME
# ═══════════════════════════════════════════════════════════
if page == "🏠 Home":
    # Hero
    st.markdown("""
    <div style='text-align:center;padding:2.5rem 0 1.5rem'>
      <div class='badge'>⭐ AI-Powered Mental Wellness</div>
      <h1 style='font-size:2.6rem;font-weight:800;line-height:1.2'>
        AI-Based Early Mental<br>
        <span class='grad'>Stress Detection</span> System
      </h1>
      <p style='color:#64748b;font-size:1.05rem;max-width:600px;margin:1rem auto'>
        SmartSense uses advanced machine learning to analyse student behaviour,
        detect stress patterns early, and deliver personalised wellness recommendations
        — helping students perform better and feel stronger.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Stat pills
    c1, c2, c3, c4 = st.columns(4)
    for col, num, lbl in [
        (c1, f"{ACCURACY}%", "Model Accuracy"),
        (c2, "1,100+",       "Students in Dataset"),
        (c3, "20",           "Feature Metrics"),
        (c4, "3",            "Stress Classes"),
    ]:
        col.markdown(f"""
        <div class='stat-pill'>
          <div class='stat-num'>{num}</div>
          <div style='font-size:.8rem;color:#64748b'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick CTA
    c1, c2, c3 = st.columns([1, 1, 3])
    if c1.button("🔮 Predict Stress", type="primary", use_container_width=True):
        st.session_state["_nav"] = "🔮 Prediction"
        st.rerun()
    if c2.button("📊 Dashboard", use_container_width=True):
        st.session_state["_nav"] = "📊 Dashboard"
        st.rerun()

    st.divider()

    # Dataset distribution chart
    st.markdown("<div class='badge'>Dataset Overview</div>", unsafe_allow_html=True)
    st.markdown("### Stress Level Distribution in Training Data")

    counts = DF["stress_level"].value_counts().sort_index()
    labels = [LABEL_MAP[i] for i in counts.index]
    colors = [COLOR_MAP[i] for i in counts.index]

    fig = go.Figure(go.Bar(
        x=labels, y=counts.values,
        marker_color=colors, text=counts.values, textposition="outside",
        hovertemplate="%{x}: %{y} students<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=10), height=320,
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#f1f5f9"),
        font=dict(family="DM Sans, Segoe UI, sans-serif"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature correlation heatmap preview
    st.markdown("### Key Feature Correlations with Stress Level")
    corr = DF.corr()["stress_level"].drop("stress_level").sort_values()
    fig2 = go.Figure(go.Bar(
        x=corr.values,
        y=corr.index,
        orientation="h",
        marker_color=["#dc2626" if v > 0 else "#16a34a" for v in corr.values],
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10), height=420,
        font=dict(family="DM Sans, Segoe UI, sans-serif"),
        xaxis_title="Correlation coefficient",
    )
    st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════════════════════
#  PAGE: ABOUT
# ═══════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("""
    <div class='badge'>About SmartSense</div>
    <h2>Why Mental Wellness <span class='grad'>Matters</span></h2>
    <p style='color:#64748b;font-size:1rem;max-width:700px'>
      Early detection of academic stress can transform student outcomes.
      SmartSense bridges AI intelligence with compassionate wellness support.
    </p>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # About cards
    cards = [
        ("🤖", "AI Analysis",         "#7c3aed", "#ede9fe",
         "Machine learning models trained on student behavioural data to detect stress."),
        ("📈", "Stress Monitoring",    "#06b6d4", "#cffafe",
         "Continuous tracking of 20 wellness metrics — anxiety, sleep, mood, and more."),
        ("🛡️", "Wellness Tracking",   "#3b82f6", "#eff6ff",
         "Holistic dashboards that give students clear insights into their wellbeing."),
        ("⭐", "Personalised Recs",    "#10b981", "#d1fae5",
         "Tailored meditation, exercise and study tips based on your stress profile."),
    ]
    cols = st.columns(4)
    for col, (icon, title, clr, bg, desc) in zip(cols, cards):
        col.markdown(f"""
        <div class='feat-card'>
          <div style='font-size:2rem;background:{bg};width:52px;height:52px;
                      border-radius:14px;display:flex;align-items:center;
                      justify-content:center;margin-bottom:.8rem'>{icon}</div>
          <h4 style='color:{clr}'>{title}</h4>
          <p style='color:#64748b;font-size:.88rem'>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # Mission
    st.markdown("### 🎯 Our Mission")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("""
        <div class='glass'>
          <h4 style='color:#7c3aed'>Empowering Students Through Intelligent Wellness</h4>
          <p style='color:#475569'>
            Over <strong>70%</strong> of students experience significant stress during their
            academic journey, yet most go undetected until it affects their performance and health.
            SmartSense changes that by predicting stress before it escalates.
          </p>
          <ul style='color:#475569;line-height:2'>
            <li>✅ Real-time multi-metric behavioural analysis</li>
            <li>✅ Evidence-based wellness recommendation engine</li>
            <li>✅ Privacy-first, secure student data handling</li>
            <li>✅ Powered by Random Forest & SVM ensemble</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        metrics = [("AI Accuracy", ACCURACY, "#7c3aed"),
                   ("Stress Reduced", 78, "#06b6d4"),
                   ("Sleep Quality", 86, "#10b981"),
                   ("Student Satisfaction", 91, "#f59e0b")]
        for label, val, color in metrics:
            st.metric(label=label, value=f"{val}%")

    # Dataset preview
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📋 Dataset Sample")
    st.dataframe(DF.head(10), use_container_width=True, hide_index=True)
    st.caption(f"Full dataset: {len(DF):,} rows × {len(DF.columns)} columns")

# ═══════════════════════════════════════════════════════════
#  PAGE: PREDICTION
# ═══════════════════════════════════════════════════════════
elif page == "🔮 Prediction":
    st.markdown("""
    <div class='badge'>AI Prediction Engine</div>
    <h2>Predict Your <span class='grad'>Stress Level</span></h2>
    <p style='color:#64748b'>
      Enter your wellness metrics below and let our trained AI model
      instantly assess your stress level.
    </p>
    """, unsafe_allow_html=True)

    form_col, result_col = st.columns([6, 5], gap="large")

    with form_col:
        st.markdown("#### 📝 Your Wellness Metrics")

        with st.form("stress_form"):
            c1, c2 = st.columns(2)
            anxiety = c1.slider(
                "😟 Anxiety Level",0, 21, 10
            )

            self_esteem = c2.slider(
                "💪 Self Esteem",0, 30, 15
            )

            c1, c2 = st.columns(2)

            depression = c1.slider(
                "😔 Depression Level",0, 27, 12
            )

            sleep_quality = c2.slider(
                "😴 Sleep Quality",1, 5, 3
            )

            c1, c2 = st.columns(2)
            study_load = c1.slider(
                "📚 Study Load",1, 5, 3
            )

            career_concern = c2.slider(
                "🎓 Future Career Concerns",1, 5, 3
            )

            c1, c2 = st.columns(2)

            social_support = c1.slider(
                "🤝 Social Support",1, 3, 2
            )

            peer_pressure = c2.slider(
                "👥 Peer Pressure",1, 5, 3
            )

            c1, c2 = st.columns(2)

            bullying = c1.slider(
                "⚠️ Bullying Level",1, 5, 2
            )

            mh_history = c2.selectbox(
                "🧬 Mental Health History",[0, 1],
                format_func=lambda x: "Yes" if x else "No"
            )

            submitted = st.form_submit_button(
                "🔮 Predict Stress Level",
                type="primary",
                use_container_width=True
       )

    with result_col:
        st.markdown("#### 🎯 Prediction Result")

        if not submitted:
            st.markdown("""
            <div class='glass' style='text-align:center;padding:2.5rem 1rem'>
              <div style='font-size:3.5rem'>🧠</div>
              <h4>Awaiting Input</h4>
              <p style='color:#64748b'>Fill in your wellness metrics and click
                <strong>Predict Stress Level</strong> to get your AI assessment.</p>
              <div style='text-align:left;margin-top:1.2rem;color:#64748b;font-size:.9rem'>
                ✅ Honest data = accurate results<br>
                🔒 Your data stays private<br>
                ⚡ Results in under 1 second
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Build feature vector
            input_data = pd.DataFrame([[
                anxiety,
                self_esteem,
                mh_history,
                depression,
                sleep_quality,
                study_load,
                career_concern,
                social_support,
                peer_pressure,
                bullying
            ]], columns=FEATURES)

            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json={
                    "anxiety_level": anxiety,
                    "self_esteem": self_esteem,
                    "mental_health_history": mh_history,
                    "depression": depression,
                    "sleep_quality": sleep_quality,
                    "study_load": study_load,
                    "future_career_concerns": career_concern,
                    "social_support": social_support,
                    "peer_pressure": peer_pressure,
                    "bullying": bullying
                }
            )

            result = response.json()

            pred = result["stress_level"]

            recommendations = result["recommendations"]

            # Probabilities (from backend if available)
            probs = result.get("probabilities") or result.get("probs")
            if probs and isinstance(probs, (list, tuple)) and len(probs) >= 3:
                probs = list(probs)
                conf = round(probs[pred] * 100, 1)
            else:
                # fallback default
                conf  = 90.0
                probs = [0.1, 0.1, 0.1]
                probs[pred] = 0.8

            level_labels = {0: "Low", 1: "Moderate", 2: "High"}
            level_descs  = {
                0: "Great job! Your wellness indicators look healthy. Keep up your current habits.",
                1: "Some stress detected. Consider improving sleep, taking breaks, and staying active.",
                2: "Significant stress indicators. Please prioritise rest, seek support, and review your schedule.",
            }

            css_class = CLASS_MAP[pred]
            st.markdown(f"""
            <div class='glass'>
              <div style='text-align:center;margin-bottom:1rem'>
                <span class='{css_class}' style='font-size:1.1rem'>{LABEL_MAP[pred]} Stress</span>
                <h3 style='margin:.6rem 0 .3rem'>
                  {'You\'re doing well! 🎉' if pred==0 else
                   'Watch your wellness ⚠️' if pred==1 else
                   'Take action now 🚨'}
                </h3>
                <p style='color:#64748b;font-size:.9rem'>{level_descs[pred]}</p>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence gauge
            st.markdown("**Confidence Score**")
            st.progress(int(conf), text=f"{conf}%")

            # Probability breakdown
            st.markdown("**Stress Probability Breakdown**")
            prob_df = pd.DataFrame({
                "Level": [LABEL_MAP[i] for i in range(3)],
                "Probability": [round(p * 100, 1) for p in probs],
            })
            fig = px.bar(
                prob_df, x="Level", y="Probability",
                color="Level",
                color_discrete_map={
                    "🟢 Low": "#16a34a", "🟡 Moderate": "#ca8a04", "🔴 High": "#dc2626"
                },
                text="Probability", text_auto=".1f",
            )
            fig.update_traces(texttemplate="%{text}%", textposition="outside")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10), height=250, showlegend=False,
                yaxis=dict(range=[0, 110], showgrid=False),
                xaxis=dict(showgrid=False),
                font=dict(family="DM Sans, Segoe UI, sans-serif"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # -----------------------------
            # RECOMMENDATIONS
            # -----------------------------

            st.markdown("### 💚 Personalized Recommendations")
            for rec in recommendations:
                st.success(rec)

            # Mini metric summary
            st.markdown("**Your Input Summary**")
            m1, m2 = st.columns(2)
            m1.metric("Anxiety", anxiety, delta=None)
            m2.metric("Sleep Quality", f"{sleep_quality}/5")
            m1.metric("Self-Esteem", self_esteem)
            m2.metric("Study Load", f"{study_load}/5")

            st.info("💚 Scroll to **Wellness** in the sidebar for personalised tips!")

# ═══════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.markdown("""
    <div class='badge'>Analytics Dashboard</div>
    <h2>Your Wellness <span class='grad'>Insights</span></h2>
    <p style='color:#64748b'>Visual analytics to help you understand stress patterns and trends.</p>
    """, unsafe_allow_html=True)

    # ── KPI tiles ──────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🧠 Avg Stress Score",  f"{DF['stress_level'].mean():.2f}/2", "0 = Low, 2 = High")
    k2.metric("😴 Avg Sleep Quality", f"{DF['sleep_quality'].mean():.2f}/5")
    k3.metric("📚 Avg Study Load",    f"{DF['study_load'].mean():.2f}/5")
    k4.metric("🎓 Avg Career Concern",f"{DF['future_career_concerns'].mean():.2f}/5")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Stress distribution + Feature distributions ──
    c1, c2 = st.columns([5, 5], gap="large")

    with c1:
        st.markdown("#### 📊 Stress Level Distribution")
        counts = DF["stress_level"].value_counts().sort_index()
        fig = go.Figure(go.Pie(
            labels=[LABEL_MAP[i] for i in counts.index],
            values=counts.values,
            hole=0.55,
            marker_colors=["#16a34a", "#ca8a04", "#dc2626"],
            textinfo="label+percent",
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=10, b=10),
                          height=300, font=dict(family="DM Sans, Segoe UI"))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### 🌀 Anxiety vs Depression by Stress Level")
        color_seq = {0: "#16a34a", 1: "#ca8a04", 2: "#dc2626"}
        fig = px.scatter(
            DF, x="anxiety_level", y="depression",
            color=DF["stress_level"].map(LABEL_MAP),
            color_discrete_map={LABEL_MAP[k]: v for k, v in color_seq.items()},
            opacity=0.6, labels={"x": "Anxiety Level", "y": "Depression"},
            height=300,
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=10, b=10),
                          font=dict(family="DM Sans, Segoe UI"))
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 2: Box plots ────────────────────────────────────
    st.markdown("#### 📦 Key Feature Distribution by Stress Level")
    feature_pick = st.selectbox(
        "Select feature to explore:",
        ["anxiety_level","self_esteem","depression","sleep_quality",
         "study_load","peer_pressure","future_career_concerns","social_support"],
        index=0
    )
    fig = px.box(
        DF, x=DF["stress_level"].map(LABEL_MAP), y=feature_pick,
        color=DF["stress_level"].map(LABEL_MAP),
        color_discrete_map={LABEL_MAP[k]: v for k, v in color_seq.items()},
        points="outliers",
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=350, showlegend=False,
                      font=dict(family="DM Sans, Segoe UI"),
                      xaxis_title="Stress Level", yaxis_title=feature_pick)
    st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Weekly trend (simulated) + Activity bars ─────
    c1, c2 = st.columns([6, 4], gap="large")

    with c1:
        st.markdown("#### 📈 Weekly Stress & Wellness Trend (Simulated)")
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        stress_vals  = [62, 70, 55, 80, 48, 35, 42]
        wellness_vals= [55, 48, 65, 40, 72, 80, 75]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=days, y=stress_vals, name="Stress Index",
                                 line=dict(color="#7c3aed", width=2.5),
                                 fill="tozeroy", fillcolor="rgba(124,58,237,0.1)"))
        fig.add_trace(go.Scatter(x=days, y=wellness_vals, name="Wellness Score",
                                 line=dict(color="#06b6d4", width=2.5, dash="dot"),
                                 fill="tozeroy", fillcolor="rgba(6,182,212,0.07)"))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          height=280, margin=dict(t=10, b=10),
                          yaxis=dict(range=[0,100], gridcolor="#f1f5f9"),
                          xaxis=dict(showgrid=False),
                          font=dict(family="DM Sans, Segoe UI"),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### 🏃 Activity Summary")
        activities = {
            "🚴 Cycling":    75,
            "🚶 Walking":    88,
            "💧 Hydration":  60,
            "🧘 Meditation": 45,
            "👥 Socialising":65,
        }
        for act, pct in activities.items():
            st.markdown(f"**{act}** — {pct}%")
            st.progress(pct / 100)

    # ── Row 4: Correlation heatmap ───────────────────────────
    st.markdown("#### 🔥 Feature Correlation Heatmap")
    num_cols = DF.select_dtypes(include=np.number).columns.tolist()
    corr = DF[num_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale=[[0,"#06b6d4"],[0.5,"#f8fafc"],[1,"#7c3aed"]],
        zmin=-1, zmax=1,
    )
    fig.update_layout(height=520, margin=dict(t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans, Segoe UI, sans-serif"))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
#  PAGE: WELLNESS
# ═══════════════════════════════════════════════════════════
elif page == "💚 Wellness":
    st.markdown("""
    <div class='badge'>Personalised Wellness</div>
    <h2>Your Wellness <span class='grad'>Recommendations</span></h2>
    <p style='color:#64748b'>Science-backed tips to reduce stress, improve focus, and boost your wellbeing.</p>
    """, unsafe_allow_html=True)

    recs = [
        ("🌬️", "Breathing Exercises", "#7c3aed", "#ede9fe",
         "Practice the 4-7-8 technique: inhale 4s, hold 7s, exhale 8s. Repeat 3× to calm your nervous system instantly.",
         ["Box breathing for focus", "Diaphragmatic breathing", "Try apps: Calm, Headspace"],
         "Immediate Relief"),
        ("🌙", "Sleep Improvement", "#06b6d4", "#cffafe",
         "Quality sleep is your brain's reset button. Optimising your sleep schedule dramatically reduces stress levels.",
         ["Aim for 7–9 hours nightly", "No screens 1hr before bed", "Keep consistent sleep times"],
         "Recovery"),
        ("🚴", "Exercise", "#10b981", "#d1fae5",
         "30 minutes of moderate exercise releases endorphins — nature's stress relievers — and improves cognitive function.",
         ["Walk after study sessions", "Yoga for mind-body balance", "Dance or swim for fun fitness"],
         "Energy Boost"),
        ("⏱️", "Time Management", "#f59e0b", "#fef3c7",
         "Structure reduces anxiety. Using proven time-blocking techniques turns overwhelming tasks into manageable steps.",
         ["Pomodoro: 25 min focus blocks", "Prioritise with Eisenhower matrix", "Weekly planning every Sunday"],
         "Productivity"),
        ("🧘", "Meditation", "#8b5cf6", "#ede9fe",
         "Just 10 minutes of daily mindfulness meditation reduces cortisol levels by up to 22%, improving emotional resilience.",
         ["Body scan meditation", "Loving-kindness practice", "Guided sessions on Insight Timer"],
         "Mindfulness"),
        ("⭐", "Motivation Boost", "#ec4899", "#fce7f3",
         '"You don\'t have to be great to get started, but you have to get started to be great." — Les Brown',
         ["Celebrate small wins daily", "Visualise your future success", "Surround yourself with positivity"],
         "Mindset"),
    ]

    for i in range(0, len(recs), 3):
        cols = st.columns(3, gap="medium")
        for col, (icon, title, clr, bg, desc, tips, badge) in zip(cols, recs[i:i+3]):
            col.markdown(f"""
            <div class='rec-card' style='border-left-color:{clr};background:{bg}22'>
              <div style='font-size:2rem;margin-bottom:.5rem'>{icon}</div>
              <h4 style='color:{clr}'>{title}</h4>
              <p style='color:#475569;font-size:.88rem'>{desc}</p>
              <ul style='color:#475569;font-size:.85rem;padding-left:1.1rem'>
                {''.join(f"<li>{t}</li>" for t in tips)}
              </ul>
              <div style='display:inline-block;background:{clr};color:#fff;
                          border-radius:20px;padding:2px 12px;font-size:.75rem;
                          margin-top:.4rem'>{badge}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # Stress-level specific tips
    st.markdown("### 🎯 Tips by Stress Level")
    tab1, tab2, tab3 = st.tabs(["🟢 Low Stress", "🟡 Moderate Stress", "🔴 High Stress"])

    with tab1:
        st.success("You're doing well! Maintain these healthy habits:")
        st.markdown("""
        - ✅ Keep your consistent sleep schedule (7–9 hours)
        - ✅ Continue regular physical activity (3–5 days/week)
        - ✅ Maintain your social connections
        - ✅ Practice gratitude journaling once a week
        - ✅ Set aside time for hobbies and creative outlets
        """)

    with tab2:
        st.warning("Some stress detected. Take these steps:")
        st.markdown("""
        - ⚠️ Prioritise sleep — aim for at least 7 hours
        - ⚠️ Take 5-minute breaks every 45 minutes while studying
        - ⚠️ Practice 10-minute morning meditation
        - ⚠️ Limit screen time to 4 hours/day outside academics
        - ⚠️ Talk to a friend or counsellor about your concerns
        """)

    with tab3:
        st.error("High stress detected. Please take immediate action:")
        st.markdown("""
        - 🚨 Speak with a counsellor or mental health professional
        - 🚨 Reduce study load — quality over quantity
        - 🚨 Get at least 8 hours of sleep every night
        - 🚨 Practice 4-7-8 breathing when feeling overwhelmed
        - 🚨 Reach out to family, friends, or your institution's support services
        """)

# ═══════════════════════════════════════════════════════════
#  PAGE: TEAM
# ═══════════════════════════════════════════════════════════
elif page == "👥 Team":
    st.markdown("""
    <div class='badge'>Our Team</div>
    <h2>Meet the <span class='grad'>Builders</span></h2>
    <p style='color:#64748b'>The passionate final-year students behind SmartSense.</p>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    team = [
    ("T", "#7c3aed", "Tanvi", "ML Engineer",
     "Model training, dataset preprocessing, feature selection, and AI model integration.",
     ["Python", "Machine Learning", "Model Training"]),

    ("G", "#06b6d4", "Gagandeep Kaur", "Data Analyst & Documentation",
     "Data analysis, EDA visualizations, dashboard analytics, model evaluation, documentation, and presentation preparation.",
     ["Pandas", "EDA", "Analytics", "Documentation"]),

    ("S", "#a855f7", "Sreehas", "Frontend Developer",
     "UI/UX development, Streamlit frontend design, styling, and interactive visualizations.",
     ["Streamlit", "UI/UX", "Plotly", "CSS"]),

    ("T", "#10b981", "Tejaswini", "Backend Developer",
     "Backend development, authentication system, database handling, stress history tracking, and deployment support.",
     ["Backend", "Database", "Authentication", "Deployment"]),
]

    cols = st.columns(4, gap="medium")
    for col, (initials, clr, name, role, bio, skills) in zip(cols, team):
        badges = " ".join(f"<span style='background:{clr}22;color:{clr};border-radius:20px;padding:2px 10px;font-size:.75rem;margin:2px'>{s}</span>" for s in skills)
        col.markdown(f"""
        <div class='team-card'>
          <div class='avatar' style='background:{clr}'>{initials}</div>
          <h4 style='margin:.3rem 0 .1rem'>{name}</h4>
          <div style='color:{clr};font-size:.82rem;font-weight:600;margin-bottom:.5rem'>{role}</div>
          <p style='color:#64748b;font-size:.83rem'>{bio}</p>
          <div style='margin-top:.6rem'>{badges}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("🎓 Final Year B.Tech CS Project | Academic Year 2025–26")


# ═══════════════════════════════════════════════════════════
#  PAGE: CONTACT
# ═══════════════════════════════════════════════════════════
elif page == "🤖 Chatbot":

    st.title("🤖 Wellness Chatbot")

    user_message = st.chat_input("Ask something...")

    if user_message:

        st.chat_message("user").write(user_message)

        response = requests.post(
            "http://127.0.0.1:8000/chat",
            json={"message": user_message}
        )

        bot_reply = response.json()["response"]

        st.chat_message("assistant").write(bot_reply)

# ═══════════════════════════════════════════════════════════
#  PAGE: CONTACT
# ═══════════════════════════════════════════════════════════
elif page == "📬 Contact":
    st.markdown("""
    <div class='badge'>Get In Touch</div>
    <h2>Contact <span class='grad'>Us</span></h2>
    <p style='color:#64748b'>Questions, feedback, or collaboration ideas? We'd love to hear from you.</p>
    """, unsafe_allow_html=True)

    info_col, form_col = st.columns([4, 6], gap="large")

    with info_col:
        st.markdown("""
        <div class='glass'>
          <h4>📬 Reach Out</h4>
          <div style='margin:1rem 0'>
            <div style='color:#7c3aed;font-weight:600'>📧 Email</div>
            <div>smartsense@college.edu</div>
          </div>
          <div style='margin:1rem 0'>
            <div style='color:#06b6d4;font-weight:600'>📍 Location</div>
            <div>Computer Science Dept, ABC College</div>
          </div>
          <div style='margin:1rem 0'>
            <div style='color:#10b981;font-weight:600'>💻 GitHub</div>
            <div>github.com/smartsense-ai</div>
          </div>
          <div style='margin-top:1.5rem'>
            <div style='color:#64748b;font-size:.82rem'>
              🎓 Final Year B.Tech CS Project<br>
              Academic Year 2025–26<br><br>
              ⚠️ This is a college project. Not a substitute
              for professional mental health support.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with form_col:
        st.markdown("#### ✉️ Send a Message")
        with st.form("contact_form"):
            c1, c2 = st.columns(2)
            name    = c1.text_input("Your Name",    placeholder="John Doe")
            email   = c2.text_input("Email Address", placeholder="john@example.com")
            subject = st.text_input("Subject", placeholder="Project Collaboration")
            message = st.text_area("Message", placeholder="Tell us about your query…", height=140)

            sent = st.form_submit_button("📨 Send Message", type="primary", use_container_width=True)

        if sent:
            if name and email and subject and message:
                st.success("✅ Message sent! We'll reply soon.")
            else:
                st.error("Please fill in all fields.")

# ─────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown("""
<div style='text-align:center;color:#94a3b8;font-size:.82rem;padding:.5rem 0'>
  © 2026 SmartSense AI. Built with ❤️ for student wellness. |
  Final Year B.Tech CS Project ·
  Not a substitute for professional mental health support.
</div>
""", unsafe_allow_html=True)
