import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ------------------------------------
# Page Config
# ------------------------------------

st.set_page_config(
    page_title="SmartSense AI Dashboard",
    layout="wide"
)

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv("data/StressLevelDataset.csv")

# Stress labels
stress_map = {
    0: "Low Stress",
    1: "Moderate Stress",
    2: "High Stress"
}

df['stress_label'] = df['stress_level'].map(stress_map)

# ------------------------------------
# Title
# ------------------------------------

st.title("SmartSense AI - Mental Stress Analytics Dashboard")

# ------------------------------------
# Metrics
# ------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Anxiety",
    round(df['anxiety_level'].mean(), 2)
)

col2.metric(
    "Average Depression",
    round(df['depression'].mean(), 2)
)

col3.metric(
    "Average Sleep Quality",
    round(df['sleep_quality'].mean(), 2)
)

st.divider()

# ------------------------------------
# Stress Distribution
# ------------------------------------

fig1 = px.pie(
    df,
    names='stress_label',
    title='Stress Distribution',
    hole=0.5
)

fig1.update_layout(template='plotly_dark')

st.plotly_chart(fig1, use_container_width=True)

# ------------------------------------
# Anxiety Distribution
# ------------------------------------

fig2 = px.histogram(
    df,
    x='anxiety_level',
    nbins=20,
    title='Anxiety Level Distribution',
    color_discrete_sequence=["#D56BFF"],
    marginal='box',
    opacity=0.8
)
# Update the markers to include a border
fig2.update_traces(marker_line_width=1, marker_line_color="black")

fig2.update_layout(template='plotly_dark')

st.plotly_chart(fig2, use_container_width=True)

# ------------------------------------
# Sleep Quality vs Stress
# ------------------------------------

fig3 = px.box(
    df,
    x='stress_label',
    y='sleep_quality',
    color='stress_label',
    title='Sleep Quality vs Stress'
)

fig3.update_layout(template='plotly_dark')

st.plotly_chart(fig3, use_container_width=True)

# ------------------------------------
# Study Load vs Stress
# ------------------------------------

fig4 = px.box(
    df,
    x='stress_label',
    y='study_load',
    color='stress_label',
    title='Study Load vs Stress'
)

fig4.update_layout(template='plotly_dark')

st.plotly_chart(fig4, use_container_width=True)

# ------------------------------------
# Correlation Heatmap
# ------------------------------------

corr = df.corr(numeric_only=True)

fig5 = px.imshow(
    corr,
    text_auto=True,
    aspect='auto',
    title='Feature Correlation Heatmap'
)

fig5.update_layout(template='plotly_dark')

st.plotly_chart(fig5, use_container_width=True)

# ------------------------------------
# Feature Importance
# ------------------------------------

X = df.drop(['stress_level', 'stress_label'], axis=1)
y = df['stress_level']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=True
)

fig6 = px.bar(
    importance_df,
    x='Importance',
    y='Feature',
    orientation='h',
    title='Feature Importance Analysis',
    text='Importance'
)

fig6.update_layout(template='plotly_dark')

st.plotly_chart(fig6, use_container_width=True)