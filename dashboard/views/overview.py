import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (INK, ORANGE, chart_title, evaluation, facts, featured, fmt_day, fmt_int, kpis,
                    load_model, need, predictions, section, show, style_fig, tour_card)

ev = need(evaluation(), "python\Solar_power_generation\dataset\evaluation_results.csv", "Notebook 06")
pred = need(predictions(), "python\Solar_power_generation\dataset\test_predictions.csv", "Notebook 05")
feat = need(featured(), "python\Solar_power_generation\dataset\featured_data.csv", "Notebook 04")

score = ev.loc["Daylight rows"]
n_days = feat["DATE_TIME"].dt.normalize().nunique()
daylight_pred = pred[pred["is_daylight"] == 1]
miss_pct = score["MAE"] / max(daylight_pred["actual"].mean(), 1e-9) * 100

st.markdown(
    '<div class="intro">This dashboard predicts how much power Plant 1 will generate in the next '
    "15 minutes, using the weather, the time of day and the power made just before.</div>",
    unsafe_allow_html=True,
)

kpis([
    ("How well it predicts", f"{score['R2']:.2f}", "R² score, daytime. 1.00 is perfect"),
    ("Typical miss", f"{fmt_int(score['MAE'])} kW", f"MAE, about {miss_pct:.0f}% of daytime power"),
    ("Biggest misses", f"{fmt_int(score['RMSE'])} kW", "RMSE, counts large mistakes more"),
    ("Data used", f"{n_days} days", f"{fmt_day(feat['DATE_TIME'].min())} to {fmt_day(feat['DATE_TIME'].max(), True)}"),
], hero=True)

st.markdown('<div style="height: 0.5rem"></div>', unsafe_allow_html=True)

# ---- Real and predicted power, with a day picker -----------------------------
test_days = sorted(pred["DATE_TIME"].dt.normalize().unique())
options = ["All test days"] + [fmt_day(d) for d in test_days]

with st.container(key="chartcard"):
    title_col, pick_col = st.columns([2, 1], vertical_alignment="center")
    with title_col:
        chart_title("Real and predicted power",
                    "The orange line should follow the dark line. These are days the model never saw.")
    with pick_col:
        choice = st.selectbox("Day", options, label_visibility="collapsed")

    view = pred if choice == options[0] else pred[pred["DATE_TIME"].dt.normalize() == test_days[options.index(choice) - 1]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["DATE_TIME"], y=view["actual"], name="Real", mode="lines",
                             line=dict(color=INK, width=1.5)))
    fig.add_trace(go.Scatter(x=view["DATE_TIME"], y=view["xgboost"], name="Predicted", mode="lines",
                             line=dict(color=ORANGE, width=2.3)))
    fig.update_yaxes(title_text="Power (kW)")
    fig.update_xaxes(tickformat="%d %b" if choice == options[0] else "%H:%M")
    show(style_fig(fig, height=360))

# ---- About the model and how it works ---------------------------------------
test_start = pd.Timestamp(test_days[0])
test_end = pd.Timestamp(test_days[-1])
train = feat[feat["DATE_TIME"] < test_start]
train_days = train["DATE_TIME"].dt.normalize().nunique()
_, model_cols = load_model()
n_inputs = len(model_cols) if model_cols else 14

train_text = (f"{fmt_day(train['DATE_TIME'].min())} to {fmt_day(test_start - pd.Timedelta(days=1), True)} "
              f"({train_days} days)") if len(train) else "Earlier days"

st.markdown('<div style="height: 0.5rem"></div>', unsafe_allow_html=True)
left, right = st.columns([1, 1.3], gap="large")

with left:
    section("About the model", "What was used to make the predictions.")
    facts([
        ("Model", "XGBoost"),
        ("What it is", "Many small decision trees working together"),
        ("What it predicts", "Plant power, 15 minutes ahead"),
        ("Inputs it reads", f"{n_inputs} (weather, time, recent power)"),
        ("Learned from", train_text),
        ("Tested on", f"{fmt_day(test_start)} to {fmt_day(test_end, True)} ({len(test_days)} days)"),
    ])

with right:
    tour_card("How it works, step by step", [
        ("1. Collect the data",
         "The plant's power is recorded every 15 minutes. Weather (sunshine, temperature, clouds, "
         "humidity, wind) is added for the same times."),
        ("2. Tidy it up",
         "Small gaps are filled in and long gaps are removed, so the model learns from clean data."),
        ("3. Teach the model",
         "XGBoost studies the earlier days. For each moment it sees the weather, the time and the "
         "recent power, and learns how much power came next."),
        ("4. Test it, then use it",
         f"The last {len(test_days)} days were kept hidden to test it fairly. That is the score above. "
         "The Future prediction page then uses the model for a day you choose."),
    ])

# ---- Go to the prediction page ----------------------------------------------
st.markdown('<div style="height: 0.5rem"></div>', unsafe_allow_html=True)
with st.container(key="cta"):
    text_col, button_col = st.columns([3, 1], vertical_alignment="center")
    with text_col:
        st.markdown('<div class="cta-title">Try it yourself</div>'
                    '<div class="cta-text">Pick a day and a type of weather, and see how much power the plant should make.</div>',
                    unsafe_allow_html=True)
    with button_col:
        try:
            st.page_link("views/future_prediction.py", label="Open Future prediction", width="stretch")
        except TypeError:
            st.page_link("views/future_prediction.py", label="Open Future prediction", use_container_width=True)
