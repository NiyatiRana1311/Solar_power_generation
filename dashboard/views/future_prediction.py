import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (INK, ORANGE, WEATHER_COLS, YELLOW, YELLOW_SOFT, chart_title, facts, featured,
                    fmt_day, fmt_int, load_model, need, run_forecast, show, style_fig,
                    to_quarter_hours)

feat = need(featured(), "dataset/featured_data.csv", "Notebook 04")
model, cols = load_model()
if model is None:
    st.warning("The saved model could not be loaded. Run Notebook 05, then reload this page.")
    st.stop()

# ---------------------------------------------------------------------------
# Page style (only for this page)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.st-key-scenario, .st-key-result, .st-key-summary, .st-key-fc_power, .st-key-fc_energy {
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 1.3rem 1.5rem 1.4rem;
}
.st-key-result, .st-key-summary { min-height: 19rem; }
.st-key-scenario [data-testid^="stBaseButton-segmented_control"] {
  font-weight: 600;
  border-color: var(--line);
}
.st-key-scenario [data-testid="stBaseButton-segmented_controlActive"] {
  background: var(--orange);
  border-color: var(--orange);
}
.st-key-scenario [data-testid="stBaseButton-segmented_controlActive"],
.st-key-scenario [data-testid="stBaseButton-segmented_controlActive"] * { color: #FFFFFF; }
.res-value {
  font-family: var(--font);
  font-size: 3.6rem;
  font-weight: 800;
  letter-spacing: -0.035em;
  line-height: 1.1;
  color: var(--orange);
  margin: 1.1rem 0 0.7rem;
}
.res-value span { font-size: 1.3rem; font-weight: 600; color: var(--muted); letter-spacing: 0; margin-left: 0.4rem; }
.res-pill {
  display: inline-block;
  background: var(--tint);
  color: var(--orange);
  border-radius: 999px;
  padding: 0.22rem 0.85rem;
  font-family: var(--font);
  font-size: 0.82rem;
  font-weight: 600;
  margin-bottom: 0.9rem;
}
.res-text { font-family: var(--font); font-size: 1rem; line-height: 1.6; color: var(--ink); }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# What the data says is normal
# ---------------------------------------------------------------------------
feat = feat.assign(tod=feat["DATE_TIME"].dt.hour * 60 + feat["DATE_TIME"].dt.minute)
hourly_avg = feat.groupby(feat["DATE_TIME"].dt.hour)[WEATHER_COLS].mean()
daylight = feat[feat["is_daylight"] == 1]
usual = {c: float(daylight[c].mean()) for c in WEATHER_COLS}

profile = (feat.groupby("tod")["AC_POWER"].mean()
           .reindex(range(0, 1440, 15)).fillna(0.0))
history = tuple(profile.values)
usual_energy = float(profile.sum() * 0.25 / 1000)

# Weather types: (sunshine as % of normal, cloud cover %). None means "as usual in the data".
WEATHER_TYPES = {
    "Sunny": (120, 10),
    "Typical": (100, None),
    "Cloudy": (65, 90),
    "Overcast": (35, 100),
}


def day_weather(day, sun_pct, cloud, temp) -> pd.DataFrame:
    hours = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
    w = hourly_avg.loc[hours.hour].set_index(hours).copy()
    w["shortwave_radiation"] = w["shortwave_radiation"] * sun_pct / 100
    w["cloud_cover"] = (w["cloud_cover"] + cloud - usual["cloud_cover"]).clip(0, 100)
    w["temperature_2m"] = w["temperature_2m"] + temp - usual["temperature_2m"]
    return to_quarter_hours(w)


# ---------------------------------------------------------------------------
# Intro and scenario
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="intro">Choose a day and the kind of weather. The model shows how much power '
    "the plant should make.</div>",
    unsafe_allow_html=True,
)

with st.container(key="scenario"):
    chart_title("Your scenario", "Change anything and the result updates instantly")
    c_day, c_time, c_weather, c_temp = st.columns([1, 1, 2.3, 1.4], gap="large")
    with c_day:
        day = st.date_input("Day", value=feat["DATE_TIME"].max().date() + dt.timedelta(days=1))
    with c_time:
        clock = st.time_input("Time to check", value=dt.time(12, 0), step=900)
    with c_weather:
        options = list(WEATHER_TYPES)
        if hasattr(st, "segmented_control"):
            kind = st.segmented_control("Weather", options, default="Typical", key="weather_kind") or "Typical"
        else:
            kind = st.radio("Weather", options, index=1, horizontal=True)
    with c_temp:
        temp = st.slider("Temperature", 10.0, 50.0, round(usual["temperature_2m"] * 2) / 2, 0.5,
                         format="%.1f°C")

    sun, cloud_choice = WEATHER_TYPES[kind]
    cloud = usual["cloud_cover"] if cloud_choice is None else cloud_choice
    st.caption(f"{kind}: sunshine at {sun}% of a normal day, cloud cover about {cloud:.0f}%.")

# ---------------------------------------------------------------------------
# Forecast the whole chosen day
# ---------------------------------------------------------------------------
picked = f"{clock.hour:02d}:{clock.minute:02d}"
weather = day_weather(day, sun, cloud, temp)
with st.spinner("Working out the forecast"):
    power = run_forecast(model, tuple(cols), weather, history)
result = pd.DataFrame({"DATE_TIME": weather["DATE_TIME"], "kw": power})

tod = clock.hour * 60 + clock.minute
idx = min(tod // 15, len(power) - 1)
at_time = float(power[idx])
usual_at_time = float(profile.iloc[idx])
diff = (at_time - usual_at_time) / usual_at_time * 100 if usual_at_time > 1 else None
day_energy = float(power.sum() * 0.25 / 1000)
day_diff = (day_energy - usual_energy) / usual_energy * 100 if usual_energy > 0 else 0.0
peak_i = int(np.argmax(power))
peak_time = result["DATE_TIME"].iloc[peak_i]

if at_time < 1:
    pill = "Almost no power at this time"
    text = "The sun is down at this time, so the plant is not expected to make power."
elif diff is None:
    pill = "Typical level"
    text = f"Over the whole day the plant should make about {day_energy:,.1f} MWh."
else:
    pill = f"{abs(diff):.0f}% {'above' if diff >= 0 else 'below'} a typical day"
    text = f"Over the whole day the plant should make about {day_energy:,.1f} MWh."

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    with st.container(key="result"):
        chart_title("Expected power", f"{fmt_day(day)} at {picked}")
        st.markdown(
            f'<div class="res-value">{fmt_int(at_time)}<span>kW</span></div>'
            f'<div class="res-pill">{pill}</div>'
            f'<div class="res-text">{text}</div>',
            unsafe_allow_html=True,
        )

with right:
    with st.container(key="summary"):
        chart_title("The whole day", "Compared with a typical day in the data")
        facts([
            ("Energy for the day", f"{day_energy:,.1f} MWh"),
            ("A typical day", f"{usual_energy:,.1f} MWh"),
            ("Difference", f"{day_diff:+.0f}%"),
            ("Highest power", f"{fmt_int(power[peak_i])} kW at {peak_time:%H:%M}"),
        ])

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
a, b = st.columns(2, gap="large")
ticks = list(range(0, 24, 3))

with a:
    with st.container(key="fc_power"):
        chart_title("Power through the day", "Orange is your forecast. The dotted line is a typical day")
        x = result["DATE_TIME"].dt.hour + result["DATE_TIME"].dt.minute / 60
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=profile.values, mode="lines", name="Typical day",
                                 line=dict(color=INK, width=1.3, dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=result["kw"], mode="lines", name="Your forecast",
                                 line=dict(color=ORANGE, width=2.6), fill="tozeroy",
                                 fillcolor=YELLOW_SOFT))
        fig.add_trace(go.Scatter(x=[(idx * 15) / 60], y=[at_time], mode="markers", name=f"At {picked}",
                                 marker=dict(color=INK, size=11, line=dict(color="white", width=2))))
        fig.update_xaxes(tickvals=ticks, ticktext=[f"{h:02d}:00" for h in ticks])
        fig.update_yaxes(title_text="Power (kW)", rangemode="tozero")
        show(style_fig(fig, height=320))

with b:
    with st.container(key="fc_energy"):
        chart_title("Energy each hour", "The hour you picked is dark orange")
        hourly = result.groupby(result["DATE_TIME"].dt.hour)["kw"].sum() * 0.25
        colors = [ORANGE if h == clock.hour else YELLOW for h in hourly.index]
        fig = go.Figure(go.Bar(x=hourly.index, y=hourly.values, marker_color=colors, showlegend=False))
        fig.update_xaxes(tickvals=ticks, ticktext=[f"{h:02d}:00" for h in ticks])
        fig.update_yaxes(title_text="Energy (kWh)")
        fig = style_fig(fig, height=320, legend=False)
        fig.update_layout(margin=dict(l=4, r=4, t=40, b=4))
        show(fig)

st.markdown(
    '<div class="fine">This is an estimate from the XGBoost model, using typical weather from the data '
    "changed by your choices. It is not a weather forecast.</div>",
    unsafe_allow_html=True,
)
