import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (FEATURE_LABELS, INK, ORANGE, WEATHER_COLS, WEATHER_LABELS, YELLOW, YELLOW_SOFT,
                    chart_title, clean, feature_group, featured, fmt_day, fmt_int, kpis, load_model, need, note,
                    predictions, section, show, style_fig)

feat = need(featured(), "dataset/featured_data.csv", "Notebook 04")
cl = clean()
pred = predictions()

tab_pattern, tab_weather, tab_energy, tab_errors = st.tabs(
    ["Daily pattern", "Weather and power", "Daily energy", "Model mistakes"]
)

HOUR_TICKS = list(range(0, 24, 2))
HOUR_TEXT = [f"{h:02d}:00" for h in HOUR_TICKS]

# ---------------------------------------------------------------------------
# Daily pattern
# ---------------------------------------------------------------------------
with tab_pattern:
    note("This shows how the plant's power rises and falls during a normal day.")
    by_hour = feat.groupby(feat["DATE_TIME"].dt.hour)
    prof = pd.DataFrame({
        "mean": by_hour["AC_POWER"].mean(),
        "p10": by_hour["AC_POWER"].quantile(0.10),
        "p90": by_hour["AC_POWER"].quantile(0.90),
    })
    peak_hour = int(prof["mean"].idxmax())
    active = prof.index[prof["mean"] > 0.05 * prof["mean"].max()]

    kpis([
        ("Best hour", f"{peak_hour:02d}:00", "Most power on average"),
        ("Average power at that hour", f"{fmt_int(prof['mean'].max())} kW", "Across all days"),
        ("Producing time", f"{active.min():02d}:00 to {active.max():02d}:00", "When the plant makes power"),
    ])

    section("An average day", "The orange line is the average. The shaded area is where most days fall.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prof.index, y=prof["p90"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=prof.index, y=prof["p10"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=YELLOW_SOFT, name="Where most days fall",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=prof.index, y=prof["mean"], mode="lines", name="Average power",
                             line=dict(color=ORANGE, width=2.6)))
    fig.update_xaxes(tickvals=HOUR_TICKS, ticktext=HOUR_TEXT)
    fig.update_yaxes(title_text="Power (kW)", range=[0, float(prof["p90"].max()) * 1.08])
    show(style_fig(fig, height=360))

    steps = feat.groupby(feat["DATE_TIME"].dt.normalize())["AC_POWER"].size()
    full_days = steps[steps >= 0.9 * steps.max()].index
    daily_rad = (feat[feat["DATE_TIME"].dt.normalize().isin(full_days)]
                 .groupby(feat["DATE_TIME"].dt.normalize())["shortwave_radiation"].sum())
    if len(daily_rad) >= 2:
        sunny, dull = daily_rad.idxmax(), daily_rad.idxmin()
        p_max = feat["AC_POWER"].max() * 1.05
        r_max = feat["shortwave_radiation"].max() * 1.05

        section("A bright day and a dull day",
                "The shaded area is the sunshine. The orange line is the power the plant made.")
        cols = st.columns(2, gap="large")
        for col, day, label in zip(cols, [sunny, dull], ["Brightest day", "Dullest day"]):
            sub = feat[feat["DATE_TIME"].dt.normalize() == day]
            cloud = sub.loc[sub["is_daylight"] == 1, "cloud_cover"].mean()
            with col:
                chart_title(f"{label}, {fmt_day(day)}", f"Cloud cover in daytime: {cloud:.0f}%")
                f = make_subplots(specs=[[{"secondary_y": True}]])
                f.add_trace(go.Scatter(x=sub["DATE_TIME"], y=sub["shortwave_radiation"], mode="lines",
                                       name="Sunshine", line=dict(width=0),
                                       fill="tozeroy", fillcolor=YELLOW_SOFT), secondary_y=True)
                f.add_trace(go.Scatter(x=sub["DATE_TIME"], y=sub["AC_POWER"], mode="lines",
                                       name="Power (kW)", line=dict(color=ORANGE, width=2.4)),
                            secondary_y=False)
                f.update_yaxes(range=[0, p_max], secondary_y=False)
                f.update_yaxes(range=[0, r_max], secondary_y=True, showgrid=False, showticklabels=False)
                f.update_xaxes(tickformat="%H:%M")
                show(style_fig(f, height=300))

# ---------------------------------------------------------------------------
# Weather and power
# ---------------------------------------------------------------------------
with tab_weather:
    day_rows = feat[feat["is_daylight"] == 1]
    corr = day_rows[WEATHER_COLS].corrwith(day_rows["AC_POWER"]).dropna().sort_values()
    strongest = corr.abs().idxmax()
    note(f"{FEATURE_LABELS[strongest]} has the strongest link with power ({corr[strongest]:+.2f}). "
         "A number near 1 means the two rise together. Near 0 means little link. "
         "Below 0 means one goes up as the other goes down.")

    pick_col, _ = st.columns([1, 2.4])
    with pick_col:
        variable = st.selectbox("Weather to look at", WEATHER_COLS, format_func=WEATHER_LABELS.get)

    left, right = st.columns(2, gap="large")
    with left:
        chart_title(f"Power against {WEATHER_LABELS[variable].split(' (')[0].lower()}",
                    "Each dot is one 15 minute reading in daytime")
        sample = day_rows.sample(min(len(day_rows), 3000), random_state=1)
        fig = go.Figure(go.Scatter(x=sample[variable], y=sample["AC_POWER"], mode="markers",
                                   marker=dict(color=ORANGE, size=5, opacity=0.5), showlegend=False))
        fig.update_xaxes(title_text=WEATHER_LABELS[variable])
        fig.update_yaxes(title_text="Power (kW)")
        show(style_fig(fig, height=360, legend=False))

    with right:
        chart_title("Which weather matters most",
                    "Bars to the right: more of it, more power. Bars to the left: more of it, less power")
        fig = go.Figure(go.Bar(
            x=corr.values, y=[FEATURE_LABELS[c] for c in corr.index], orientation="h",
            marker_color=[ORANGE if v >= 0 else YELLOW for v in corr.values],
            text=[f"{v:.2f}" for v in corr.values], textposition="outside", cliponaxis=False,
            showlegend=False))
        fig.update_xaxes(range=[min(0, corr.min()) - 0.3, max(0, corr.max()) + 0.2],
                         title_text="Link with power", zeroline=True, zerolinecolor=INK)
        fig.update_yaxes(showgrid=False)
        show(style_fig(fig, height=360, legend=False))

# ---------------------------------------------------------------------------
# Daily energy
# ---------------------------------------------------------------------------
with tab_energy:
    if cl is None:
        st.warning("dataset/clean_data.csv was not found. Run Notebook 03 first, then reload this page.")
    else:
        note("Energy is the total power produced over a whole day, shown in MWh.")
        usable = cl[cl["AC_POWER"].notna()]
        day_key = usable["DATE_TIME"].dt.normalize()
        daily = pd.DataFrame({
            "mwh": usable.groupby(day_key)["AC_POWER"].sum() * 0.25 / 1000,
            "steps": usable.groupby(day_key)["AC_POWER"].size(),
        })
        daily["complete"] = daily["steps"] >= 96
        labels = [fmt_day(d) for d in daily.index]
        full = daily[daily["complete"]]

        if len(full):
            kpis([
                ("Average day", f"{full['mwh'].mean():,.1f} MWh", f"{len(full)} days with all readings"),
                ("Best day", f"{full['mwh'].max():,.1f} MWh", fmt_day(full['mwh'].idxmax())),
                ("Lowest day", f"{full['mwh'].min():,.1f} MWh", fmt_day(full['mwh'].idxmin())),
            ])

        section("Energy each day",
                "Lighter bars are days with missing readings, so the real energy was higher than shown.")
        fig = go.Figure()
        for flag, name, color in [(True, "Full day", ORANGE), (False, "Some readings missing", YELLOW)]:
            part = daily[daily["complete"] == flag]
            fig.add_trace(go.Bar(x=[fmt_day(d) for d in part.index], y=part["mwh"], name=name,
                                 marker_color=color))
        fig.update_xaxes(categoryorder="array", categoryarray=labels, tickangle=-60)
        fig.update_yaxes(title_text="Energy (MWh)")
        show(style_fig(fig, height=360))

# ---------------------------------------------------------------------------
# Model mistakes
# ---------------------------------------------------------------------------
GROUPS = {
    "shortwave_radiation": "Solar radiation", "temperature_2m": "Air temperature",
    "cloud_cover": "Cloud cover", "relative_humidity_2m": "Humidity", "wind_speed_10m": "Wind speed",
    "hour_sin": "Time of day", "hour_cos": "Time of day",
    "doy_sin": "Time of year", "doy_cos": "Time of year",
    "power_lag_1": "Recent power", "power_lag_4": "Recent power", "power_lag_96": "Recent power",
    "power_roll_4": "Recent power", "power_roll_12": "Recent power",
}

with tab_errors:
    if pred is None:
        st.warning("dataset/test_predictions.csv was not found. Run Notebook 05 first, then reload this page.")
    else:
        dayp = pred[pred["is_daylight"] == 1].copy()
        dayp["error"] = dayp["actual"] - dayp["xgboost"]
        dayp["abs_error"] = dayp["error"].abs()
        dayp["hour"] = dayp["DATE_TIME"].dt.hour
        hourly = dayp.groupby("hour")["abs_error"].mean()
        daily_err = dayp.groupby(dayp["DATE_TIME"].dt.normalize())["abs_error"].mean()
        bias = dayp["error"].mean()

        note("No model is perfect. This tab shows when and by how much the predictions were off, "
             "using days the model never saw.")
        kpis([
            ("Typical miss", f"{fmt_int(dayp['abs_error'].mean())} kW", "Average gap from real power"),
            ("Hardest time of day", f"{int(hourly.idxmax()):02d}:00", f"Off by {fmt_int(hourly.max())} kW on average"),
            ("Hardest day", fmt_day(daily_err.idxmax()), f"Off by {fmt_int(daily_err.max())} kW on average"),
        ])
        st.caption(f"Overall the model predicts slightly {'low' if bias > 0 else 'high'}, "
                   f"by about {abs(bias):,.0f} kW on average.")

        r1 = st.columns(2, gap="large")
        with r1[0]:
            chart_title("When the model misses most", "Average miss for each hour of the day")
            fig = go.Figure(go.Bar(x=hourly.index, y=hourly.values, marker_color=ORANGE, showlegend=False))
            ticks = list(hourly.index)[::2]
            fig.update_xaxes(tickvals=ticks, ticktext=[f"{h:02d}:00" for h in ticks])
            fig.update_yaxes(title_text="Average miss (kW)")
            show(style_fig(fig, height=320, legend=False))
        with r1[1]:
            chart_title("Predicted against real",
                        "Each dot is one reading. Dots close to the dashed line are good predictions")
            top = float(max(dayp["actual"].max(), dayp["xgboost"].max()))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dayp["actual"], y=dayp["xgboost"], mode="markers",
                                     marker=dict(color=ORANGE, size=5, opacity=0.5), showlegend=False))
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines",
                                     line=dict(color=INK, width=1, dash="dash"), showlegend=False,
                                     hoverinfo="skip"))
            fig.update_xaxes(title_text="Real power (kW)")
            fig.update_yaxes(title_text="Predicted power (kW)")
            show(style_fig(fig, height=320, legend=False))

        st.markdown('<div style="height: 0.75rem"></div>', unsafe_allow_html=True)
        chart_title("What the model relies on", "Share of the model's decisions that depend on each kind of input")
        model, cols = load_model()
        if model is None:
            st.caption("The saved model could not be loaded, so this chart is not shown.")
        else:
            imp = pd.Series(model.feature_importances_, index=cols)
            imp = imp.groupby(imp.index.map(feature_group)).sum()
            imp = (imp / imp.sum() * 100).sort_values()
            fig = go.Figure(go.Bar(
                x=imp.values, y=imp.index, orientation="h", marker_color=ORANGE,
                text=[f"{v:.0f}%" for v in imp.values], textposition="outside", cliponaxis=False,
                showlegend=False))
            fig.update_xaxes(title_text="Share of influence (%)", range=[0, float(imp.max()) * 1.15])
            fig.update_yaxes(showgrid=False)
            show(style_fig(fig, height=300, legend=False))
