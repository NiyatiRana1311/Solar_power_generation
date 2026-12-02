import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (GREY, ORANGE, YELLOW, clean, describe_column, facts, featured, fmt_day, fmt_int, html_table,
                    kpis, load_model, need, note, section, show, show_table, style_fig)

cl = need(clean(), "dataset/clean_data.csv", "Notebook 03")
feat = need(featured(), "dataset/featured_data.csv", "Notebook 04")

first, last = cl["DATE_TIME"].min(), cl["DATE_TIME"].max()
n_days = cl["DATE_TIME"].dt.normalize().nunique()

kpis([
    ("Days of data", f"{n_days}", f"{fmt_day(first)} to {fmt_day(last, True)}"),
    ("Readings", fmt_int(len(cl)), "One every 15 minutes"),
    ("Used to teach the model", fmt_int(len(feat)),
     f"{fmt_int(len(cl) - len(feat))} removed: long gaps and the first day"),
    ("Small gaps filled", fmt_int(cl["power_filled"].sum()), "Filled in automatically"),
])

tab_table, tab_quality, tab_columns = st.tabs(["Data table", "Data quality", "What the columns mean"])

RENAME = {
    "DATE_TIME": "Time",
    "AC_POWER": "Power (kW)",
    "shortwave_radiation": "Solar radiation (W/m²)",
    "cloud_cover": "Cloud cover (%)",
    "temperature_2m": "Temperature (°C)",
}

# ---------------------------------------------------------------------------
# Data table
# ---------------------------------------------------------------------------
with tab_table:
    note("This is the data the model learned from. Pick the dates you want to look at.")
    lo, hi = feat["DATE_TIME"].min().date(), feat["DATE_TIME"].max().date()
    c1, c2, c3 = st.columns([1.4, 1.2, 1], gap="large")
    with c1:
        picked = st.date_input("Dates", value=(lo, hi), min_value=lo, max_value=hi)
    with c2:
        mode = st.radio("Columns to show", ["Main columns", "All columns"], horizontal=True)
    with c3:
        daylight_only = st.toggle("Daytime only", value=False)

    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start, end = picked
    else:
        start = end = picked[0] if isinstance(picked, (tuple, list)) else picked

    rows = feat[(feat["DATE_TIME"].dt.date >= start) & (feat["DATE_TIME"].dt.date <= end)]
    if daylight_only:
        rows = rows[rows["shortwave_radiation"] > 0]
    main = ["DATE_TIME", "AC_POWER", "shortwave_radiation", "cloud_cover", "temperature_2m"]
    rows = rows[[c for c in main if c in rows.columns]] if mode == "Main columns" else rows
    rows = rows.rename(columns=RENAME)

    st.caption(f"{len(rows):,} rows")
    show_table(rows, height=380)
    st.download_button("Download this table as CSV", rows.to_csv(index=False).encode("utf-8"),
                       file_name="solar_selection.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
with tab_quality:
    section("How complete is each day?",
            "Each bar is one day. A full day has 96 readings, one every 15 minutes. "
            "Filled in means a short gap was repaired. Missing means a long gap was left empty.")

    status = pd.Series("Real reading", index=cl.index)
    status[cl["AC_POWER"].notna() & (cl["was_missing"] | cl["power_filled"])] = "Filled in"
    status[cl["AC_POWER"].isna()] = "Missing"
    per_day = (pd.crosstab(cl["DATE_TIME"].dt.normalize(), status)
               .reindex(columns=["Real reading", "Filled in", "Missing"], fill_value=0))
    labels = [fmt_day(d) for d in per_day.index]

    fig = go.Figure()
    for name, color in [("Real reading", ORANGE), ("Filled in", YELLOW), ("Missing", GREY)]:
        fig.add_trace(go.Bar(x=labels, y=per_day[name], name=name, marker_color=color))
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(title_text="Readings per day", range=[0, 96])
    fig.update_xaxes(tickangle=-60)
    show(style_fig(fig, height=360))

    left, right = st.columns(2, gap="large")
    with left:
        section("Days with the most missing readings")
        worst = per_day[per_day["Missing"] > 0].sort_values("Missing", ascending=False).head(6)
        if worst.empty:
            st.caption("No day has missing power readings.")
        else:
            table = pd.DataFrame({
                "Day": [fmt_day(d) for d in worst.index],
                "Missing readings": worst["Missing"].astype(int).values,
                "Share of day": [f"{v / 96:.0%}" for v in worst["Missing"].values],
            })
            html_table(table, numeric={"Missing readings", "Share of day"})
    with right:
        section("What was repaired")
        facts([
            ("Time steps that were absent and added", fmt_int(cl["was_missing"].sum())),
            ("Short gaps filled in", fmt_int(cl["power_filled"].sum())),
            ("Readings still missing", fmt_int(cl["AC_POWER"].isna().sum())),
        ])

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
DESCRIPTIONS = {
    "DATE_TIME": ("Time", "Start of each 15 minute reading"),
    "AC_POWER": ("Power", "Power the plant produced (kW). This is what the model predicts"),
    "IRRADIATION": ("Plant sensor", "Sunlight measured at the plant"),
    "MODULE_TEMPERATURE": ("Plant sensor", "Temperature of the solar panels (°C)"),
    "AMBIENT_TEMPERATURE": ("Plant sensor", "Air temperature at the plant (°C)"),
    "N_INVERTERS": ("Plant sensor", "How many inverters sent a reading (out of 22)"),
    "shortwave_radiation": ("Weather", "Sunshine strength (W/m²)"),
    "temperature_2m": ("Weather", "Air temperature (°C)"),
    "cloud_cover": ("Weather", "How much of the sky is covered by cloud (%)"),
    "relative_humidity_2m": ("Weather", "Humidity in the air (%)"),
    "wind_speed_10m": ("Weather", "Wind speed (km/h)"),
    "hour_f": ("Time", "Time of day as a number, 13:15 is 13.25"),
    "hour_sin": ("Time", "Time of day, in a form the model can read"),
    "hour_cos": ("Time", "Time of day, in a form the model can read"),
    "doy_sin": ("Time", "Time of year, in a form the model can read"),
    "doy_cos": ("Time", "Time of year, in a form the model can read"),
    "is_daylight": ("Time", "1 when the sun is up, 0 at night"),
    "power_lag_1": ("Recent power", "Power 15 minutes earlier"),
    "power_lag_4": ("Recent power", "Power 1 hour earlier"),
    "power_lag_96": ("Recent power", "Power at the same time yesterday"),
    "power_roll_4": ("Recent power", "Average power over the last hour"),
    "power_roll_12": ("Recent power", "Average power over the last 3 hours"),
    "was_missing": ("Cleaning note", "This reading was added because it was absent"),
    "partial_daylight": ("Cleaning note", "Daytime reading where too few inverters reported"),
    "power_filled": ("Cleaning note", "Power was filled in across a short gap"),
    "daytime_zero": ("Cleaning note", "Daytime reading where power is exactly zero"),
}

with tab_columns:
    section("What each column means", "Columns marked Yes are the inputs the model reads.")
    _, model_cols = load_model()
    model_cols = set(model_cols or [])
    table = pd.DataFrame([{
        "Column": col,
        "Group": (DESCRIPTIONS.get(col) or describe_column(col))[0],
        "Meaning": (DESCRIPTIONS.get(col) or describe_column(col))[1],
        "Used by model": "Yes" if col in model_cols else "No",
    } for col in feat.columns])
    show_table(table, height=520)
