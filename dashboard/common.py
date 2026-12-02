
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent


def _find_dir(name: str) -> Path:
    """Find the dataset / models folder wherever it is (next to, above or inside the dashboard folder)."""
    starts = [APP_DIR, APP_DIR.parent, APP_DIR.parent.parent, Path.cwd(), Path.cwd().parent]
    for base in starts:
        if (base / name).is_dir():
            return base / name
    for base in starts[:3]:
        try:
            for hit in base.rglob(name):
                if hit.is_dir() and ".git" not in hit.parts:
                    return hit
        except Exception:
            pass
    return ROOT / name


DATA_DIR = _find_dir("dataset")
MODEL_DIR = _find_dir("models")
SEARCH_DIRS = []
for _d in (DATA_DIR, MODEL_DIR, DATA_DIR.parent, APP_DIR, APP_DIR / "dataset", APP_DIR / "models"):
    if _d not in SEARCH_DIRS:
        SEARCH_DIRS.append(_d)

# ----------------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------------
ORANGE = "#F56526"
ORANGE_2 = "#F6804B"
PEACH = "#FBC8AD"
YELLOW = PEACH            # second chart colour (a light tint of the palette)
INK = "#26201C"
MUTED = "#7B716A"
LINE = "#F1E9E4"
GREY = "#DDD5CF"
YELLOW_SOFT = "rgba(246, 128, 75, 0.16)"
FONT = "'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"

WEATHER_COLS = ["shortwave_radiation", "temperature_2m", "cloud_cover",
                "relative_humidity_2m", "wind_speed_10m"]

WEATHER_LABELS = {
    "shortwave_radiation": "Solar radiation (W/m²)",
    "temperature_2m": "Air temperature (°C)",
    "cloud_cover": "Cloud cover (%)",
    "relative_humidity_2m": "Relative humidity (%)",
    "wind_speed_10m": "Wind speed (km/h)",
}

import re


def _duration(steps: int) -> str:
    """15 minute steps -> '15 minutes', '1 hour', '3 hours', '1 day'."""
    m = int(steps) * 15
    if m < 60:
        return f"{m} minutes"
    if m % 1440 == 0:
        d = m // 1440
        return "1 day" if d == 1 else f"{d} days"
    if m % 60 == 0:
        h = m // 60
        return "1 hour" if h == 1 else f"{h} hours"
    return f"{m} minutes"


def _auto_label(col: str) -> str:
    col = str(col)
    m = re.fullmatch(r"power_lag_(\d+)", col)
    if m:
        return f"Power {_duration(m.group(1))} earlier"
    m = re.fullmatch(r"power_roll_(\d+)", col)
    if m:
        return f"Average power, last {_duration(m.group(1))}"
    return col.replace("_", " ").strip().capitalize()


class _Labels(dict):
    """Known names first, a readable name made from the column otherwise."""
    def __missing__(self, key):
        return _auto_label(key)

    def get(self, key, default=None):
        return self[key]


def feature_group(col: str) -> str:
    col = str(col)
    if col.startswith("power_"):
        return "Recent power"
    if col.startswith("hour") or col in ("minute", "is_daylight"):
        return "Time of day"
    if col.startswith("doy") or col in ("month", "dayofweek", "day_of_week"):
        return "Time of year"
    return FEATURE_LABELS[col]


def describe_column(col: str):
    """(group, meaning) for a column that has no hand written description."""
    col = str(col)
    m = re.fullmatch(r"power_lag_(\d+)", col)
    if m:
        return ("Recent power", f"Power {_duration(m.group(1))} earlier")
    m = re.fullmatch(r"power_roll_(\d+)", col)
    if m:
        return ("Recent power", f"Average power over the last {_duration(m.group(1))}")
    if col in WEATHER_LABELS:
        return ("Weather", WEATHER_LABELS[col])
    if col.startswith(("hour", "doy", "minute", "month", "dayofweek", "day_of_week")):
        return ("Time", "Time of day or year, in a form the model can read")
    return ("Other", _auto_label(col))


FEATURE_LABELS = _Labels({
    "shortwave_radiation": "Solar radiation",
    "temperature_2m": "Air temperature",
    "cloud_cover": "Cloud cover",
    "relative_humidity_2m": "Relative humidity",
    "wind_speed_10m": "Wind speed",
    "hour_sin": "Hour of day (sine)",
    "hour_cos": "Hour of day (cosine)",
    "doy_sin": "Day of year (sine)",
    "doy_cos": "Day of year (cosine)",
    "power_lag_1": "Power 15 min earlier",
    "power_lag_4": "Power 1 hour earlier",
    "power_lag_96": "Power 1 day earlier",
    "power_roll_4": "Average power, last hour",
    "power_roll_12": "Average power, last 3 hours",
})


# ----------------------------------------------------------------------------
# Small formatting helpers
# ----------------------------------------------------------------------------
def fmt_day(ts, year: bool = False) -> str:
    ts = pd.Timestamp(ts)
    text = f"{ts.day} {ts.strftime('%b')}"
    return f"{text} {ts.year}" if year else text


def nice_axis(max_value: float, intervals: int = 4):
    """Round top and step so two axes can share the same gridlines."""
    import math
    raw = max(float(max_value), 1e-9) / intervals
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag * intervals, m * mag
    return 10 * mag * intervals, 10 * mag


def fmt_int(x) -> str:
    return f"{x:,.0f}"


# ----------------------------------------------------------------------------
# Page chrome
# ----------------------------------------------------------------------------
def inject_css() -> None:
    path = APP_DIR / "assets" / "style.css"
    if not path.exists():
        st.sidebar.warning("assets/style.css is missing, so the page has no styling. "
                           "Copy the assets folder back into the dashboard folder.")
        return
    css = path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header(title: str = "", text: str = "", eyebrow: str = "") -> None:
    """Pages no longer show a heading block. Kept so existing page files keep working."""
    return None


def section(title: str, note: str = "") -> None:
    note_html = f'<div class="section-note">{html.escape(note)}</div>' if note else ""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>{note_html}',
                unsafe_allow_html=True)


def chart_title(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="chart-title">{html.escape(title)}</div>'
        f'<div class="chart-sub">{html.escape(sub)}</div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)


def kpis(items, columns: int | None = None, hero: bool = False) -> None:
    """items: list of (label, value, note). columns fixes the grid width when set."""
    cells = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(str(l))}</div>'
        f'<div class="kpi-value">{html.escape(str(v))}</div>'
        f'<div class="kpi-note">{html.escape(str(n))}</div></div>'
        for l, v, n in items
    )
    style = f' style="grid-template-columns: repeat({columns}, 1fr)"' if columns else ""
    cls = "kpi-grid" + (" compact" if columns else "") + (" hero-first" if hero else "")
    st.markdown(f'<div class="{cls}"{style}>{cells}</div>', unsafe_allow_html=True)


def about_cards(items) -> None:
    """items: list of (label, text). Three short cards in a row."""
    cells = "".join(
        f'<div class="about"><div class="about-label">{html.escape(l)}</div>'
        f'<div class="about-text">{html.escape(t)}</div></div>' for l, t in items
    )
    st.markdown(f'<div class="about-grid">{cells}</div>', unsafe_allow_html=True)


def tour_card(title: str, items) -> None:
    """items: list of (name, description)."""
    rows = "".join(
        f'<div class="tour-row"><div class="tour-name">{html.escape(n)}</div>'
        f'<div class="tour-text">{html.escape(t)}</div></div>' for n, t in items
    )
    st.markdown(f'<div class="card tour"><div class="chart-title">{html.escape(title)}</div>{rows}</div>',
                unsafe_allow_html=True)


def facts(rows) -> None:
    """rows: list of (label, value)."""
    body = "".join(
        f"<div><dt>{html.escape(str(k))}</dt><dd>{html.escape(str(v))}</dd></div>" for k, v in rows
    )
    st.markdown(f'<dl class="facts">{body}</dl>', unsafe_allow_html=True)


def html_table(df: pd.DataFrame, numeric: set | None = None) -> None:
    numeric = numeric or set()
    head = "".join(
        f'<th class="{"num" if c in numeric else ""}">{html.escape(str(c))}</th>' for c in df.columns
    )
    rows = ""
    for _, r in df.iterrows():
        rows += "<tr>" + "".join(
            f'<td class="{"num" if c in numeric else ""}">{html.escape(str(r[c]))}</td>' for c in df.columns
        ) + "</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="none",
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family=FONT, size=12, color=INK),
        margin=dict(l=4, r=4, t=40 if legend else 8, b=4),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONT, size=12, color=INK)),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, tickcolor=LINE,
                     ticks="outside", automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, showline=False, ticks="",
                     automargin=True, title_standoff=10)
    return fig


def show(fig: go.Figure) -> None:
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=config)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, config=config)


def show_table(df: pd.DataFrame, height: int | None = None) -> None:
    kwargs = {"hide_index": True}
    if height:
        kwargs["height"] = height
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


# ----------------------------------------------------------------------------
# Data loading (works with the old file names and with the new project layout)
# ----------------------------------------------------------------------------
DEFAULT_FEATURES = ["shortwave_radiation", "temperature_2m", "cloud_cover", "relative_humidity_2m",
                    "wind_speed_10m", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                    "power_lag_1", "power_lag_4", "power_lag_96", "power_roll_4", "power_roll_12"]

_TIME_NAMES = {"date_time", "datetime", "timestamp", "time", "date"}
_PRED_ALIASES = {"xgboost": ["xgboost", "xgb", "predicted", "prediction", "y_pred", "pred", "xgboost_pred"],
                 "actual": ["actual", "AC_POWER", "y_true", "real", "true"]}


def _first_existing(base: Path, names):
    for n in names:
        for d in [base] + SEARCH_DIRS:
            if (d / n).exists():
                return d / n
    # last resort: search the whole project folder
    for n in names:
        try:
            for hit in DATA_DIR.parent.rglob(n):
                if hit.is_file() and ".git" not in hit.parts and "node_modules" not in hit.parts:
                    return hit
        except Exception:
            pass
    return None


def _tidy_columns(d: pd.DataFrame) -> pd.DataFrame:
    """Fix the time column name and Open-Meteo style names like 'cloud_cover (%)'."""
    ren = {}
    for c in d.columns:
        base = str(c).split(" (")[0].strip()
        if base in WEATHER_COLS and c != base:
            ren[c] = base
        elif c != "DATE_TIME" and str(c).lower().replace(" ", "_") in _TIME_NAMES and "DATE_TIME" not in d.columns:
            ren[c] = "DATE_TIME"
    d = d.rename(columns=ren)
    if "DATE_TIME" not in d.columns and len(d.columns):
        first = d.columns[0]
        try:
            parsed = pd.to_datetime(d[first], errors="coerce")
            if parsed.notna().mean() > 0.9:
                d = d.rename(columns={first: "DATE_TIME"})
        except Exception:
            pass
    if "DATE_TIME" in d.columns:
        d["DATE_TIME"] = pd.to_datetime(d["DATE_TIME"], errors="coerce")
        d = d.dropna(subset=["DATE_TIME"])
    return d


@st.cache_data(show_spinner=False)
def _read(folder: str, name: str, dates: bool, index_col):
    path = _first_existing(DATA_DIR if folder == "dataset" else MODEL_DIR, [name])
    if path is None:
        return None
    d = pd.read_csv(path, index_col=index_col)
    return _tidy_columns(d) if dates else d


@st.cache_data(show_spinner=False)
def _build_clean():
    path = _first_existing(DATA_DIR, ["merged_data.csv"])
    if path is None:
        return None
    m = _tidy_columns(pd.read_csv(path))
    if "DATE_TIME" not in m.columns or "AC_POWER" not in m.columns:
        return None
    m = m.sort_values("DATE_TIME").drop_duplicates("DATE_TIME").set_index("DATE_TIME")
    full = pd.date_range(m.index.min(), m.index.max(), freq="15min")
    was_missing = ~full.isin(m.index)
    m = m.reindex(full)
    for c in WEATHER_COLS:
        if c in m.columns:
            m[c] = m[c].interpolate(limit=8, limit_direction="both")
    raw = m["AC_POWER"]
    filled = raw.interpolate(limit=8, limit_area="inside")
    m["power_filled"] = (raw.isna() & filled.notna()).values
    m["AC_POWER"] = filled
    m["was_missing"] = was_missing
    rad = m["shortwave_radiation"] if "shortwave_radiation" in m.columns else pd.Series(0, index=m.index)
    if "partial_daylight" not in m.columns:
        m["partial_daylight"] = False
    m["daytime_zero"] = ((rad > 0) & (m["AC_POWER"] == 0)).values
    return m.rename_axis("DATE_TIME").reset_index()


@st.cache_data(show_spinner=False)
def _build_featured():
    cl = clean()
    if cl is None:
        return None
    d = cl.copy()
    t = d["DATE_TIME"]
    hour = t.dt.hour + t.dt.minute / 60
    d["hour_f"] = hour
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["doy_sin"] = np.sin(2 * np.pi * t.dt.dayofyear / 365)
    d["doy_cos"] = np.cos(2 * np.pi * t.dt.dayofyear / 365)
    d["is_daylight"] = (d["shortwave_radiation"] > 0).astype(int) if "shortwave_radiation" in d.columns else 0
    p = d["AC_POWER"]
    d["power_lag_1"] = p.shift(1)
    d["power_lag_4"] = p.shift(4)
    d["power_lag_96"] = p.shift(96)
    d["power_roll_4"] = p.shift(1).rolling(4).mean()
    d["power_roll_12"] = p.shift(1).rolling(12).mean()
    need_cols = ["AC_POWER"] + [c for c in DEFAULT_FEATURES if c in d.columns]
    return d.dropna(subset=need_cols).reset_index(drop=True)


def featured():
    d = _read("dataset", "featured_data.csv", True, None)
    d = _build_featured() if d is None else d
    return None if d is None else d.sort_values("DATE_TIME").reset_index(drop=True)


def _flag(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "yes"])


def _ensure_clean_cols(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    keys = {"was_missing": ["missing"], "power_filled": ["fill", "interpol", "imput"],
            "partial_daylight": ["partial"], "daytime_zero": ["zero"]}
    for col, words in keys.items():
        if col not in d.columns:
            src = next((c for c in d.columns if c not in keys and c != "AC_POWER"
                        and any(w in str(c).lower() for w in words)), None)
            if src is not None:
                d[col] = _flag(d[src])
            elif col == "daytime_zero" and "shortwave_radiation" in d.columns and "AC_POWER" in d.columns:
                d[col] = ((d["shortwave_radiation"] > 0) & (d["AC_POWER"] == 0))
            else:
                d[col] = False
        d[col] = _flag(d[col])
    return d


def clean():
    d = _read("dataset", "clean_data.csv", True, None)
    d = _build_clean() if d is None else d
    if d is None:
        return None
    return _ensure_clean_cols(d).sort_values("DATE_TIME").reset_index(drop=True)


def _match(cols, exact, contains):
    low = {str(c).lower(): c for c in cols}
    for e in exact:
        if e.lower() in low:
            return low[e.lower()]
    for c in cols:
        if any(k in str(c).lower() for k in contains):
            return c
    return None


def predictions():
    d = _read("dataset", "test_predictions.csv", True, None)
    if d is None:
        return None
    d = d.copy()
    cols = list(d.columns)
    a = None
    if "actual" not in d.columns:
        a = _match(cols, ["actual", "AC_POWER", "y_true", "real", "true", "actual_power"],
                   ["actual", "true", "real"])
        if a is not None:
            d["actual"] = d[a]
    if "xgboost" not in d.columns:
        rest = [c for c in cols if c not in ("actual", "DATE_TIME") and c != a]
        p = _match(rest, ["xgboost", "xgb", "predicted", "prediction", "y_pred", "pred", "xgboost_pred"],
                   ["xgb", "pred"])
        if p is not None:
            d["xgboost"] = d[p]
    if "DATE_TIME" not in d.columns or "xgboost" not in d.columns or "actual" not in d.columns:
        st.warning("test_predictions.csv was found, but the dashboard could not recognise its columns. "
                   f"Columns in the file: {cols}. It needs a time column, the real power and the predicted power.")
        return None
    if "is_daylight" not in d.columns:
        if "shortwave_radiation" in d.columns:
            d["is_daylight"] = (d["shortwave_radiation"] > 0).astype(int)
        else:
            f = featured()
            if f is not None and "is_daylight" in f.columns:
                d = d.merge(f[["DATE_TIME", "is_daylight"]], on="DATE_TIME", how="left")
                d["is_daylight"] = d["is_daylight"].fillna(0).astype(int)
            else:
                d["is_daylight"] = (d["actual"] > 0).astype(int)
    return d.sort_values("DATE_TIME").reset_index(drop=True)


def saved_future():
    return _read("dataset", "future_forecast.csv", True, None)


def _tidy_eval(d):
    if d is None:
        return None
    d = d.copy()
    if "Daylight rows" not in d.index:
        for c in d.columns:
            if d[c].astype(str).str.strip().str.lower().eq("daylight rows").any():
                d = d.set_index(c)
                break
    d.index = [str(i).strip() for i in d.index]
    ren = {}
    for c in d.columns:
        k = str(c).strip().lower().replace("²", "2")
        if k in ("mae", "rmse", "r2"):
            ren[c] = {"mae": "MAE", "rmse": "RMSE", "r2": "R2"}[k]
    d = d.rename(columns=ren)
    ok = "Daylight rows" in d.index and {"MAE", "RMSE", "R2"} <= set(d.columns)
    return d if ok else None


def evaluation():
    d = _tidy_eval(_read("models", "evaluation_results.csv", False, 0))
    if d is not None:
        return d
    p = predictions()
    if p is None:
        return None
    rows = {}
    for name, sub in [("All rows", p), ("Daylight rows", p[p["is_daylight"] == 1])]:
        err = sub["actual"] - sub["xgboost"]
        ss_tot = ((sub["actual"] - sub["actual"].mean()) ** 2).sum()
        rows[name] = {"MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
                      "R2": 1 - (err ** 2).sum() / ss_tot if ss_tot else 0.0}
    return pd.DataFrame(rows).T


def hours_ahead():
    return _read("models", "error_vs_hours_ahead.csv", False, 0)


def need(df, filename: str, notebook: str):
    """Stop the page with a clear message when an input file is missing."""
    if df is None:
        st.warning(f"{filename} was not found. Run {notebook} first, then reload this page. "
                   f"(Looked in: {DATA_DIR} and {MODEL_DIR})")
        st.stop()
    return df


@st.cache_resource(show_spinner=False)
def _load_model_cached():
    """Returns (model, feature_columns, error_text)."""
    import joblib
    errors = []
    for name in ("model_xgboost.joblib", "xgboost_model.joblib"):
        path = _first_existing(MODEL_DIR, [name])
        if path is None:
            continue
        try:
            obj = joblib.load(path)
            cols = None
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if "feature" in str(k).lower() and isinstance(v, (list, tuple, pd.Index)):
                        cols = list(v)
                model = next((v for v in obj.values() if hasattr(v, "predict")), None)
                if model is None:
                    raise ValueError(f"No model found inside the file (keys: {list(obj.keys())})")
                obj = model
            elif isinstance(obj, (tuple, list)):
                model = next((v for v in obj if hasattr(v, "predict")), None)
                cols = next((list(v) for v in obj if isinstance(v, (list, tuple, pd.Index))), None)
                if model is None:
                    raise ValueError("No model found inside the file")
                obj = model
            if cols is None:
                cfg = _first_existing(MODEL_DIR, ["model_config.joblib"])
                if cfg is not None:
                    try:
                        cols = joblib.load(cfg)["feature_columns"]
                    except Exception:
                        cols = None
            if cols is None:
                cols = getattr(obj, "feature_names_in_", None)
            if cols is None:
                try:
                    cols = obj.get_booster().feature_names
                except Exception:
                    cols = None
            if not hasattr(obj, "predict"):
                raise ValueError(f"Loaded object of type {type(obj).__name__} has no predict method")
            cols = DEFAULT_FEATURES if cols is None or len(cols) == 0 else [str(c) for c in list(cols)]
            return obj, cols, ""
        except Exception as e:  # keep the reason so it can be shown
            errors.append(f"{name}: {type(e).__name__}: {e}")
    if not errors:
        errors.append(f"No model file (xgboost_model.joblib) found in {MODEL_DIR}")
    return None, None, " | ".join(errors)


def load_model():
    """Returns (model, feature_columns) or (None, None) when the model cannot be loaded."""
    model, cols, err = _load_model_cached()
    if model is None:
        st.error(f"Model load problem: {err}")
    return model, cols


# ----------------------------------------------------------------------------
# Forecast
# ----------------------------------------------------------------------------
def average_weather(feat: pd.DataFrame, days: int) -> pd.DataFrame:
    """Hourly average weather for the days after the data ends (same idea as Notebook 07)."""
    start = feat["DATE_TIME"].max().normalize() + pd.Timedelta(days=1)
    hourly = feat.groupby(feat["DATE_TIME"].dt.hour)[WEATHER_COLS].mean()
    hours = pd.date_range(start, periods=24 * days, freq="h")
    return hourly.loc[hours.hour].set_index(hours)


def to_quarter_hours(weather: pd.DataFrame, step_minutes: int = 60) -> pd.DataFrame:
    """Turn a table with one row per hour (or per step) into 15 minute rows, straight line between."""
    steps = pd.date_range(weather.index[0],
                          weather.index[-1] + pd.Timedelta(minutes=max(step_minutes - 15, 0)),
                          freq="15min")
    out = weather.reindex(steps).interpolate(limit_direction="both")
    return out.rename_axis("DATE_TIME").reset_index()


def apply_scenario(hourly: pd.DataFrame, sun_pct: float, cloud_shift: float, temp_shift: float) -> pd.DataFrame:
    w = hourly.copy()
    w["shortwave_radiation"] = (w["shortwave_radiation"] * sun_pct / 100).clip(lower=0)
    w["cloud_cover"] = (w["cloud_cover"] + cloud_shift).clip(0, 100)
    w["temperature_2m"] = w["temperature_2m"] + temp_shift
    return w


@st.cache_data(show_spinner=False)
def run_forecast(_model, feature_columns: tuple, weather: pd.DataFrame, history: tuple) -> np.ndarray:
    """Step by step forecast: each prediction becomes the next lag (same logic as Notebook 07)."""
    import re
    past = list(history)
    out = []
    cols = list(feature_columns)
    lag_cols = {c: int(m.group(1)) for c in cols if (m := re.fullmatch(r"power_lag_(\d+)", c))}
    roll_cols = {c: int(m.group(1)) for c in cols if (m := re.fullmatch(r"power_roll_(\d+)", c))}
    for rec in weather.to_dict("records"):
        t = rec["DATE_TIME"]
        hour = t.hour + t.minute / 60
        x = {c: rec[c] for c in WEATHER_COLS if c in rec}
        x["hour_f"] = hour
        x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        x["doy_sin"] = np.sin(2 * np.pi * t.dayofyear / 365)
        x["doy_cos"] = np.cos(2 * np.pi * t.dayofyear / 365)
        x["is_daylight"] = int(rec["shortwave_radiation"] > 0)
        x["hour"] = t.hour
        x["minute"] = t.minute
        x["month"] = t.month
        x["dayofweek"] = t.dayofweek
        x["day_of_week"] = t.dayofweek
        for c, n in lag_cols.items():
            x[c] = past[-n] if len(past) >= n else past[0]
        for c, n in roll_cols.items():
            x[c] = float(np.mean(past[-n:]))

        frame = pd.DataFrame([x]).reindex(columns=cols, fill_value=0.0)
        value = max(float(_model.predict(frame)[0]), 0.0)
        if rec["shortwave_radiation"] <= 0:
            value = 0.0
        out.append(value)
        past.append(value)
    return np.array(out)


# ----------------------------------------------------------------------------
# Sidebar footer
# ----------------------------------------------------------------------------
def sidebar_footer() -> None:
    feat = featured()
    if feat is None:
        return
    first, last = feat["DATE_TIME"].min(), feat["DATE_TIME"].max()
    with st.sidebar:
        st.markdown(
            '<div class="side-note"><div class="side-label">Data</div>'
            '<strong>Plant 1</strong><br>15 minute readings<br>'
            f"{fmt_day(first, True)} to {fmt_day(last, True)}</div>",
            unsafe_allow_html=True,
        )
