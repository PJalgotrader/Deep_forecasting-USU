"""
Track 1 template: a univariate forecasting app built from scratch with statsmodels and scikit-learn.

It already runs end to end: upload a CSV (or pick a sample), choose the date and target columns,
hold out the last `horizon` periods, fit the models, compare them against two benchmarks, and
forecast past the data. Your grade is about what you add to it (see README.md).

All the forecasting logic is in forecasting.py. This file is only the user interface.

Run it:  streamlit run streamlit_app.py
Author: Prof. Pedram Jahangiry
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecasting as fc

HERE = Path(__file__).parent
SAMPLES = {
    "Airline passengers (monthly)": "airline_passengers.csv",
    "US macro (quarterly)": "US_macro_Quarterly.csv",
    "US macro (monthly)": "US_macro_monthly.csv",
}
COLORS = {"Actual": "#8c8c8c", "Naive": "#9e9e9e", "Seasonal naive": "#b0855a",
          "Holt-Winters": "#1f77b4", "Random forest": "#2ca02c"}

st.set_page_config(page_title="Forecasting App", layout="wide")


# ---------------------------------------------------------------------------
# Cached steps: they only rerun when their inputs change
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_csv(source: str, file_bytes: bytes | None) -> pd.DataFrame:
    if file_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")  # sep=None sniffs , ; or tab
    return pd.read_csv(HERE / SAMPLES[source])


@st.cache_data(show_spinner=False)
def prepare(df: pd.DataFrame, date_col: str, target_col: str, freq: str | None) -> fc.PreparedSeries:
    return fc.prepare_series(df, date_col, target_col, freq)


@st.cache_data(show_spinner="Fitting models...")
def fit_and_score(filled: pd.Series, observed: pd.Series, horizon: int, models: tuple, season_length: int,
                  settings: dict) -> dict:
    train, test = fc.split_holdout(filled, horizon, fc.min_train_length(season_length))
    actual = observed.loc[test.index]
    forecasts, errors = fc.run_models(train, horizon, list(models), season_length, settings)
    future, future_errors = fc.forecast_future(filled, horizon, list(models), season_length, settings)
    return {
        "train": train, "actual": actual, "forecasts": forecasts, "future": future,
        "metrics": fc.score(actual, forecasts, train, season_length),
        "notes": fc.scoring_notes(actual), "errors": {**future_errors, **errors},
    }


def future_chart(history: pd.Series, future: pd.DataFrame, show_last: int) -> go.Figure:
    fig = go.Figure()
    recent = history.iloc[-show_last:]
    fig.add_scatter(x=to_time(recent.index), y=recent, name="Actual", line=dict(color=COLORS["Actual"]))
    for name in future:
        fig.add_scatter(x=to_time(future.index), y=future[name], name=name,
                        line=dict(color=COLORS.get(name), dash="dot"))
    fig.update_layout(title="Future forecast", height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def to_time(index: pd.PeriodIndex) -> pd.DatetimeIndex:
    return index.to_timestamp()


def forecast_chart(train: pd.Series, actual: pd.Series, forecasts: pd.DataFrame, title: str,
                   show_last: int | None = None) -> go.Figure:
    history = train.iloc[-show_last:] if show_last else train
    fig = go.Figure()
    fig.add_scatter(x=to_time(history.index), y=history, name="Train", line=dict(color=COLORS["Actual"]))
    fig.add_scatter(x=to_time(actual.index), y=actual, name="Test (actual)", mode="lines+markers",
                    line=dict(color=COLORS["Actual"], width=3))
    for name in forecasts:
        fig.add_scatter(x=to_time(forecasts.index), y=forecasts[name], name=f"{name} (test)",
                        line=dict(color=COLORS.get(name), dash="solid"))
    fig.add_vline(x=to_time(actual.index[:1])[0], line_dash="dash", line_color="gray")
    fig.update_layout(title=title, height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ---------------------------------------------------------------------------
# Sidebar: data
# ---------------------------------------------------------------------------

st.title("Time Series Forecasting App")
st.caption("Hold out the last periods, fit each model on the rest, and compare them against two benchmarks.")

with st.sidebar:
    st.header("1. Data")
    source = st.radio("Data source", [*SAMPLES, "Upload a CSV"], index=0)
    upload = st.file_uploader("CSV file", type=["csv", "txt"]) if source == "Upload a CSV" else None
    if source == "Upload a CSV" and upload is None:
        st.info("Upload a CSV with one date column and at least one numeric column.")
        st.stop()

    try:
        raw = load_csv(source, upload.getvalue() if upload else None)
    except Exception as exc:
        st.error(f"Couldn't read that file as a CSV ({exc}). Save it as comma separated text and try again.")
        st.stop()
    if raw.empty or raw.shape[1] < 2:
        st.error("The file needs at least two columns: one with dates and one with numbers.")
        st.stop()

    guessed = fc.guess_date_column(raw)
    if guessed is None:
        st.error("No column looks like dates. Check that one column holds dates such as 2024-01-31 or 2024-01.")
        st.stop()
    date_col = st.selectbox("Date column", raw.columns, index=list(raw.columns).index(guessed))
    targets = fc.numeric_columns(raw, exclude=date_col)
    if not targets:
        st.error("No numeric column found besides the date. The target must be numbers.")
        st.stop()
    target_col = st.selectbox("Column to forecast", targets)

    try:
        detected = fc.infer_frequency(pd.to_datetime(raw[date_col], errors="coerce", format="mixed"))
    except fc.DataError as exc:
        st.error(str(exc))
        st.stop()
    freq_keys = list(fc.FREQUENCIES)
    freq = st.selectbox("Frequency", freq_keys, index=freq_keys.index(detected),
                        format_func=lambda k: fc.FREQUENCIES[k][0] + (" (detected)" if k == detected else ""))

    try:
        prepared = prepare(raw, date_col, target_col, freq)
    except fc.DataError as exc:
        st.error(str(exc))
        st.stop()

    season_length = st.number_input("Season length", 1, 400, prepared.season_length,
                                    help="Periods in one seasonal cycle: 12 for monthly, 4 for quarterly, 7 for daily.")
    n = len(prepared.observed)
    keep = n if n <= 24 else st.slider("Use the last N periods", 24, n, n,
                                        help="Filter the date range. Older data can hurt when the series has changed.")
    observed, filled = prepared.observed.iloc[-keep:], prepared.filled.iloc[-keep:]

    st.header("2. Forecast")
    max_h = max(1, len(filled) - fc.min_train_length(season_length))
    horizon = st.number_input("Horizon (periods held out and forecast)", 1, max_h,
                              min(max_h, max(season_length, 4) if season_length > 1 else 8))

    st.header("3. Models")
    st.caption("Naive and seasonal naive always run: they are the bar to beat.")
    chosen = [m for m in ("Holt-Winters", "Random forest") if st.checkbox(m, value=True)]
    settings = {}
    with st.expander("Holt-Winters settings"):
        settings["Holt-Winters"] = {
            "seasonal": st.selectbox("Seasonality", ["add", "mul", None],
                                     format_func=lambda s: {"add": "Additive", "mul": "Multiplicative", None: "None"}[s]),
            "damped": st.checkbox("Damped trend", value=True),
        }
    with st.expander("Random forest settings"):
        settings["Random forest"] = {
            "n_lags": st.slider("Number of lags", 1, 12, 3),
            "difference": st.checkbox("Model the change (first difference)", value=True,
                                      help="Trees can't extrapolate a trend. On differences they learn the change instead."),
        }
    run = st.button("Run forecast", type="primary", width="stretch")

run_key = (source, upload.name if upload else None, date_col, target_col, freq, season_length, keep, horizon,
           tuple(chosen), str(settings))
if run:
    try:
        st.session_state["result"] = fit_and_score(filled, observed, int(horizon), tuple(chosen), int(season_length),
                                                   settings)
        st.session_state["result_key"] = run_key
    except fc.DataError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

tab_results, tab_data, tab_about = st.tabs(["Results", "Data", "About"])

with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Periods", len(observed))
    c2.metric("Frequency", fc.FREQUENCIES[freq][0])
    c3.metric("Missing values", int(observed.isna().sum()))
    for note in prepared.notes:
        st.info(note)
    fig = go.Figure(go.Scatter(x=to_time(observed.index), y=observed, line=dict(color=COLORS["Actual"])))
    fig.update_layout(title=target_col, height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(raw.head(20), width="stretch")

with tab_results:
    result = st.session_state.get("result")
    if result is None:
        st.info("Set things up in the sidebar and click **Run forecast**.")
    else:
        if st.session_state.get("result_key") != run_key:
            st.warning("The settings changed since this run. Click **Run forecast** to update the results.")
        for name, message in result["errors"].items():
            st.error(f"{name} failed: {message}")

        metrics = result["metrics"]
        best = metrics.iloc[0]["Model"]
        st.subheader("Model comparison (test periods)")
        st.caption(f"Each model was fit on {len(result['train'])} periods and scored on the next "
                   f"{len(result['actual'])}. Sorted by MASE: below 1 beats a seasonal naive forecast "
                   f"on the training data. Lowest MASE: **{best}**.")
        st.dataframe(metrics.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "MAPE (%)": "{:.2f}", "MASE": "{:.3f}"}),
                     width="stretch", hide_index=True)
        for note in result["notes"]:
            st.caption(note)

        st.plotly_chart(forecast_chart(result["train"], result["actual"], result["forecasts"],
                                       "All models on the test periods", show_last=4 * len(result["actual"])),
                        width="stretch")
        st.subheader("Each model")
        cols = st.columns(2)
        for i, name in enumerate(result["forecasts"]):
            with cols[i % 2]:
                st.plotly_chart(forecast_chart(result["train"], result["actual"], result["forecasts"][[name]],
                                               name, show_last=4 * len(result["actual"])),
                                width="stretch")

        st.subheader("Forecast past the data")
        st.caption("Every model refit on all the data, test periods included. Dotted lines are the future.")
        future = result["future"]
        full = pd.concat([result["train"], result["actual"]])
        st.plotly_chart(future_chart(full, future, show_last=6 * len(future)), width="stretch")
        table = future.copy()
        table.index = table.index.astype(str)
        st.dataframe(table.round(3), width="stretch")
        st.download_button("Download forecasts (CSV)", table.to_csv().encode(), "forecasts.csv", "text/csv")

with tab_about:
    st.markdown(f"""
**How the comparison works**

- **Split.** The last `horizon` periods are the test set. Models never see them while fitting.
  The data is never shuffled.
- **Benchmarks.** Naive repeats the last value. Seasonal naive repeats the last season.
  A model is only useful if it beats both.
- **Models.** Holt-Winters (statsmodels exponential smoothing with a damped trend and seasonality) and a
  random forest (scikit-learn) on features built from past values only: recent lags, the value one season
  ago, a rolling mean, and the month, quarter or weekday. The forest forecasts recursively, feeding each
  prediction back in.
- **Missing values.** Gaps are forward filled for fitting (that uses only the past). Scores use only periods
  with a real value.
- **Metrics.** RMSE and MAE are in the target's units. MAPE is a percentage and skips zero actuals.
  MASE divides MAE by the in-sample seasonal naive error: below 1 beats it, and it works with zeros.
- **Future.** Each model is refit on all the data and forecasts {int(horizon)} periods past the last date.
""")
