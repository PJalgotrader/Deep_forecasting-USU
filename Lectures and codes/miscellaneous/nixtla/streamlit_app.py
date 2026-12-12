"""
Time Series Forecasting App with Streamlit
Supports StatsForecast, MLForecast, and NeuralForecast modules

One model, one strategy, one train/test split per run, scored next to a Seasonal Naive
benchmark. For the final project you extend it (several models, rolling back-tests, a
leaderboard): full_pipeline/backtest.py is the shared building block for the back-tests.
"""

import io
import sys
import warnings
from functools import partial
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mape, mase, rmse

# Page configuration (first Streamlit call)
st.set_page_config(
    page_title="Time Series Forecasting App",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add the full_pipeline directory to path to import forecasting modules
pipeline_path = Path(__file__).parent / 'full_pipeline'
sys.path.insert(0, str(pipeline_path))

# Import forecasting modules
try:
    from df_statsforecast import StatsforecastForecaster, train_test_split_ts
    STATSFORECAST_AVAILABLE = True
except ImportError as e:
    STATSFORECAST_AVAILABLE = False
    st.error(f"StatsForecast module not available: {e}")

try:
    from df_mlforecast import MLForecastForecaster, default_lags, default_date_features
    MLFORECAST_AVAILABLE = True
except ImportError as e:
    MLFORECAST_AVAILABLE = False
    st.error(f"MLForecast module not available: {e}")

try:
    from df_neuralforecast import NeuralForecastForecaster
    NEURALFORECAST_AVAILABLE = True
except ImportError as e:
    NEURALFORECAST_AVAILABLE = False
    st.error(f"NeuralForecast module not available: {e}")

# Import sample data
try:
    from sample_data import DATASETS, get_sample_data
    SAMPLE_DATA_AVAILABLE = True
except ImportError:
    SAMPLE_DATA_AVAILABLE = False
    st.warning("Sample data module not available. Only file upload will work.")


# Model configurations
STATSFORECAST_MODELS = [
    'arima', 'auto_arima', 'auto_ets', 'naive', 'seasonal_naive', 'rw_drift'
]

MLFORECAST_MODELS = [
    'xgboost', 'lightgbm', 'random_forest', 'catboost', 'linear'
]

NEURALFORECAST_MODELS = [
    'mlp', 'rnn', 'lstm', 'gru'
]

RECURRENT_MODELS = ['rnn', 'lstm', 'gru']

# Frequency options (pandas 2.2+ aliases: 'h', 'ME', 'QE', 'YE')
FREQUENCY_OPTIONS = {
    'Hourly': 'h',
    'Daily': 'D',
    'Weekly (Sunday)': 'W',
    'Monthly (Start)': 'MS',
    'Monthly (End)': 'ME',
    'Quarterly (Start)': 'QS',
    'Quarterly (End)': 'QE',
    'Yearly (Start)': 'YS',
    'Yearly (End)': 'YE'
}

# How missing periods are filled. Both use no future values, so nothing leaks from the test set.
FILL_METHODS = {
    'Forward fill (last observed value)': 'ffill',
    'Zero (for counts, such as sales)': 'zero',
}

# MLForecast date features the app accepts
DATE_FEATURES = ['hour', 'dayofweek', 'day', 'dayofyear', 'week', 'month', 'quarter', 'year']

# Friendly names for the settings stored with each result
SETTING_LABELS = {
    'data': 'data', 'freq': 'frequency', 'season_length': 'season length', 'fill': 'fill method',
    'module': 'module', 'model': 'model', 'strategy': 'strategy', 'horizon': 'horizon',
    'lags': 'lags', 'date_features': 'date features', 'input_size': 'input size',
    'hidden_size': 'hidden size', 'max_steps': 'training steps', 'random_seed': 'random seed',
}


def initialize_session_state():
    """Initialize session state variables"""
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None


# ---------------------------------------------------------------------------
# Loading, frequency detection and cleaning (pure functions: no Streamlit calls,
# so they can be cached and tested on their own)
# ---------------------------------------------------------------------------

def _n(count: int, word: str) -> str:
    """'1 row', '3 rows'."""
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def load_csv(file_bytes: bytes) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read an uploaded CSV. Returns (DataFrame, None) or (None, error message)."""
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        return None, f"Could not read the file as a CSV: {e}"
    if df.empty or df.shape[1] < 2:
        return None, "The file needs at least two columns (dates and values) and some rows."
    return df, None


def parse_dates(col: pd.Series) -> Tuple[pd.Series, Optional[str]]:
    """
    Turn a column into datetimes; values that cannot be read become NaT.

    Whole numbers between 1000 and 2999 are read as years. Other numbers are refused
    (pandas would read them as nanoseconds after 1970). Returns (dates, note or None).
    """
    if pd.api.types.is_bool_dtype(col):
        return pd.Series(pd.NaT, index=col.index), None
    if pd.api.types.is_numeric_dtype(col):
        vals = col.dropna()
        if len(vals) and (vals % 1 == 0).all() and vals.between(1000, 2999).all():
            years = col.astype('Int64').astype('string')
            return pd.to_datetime(years, format='%Y', errors='coerce'), "Read the whole numbers as years."
        return pd.Series(pd.NaT, index=col.index), None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ds = pd.to_datetime(col, errors='coerce')
        if ds.isna().sum() > col.isna().sum():
            # Some dates did not match the first date's format: try each value on its own
            mixed = pd.to_datetime(col, errors='coerce', format='mixed')
            if mixed.isna().sum() < ds.isna().sum():
                ds = mixed
    if not pd.api.types.is_datetime64_any_dtype(ds):
        ds = pd.to_datetime(ds, errors='coerce', utc=True)
    if getattr(ds.dt, 'tz', None) is not None:
        ds = ds.dt.tz_localize(None)
    return ds, None


def _alias_from_step(step: pd.Timedelta, dates: pd.DatetimeIndex) -> Optional[str]:
    """Pandas frequency for the most common gap between dates (used when the dates have holes)."""
    days = step / pd.Timedelta(days=1)
    first = dates[0]
    month = first.strftime('%b').upper()
    if step == pd.Timedelta(hours=1):
        return 'h'
    if days == 1:
        # Daily dates that never fall on a weekend are business days
        return 'B' if len(dates) >= 10 and dates.dayofweek.max() < 5 else 'D'
    if days == 7:
        return 'W-' + first.strftime('%a').upper()
    if 28 <= days <= 31:
        return 'MS' if dates.is_month_start.all() else ('ME' if dates.is_month_end.all() else None)
    if 89 <= days <= 92:
        return (f'QS-{month}' if dates.is_month_start.all()
                else (f'QE-{month}' if dates.is_month_end.all() else None))
    if 365 <= days <= 366:
        return (f'YS-{month}' if dates.is_month_start.all()
                else (f'YE-{month}' if dates.is_month_end.all() else None))
    try:
        return pd.tseries.frequencies.to_offset(step).freqstr
    except ValueError:
        return None


def detect_frequency(dates: pd.Series) -> Tuple[Optional[str], str]:
    """
    Detect the frequency of a date column.

    pd.infer_freq on the sorted unique dates; if the dates have gaps it gives up, and the most
    common gap between dates is used instead. The result is mapped to a FREQUENCY_OPTIONS value
    with the same date grid ('QS-OCT' and 'QS' give the same quarters). If none matches (weekly
    data on Mondays: 'W-MON'), the detected alias is returned as is.

    Returns (frequency or None, how it was found).
    """
    d = pd.DatetimeIndex(pd.Series(dates).dropna().drop_duplicates().sort_values())
    if len(d) < 3:
        return None, "fewer than 3 distinct dates"
    alias = pd.infer_freq(d)
    how = "from the dates"
    if alias is None:
        step = d.to_series().diff().dropna().mode().iloc[0]
        alias = _alias_from_step(step, d)
        how = f"from the most common gap between dates ({step})"
        if alias is None:
            return None, f"no regular pattern (most common gap: {step})"
    try:
        grid = pd.date_range(d[0], d[-1], freq=alias)
    except ValueError:
        return None, f"pandas does not know the frequency '{alias}'"
    for value in FREQUENCY_OPTIONS.values():
        candidate = pd.date_range(d[0], d[-1], freq=value)
        if len(candidate) == len(grid) and (candidate == grid).all():
            return value, how
    return alias, how


def suggest_season_length(freq: str) -> int:
    """Hourly 24, daily 7, weekly 52, monthly 12, quarterly 4, yearly 1, business days 5."""
    f = freq.upper()
    if f == 'H':
        return 24
    if f == 'D':
        return 7
    if f == 'B':
        return 5
    if f.startswith('W'):
        return 52
    if f.startswith('M'):
        return 12
    if f.startswith('Q'):
        return 4
    return 1


def suggest_horizon(freq: str) -> int:
    """A sensible default horizon: two days of hours, two weeks of days, a year of months, ..."""
    f = freq.upper()
    if f == 'H':
        return 48
    if f in ('D', 'B'):
        return 14
    if f.startswith('W'):
        return 8
    if f.startswith('Q'):
        return 4
    if f.startswith('Y'):
        return 3
    return 12


def freq_label(freq: str) -> str:
    """Label for a frequency value, e.g. 'MS' -> 'Monthly (Start)'."""
    for label, value in FREQUENCY_OPTIONS.items():
        if value == freq:
            return label
    return f"Detected ({freq})"


def check_enough_rows(n_rows: int, horizon: int, season_length: int = 1) -> Optional[str]:
    """
    The test set is the last `horizon` rows. The rest must hold at least the larger of
    h and season_length + 1 rows (the seasonal naive benchmark and MASE need one full
    season plus one). Returns an error message, or None if there is enough data.
    """
    min_train = max(horizon, season_length + 1, 2)
    n_train = n_rows - horizon
    if n_train < min_train:
        return (f"Too few rows for this horizon: {n_rows} rows minus h = {horizon} leaves {max(n_train, 0)} "
                f"for training, and at least {min_train} are needed (the larger of h and season length + 1). "
                f"Use a shorter horizon, a shorter season length or more data.")
    return None


def validate_and_prepare_data(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    freq: Optional[str] = None,
    fill_method: str = 'ffill',
    horizon: Optional[int] = None,
    season_length: int = 1,
) -> Tuple[Optional[pd.DataFrame], List[Tuple[str, str]]]:
    """
    Clean a table into an evenly spaced series in Nixtla format (columns ds, y).

    1. Dates: read with errors='coerce'; rows whose date cannot be read are dropped.
    2. Target: read as numbers with errors='coerce' (thousands separators removed); values
       that are not numbers become missing and are filled in step 5.
    3. Duplicate dates: the values on the same date are averaged.
    4. Regular grid: the series is reindexed to every period at `freq` (detected if None).
       Missing dates become missing values.
    5. Fill: 'ffill' copies the last observed value forward; 'zero' puts 0. Neither uses a
       later value, so no test value leaks into training. Rows at the start with no value
       yet are dropped.
    6. If `horizon` is given: check_enough_rows.

    Returns (prepared DataFrame or None, messages). Each message is (level, text) with level
    'error', 'warning' or 'info'. An 'error' means the DataFrame is None.
    """
    msgs: List[Tuple[str, str]] = []

    def fail(text: str):
        msgs.append(('error', text))
        return None, msgs

    if date_col not in df.columns:
        return fail(f"Column '{date_col}' not found in the data.")
    if value_col not in df.columns:
        return fail(f"Column '{value_col}' not found in the data.")
    if date_col == value_col:
        return fail("Pick two different columns: one with dates, one with the values to forecast.")

    # 1. Dates
    ds, note = parse_dates(df[date_col])
    if note:
        msgs.append(('info', note))
    examples = ", ".join(repr(v) for v in df[date_col].dropna().astype(str).head(3))
    if ds.notna().sum() == 0 and pd.api.types.is_numeric_dtype(df[date_col]):
        return fail(f"Column '{date_col}' holds numbers, not dates (first values: {examples}). "
                    f"Pick the column with dates, written like 2024-01-31.")
    if ds.notna().sum() == 0:
        return fail(f"No dates could be read from column '{date_col}' (first values: {examples}). "
                    f"Pick the column with dates, written like 2024-01-31.")
    n_bad_dates = int(ds.isna().sum())
    if n_bad_dates:
        msgs.append(('warning', f"Dropped {_n(n_bad_dates, 'row')} whose date could not be read."))

    # 2. Target
    raw_y = df[value_col]
    if pd.api.types.is_numeric_dtype(raw_y) and not pd.api.types.is_bool_dtype(raw_y):
        y = pd.to_numeric(raw_y, errors='coerce')
    else:
        cleaned = raw_y.astype('string').str.replace(',', '', regex=False).str.strip()
        y = pd.to_numeric(cleaned, errors='coerce')
    keep = ds.notna()
    y_examples = ", ".join(repr(v) for v in raw_y.dropna().astype(str).head(3))
    if y[keep].notna().sum() == 0:
        return fail(f"Column '{value_col}' has no numbers (first values: {y_examples}). "
                    f"Pick a numeric column for the target.")
    n_not_numbers = int((y.isna() & raw_y.notna() & keep).sum())
    if n_not_numbers:
        msgs.append(('warning', f"{_n(n_not_numbers, 'value')} in '{value_col}' could not be read as numbers. "
                                f"They are treated as missing and filled below."))

    frame = pd.DataFrame({'ds': ds[keep].values, 'y': y[keep].astype(float).values})

    # 3. Duplicate dates
    n_dup = int(frame['ds'].duplicated().sum())
    if n_dup:
        n_dates = int(frame.loc[frame['ds'].duplicated(keep=False), 'ds'].nunique())
        frame = frame.groupby('ds', as_index=False)['y'].mean()
        msgs.append(('warning', f"{_n(n_dup, 'row')} repeated a date ({_n(n_dates, 'date')} in all). "
                                f"Values on the same date were averaged."))
    frame = frame.sort_values('ds').reset_index(drop=True)

    if len(frame) < 3:
        return fail(f"Only {len(frame)} usable dates. A forecast needs much more data than that.")

    # 4. Regular grid
    detected, _ = detect_frequency(frame['ds'])
    if freq is None:
        freq = detected
        if freq is None:
            return fail("Could not detect the frequency of the dates. Pick it in the sidebar.")
    try:
        grid = pd.date_range(frame['ds'].min(), frame['ds'].max(), freq=freq)
    except ValueError as e:
        return fail(f"Unknown frequency '{freq}': {e}")
    off_grid = ~frame['ds'].isin(grid)
    if off_grid.any():
        first_off = frame.loc[off_grid, 'ds'].iloc[0]
        first_off = first_off.date() if first_off == first_off.normalize() else first_off
        hint = f" The dates look like '{freq_label(detected)}'." if detected else ""
        return fail(f"{int(off_grid.sum())} of {len(frame)} dates do not fall on the "
                    f"'{freq_label(freq)}' grid (first one: {first_off}).{hint} "
                    f"Pick the frequency that matches your dates.")
    if len(grid) > 2 * len(frame):
        hint = f" The dates look like '{freq_label(detected)}'." if detected else ""
        return fail(f"At '{freq_label(freq)}' more than half of the periods would be empty "
                    f"({len(grid)} periods, {len(frame)} with data). The frequency is probably wrong.{hint}")
    n_missing_values = int(frame['y'].isna().sum())
    n_gaps = len(grid) - len(frame)
    frame = frame.set_index('ds').reindex(grid).rename_axis('ds').reset_index()

    # 5. Fill (no future values used)
    first_valid = frame['y'].first_valid_index()
    n_leading = int(first_valid)
    if n_leading:
        frame = frame.iloc[n_leading:].reset_index(drop=True)
        msgs.append(('warning', f"Dropped {_n(n_leading, 'period')} at the start that had no value yet."))
    n_fill = int(frame['y'].isna().sum())
    if n_fill:
        if fill_method == 'zero':
            frame['y'] = frame['y'].fillna(0.0)
            how = "0"
        else:
            frame['y'] = frame['y'].ffill()
            how = "the last observed value (forward fill)"
        msgs.append(('warning', f"Filled {_n(n_fill, 'period')} with {how}: {_n(n_gaps, 'missing date')} and "
                                f"{_n(n_missing_values, 'missing value')}. Only past values are used, so no "
                                f"test value leaks into training."))

    # 6. Enough rows for the horizon
    if horizon is not None:
        problem = check_enough_rows(len(frame), horizon, season_length)
        if problem:
            return fail(problem)

    msgs.append(('info', f"{len(frame)} rows at '{freq_label(freq)}', from "
                         f"{frame['ds'].min().date()} to {frame['ds'].max().date()}."))
    return frame[['ds', 'y']], msgs


# Cached versions for the app: a rerun after a widget change does not reread or reclean the data
load_csv_cached = st.cache_data(show_spinner=False)(load_csv)
prepare_data_cached = st.cache_data(show_spinner=False)(validate_and_prepare_data)


@st.cache_data(show_spinner=False)
def detect_frequency_cached(df: pd.DataFrame, date_col: str) -> Tuple[Optional[str], str]:
    """Parse the date column and detect its frequency (cached)."""
    ds, _ = parse_dates(df[date_col])
    return detect_frequency(ds)


@st.cache_data(show_spinner=False)
def load_sample_cached(name: str) -> Tuple[pd.DataFrame, dict]:
    """Load a sample dataset (cached)."""
    return get_sample_data(name)


def data_fingerprint(df: pd.DataFrame) -> int:
    """A short hash of the data, stored with the results to spot stale results."""
    return int(pd.util.hash_pandas_object(df, index=False).sum())


# ---------------------------------------------------------------------------
# Plots and metrics
# ---------------------------------------------------------------------------

def plot_time_series(df: pd.DataFrame, title: str = "Time Series Data"):
    """Plot time series using Plotly"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        mode='lines',
        name='Actual',
        line=dict(color='#1f77b4', width=2)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


def plot_forecast_results(forecasts_df: pd.DataFrame, benchmark_df: Optional[pd.DataFrame] = None,
                          title: str = "Forecast Results"):
    """Plot forecast vs actual values, with the Seasonal Naive benchmark if given"""
    fig = go.Figure()

    # Only plot if we have actual values (not NaN)
    if 'y_true' in forecasts_df.columns and not forecasts_df['y_true'].isna().all():
        fig.add_trace(go.Scatter(
            x=forecasts_df['ds'],
            y=forecasts_df['y_true'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))

    fig.add_trace(go.Scatter(
        x=forecasts_df['ds'],
        y=forecasts_df['y_pred'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6, symbol='diamond')
    ))

    if benchmark_df is not None:
        fig.add_trace(go.Scatter(
            x=benchmark_df['ds'],
            y=benchmark_df['y_pred'],
            mode='lines',
            name='Seasonal Naive (benchmark)',
            line=dict(color='#7f7f7f', width=1.5, dash='dot')
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True
    )

    return fig


def align_with_actuals(forecasts: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the actual values to the forecasts by date (a merge on 'ds', not by position).

    Returns [ds, y_true, y_pred]. y_true is NaN where a forecast date has no actual value,
    which happens when the frequency does not match the dates.
    """
    preds = forecasts[['ds', 'y_pred']].copy()
    preds['ds'] = pd.to_datetime(preds['ds'])
    actuals = test_df[['ds', 'y']].rename(columns={'y': 'y_true'})
    return preds.merge(actuals, on='ds', how='left')[['ds', 'y_true', 'y_pred']]


def score_forecast(aligned: pd.DataFrame, train_df: pd.DataFrame, season_length: int) -> Dict[str, float]:
    """
    MAE, RMSE, MAPE and MASE with utilsforecast.evaluate.

    MAPE is in percent and skips actuals equal to 0 (a zero has no percentage error);
    'mape_skipped' counts them. MASE is the MAE divided by the in-sample MAE of a seasonal
    naive forecast (lag season_length) on the training data, so it is safe with zeros.
    MASE below 1 beats that in-sample seasonal naive.
    """
    scored = aligned.dropna(subset=['y_true'])
    out = {'mae': np.nan, 'rmse': np.nan, 'mape': np.nan, 'mase': np.nan,
           'mape_skipped': int((scored['y_true'] == 0).sum()), 'n_scored': len(scored)}
    if scored.empty:
        return out
    df = pd.DataFrame({'unique_id': '1', 'ds': scored['ds'].values,
                       'y': scored['y_true'].values, 'model': scored['y_pred'].values})
    train = pd.DataFrame({'unique_id': '1', 'ds': train_df['ds'].values, 'y': train_df['y'].values})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ev = evaluate(df, metrics=[mae, rmse, mape, partial(mase, seasonality=season_length)],
                      models=['model'], train_df=train)
    for _, row in ev.iterrows():
        out[row['metric']] = float(row['model'])
    out['mape'] = out['mape'] * 100
    return out


def _fmt(value: float, pct: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.2f}%" if pct else f"{value:.4f}"


def display_metrics(metrics: Dict[str, float], benchmark: Optional[Dict[str, float]] = None):
    """Display the four metrics; the delta is the model minus the Seasonal Naive benchmark"""
    specs = [
        ('mae', "MAE (Mean Absolute Error)", "Average absolute difference between forecast and actual", False),
        ('rmse', "RMSE (Root Mean Squared Error)", "Square root of the average squared error (penalizes large errors)", False),
        ('mape', "MAPE (Mean Absolute % Error)",
         f"Average percentage error over the nonzero actuals. Skipped zeros: {metrics.get('mape_skipped', 0)}. "
         "Unstable when actuals are near zero: compare with MASE.", True),
        ('mase', "MASE (Mean Absolute Scaled Error)",
         "MAE divided by the in-sample MAE of a seasonal naive forecast on the training data. "
         "Below 1 beats that in-sample benchmark. Safe when actuals are zero.", False),
    ]
    cols = st.columns(4)
    for col, (key, label, help_text, pct) in zip(cols, specs):
        value = metrics.get(key, np.nan)
        delta = None
        if benchmark is not None and np.isfinite(value) and np.isfinite(benchmark.get(key, np.nan)):
            diff = value - benchmark[key]
            delta = f"{diff:+.2f}%" if pct else f"{diff:+.4f}"
        with col:
            st.metric(label=label, value=_fmt(value, pct), delta=delta, delta_color="inverse", help=help_text)


# ---------------------------------------------------------------------------
# Running a forecast
# ---------------------------------------------------------------------------

def run_forecast(
    module_type: str,
    model_type: str,
    strategy: str,
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Run forecasting based on selected module and strategy. Returns the forecaster's results."""

    try:
        # Create forecaster based on module type
        if module_type == "StatsForecast":
            if not STATSFORECAST_AVAILABLE:
                st.error("StatsForecast module is not available")
                return None

            forecaster = StatsforecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                season_length=params['season_length'],
                **params.get('model_params', {})
            )

        elif module_type == "MLForecast":
            if not MLFORECAST_AVAILABLE:
                st.error("MLForecast module is not available")
                return None

            forecaster = MLForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                lags=params.get('lags'),
                date_features=params.get('date_features'),
                season_length=params['season_length'],
                **params.get('model_params', {})
            )

        elif module_type == "NeuralForecast":
            if not NEURALFORECAST_AVAILABLE:
                st.error("NeuralForecast module is not available")
                return None

            forecaster = NeuralForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                input_size=params.get('input_size', 12),
                horizon=params['horizon'],
                **params.get('model_params', {})
            )

        else:
            st.error(f"Unknown module type: {module_type}")
            return None

        # Run forecast based on strategy
        # Note: Data is already in standard format with columns 'ds' and 'y'
        if strategy == "One-step forecast":
            if test_df is None:
                st.error("Test data is required for one-step forecasting")
                return None
            results = forecaster.one_step_forecast(
                train_df,
                test_df,
                target_col='y',
                date_col='ds',
                unique_id='1'
            )

        elif strategy == "Multi-step recursive":
            if module_type == "NeuralForecast" and model_type in RECURRENT_MODELS:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df,
                    use_recurrent=True
                )
            else:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df
                )

        elif strategy == "Multi-output direct":
            # Check if multi-output is supported
            if module_type == "StatsForecast":
                st.error("❌ Multi-output forecasting is not supported for StatsForecast models. "
                        "Statistical models (ARIMA/ETS) can only do recursive forecasting. "
                        "Please select 'Multi-step recursive' or use ML/Neural models.")
                return None

            results = forecaster.multi_output_forecast(
                train_df,
                params['horizon'],
                target_col='y',
                date_col='ds',
                unique_id='1',
                test_df=test_df
            )

        else:
            st.error(f"Unknown strategy: {strategy}")
            return None

        return results

    except NotImplementedError as e:
        st.error(f"❌ {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error during forecasting: {e}")
        st.exception(e)
        return None


def run_benchmark(strategy: str, train_df: pd.DataFrame, test_df: pd.DataFrame,
                  params: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Seasonal Naive on the same split: every run gets a bar to beat.

    One-step: each test period gets the actual value one season earlier. Multi-step and
    multi-output: the last season of the training data, repeated (the same forecast either way).
    Returns (results, None) or (None, reason).
    """
    if not STATSFORECAST_AVAILABLE:
        return None, "StatsForecast is not available."
    try:
        bench = StatsforecastForecaster('seasonal_naive', freq=params['freq'],
                                        season_length=params['season_length'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if strategy == "One-step forecast":
                return bench.one_step_forecast(train_df, test_df, unique_id='1'), None
            return bench.multi_step_forecast(train_df, params['horizon'], unique_id='1'), None
    except Exception as e:
        return None, f"Seasonal Naive could not run: {e}"


def show_messages(messages: List[Tuple[str, str]], where=st):
    """Show (level, text) messages from validate_and_prepare_data."""
    for level, text in messages:
        getattr(where, level)(text)


def main():
    """Main Streamlit app"""
    initialize_session_state()

    # Header
    st.title("📈 Time Series Forecasting App")
    st.markdown("""
    This app supports three forecasting paradigms using Nixtla's ecosystem:
    - **StatsForecast**: Statistical models (ARIMA, ETS, etc.)
    - **MLForecast**: Machine learning models (XGBoost, LightGBM, etc.)
    - **NeuralForecast**: Deep learning models (MLP, RNN, LSTM, GRU)
    """)

    # Sidebar
    st.sidebar.header("⚙️ Configuration")

    # Data Source Selection
    st.sidebar.subheader("1. Data Source")
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Upload CSV", "Sample Dataset"],
        help="Upload your own CSV file or use a pre-loaded example dataset"
    )

    raw = None
    metadata = {}
    date_col, value_col = 'ds', 'y'

    if data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="CSV file with a date column and a numeric column"
        )

        if uploaded_file is not None:
            raw, load_error = load_csv_cached(uploaded_file.getvalue())
            if load_error:
                st.sidebar.error(load_error)
            else:
                st.sidebar.success(f"✅ Loaded {len(raw)} rows")
                columns = raw.columns.tolist()
                date_col = st.sidebar.selectbox("Select date column:", options=columns)
                value_col = st.sidebar.selectbox("Select value column:", options=columns,
                                                 index=min(1, len(columns) - 1))

    else:  # Sample Dataset
        if SAMPLE_DATA_AVAILABLE:
            dataset_name = st.sidebar.selectbox(
                "Select dataset:",
                options=list(DATASETS.keys()),
                help="Pre-loaded example datasets"
            )
            raw, metadata = load_sample_cached(dataset_name)
            st.sidebar.success(f"✅ Loaded {len(raw)} rows")
            st.sidebar.info(f"📝 {metadata['description']}")
        else:
            st.sidebar.error("Sample data module not available")

    if raw is None:
        show_getting_started()
        show_about()
        return

    # Frequency: detected from the dates, preselected, and shown to the user
    detected_freq, how = detect_frequency_cached(raw, date_col)
    default_freq = metadata.get('freq') or detected_freq or 'MS'
    freq_options = dict(FREQUENCY_OPTIONS)
    if default_freq not in freq_options.values():
        freq_options[f"Detected ({default_freq})"] = default_freq
    freq_values = list(freq_options.values())
    if detected_freq:
        st.sidebar.caption(f"Detected frequency: **{freq_label(detected_freq)}** ({how}).")
    else:
        st.sidebar.warning(f"Could not detect the frequency ({how}). Pick it below.")

    freq_choice = st.sidebar.selectbox(
        "Frequency:",
        options=list(freq_options.keys()),
        index=freq_values.index(default_freq),
        help="Preselected from the dates. Lags, season length and calendar features follow it."
    )
    freq = freq_options[freq_choice]

    default_season = metadata.get('season_length') if metadata.get('freq') == freq else None
    default_season = default_season or suggest_season_length(freq)
    season_length = int(st.sidebar.number_input(
        "Season length:",
        min_value=1,
        max_value=400,
        value=int(default_season),
        help="Periods in one season: 12 for monthly, 7 for daily (weekly pattern), 52 for weekly, 24 for hourly"
    ))

    fill_label = st.sidebar.selectbox(
        "Fill missing periods with:",
        options=list(FILL_METHODS.keys()),
        help="Gaps in the dates and missing values are filled. Both options use only past values, "
             "so nothing from the test period leaks into training."
    )
    fill_method = FILL_METHODS[fill_label]

    data, messages = prepare_data_cached(raw, date_col, value_col, freq, fill_method)
    if data is None:
        st.header("📊 Data Overview")
        show_messages(messages)
        show_about()
        return

    # Module Selection
    st.sidebar.subheader("2. Forecasting Module")
    available_modules = []
    if STATSFORECAST_AVAILABLE:
        available_modules.append("StatsForecast")
    if MLFORECAST_AVAILABLE:
        available_modules.append("MLForecast")
    if NEURALFORECAST_AVAILABLE:
        available_modules.append("NeuralForecast")

    if not available_modules:
        st.error("No forecasting modules available. Please install required packages.")
        return

    module_type = st.sidebar.radio(
        "Select module:",
        options=available_modules,
        help="StatsForecast=Statistical, MLForecast=ML, NeuralForecast=DL"
    )

    # Model Selection
    st.sidebar.subheader("3. Model Selection")
    if module_type == "StatsForecast":
        model_type = st.sidebar.selectbox("Select model:", STATSFORECAST_MODELS)
    elif module_type == "MLForecast":
        model_type = st.sidebar.selectbox("Select model:", MLFORECAST_MODELS)
    else:  # NeuralForecast
        model_type = st.sidebar.selectbox("Select model:", NEURALFORECAST_MODELS)

    # Strategy Selection
    st.sidebar.subheader("4. Forecasting Strategy")
    strategy = st.sidebar.radio(
        "Select strategy:",
        [
            "One-step forecast",
            "Multi-step recursive",
            "Multi-output direct"
        ],
        help="One-step: each test period forecast from the real data before it (cross_validation, h=1). Recursive: one-step model fed its own forecasts. Direct: the whole horizon at once (multi-output)."
    )

    # Show warning for StatsForecast + Multi-output
    if module_type == "StatsForecast" and strategy == "Multi-output direct":
        st.sidebar.warning("⚠️ Multi-output is NOT supported for StatsForecast models")

    # Parameters
    st.sidebar.subheader("5. Parameters")

    # Forecast horizon = test set size
    max_horizon = min(len(data) // 2, len(data) - season_length - 1)
    if max_horizon < 1:
        st.error(check_enough_rows(len(data), 1, season_length))
        show_about()
        return
    default_horizon = metadata.get('recommended_horizon') if metadata.get('freq') == freq else None
    default_horizon = min(default_horizon or suggest_horizon(freq), max_horizon)
    horizon = int(st.sidebar.number_input(
        "Forecast horizon (h) = test set size:",
        min_value=1,
        max_value=int(max_horizon),
        value=int(default_horizon),
        help="The test set is the last h periods, for every strategy."
    ))
    problem = check_enough_rows(len(data), horizon, season_length)
    if problem:
        st.error(problem)
        show_about()
        return

    train_df, test_df = train_test_split_ts(data, test_size=horizon)
    st.sidebar.info(f"Train: {len(train_df)} | Test: the last {len(test_df)} periods")
    st.sidebar.caption("All three strategies are scored on the same h test periods. One-step uses the "
                       "real value before each test date; recursive and direct forecast all h from the "
                       "end of training.")

    # Module-specific parameters
    model_params = {}
    settings = {
        'data': data_fingerprint(data), 'freq': freq, 'season_length': season_length,
        'fill': fill_method, 'module': module_type, 'model': model_type,
        'strategy': strategy, 'horizon': horizon,
    }
    params = {
        'freq': freq,
        'season_length': season_length,
        'horizon': horizon,
    }

    if module_type == "MLForecast":
        with st.sidebar.expander("ML-Specific Parameters", expanded=True):
            lag_default = ",".join(str(l) for l in default_lags(season_length))
            lags_input = st.text_input(
                "Lags (comma-separated):",
                value=lag_default,
                help="Default: the last 3 periods plus one season back"
            )
            try:
                lags = sorted({int(x) for x in lags_input.split(',') if x.strip()})
                if not lags or min(lags) < 1:
                    raise ValueError
            except ValueError:
                st.error(f"Lags must be positive whole numbers, like 1,2,3,12. Using {lag_default}.")
                lags = default_lags(season_length)
            if max(lags) > len(train_df) // 2:
                st.warning(f"The largest lag ({max(lags)}) is close to the training size "
                           f"({len(train_df)} rows): few rows are left to train on.")

            feat_default = ",".join(default_date_features(freq))
            feats_input = st.text_input(
                "Date features (comma-separated, blank for none):",
                value=feat_default,
                help=f"Calendar features from the dates. Allowed: {', '.join(DATE_FEATURES)}. "
                     "They enter as integers: good for trees, weak for linear regression."
            )
            date_features = [f.strip() for f in feats_input.split(',') if f.strip()]
            unknown = [f for f in date_features if f not in DATE_FEATURES]
            if unknown:
                st.error(f"Unknown date features ignored: {', '.join(unknown)}")
                date_features = [f for f in date_features if f in DATE_FEATURES]
        params['lags'] = lags
        params['date_features'] = date_features
        settings.update(lags=tuple(lags), date_features=tuple(date_features))

    elif module_type == "NeuralForecast":
        with st.sidebar.expander("Neural-Specific Parameters", expanded=True):
            input_size = st.number_input(
                "Input size (lookback window):",
                min_value=1,
                max_value=min(100, len(train_df)),
                value=min(max(season_length, 12), 100, len(train_df) // 2),
                help="Number of past observations to use"
            )

            hidden_size = st.number_input(
                "Hidden size:",
                min_value=4,
                max_value=128,
                value=16,
                help="Size of hidden layers"
            )

            max_steps = st.number_input(
                "Max training steps:",
                min_value=10,
                max_value=1000,
                value=100,
                help="Number of training steps (batches)"
            )

            random_seed = st.number_input(
                "Random seed:",
                min_value=0,
                max_value=100000,
                value=42,
                help="Networks give different results with different seeds. Try 2 or 3 seeds before "
                     "you trust a small difference."
            )

            model_params = {
                'hidden_size': int(hidden_size),          # MLP
                'encoder_hidden_size': int(hidden_size),  # RNN, LSTM, GRU
                'max_steps': int(max_steps),
                'random_seed': int(random_seed),
            }
        params['input_size'] = int(input_size)
        settings.update(input_size=int(input_size), hidden_size=int(hidden_size),
                        max_steps=int(max_steps), random_seed=int(random_seed))

    params['model_params'] = model_params

    show_about()

    # Main area - Data Preview
    st.header("📊 Data Overview")
    with st.expander("Data checks", expanded=any(level != 'info' for level, _ in messages)):
        show_messages(messages)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Data Summary")
        st.write(f"**Total observations:** {len(data)}")
        st.write(f"**Date range:** {data['ds'].min().date()} to {data['ds'].max().date()}")
        st.write(f"**Frequency:** {freq_label(freq)}, season length {season_length}")
        st.write(f"**Value range:** {data['y'].min():.2f} to {data['y'].max():.2f}")
        st.write(f"**Mean:** {data['y'].mean():.2f}")
        st.write(f"**Std Dev:** {data['y'].std():.2f}")

    with col2:
        st.subheader("Train/Test Split")
        st.write(f"**Training set:** {len(train_df)} observations")
        st.write(f"**Test set:** the last {len(test_df)} observations (h = {horizon})")

    # Plot time series
    st.subheader("Time Series Plot")
    fig = plot_time_series(data)
    st.plotly_chart(fig, width='stretch')

    # Show data table
    with st.expander("View Data Table"):
        col_left, col_right = st.columns(2)
        with col_left:
            st.write("**First 10 rows:**")
            st.dataframe(data.head(10))
        with col_right:
            st.write("**Last 10 rows:**")
            st.dataframe(data.tail(10))

    # Run Forecast Button
    st.header("🚀 Run Forecast")

    if st.button("Run Forecast", type="primary", width='stretch'):
        with st.spinner(f"Running {strategy} with {module_type} - {model_type}..."):
            results = run_forecast(
                module_type=module_type,
                model_type=model_type,
                strategy=strategy,
                train_df=train_df,
                test_df=test_df,
                params=params
            )

            if results is not None:
                aligned = align_with_actuals(results['forecasts'], test_df)
                bench_results, bench_note = run_benchmark(strategy, train_df, test_df, params)
                bench_aligned = (align_with_actuals(bench_results['forecasts'], test_df)
                                 if bench_results is not None else None)
                st.session_state.forecast_results = {
                    'forecasts': aligned,
                    'metrics': score_forecast(aligned, train_df, season_length),
                    'benchmark': bench_aligned,
                    'benchmark_metrics': (score_forecast(bench_aligned, train_df, season_length)
                                          if bench_aligned is not None else None),
                    'benchmark_note': bench_note,
                    'settings': settings,
                }
                st.success("✅ Forecast completed successfully!")

    # Display Results
    stored = st.session_state.forecast_results
    if stored is not None:
        s = stored['settings']
        st.header("📈 Forecast Results")

        changed = [SETTING_LABELS.get(k, k) for k in sorted(set(s) | set(settings))
                   if s.get(k) != settings.get(k)]
        if changed:
            st.warning(f"These results come from different settings (changed since: {', '.join(changed)}). "
                       f"Click Run Forecast to update them.")

        forecasts = stored['forecasts']
        metrics = stored['metrics']
        n_missing = int(forecasts['y_true'].isna().sum())
        if n_missing:
            st.warning(f"{n_missing} forecast dates have no actual value in the test set, so they are not "
                       f"scored. Check the frequency.")

        st.caption(f"{s['module']} - {s['model']} ({s['strategy']}), scored on the last {s['horizon']} "
                   f"periods. Benchmark: Seasonal Naive (season length {s['season_length']}) on the same split.")

        # Metrics
        st.subheader("Performance Metrics")
        display_metrics(metrics, stored['benchmark_metrics'])
        if stored['benchmark_metrics'] is not None:
            bm = stored['benchmark_metrics']
            st.caption("Delta = model minus Seasonal Naive. Green means the model has the smaller error.")
            table = pd.DataFrame(
                [{k: metrics[k] for k in ('mae', 'rmse', 'mape', 'mase')},
                 {k: bm[k] for k in ('mae', 'rmse', 'mape', 'mase')}],
                index=[f"{s['model']} ({s['module']})", "Seasonal Naive (benchmark)"]
            ).rename(columns={'mae': 'MAE', 'rmse': 'RMSE', 'mape': 'MAPE (%)', 'mase': 'MASE'})
            st.dataframe(table.style.format("{:.4f}"))
            if np.isfinite(metrics['mae']) and np.isfinite(bm['mae']):
                if metrics['mae'] < bm['mae']:
                    st.write("The model beats the Seasonal Naive benchmark on MAE in this split. "
                             "One split is one draw: back-test several windows before you trust it.")
                else:
                    st.write("The model does **not** beat the Seasonal Naive benchmark on MAE in this split.")
        else:
            st.info(f"No benchmark for this run. {stored['benchmark_note'] or ''}")

        # Forecast Plot
        st.subheader("Forecast vs Actual")
        fig_forecast = plot_forecast_results(
            forecasts,
            stored['benchmark'],
            title=f"{s['module']} - {s['model']} ({s['strategy']})"
        )
        st.plotly_chart(fig_forecast, width='stretch')

        # Results table
        table = forecasts.copy()
        if stored['benchmark'] is not None:
            table = table.merge(stored['benchmark'][['ds', 'y_pred']].rename(
                columns={'y_pred': 'y_pred_seasonal_naive'}), on='ds', how='left')
        with st.expander("View Forecast Table"):
            st.dataframe(table)

        # Download results
        st.subheader("💾 Download Results")
        st.download_button(
            label="Download Forecast CSV",
            data=table.to_csv(index=False),
            file_name=f"forecast_{s['module']}_{s['model']}_{s['strategy'].replace(' ', '_')}.csv",
            mime="text/csv",
            width='stretch'
        )


def show_about():
    """Short help in the sidebar, always visible."""
    with st.sidebar.expander("About this template"):
        st.markdown("""
        One model, one split, one Seasonal Naive benchmark per run.

        For the final project you add several models per run and **rolling back-tests**.
        Start from `full_pipeline/backtest.py`: it runs StatsForecast, MLForecast and
        NeuralForecast on the same windows, adds the benchmarks, and scores every window
        (MAE, RMSE, MAPE, MASE) into a leaderboard with the spread across windows.
        Read "Common pitfalls" in the README first.
        """)


def show_getting_started():
    """Instructions shown before data is loaded."""
    st.info("👈 Please load data from the sidebar to get started")

    st.markdown("""
    ### Getting Started

    1. **Choose a data source:**
       - Upload your own CSV file with a date column and a value column
       - Or select a pre-loaded sample dataset

    2. **Check the data settings:** the frequency is detected from the dates and preselected,
       with a matching season length. Gaps are filled with the last observed value.

    3. **Configure forecasting:**
       - Select forecasting module (Statistical, ML, or Neural)
       - Choose a specific model
       - Pick a forecasting strategy and the horizon h (the test set is the last h periods)

    4. **Run forecast and analyze results:**
       - MAE, RMSE, MAPE and MASE, next to a Seasonal Naive benchmark on the same split
       - Forecast vs actual plot
       - Download results as CSV

    ### Forecasting Strategies

    - **One-step forecast**: each test period is forecast from the real values before it
      (`cross_validation` with h=1; the model is trained once). The easiest test, not a real deployment.
    - **Multi-step recursive**: a one-step model fed its own forecasts until the horizon is covered.
    - **Multi-output direct**: the whole horizon at once, from real data only. MLForecast trains one
      model per step (`max_horizon`); NeuralForecast trains one network with one output per step.

    ### Module Capabilities

    | Module | One-step | Recursive | Direct |
    |--------|----------|-----------|--------|
    | StatsForecast | ✅ | ✅ | ❌ |
    | MLForecast | ✅ | ✅ | ✅ |
    | NeuralForecast | ✅ | ✅ | ✅ |
    """)


if __name__ == "__main__":
    main()
