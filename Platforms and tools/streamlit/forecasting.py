"""
Forecasting core for the Track 1 template. No Streamlit code lives here, so every
function can be tested or reused in a notebook.

The pipeline, in order:
    prepare_series   CSV columns -> one regular, evenly spaced series (gaps found, not hidden)
    split_holdout    the last `horizon` periods are the test set, everything before is training
    run_models       fit every selected model on the training data, forecast the test periods
    score            RMSE, MAE, MAPE and MASE on the observed test values, one row per model
    forecast_future  refit the models on all the data and forecast past the last date

Two rules hold everywhere:
    1. Nothing after the forecast origin is used to build a forecast. Missing values are
       forward filled (that only uses the past), and features are built from lagged values.
    2. Every model is scored on the same test periods against the same benchmarks
       (naive and seasonal naive), so the comparison is apples to apples.

Author: Prof. Pedram Jahangiry
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Period frequency -> (label, default season length)
FREQUENCIES = {
    "D": ("Daily", 7),
    "W": ("Weekly", 52),
    "M": ("Monthly", 12),
    "Q": ("Quarterly", 4),
    "Y": ("Yearly", 1),
}

BENCHMARKS = ("Naive", "Seasonal naive")
MODELS = ("Naive", "Seasonal naive", "Holt-Winters", "Random forest")


class DataError(ValueError):
    """A problem with the user's data, with a message that says how to fix it."""


def _n(count: int, word: str) -> str:
    """'1 row', '3 rows'."""
    return f"{count} {word}{'' if count == 1 else 's'}"


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------

def guess_date_column(df: pd.DataFrame) -> str | None:
    """The first column where most values parse as dates (works for unnamed index columns too)."""
    for col in df.columns:
        values = df[col].dropna().astype(str).head(50)
        if values.empty or values.str.fullmatch(r"-?\d+(\.\d+)?").all():
            continue  # plain numbers are not dates
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9:
            return col
    return None


def numeric_columns(df: pd.DataFrame, exclude: str | None = None) -> list[str]:
    """Columns where most values convert to numbers."""
    cols = []
    for col in df.columns:
        if col == exclude:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() >= max(3, 0.8 * df[col].notna().sum()):
            cols.append(col)
    return cols


def infer_frequency(dates: pd.Series) -> str:
    """Detect D, W, M, Q or Y from the typical gap between consecutive dates."""
    unique = pd.Series(pd.to_datetime(dates).dropna().unique()).sort_values()
    if len(unique) < 3:
        raise DataError("Need at least three distinct dates to detect the frequency.")
    days = unique.diff().dt.days.dropna().median()
    if days <= 1.5:
        return "D"
    if days <= 10:
        return "W"
    if days <= 45:
        return "M"
    if days <= 135:
        return "Q"
    return "Y"


@dataclass
class PreparedSeries:
    observed: pd.Series          # the target on a regular grid, NaN where a period is missing
    filled: pd.Series            # forward filled copy used to fit models
    freq: str                    # D, W, M, Q or Y
    notes: list[str] = field(default_factory=list)

    @property
    def season_length(self) -> int:
        return FREQUENCIES[self.freq][1]


def prepare_series(df: pd.DataFrame, date_col: str, target_col: str, freq: str | None = None) -> PreparedSeries:
    """
    Turn two columns into a clean, evenly spaced series.

    - Dates that don't parse are dropped (and counted).
    - Text or symbols in the target ('$1,200', 'n/a') become missing values.
    - Several rows in the same period are averaged.
    - Missing periods are added back, so a gap is visible instead of silently closing up.
    - Missing values are forward filled for model fitting only. Scoring uses observed values.
    """
    notes: list[str] = []
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    if dates.notna().sum() == 0:
        raise DataError(f"No dates could be read from '{date_col}'. Pick the column that holds dates.")
    raw = df[target_col]
    if raw.dtype == object:
        raw = raw.astype(str).str.replace(r"[,$%\s]", "", regex=True)
    values = pd.to_numeric(raw, errors="coerce")
    if values.notna().sum() == 0:
        raise DataError(f"'{target_col}' has no numeric values. Pick a numeric column to forecast.")
    unreadable = int((values.isna() & df[target_col].notna()).sum())
    if unreadable:
        notes.append(f"Treated {_n(unreadable, 'value')} in '{target_col}' as missing because they are not numbers.")

    bad_dates = int(dates.isna().sum())
    if bad_dates:
        notes.append(f"Dropped {_n(bad_dates, 'row')} whose date could not be read.")
    frame = pd.DataFrame({"date": dates, "y": values}).dropna(subset=["date"])

    freq = freq or infer_frequency(frame["date"])
    frame["period"] = frame["date"].dt.to_period(freq)
    duplicates = int(frame["period"].duplicated().sum())
    if duplicates:
        notes.append(f"Averaged {_n(duplicates, 'extra row')} that fell in an already used {FREQUENCIES[freq][0].lower()} period.")
    series = frame.groupby("period")["y"].mean()

    full_index = pd.period_range(series.index.min(), series.index.max(), freq=freq)
    observed = series.reindex(full_index)
    observed = observed.loc[observed.first_valid_index():observed.last_valid_index()]
    added = len(full_index) - len(series)
    if added:
        notes.append(f"Added {_n(added, 'missing period')} so the series is evenly spaced.")
    missing = int(observed.isna().sum())
    if missing:
        notes.append(f"{_n(missing, 'period')} without a value: models see the last known value (forward fill), "
                     f"and scores skip these periods.")
    observed.name = target_col
    return PreparedSeries(observed=observed, filled=observed.ffill(), freq=freq, notes=notes)


def split_holdout(series: pd.Series, horizon: int, min_train: int) -> tuple[pd.Series, pd.Series]:
    """The last `horizon` periods are the test set. Never shuffled."""
    if horizon < 1:
        raise DataError("The horizon must be at least 1.")
    if len(series) - horizon < min_train:
        raise DataError(f"Only {len(series)} periods: with a horizon of {horizon} that leaves "
                        f"{len(series) - horizon} for training, and these settings need at least {min_train}. "
                        f"Shorten the horizon or use more history.")
    return series.iloc[:-horizon], series.iloc[-horizon:]


def min_train_length(season_length: int) -> int:
    """Two full seasons for Holt-Winters, and never fewer than 12 periods."""
    return max(12, 2 * season_length)


# ---------------------------------------------------------------------------
# 2. Models. Each takes the training series and returns `horizon` forecasts.
# ---------------------------------------------------------------------------

def naive(train: pd.Series, horizon: int, **_) -> np.ndarray:
    """Tomorrow looks like today: repeat the last value."""
    return np.repeat(train.iloc[-1], horizon)


def seasonal_naive(train: pd.Series, horizon: int, season_length: int = 1, **_) -> np.ndarray:
    """Repeat the last full season. With no seasonality this is the naive forecast."""
    m = max(1, season_length)
    if len(train) < m:
        return naive(train, horizon)
    last_season = train.iloc[-m:].to_numpy()
    return np.resize(last_season, horizon)


def holt_winters(train: pd.Series, horizon: int, season_length: int = 1,
                 seasonal: str | None = "add", damped: bool = True, **_) -> np.ndarray:
    """Exponential smoothing with an additive trend and optional seasonality (statsmodels)."""
    use_season = seasonal if season_length > 1 and len(train) >= 2 * season_length else None
    if use_season == "mul" and (train <= 0).any():
        use_season = "add"  # multiplicative seasonality needs strictly positive data
    with warnings.catch_warnings():  # convergence chatter on short or flat series
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train.to_numpy(dtype=float), trend="add", damped_trend=damped,
            seasonal=use_season, seasonal_periods=season_length if use_season else None,
            initialization_method="estimated",
        ).fit()
    return np.asarray(fit.forecast(horizon))


def _features(history: list[float], periods: pd.PeriodIndex, i: int, lags: list[int],
              season_length: int) -> list[float]:
    """Features for predicting position i, built only from values before i."""
    row = [history[i - lag] for lag in lags]
    window = history[max(0, i - max(season_length, 3)):i]
    row.append(float(np.mean(window)))
    period = periods[i]
    if season_length == 12:
        row.append(period.month)
    elif season_length == 4:
        row.append(period.quarter)
    elif season_length == 7:
        row.append(period.dayofweek)
    return row


def random_forest(train: pd.Series, horizon: int, season_length: int = 1, n_lags: int = 3,
                  difference: bool = True, n_estimators: int = 300, **_) -> np.ndarray:
    """
    Random forest on features we build ourselves: recent lags, the value one season ago,
    a rolling mean of the previous season, and a calendar feature (month, quarter or weekday).

    Trees can't predict values outside the range they were trained on, so a trending series
    flattens out. With difference=True the model learns the period-to-period change instead,
    and the forecast is added back onto the last value.

    The forecast is recursive: each prediction is fed back in as the next step's lag 1.
    """
    values = train.to_numpy(dtype=float)
    target = np.diff(values) if difference else values
    lags = list(range(1, n_lags + 1))
    if season_length > n_lags:
        lags.append(season_length)
    start = max(lags + [max(season_length, 3)])
    if len(target) - start < 10:
        raise DataError("Not enough training data for the random forest's lags. Use more history or fewer lags.")

    future_index = pd.period_range(train.index[-1] + 1, periods=horizon, freq=train.index.freq)
    periods = (train.index[1:] if difference else train.index).append(future_index)
    history = list(target)
    X = [_features(history, periods, i, lags, season_length) for i in range(start, len(history))]
    y = history[start:]
    model = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X, y)

    for _ in range(horizon):
        i = len(history)
        history.append(float(model.predict([_features(history, periods, i, lags, season_length)])[0]))
    steps = np.array(history[-horizon:])
    return values[-1] + np.cumsum(steps) if difference else steps


MODEL_FUNCTIONS = {
    "Naive": naive,
    "Seasonal naive": seasonal_naive,
    "Holt-Winters": holt_winters,
    "Random forest": random_forest,
}


def run_models(train: pd.Series, horizon: int, models: list[str], season_length: int,
               settings: dict[str, dict] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Fit each model on `train` and forecast the next `horizon` periods.
    The benchmarks always run, so there is always something to beat.
    Returns (forecasts with one column per model, {model: error message} for models that failed).
    """
    settings = settings or {}
    index = pd.period_range(train.index[-1] + 1, periods=horizon, freq=train.index.freq)
    forecasts, errors = {}, {}
    for name in dict.fromkeys([*BENCHMARKS, *models]):  # benchmarks first, no duplicates
        try:
            forecasts[name] = MODEL_FUNCTIONS[name](train, horizon, season_length=season_length,
                                                    **settings.get(name, {}))
        except Exception as exc:  # one failing model shouldn't take down the others
            errors[name] = str(exc)
    return pd.DataFrame(forecasts, index=index), errors


# ---------------------------------------------------------------------------
# 3. Scoring
# ---------------------------------------------------------------------------

def score(actual: pd.Series, forecasts: pd.DataFrame, train: pd.Series, season_length: int) -> pd.DataFrame:
    """
    One row per model, on the test periods that have an observed value.

    MAPE skips zero actuals (it divides by them). MASE divides the MAE by the in-sample
    error of a seasonal naive forecast on the training data: below 1 beats that benchmark,
    and it works when the data has zeros. The table is sorted by MASE.
    """
    observed = actual.notna()
    y = actual[observed].to_numpy(dtype=float)
    nonzero = ~np.isclose(y, 0)
    m = season_length if len(train) > season_length else 1
    history = train.to_numpy(dtype=float)
    scale = np.mean(np.abs(history[m:] - history[:-m]))  # in-sample seasonal naive error
    rows = []
    for name in forecasts:
        err = forecasts.loc[observed, name].to_numpy(dtype=float) - y
        mae = np.mean(np.abs(err))
        rows.append({
            "Model": name,
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE": mae,
            "MAPE (%)": 100 * np.mean(np.abs(err[nonzero] / y[nonzero])) if nonzero.any() else np.nan,
            "MASE": mae / scale if scale > 0 else np.nan,
        })
    table = pd.DataFrame(rows).sort_values("MASE", na_position="last").reset_index(drop=True)
    best_benchmark = table.loc[table["Model"].isin(BENCHMARKS), "MASE"].min()
    table["Beats both benchmarks"] = np.where(table["Model"].isin(BENCHMARKS), "",
                                             np.where(table["MASE"] < best_benchmark, "yes", "no"))
    return table


def scoring_notes(actual: pd.Series) -> list[str]:
    notes = []
    missing = int(actual.isna().sum())
    zeros = int(np.isclose(actual.dropna(), 0).sum())
    if missing:
        notes.append(f"{_n(missing, 'test period')} without an observed value are not scored.")
    if zeros:
        notes.append(f"MAPE skips {_n(zeros, 'test period')} where the actual value is zero. Use MASE to compare.")
    return notes


# ---------------------------------------------------------------------------
# 4. Forecasting past the data
# ---------------------------------------------------------------------------

def forecast_future(series: pd.Series, horizon: int, models: list[str], season_length: int,
                    settings: dict[str, dict] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Refit each model on all the data (the test periods included) and forecast past the last date."""
    return run_models(series, horizon, models, season_length, settings)
