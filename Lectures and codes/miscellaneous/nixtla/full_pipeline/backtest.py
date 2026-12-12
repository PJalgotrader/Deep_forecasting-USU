"""
backtest.py
Rolling back-test for StatsForecast, MLForecast and NeuralForecast on the SAME windows.

One shared building block for the final project. Every model, from every library, is scored
on the same cutoffs (same h, n_windows and step_size), next to two benchmarks (SeasonalNaive
and Naive), and the output records how each model was trained (refit each window or trained
once) so a leaderboard can show it.

1. rolling_backtest(df, models_by_library, h, n_windows, ...)
       -> one long DataFrame [unique_id, ds, cutoff, y, model, library, yhat, training, strategy]
2. score_backtest(cv, df, season_length)
       -> MAE, RMSE, MAPE, MASE for every model in every window (utilsforecast.evaluate)
3. make_leaderboard(scores, sort_by='mase')
       -> one row per model: the mean across windows and the std across windows

Three things this module handles for you (read them before you change it):

(a) NeuralForecast.cross_validation(refit=True) does NOT train from scratch. It calls fit()
    again on the same network, which continues from the previous window's weights (a warm
    start). Here, refit=True for neural models builds a fresh copy of each network for every
    window and trains it from scratch on the data up to that cutoff.
(b) SeasonalNaive and Naive are always added. A model that cannot beat the harder of the two
    is not useful.
(c) Each row says how the model was trained ('training') and how it reaches h steps
    ('strategy'). If you mix refit rules or strategies, the leaderboard shows it.

Leakage: the libraries only train on data up to each cutoff, but anything you do to `df`
BEFORE calling rolling_backtest (scaling, log, differencing, filling with interpolation) uses
the whole series. Pass the raw series (forward fill is fine: it only uses past values) and put
transforms inside the models: target_transforms in MLForecast, scaler_type in NeuralForecast.

Author: Dr. Pedram Jahangiry, Deep Forecasting course
Docs: https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/crossvalidation.html
      https://nixtlaverse.nixtla.io/utilsforecast/evaluation.html
"""

import copy
import warnings
from functools import partial
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive
from mlforecast import MLForecast
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mape, mase, rmse
import utilsforecast.processing as ufp

from df_mlforecast import default_date_features, default_lags

# Benchmarks added to every back-test
BENCHMARK_MODELS = ('SeasonalNaive', 'Naive')

# Accepted spellings of the three libraries in models_by_library
_LIBRARY_KEYS = {
    'statsforecast': 'statsforecast', 'stats': 'statsforecast', 'sf': 'statsforecast',
    'mlforecast': 'mlforecast', 'ml': 'mlforecast', 'mlf': 'mlforecast',
    'neuralforecast': 'neuralforecast', 'neural': 'neuralforecast', 'nf': 'neuralforecast',
}

_KEYS = ['unique_id', 'ds', 'cutoff', 'y']


def _refit_for(refit: Union[bool, Dict[str, bool]], library: str) -> bool:
    """refit can be one bool for all libraries or a dict like {'neuralforecast': False}."""
    if isinstance(refit, dict):
        value = refit.get(library, False)
    else:
        value = refit
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("refit must be True or False here (refit every n windows is not supported, "
                         "so the 'training' label stays honest).")
    return bool(value)


def _to_long(cv: pd.DataFrame, library: str, training: Dict[str, str],
             strategy: Dict[str, str]) -> pd.DataFrame:
    """Turn a wide cross_validation result into long rows: one row per model per date."""
    cv = cv.reset_index(drop=True) if 'unique_id' in cv.columns else cv.reset_index()
    model_cols = [c for c in cv.columns if c not in _KEYS]
    long = cv.melt(id_vars=_KEYS, value_vars=model_cols, var_name='model', value_name='yhat')
    long['library'] = library
    long['training'] = long['model'].map(training)
    long['strategy'] = long['model'].map(strategy)
    return long


def _run_statsforecast(df, models, h, n_windows, step_size, refit, freq):
    """One StatsForecast run per model, so each model gets its own 'training' label."""
    parts = []
    for model in models:
        name = str(model)
        sf = StatsForecast(models=[model], freq=freq)
        label = 'refit each window' if refit else 'trained once (forward)'
        try:
            cv = sf.cross_validation(df=df, h=h, n_windows=n_windows, step_size=step_size, refit=refit)
        except ValueError as e:
            # refit=False needs the model's forward method; a few models (RandomWalkWithDrift) have none
            if refit or 'forward' not in str(e):
                raise
            warnings.warn(f"{name} has no forward method, so it is refit every window. "
                          f"The leaderboard labels it that way.")
            cv = sf.cross_validation(df=df, h=h, n_windows=n_windows, step_size=step_size, refit=True)
            label = 'refit each window (no forward method)'
        parts.append(_to_long(cv, 'statsforecast', {name: label}, {name: 'recursive'}))
    return pd.concat(parts, ignore_index=True)


def _run_mlforecast(df, models, h, n_windows, step_size, refit, freq, season_length,
                    mlforecast_kwargs, ml_direct):
    """One MLForecast run with all ML models (they share the same lag features)."""
    cfg = {'lags': default_lags(season_length), 'date_features': default_date_features(freq)}
    cfg.update(mlforecast_kwargs or {})
    mlf = MLForecast(models=models, freq=freq, **cfg)
    cv = mlf.cross_validation(df=df, n_windows=n_windows, h=h, step_size=step_size, refit=refit,
                              max_horizon=h if ml_direct else None)
    names = [c for c in cv.columns if c not in _KEYS]
    label = 'refit each window' if refit else 'trained once'
    strat = f'direct ({h} models)' if ml_direct else 'recursive'
    return _to_long(cv, 'mlforecast', {n: label for n in names}, {n: strat for n in names})


def _run_neuralforecast(df, models, h, n_windows, step_size, refit, freq):
    """
    NeuralForecast on the same windows.

    refit=False: NeuralForecast.cross_validation(refit=False). The networks are trained once on
        the data up to the first cutoff and then predict every window from the real values.
    refit=True: NOT NeuralForecast.cross_validation(refit=True), which warm-starts each window
        from the previous window's weights. Instead, for every window a fresh deep copy of each
        (untrained) network is trained from scratch on the data up to that cutoff.
    """
    from neuralforecast import NeuralForecast

    for m in models:
        if getattr(m, 'h', h) != h:
            raise ValueError(f"Neural model {m} has h={m.h}, but the back-test uses h={h}. "
                             f"Build every network with h={h}.")
    strategy = {}
    for m in models:
        strategy[str(m)] = 'recursive' if getattr(m, 'recurrent', False) else f'direct ({h} outputs)'

    if not refit:
        nf = NeuralForecast(models=[copy.deepcopy(m) for m in models], freq=freq)
        cv = nf.cross_validation(df=df, n_windows=n_windows, step_size=step_size, refit=False)
        cv = cv[[c for c in cv.columns if c in _KEYS or c in strategy]]
        return _to_long(cv, 'neuralforecast', {n: 'trained once' for n in strategy}, strategy)

    folds = []
    splits = ufp.backtest_splits(df, n_windows=n_windows, h=h, id_col='unique_id', time_col='ds',
                                 freq=freq, step_size=step_size)
    for cutoffs, train, test in splits:
        # A fresh, untrained copy for this window: no weights carried over from the last one
        nf = NeuralForecast(models=[copy.deepcopy(m) for m in models], freq=freq)
        nf.fit(df=train)
        preds = nf.predict()
        preds = preds.merge(cutoffs, on='unique_id', how='left')
        fold = preds.merge(test[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='left')
        folds.append(fold)
    cv = pd.concat(folds, ignore_index=True)
    cv = cv[[c for c in cv.columns if c in _KEYS or c in strategy]]
    return _to_long(cv, 'neuralforecast', {n: 'refit from scratch each window' for n in strategy}, strategy)


def rolling_backtest(
    df: pd.DataFrame,
    models_by_library: Dict[str, Any],
    h: int,
    n_windows: int,
    freq: str,
    season_length: int,
    step_size: Optional[int] = None,
    refit: Union[bool, Dict[str, bool]] = False,
    mlforecast_kwargs: Optional[Dict[str, Any]] = None,
    ml_direct: bool = False,
    add_benchmarks: bool = True,
) -> pd.DataFrame:
    """
    Back-test models from all three libraries on the same rolling windows.

    Window i ends at cutoff_i; the model forecasts the h periods after it. The last window ends
    at the last date of the series and the cutoffs are step_size periods apart. All three
    libraries get the same h, n_windows and step_size, and the function checks that they
    produced the same cutoffs.

    Parameters
    ----------
    df : pd.DataFrame
        Columns ds, y (and unique_id for several series; added as 'series_1' if missing).
        Evenly spaced, no missing y. All series must end on the same date.
    models_by_library : dict
        {'statsforecast': [AutoETS(season_length=12), ...],
         'mlforecast': {'lr': LinearRegression(), 'xgb': XGBRegressor()} (or a list),
         'neuralforecast': [MLP(h=12, input_size=24, ...), ...]}
        Neural models must be built with the same h. Names must be unique across libraries
        (use alias= in StatsForecast and NeuralForecast, dict keys in MLForecast).
    h : int
        Forecast horizon of every window.
    n_windows : int
        Number of windows. More windows give a steadier average and a real std.
    freq : str
        Pandas frequency of the series ('MS', 'D', 'W-MON', ...).
    season_length : int
        Season length for SeasonalNaive and the default ML lags.
    step_size : int, optional
        Periods between cutoffs. Default h (windows do not overlap). With step_size < h the
        windows overlap, their errors are correlated, and the std looks smaller than it is.
    refit : bool or dict, default False
        False: every model is trained once, on the data up to the first cutoff, and then
        predicts each window from the real values before it. True: every model is retrained
        on the data up to each cutoff (neural models from scratch: see the module docstring).
        A dict sets it per library, e.g. {'statsforecast': True, 'mlforecast': True,
        'neuralforecast': False}; the 'training' column then shows the difference.
    mlforecast_kwargs : dict, optional
        Passed to MLForecast(...): lags, lag_transforms, date_features, target_transforms.
        Default lags [1, 2, 3, season_length] and frequency-based date features.
    ml_direct : bool, default False
        False: MLForecast is recursive (one model, its forecasts fed back). True: direct,
        max_horizon=h (h models per algorithm).
    add_benchmarks : bool, default True
        Add SeasonalNaive(season_length) and Naive() unless you already passed them.

    Returns
    -------
    pd.DataFrame
        Long format: [unique_id, ds, cutoff, y, model, library, yhat, training, strategy].
        training: 'trained once', 'trained once (forward)', 'refit each window',
        'refit from scratch each window' or 'refit each window (no forward method)'.
    """
    df = df.copy()
    if 'unique_id' not in df.columns:
        df['unique_id'] = 'series_1'
    missing = {'ds', 'y'} - set(df.columns)
    if missing:
        raise ValueError(f"df needs the columns ds and y; missing: {sorted(missing)}")
    df = df[['unique_id', 'ds', 'y']]
    df['unique_id'] = df['unique_id'].astype(str)
    df['ds'] = pd.to_datetime(df['ds'])
    df['y'] = df['y'].astype(float)
    df = df.sort_values(['unique_id', 'ds']).reset_index(drop=True)
    if df['y'].isna().any():
        raise ValueError(f"y has {int(df['y'].isna().sum())} missing values. Fill them first "
                         f"(forward fill uses only past values).")
    if df.groupby('unique_id')['ds'].max().nunique() > 1:
        raise ValueError("All series must end on the same date, so every model gets the same cutoffs.")
    step_size = h if step_size is None else step_size

    libs: Dict[str, Any] = {}
    for key, value in models_by_library.items():
        lib = _LIBRARY_KEYS.get(key.lower())
        if lib is None:
            raise ValueError(f"Unknown library '{key}'. Use statsforecast, mlforecast or neuralforecast.")
        libs[lib] = value

    stats_models = list(libs.get('statsforecast', []))
    if add_benchmarks:
        have = {str(m) for m in stats_models}
        if 'SeasonalNaive' not in have:
            stats_models.append(SeasonalNaive(season_length=season_length))
        if 'Naive' not in have:
            stats_models.append(Naive())

    parts = []
    if stats_models:
        parts.append(_run_statsforecast(df, stats_models, h, n_windows, step_size,
                                        _refit_for(refit, 'statsforecast'), freq))
    if libs.get('mlforecast'):
        parts.append(_run_mlforecast(df, libs['mlforecast'], h, n_windows, step_size,
                                     _refit_for(refit, 'mlforecast'), freq, season_length,
                                     mlforecast_kwargs, ml_direct))
    if libs.get('neuralforecast'):
        parts.append(_run_neuralforecast(df, list(libs['neuralforecast']), h, n_windows, step_size,
                                         _refit_for(refit, 'neuralforecast'), freq))

    # Same windows for everyone, or the comparison is not apples to apples
    cutoff_sets = {p['library'].iloc[0]: tuple(sorted(p['cutoff'].unique())) for p in parts}
    if len(set(cutoff_sets.values())) > 1:
        raise RuntimeError(f"The libraries produced different cutoffs: {cutoff_sets}. "
                           f"Check that the series is evenly spaced at freq='{freq}'.")

    out = pd.concat(parts, ignore_index=True)
    owners = out.groupby('model')['library'].nunique()
    clashes = owners[owners > 1].index.tolist()
    if clashes:
        raise ValueError(f"Model names used in more than one library: {clashes}. Give them an alias.")
    cols = ['unique_id', 'ds', 'cutoff', 'y', 'model', 'library', 'yhat', 'training', 'strategy']
    return out[cols].sort_values(['model', 'unique_id', 'cutoff', 'ds']).reset_index(drop=True)


def score_backtest(cv: pd.DataFrame, df: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """
    Score every model in every window with utilsforecast.evaluate.

    Metrics: MAE, RMSE, MAPE (in percent, over the nonzero actuals only) and MASE. MASE divides
    the MAE by the in-sample MAE of a seasonal naive forecast on the training data up to each
    window's cutoff (never on the test part), so it is safe when actuals are zero and
    comparable across series. MASE below 1: better than the in-sample seasonal naive.

    Parameters
    ----------
    cv : pd.DataFrame
        Output of rolling_backtest.
    df : pd.DataFrame
        The series passed to rolling_backtest (ds, y and optionally unique_id).
    season_length : int
        Seasonality used by MASE.

    Returns
    -------
    pd.DataFrame
        Long format: [unique_id, cutoff, model, library, training, strategy, metric, value].
    """
    train = df.copy()
    if 'unique_id' not in train.columns:
        train['unique_id'] = 'series_1'
    train = train[['unique_id', 'ds', 'y']].astype({'unique_id': str})
    train['ds'] = pd.to_datetime(train['ds'])
    train = train.sort_values(['unique_id', 'ds']).reset_index(drop=True)

    wide = cv.pivot(index=['unique_id', 'ds', 'cutoff'], columns='model', values='yhat').reset_index()
    actuals = cv.drop_duplicates(['unique_id', 'ds', 'cutoff'])[['unique_id', 'ds', 'cutoff', 'y']]
    wide = wide.merge(actuals, on=['unique_id', 'ds', 'cutoff'], how='left')
    wide.columns.name = None
    models = sorted(cv['model'].unique())

    n_zero = int((wide['y'] == 0).sum())
    if n_zero:
        warnings.warn(f"MAPE skips {n_zero} forecast dates whose actual is 0. Use MASE to compare.")

    ev = evaluate(
        wide,
        metrics=[mae, rmse, mape, partial(mase, seasonality=season_length)],
        models=models,
        train_df=train,
    )
    scores = ev.melt(id_vars=['unique_id', 'cutoff', 'metric'], value_vars=models,
                     var_name='model', value_name='value')
    scores.loc[scores['metric'] == 'mape', 'value'] *= 100
    meta = cv.drop_duplicates('model')[['model', 'library', 'training', 'strategy']]
    scores = scores.merge(meta, on='model', how='left')
    return scores[['unique_id', 'cutoff', 'model', 'library', 'training', 'strategy', 'metric', 'value']]


def make_leaderboard(scores: pd.DataFrame, sort_by: str = 'mase') -> pd.DataFrame:
    """
    Average the per-window scores into a leaderboard.

    With several series, each window's score is first averaged over the series; then the mean
    and the std are taken across windows. A gap between two models that is smaller than their
    std is noise: say so in your report instead of crowning a winner.

    Parameters
    ----------
    scores : pd.DataFrame
        Output of score_backtest.
    sort_by : str, default 'mase'
        'mae', 'rmse', 'mape' or 'mase'.

    Returns
    -------
    pd.DataFrame
        One row per model: library, training, strategy, n_windows, then for each metric its mean
        and '<metric>_std', is_benchmark and beats_benchmark (better than the best of
        SeasonalNaive and Naive on sort_by).
    """
    per_window = (scores.groupby(['model', 'metric', 'cutoff'])['value'].mean().reset_index())
    stats = per_window.groupby(['model', 'metric'])['value'].agg(['mean', 'std']).reset_index()
    mean = stats.pivot(index='model', columns='metric', values='mean')
    std = stats.pivot(index='model', columns='metric', values='std').add_suffix('_std')
    metric_cols = []
    for m in ['mae', 'rmse', 'mape', 'mase']:
        if m in mean.columns:
            metric_cols += [m, f'{m}_std']
    board = mean.join(std)[metric_cols]
    board.columns.name = None

    meta = scores.drop_duplicates('model').set_index('model')[['library', 'training', 'strategy']]
    board = meta.join(board)
    board.insert(3, 'n_windows', per_window.groupby('model')['cutoff'].nunique())
    board['is_benchmark'] = board.index.isin(BENCHMARK_MODELS)
    if board['is_benchmark'].any():
        bar = board.loc[board['is_benchmark'], sort_by].min()
        board['beats_benchmark'] = (board[sort_by] < bar) & ~board['is_benchmark']
    board = board.sort_values(sort_by).reset_index().rename(columns={'index': 'model'})
    return board


if __name__ == "__main__":
    # Example: AirPassengers, 3 windows of 12 months, two stats models, one ML model, one MLP.
    #   python backtest.py            train once (refit=False)
    #   python backtest.py --refit    retrain every window (the MLP from scratch each time)
    import argparse
    from neuralforecast.models import MLP
    from neuralforecast.utils import AirPassengersDF
    from statsforecast.models import AutoARIMA, AutoETS
    from sklearn.linear_model import LinearRegression
    from mlforecast.target_transforms import Differences
    from df_neuralforecast import default_accelerator

    parser = argparse.ArgumentParser(description="Rolling back-test on AirPassengers")
    parser.add_argument('--refit', action='store_true', help="retrain every model at every window")
    parser.add_argument('--max-steps', type=int, default=100, help="training steps for the MLP")
    args = parser.parse_args()

    # AirPassengersDF has month-end dates, so freq='ME'
    air = AirPassengersDF.assign(unique_id='AirPassengers', y=lambda d: d['y'].astype(float))
    H, SEASON = 12, 12

    models = {
        'statsforecast': [AutoETS(season_length=SEASON), AutoARIMA(season_length=SEASON)],
        'mlforecast': {'LinearRegression': LinearRegression()},
        'neuralforecast': [MLP(h=H, input_size=2 * SEASON, max_steps=args.max_steps, random_seed=42,
                               accelerator=default_accelerator(), logger=False,
                               enable_progress_bar=False, enable_model_summary=False)],
    }
    cv = rolling_backtest(
        air, models, h=H, n_windows=3, step_size=H, freq='ME', season_length=SEASON,
        refit=args.refit,
        mlforecast_kwargs={'target_transforms': [Differences([1, SEASON])]},
    )
    print(f"Cutoffs: {[str(c.date()) for c in sorted(cv['cutoff'].unique())]}")
    scores = score_backtest(cv, air, season_length=SEASON)
    board = make_leaderboard(scores, sort_by='mase')
    with pd.option_context('display.width', 200, 'display.max_columns', 30,
                           'display.float_format', '{:.3f}'.format):
        print(board)
