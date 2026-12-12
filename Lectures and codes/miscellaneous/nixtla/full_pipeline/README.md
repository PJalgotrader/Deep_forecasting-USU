# Nixtla full pipeline: one step, multi-step and multi-output

**Nixtla documentation:** [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io) · [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast) · [MLForecast](https://nixtlaverse.nixtla.io/mlforecast) · [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast) · [utilsforecast](https://nixtlaverse.nixtla.io/utilsforecast)

Three Python modules that run any model from Nixtla's three forecasting libraries at the three forecast horizons
we use all semester. The Streamlit app one folder up (`../streamlit_app.py`) is built on them.

| File | Library | Models |
|---|---|---|
| `df_statsforecast.py` | StatsForecast (classical econometrics) | ARIMA, AutoARIMA, AutoETS, Naive, SeasonalNaive, RandomWalkWithDrift |
| `df_mlforecast.py` | MLForecast (machine learning) | LinearRegression, RandomForest, XGBoost, LightGBM, CatBoost |
| `df_neuralforecast.py` | NeuralForecast (deep learning) | MLP, RNN, LSTM, GRU, NBEATS, NHITS, TCN |
| `backtest.py` | all three, on the same windows | any of the above, plus Naive and SeasonalNaive as benchmarks |

All three modules score with the same metrics (MAE, RMSE, MAPE; MAPE skips actuals equal to 0). `backtest.py` and
the app add MASE. The fourth package, **utilsforecast**, holds the scorer and plots the other three share.

**Watch first:**

- [Nixtla in Python: StatsForecast, MLForecast, NeuralForecast at Three Horizons](https://youtu.be/TisaPDvNDG0):
  the walkthrough, every family at every horizon on the airline series.
- [Install Nixtla with uv: StatsForecast, MLForecast, NeuralForecast (2027 Setup)](https://youtu.be/OGGG62atn_4): the installation.
- [StatsForecast vs MLForecast vs NeuralForecast: Horizons Explained Visually](https://youtu.be/mArRpPLPaz8):
  the cheat sheet below, explained.
- The walkthrough's notebook: [`01_nixtla_three_horizons.ipynb`](https://github.com/PJalgotrader/advanced-timeseries-forecasting/blob/main/nixtla/01_nixtla_three_horizons.ipynb)
  (opens in Colab from its badge).

**One library at a time:** the module notebooks in [`../individual models`](../individual%20models) redo the course
modules with Nixtla: ETS (Module 3) and ARIMA (Module 4) with StatsForecast, machine learning with MLForecast
(Module 5, plus an advanced notebook with all three horizons), the MLP (Module 6) and RNN/LSTM (Module 7) with
NeuralForecast.

## The cheat sheet: same word, different model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nixtla-cheat-sheet-navy.jpg">
  <img src="img/nixtla-cheat-sheet-light.jpg" width="720" alt="Cheat sheet: one step ahead, multi-step and multi-output in StatsForecast, MLForecast and NeuralForecast, each drawn as the model it builds, with the word each package's docs use for it">
</picture>

MLForecast and NeuralForecast both call multi-output "direct", but one trains a separate model per step and the
other trains one network with several outputs. And `h` lands in a different row depending on the package. The
cheat sheet uses a 6-month horizon (h = 6) so it does not get mixed up with the 12-month input window (Tx = 12).
Section 1 below explains every cell.

---

## 1. The three horizons (Tx in, Ty out)

| Horizon | What it means | Error feedback | In Nixtla |
|---|---|---|---|
| **One step ahead** | each test period forecast from the **real** values before it | none | `cross_validation(h=1, n_windows=len(test), step_size=1, refit=False)` |
| **Multi-step (recursive)** | a Ty = 1 model fed its **own forecasts**, h times | errors compound | StatsForecast `forecast(h)`, MLForecast `predict(h)`, `recurrent=True` (RNN, GRU, LSTM) or a loop |
| **Multi-output** | a Ty = h model: the whole horizon at once, from real data only | none | MLForecast `fit(max_horizon=h)`; NeuralForecast `h=h` (the default) |

One step ahead is the easiest test (the model always sees the real past) and is not something you can deploy for
a whole year: in real life, next month's actual value is not there yet. Multi-step and multi-output are the two
honest ways to forecast a horizon you cannot see.

### How many models get trained

With one series:

| | StatsForecast | MLForecast | NeuralForecast |
|---|---|---|---|
| **One step** | 1 model, fit once | 1 model, fit once | 1 network (`h=1`), fit once |
| **Multi-step** | 1 model, fit once | 1 model, fit once, its lags rolled forward | 1 network, fit once (`recurrent=True`, or an `h=1` MLP in a loop) |
| **Multi-output** | not available | **h models**, one per step ahead (or 1 tree-based model, outside MLForecast: see below) | **1 network, h outputs** |

- **One step trains once because of `refit=False`.** The model slides through the test set on the real values;
  `refit=True` would retrain it at every window.
- **Multi-step and multi-output differ in what the model learned to output, not in how often it is trained:** Ty = 1
  reused h times with its own forecasts fed back, or Ty = h at once.
- **StatsForecast: `forecast(df=df, h=6)` is `fit(df)` then `predict(h=6)` in one call**, with the same numbers.
  `fit` + `predict` keeps the fitted models (`sf.fitted_`) so you can predict again without refitting; `forecast`
  does not keep them, so it uses less memory on many series.
- **The MLP has no `recurrent` switch, so multi-step is a loop:** an `h=1` MLP is fit once, predicts one month, that
  forecast is appended to the history, and it predicts again (`multi_step_forecast` in `df_neuralforecast.py`).
  `MLP(h=6)` is a different thing: multi-output, one network with 6 outputs.
- **One tree-based model for all h steps is possible, just not in MLForecast:** a decision tree can take an
  h-column target, pick each split by the error summed over all h, and store h values in each leaf. MLForecast passes
  each model one target column, so `max_horizon` trains h models. To do it yourself, fit an h-column y with
  scikit-learn's trees and forests, XGBoost (`multi_strategy="multi_output_tree"`) or CatBoost (`MultiRMSE`).
- **NeuralForecast's one network:** the MLP has h units in its last layer; the LSTM has 1, used at each of the last h
  time steps.
- **MLForecast's h models are per algorithm:** `max_horizon=6` with LinearRegression and XGBoost trains 12 models.
- **Many series** (several `unique_id`s): StatsForecast fits one model per series; MLForecast and NeuralForecast
  train one global model across all of them (h of them for MLForecast multi-output).

---

## 2. Where this is in the Nixtla docs

**One step ahead: `cross_validation` with h=1.** The docs call it temporal cross-validation; `h=1` with
`step_size=1` is what makes it one step ahead.

- StatsForecast: [`StatsForecast.cross_validation`](https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html#statsforecast-cross_validation).
  `refit=False` fits once and then "uses the forward method" (the fitted model is moved forward with the real
  values, without re-estimating it). The default is `refit=True`.
- MLForecast: [`MLForecast.cross_validation`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-cross_validation).
  With `refit=False` "the models are trained at the beginning and then used to predict each window". The default is `True`.
- NeuralForecast: [`NeuralForecast.cross_validation`](https://nixtlaverse.nixtla.io/neuralforecast/core.html#neuralforecast-cross_validation).
  Same wording; here the default is already `refit=False`. The horizon comes from the model's `h`.
- Tutorial: [StatsForecast cross-validation](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/crossvalidation.html).

`refit=False` (our default in all three modules) trains once on the training data, so every family is compared on
the same footing. `refit=True` re-trains before every forecast on a growing window: still one step ahead, just a
different (and slower) experiment. All three modules take `refit=` if you want it. One exception:
`refit=False` needs a model with a forward method, and RandomWalkWithDrift has none, so `df_statsforecast.py`
re-fits it before every forecast (with a warning).

**Multi-step (recursive).**

- MLForecast: [One model per step](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/one_model_per_horizon.html)
  says recursive is the default: one model predicts the next value, its prediction becomes the new target, the
  features are recomputed, and it predicts again. So `fit()` then [`predict(h)`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-predict) is recursive.
- NeuralForecast: [LSTM](https://nixtlaverse.nixtla.io/neuralforecast/models.lstm.html), `recurrent`:
  "whether to produce forecasts recursively (True) or direct (False)". Default `False`. RNN and GRU have the same
  switch. With `recurrent=True` the model trains on one step ahead (`h_train=1`, the default) and feeds each
  forecast back in. [MLP](https://nixtlaverse.nixtla.io/neuralforecast/models.mlp.html) has no such switch, so
  `df_neuralforecast.py` runs the recursion as a loop for MLP, NBEATS, NHITS and TCN.
- StatsForecast: [`forecast(h)`](https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html#statsforecast-forecast)
  does not say "recursive"; it is recursive because of the models. ARIMA puts its own forecasts in place of the
  future values it does not know, and ETS steps its level, trend and season forward one period at a time. See
  Hyndman and Athanasopoulos, [ARIMA forecasting](https://otexts.com/fpp3/arima-forecasting.html) and
  [ETS forecasting](https://otexts.com/fpp3/ets-forecasting.html).

**Multi-output.**

- MLForecast: the same [One model per step](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/one_model_per_horizon.html)
  page (`max_horizon` trains the models for steps 1 to h; `horizons=[7, 14]` trains only those), and
  [`MLForecast.fit`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-fit): `max_horizon`,
  "Train this many models, where each model will predict a specific horizon."
- NeuralForecast: `recurrent=False` (the default) on RNN, LSTM and GRU; every other model only works this way.
  The [introduction](https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html) runs the
  airline series with `h=12` and predicts the whole of 1960 in one call.

---

## 3. Using the modules

```python
from df_statsforecast import StatsforecastForecaster, train_test_split_ts
from df_mlforecast import MLForecastForecaster
from df_neuralforecast import NeuralForecastForecaster
from mlforecast.target_transforms import Differences

# df has columns ds (dates) and y (values)
train, test = train_test_split_ts(df, test_size=12)

sf = StatsforecastForecaster("auto_arima", freq="MS", season_length=12)
one = sf.one_step_forecast(train, test)                    # cross_validation, h=1, refit=False
many = sf.multi_step_forecast(train, 12, test_df=test)     # forecast(h=12): recursive

ml = MLForecastForecaster("linear", freq="MS", lags=list(range(1, 13)), target_transforms=[Differences([1, 12])])
ml.one_step_forecast(train, test)
ml.multi_step_forecast(train, 12, test_df=test)            # predict(h=12): recursive
ml.multi_output_forecast(train, 12, test_df=test)          # fit(max_horizon=12): 12 models

nf = NeuralForecastForecaster("lstm", freq="MS", input_size=12, max_steps=300)
nf.one_step_forecast(train, test)
nf.multi_step_forecast(train, 12, test_df=test)            # recurrent=True (a loop for MLP, NBEATS, ...)
nf.multi_output_forecast(train, 12, test_df=test)          # one network, 12 outputs

print(one["metrics"])          # {'mae': ..., 'rmse': ..., 'mape': ...}
print(one["forecasts"].head()) # unique_id, ds, y_true, y_pred
```

**MLForecast defaults follow the frequency.** Without `lags=`, `MLForecastForecaster` uses the last three periods
plus one season back, `[1, 2, 3, season_length]` (so `[1, 2, 3, 12]` for monthly data, `[1, 2, 3, 7]` for daily).
Without `date_features=`, daily data gets `dayofweek` and `month`, weekly data `month`, hourly data `hour` and
`dayofweek`, monthly data none. The season length comes from `freq` unless you pass `season_length=`. Explicit
`lags=` and `date_features=` always win (`date_features=[]` for none). Before 2027 the default was `[1, 12]` at
every frequency.

Run a module on its own (`python df_statsforecast.py`) to see its three examples. `multi_output_forecast` on
StatsForecast raises `NotImplementedError` on purpose.

**A lesson from the walkthrough: a flat LSTM.** On a short series with a strong trend and season (132 months of
airline data), a recursive LSTM can learn almost nothing and forecast a flat line. More data would allow a longer
memory (`input_size`), but there is no more data. The fix that works: detrend and deseasonalize first,
`y.diff(1).diff(12)`, train on the differenced series, then add the trend and season back:
`y_t = d_t + y_{t-1} + y_{t-12} - y_{t-13}`. The walkthrough's notebook has the code. MLForecast does the same
thing for you with `target_transforms=[Differences([1, 12])]`.

**Check the scaler when you difference.** NeuralForecast's `scaler_type` rescales every input window on its own.
On the airline's differenced passenger counts, the robust scaler wrecked the recursive LSTM and
`scaler_type="identity"` (no scaler) fixed it: 4.2 percent for 1960. On the much smaller **log** differences of
Module 7 it is the other way round: with no scaler the networks barely learn, and the robust scaler wins clearly.
So it depends on the scale of what you feed in: try both.

**Check more than one seed.** Every NeuralForecast model here takes `random_seed=` (default 42; the app has a box for
it). A network trained with seed 1 and seed 2 can differ by more than the gap between two models. Before you claim
one network beats another, rerun with two or three seeds and report the spread.

---

## 4. Back-testing several models: `backtest.py`

One train/test split is one draw. The final project asks for rolling back-tests: several windows, every model scored
in each, averaged into a leaderboard. `backtest.py` is the shared building block. It runs StatsForecast, MLForecast
and NeuralForecast `cross_validation` on the **same** windows and returns one long table.

```python
from backtest import rolling_backtest, score_backtest, make_leaderboard
from statsforecast.models import AutoETS, AutoARIMA
from sklearn.linear_model import LinearRegression
from neuralforecast.models import MLP
from mlforecast.target_transforms import Differences

models = {
    "statsforecast": [AutoETS(season_length=12), AutoARIMA(season_length=12)],
    "mlforecast": {"LinearRegression": LinearRegression()},
    "neuralforecast": [MLP(h=12, input_size=24, max_steps=300, random_seed=1)],
}
cv = rolling_backtest(df, models, h=12, n_windows=3, step_size=12, freq="MS", season_length=12,
                      refit=False, mlforecast_kwargs={"target_transforms": [Differences([1, 12])]})
# cv: unique_id, ds, cutoff, y, model, library, yhat, training, strategy
scores = score_backtest(cv, df, season_length=12)   # MAE, RMSE, MAPE, MASE per model per window
board = make_leaderboard(scores, sort_by="mase")     # mean and std across windows, beats_benchmark
```

What it handles for you:

- **Same windows.** All three libraries get the same `h`, `n_windows` and `step_size`, and the function checks that
  they produced the same cutoffs. `step_size=h` (the default) keeps the windows from overlapping.
- **Benchmarks.** Naive and SeasonalNaive are always added, and the leaderboard says which models beat the better of
  the two.
- **How each model was trained.** `refit=False` trains every model once, on the data up to the first cutoff, and
  then predicts each window from the real values before it. `refit=True` retrains at every cutoff. A dict sets it per
  library. The `training` column records it, and `strategy` records recursive or direct.
- **A NeuralForecast trap.** `NeuralForecast.cross_validation(refit=True)` does not train from scratch: it keeps
  training the same network from the previous window's weights. With `refit=True`, `backtest.py` builds a fresh
  network for every window instead.
- **Metrics.** MAPE is in percent over the nonzero actuals. MASE divides the MAE by the in-sample error of a seasonal
  naive forecast on the data up to each cutoff, so it is safe with zeros.

Run `python backtest.py` for the AirPassengers example (`--refit` to retrain every window). What is left for you:
choosing the models, running several seeds, and showing the leaderboard and plots in your app.

## 5. Common pitfalls (from past projects)

- **Compare apples to apples.** Same windows, same strategy, same refit rule for every model, or label the
  difference. `backtest.py` does the first and records the other two.
- **Always beat a benchmark,** and the harder of Naive and Seasonal Naive.
- **Small gaps over few windows or one seed are noise.** Show the std across windows (and seeds) next to the mean.
- **Leakage hides in preprocessing.** Fill, scale and transform after the split, using only data before each cutoff.
  Forward fill only looks back; interpolation does not. Pass the raw series to `rolling_backtest` and put transforms
  inside the models (`target_transforms`, `scaler_type`).
- **Detect the frequency and tie lags and season to it.** Weekly data on Mondays is `W-MON`. Daily data needs
  calendar features.
- **MAPE breaks near zero.** Report MASE too.

---

## 6. Setup

**Step by step for Mac and Windows: [`../README.md`](../README.md).** One conda environment (`nixtla`, Python 3.12)
runs these modules, the Streamlit app and the notebooks in `individual models`. It also covers an NVIDIA GPU on
Windows and the two Mac issues the modules already handle (the LSTM on the CPU, one PyTorch thread).

**Google Colab.** Nothing to set up but the install. Run this in the first cell, then restart the session
(**Runtime → Restart session**):

```python
!pip install statsforecast mlforecast neuralforecast utilsforecast
```
