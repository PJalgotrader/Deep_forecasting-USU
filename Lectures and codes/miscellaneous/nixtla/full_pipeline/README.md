# Nixtla full pipeline: one step, multi-step and multi-output

Three Python modules that run any model from Nixtla's three forecasting libraries at the three forecast horizons
we use all semester. The Streamlit app one folder up (`../streamlit_app.py`) is built on them.

| File | Library | Models |
|---|---|---|
| `df_statsforecast.py` | StatsForecast (classical econometrics) | ARIMA, AutoARIMA, AutoETS, Naive, SeasonalNaive, RandomWalkWithDrift |
| `df_mlforecast.py` | MLForecast (machine learning) | LinearRegression, RandomForest, XGBoost, LightGBM, CatBoost |
| `df_neuralforecast.py` | NeuralForecast (deep learning) | MLP, RNN, LSTM, GRU, NBEATS, NHITS, TCN |

All three score with the same metrics (MAE, RMSE, MAPE). The fourth package, **utilsforecast**, holds the
scorer and plots the other three share.

**Watch first:**

- [Nixtla in Python: StatsForecast, MLForecast and NeuralForecast (One-Step, Multi-Step, Multi-Output)](https://youtu.be/cC-Pl6ejdjk):
  the walkthrough, every family at every horizon on the airline series.
- [How to Install Nixtla in Python (2027 Setup)](https://youtu.be/euXVd4yEsaQ): the installation.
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

### What each library supports

| | One step | Multi-step (recursive) | Multi-output |
|---|---|---|---|
| StatsForecast | ✅ `cross_validation` | ✅ the default: `forecast(h)` | ❌ no option (ARIMA and ETS step one model forward) |
| MLForecast | ✅ `cross_validation` | ✅ the default: `fit()` then `predict(h)` | ✅ `fit(max_horizon=h)`: **h separate models** |
| NeuralForecast | ✅ `cross_validation` | ✅ `recurrent=True` (RNN, GRU, LSTM); a loop for the others | ✅ `h=h`: **one network, h outputs** |

### Careful: "direct" means two different things

Both libraries call multi-output "direct", but they build it differently:

| Library | "Direct" means | How many models |
|---|---|---|
| MLForecast (`max_horizon=12`) | one model per step: model 1 predicts next month, model 12 predicts a year out | 12 |
| NeuralForecast (`h=12`, `recurrent=False`) | one network whose last layer has 12 outputs, trained on all 12 together | 1 |

Both are multi-output (Ty = 12): neither feeds a forecast back in.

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

---

## 4. Setup

Tested on 2026-11-30 with Python 3.12: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0,
utilsforecast 0.2.17, scikit-learn 1.9.1, PyTorch 2.15. The pages and versions change; if something here no
longer works, check for the latest installation video or ask your coding agent to set it up (give it the four
package names and your operating system).

**Google Colab.** Nothing to set up but the install. Run this in the first cell, then restart the session
(**Runtime → Restart session**):

```python
!pip install statsforecast mlforecast neuralforecast utilsforecast
```

**Your computer, CPU only.** A fresh environment (venv, uv or conda) with Python 3.12, then the one line, or the
whole folder's requirements (adds the Streamlit app and the gradient-boosting libraries):

```bash
pip install statsforecast mlforecast neuralforecast utilsforecast scikit-learn
pip install -r ../requirements.txt
```

**Your computer, NVIDIA GPU.** Install PyTorch for your graphics card **first**; otherwise pip on Windows gives
you the CPU-only build. You do not need the CUDA Toolkit: PyTorch brings its own CUDA runtime, so only an
up-to-date NVIDIA driver is needed (`nvidia-smi` shows it).

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install statsforecast mlforecast neuralforecast utilsforecast scikit-learn ipykernel jupyter
```

`cu132` is the CUDA 13.2 build we tested; pick the one the selector at [pytorch.org](https://pytorch.org/get-started/locally/)
gives you for your driver. PyTorch is installed with pip, not `conda install pytorch`: PyTorch no longer publishes
packages on its conda channel. Check it:

```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

The networks in these modules and in the walkthrough train fine on a laptop's processor; a GPU only helps with
bigger models and longer series.
