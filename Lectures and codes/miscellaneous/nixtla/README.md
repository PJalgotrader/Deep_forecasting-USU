# Nixtla (final project)

**Nixtla documentation:** [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io) · [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast) · [MLForecast](https://nixtlaverse.nixtla.io/mlforecast) · [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast) · [utilsforecast](https://nixtlaverse.nixtla.io/utilsforecast)

Nixtla's forecasting libraries (StatsForecast, MLForecast, NeuralForecast and utilsforecast), at the three horizons we
use all semester: one step ahead, multi-step and multi-output.

| What | Where |
|---|---|
| The guide: the three horizons, the Nixtla docs behind each, the cheat sheet | [`full_pipeline/README.md`](full_pipeline/README.md) |
| One module per library, the code behind the app | [`full_pipeline/`](full_pipeline) |
| Rolling back-tests of all three libraries on the same windows, with a leaderboard | [`full_pipeline/backtest.py`](full_pipeline/backtest.py) |
| The course modules redone with Nixtla (ETS, ARIMA, ML, MLP, RNN/LSTM) | [`individual models/`](individual%20models) |
| An app to try every model at every horizon | `streamlit_app.py` (with `sample_data.py`) |
| The packages | [`requirements.txt`](requirements.txt) |

Read [Common pitfalls](#common-pitfalls-from-past-projects) before you start the final project. The rest of this
page sets it up on your computer.

---

# Setup on Mac and Windows

One conda environment, `nixtla`, runs everything in this folder: the three `full_pipeline` modules, the Streamlit
app and the notebooks in `individual models`. It takes about five minutes and 2 GB.

If something here no longer works, ask your coding agent to set it up (give it this page and your operating
system).

You need [Anaconda or Miniconda](https://www.anaconda.com/download) and a copy of this repository (clone it outside
OneDrive, iCloud or Google Drive folders).

Rather not install anything? Open a notebook on GitHub, click its **Open in Colab** badge, run the install cell, then
**Runtime → Restart session**.

---

## Mac (Apple Silicon or Intel)

Open **Terminal**.

**1. Create and activate the environment**

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
```

**2. Go to this folder and install** (the quotes matter: the path has spaces)

```bash
cd "Deep_forecasting-USU/Lectures and codes/miscellaneous/nixtla"
pip install -r requirements.txt
```

PyTorch comes with NeuralForecast. On a Mac the normal pip build is the right one: there is no separate PyTorch step.

**3. XGBoost and LightGBM need OpenMP on a Mac.** Check:

```bash
python -c "import xgboost, lightgbm; print('ok')"
```

If it fails with `Library not loaded: @rpath/libomp.dylib`, install OpenMP with [Homebrew](https://brew.sh) and check
again:

```bash
brew install libomp
```

Without it everything else still runs; XGBoost and LightGBM just drop out of the model list.

**4. Register the environment for Jupyter and VS Code**

```bash
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

When you open a notebook, pick the kernel **Python 3.12 (nixtla)**.

**Two things the code already handles on a Mac** (good to know when you write your own):

- **The LSTM runs on the CPU, not the Apple GPU.** PyTorch cannot run `LSTM(recurrent=True)` on the Apple GPU (MPS):
  it stops with "LSTM with projections is not currently supported with MPS". `df_neuralforecast.py` uses the CPU on a
  Mac. In your own code, add `accelerator="cpu"` to the model: `LSTM(h=12, input_size=12, recurrent=True, accelerator="cpu")`.
  These networks are small, so the CPU is fast enough.
- **PyTorch uses one thread on a Mac.** PyTorch, scikit-learn, XGBoost and LightGBM each bring their own copy of
  OpenMP (the library that runs code on several cores). In one Python process (a notebook, the Streamlit app), a
  network trained after the other models can freeze for good or crash the kernel. `df_neuralforecast.py` calls
  `torch.set_num_threads(1)` on a Mac to avoid it. In your own notebook, put `import torch; torch.set_num_threads(1)`
  in the first cell.

---

## Windows

Open **Anaconda Prompt** from the Start menu.

**1. Create and activate the environment**

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
```

**2. NVIDIA graphics card only: install PyTorch for it first.** Otherwise pip gives you the CPU-only build. You do not
need the CUDA Toolkit, only an up-to-date NVIDIA driver (`nvidia-smi` shows it). No NVIDIA card? Skip this step.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
```

`cu132` is the CUDA 13.2 build we tested; pick the one the selector at
[pytorch.org](https://pytorch.org/get-started/locally/) gives you for your driver. Install PyTorch with pip, not
`conda install pytorch`: PyTorch no longer publishes packages on its conda channel.

**3. Go to this folder and install** (the quotes matter: the path has spaces)

```bash
cd "Deep_forecasting-USU\Lectures and codes\miscellaneous\nixtla"
pip install -r requirements.txt
```

**4. Register the environment for Jupyter and VS Code**

```bash
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

When you open a notebook, pick the kernel **Python 3.12 (nixtla)**.

---

## Check it (Mac and Windows)

```bash
python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` at the end means PyTorch sees an NVIDIA GPU; `False` is normal on a Mac or a laptop without one. The networks
here train fine on a CPU.

## Run the pipeline

From the `nixtla` folder, with `conda activate nixtla`:

```bash
cd full_pipeline
python df_statsforecast.py
python df_mlforecast.py
python df_neuralforecast.py
python backtest.py
cd ..
```

The first three each print three examples (one step ahead, multi-step, multi-output) in a few seconds. `backtest.py`
prints a leaderboard: two statistical models, one ML model and one MLP on AirPassengers, three windows of 12 months,
next to Naive and Seasonal Naive (`python backtest.py --refit` retrains every model at every window). Then the app:

```bash
streamlit run streamlit_app.py
```

It opens in your browser at http://localhost:8501. Pick **Sample Dataset**, a module, a model and a strategy, then
**Run Forecast**. Stop it with `Ctrl+C` in the terminal.

What the app does for you, so you can build on it:

- **Frequency:** detected from the dates and preselected, with a matching season length. Check it in the sidebar.
- **Cleaning:** dates and values that cannot be read are reported; duplicate dates are averaged; gaps are filled
  with the last observed value (forward fill uses only past values, so nothing leaks from the test set). The
  **Data checks** box says what was changed.
- **Test set = the last h periods** for every strategy, so one-step, recursive and direct are scored on the same dates.
- **Metrics:** MAE, RMSE, MAPE (over the nonzero actuals) and MASE, next to a **Seasonal Naive benchmark** on the
  same split.
- **Seeds:** NeuralForecast models take a random seed (default 42). Rerun with two or three seeds before you trust
  a small difference.

The app runs one model on one split. The final project asks for more (several models, rolling back-tests, a
leaderboard): start from `full_pipeline/backtest.py`, explained in
[`full_pipeline/README.md`](full_pipeline/README.md#4-back-testing-several-models-backtestpy).

## Common pitfalls (from past projects)

- **Compare apples to apples.** Every model gets the same windows, the same strategy (recursive or direct) and the
  same refit rule. If they differ, label it in the leaderboard. `backtest.py` uses the same cutoffs for all three
  libraries and records how each model was trained.
- **Always beat a benchmark.** Report Naive and Seasonal Naive and compare against the harder of the two. A model
  that loses to Seasonal Naive is not ready, however fancy it is.
- **Small gaps are noise.** One split, a few windows or one seed is one draw. Show the std across windows (and across
  seeds for networks) next to the mean. A gap smaller than the spread is not a win.
- **Leakage hides in preprocessing.** Filling, scaling, logs or differencing done on the whole series before the split
  let the test period shape the training data. Do them after the split, with only the data before each cutoff.
  Forward fill is safe (it only looks back); interpolation is not. In Nixtla, put transforms inside the model:
  `target_transforms` in MLForecast, `scaler_type` in NeuralForecast.
- **Get the frequency right.** Detect it from the dates (`pd.infer_freq`) and tie the season length and the lags to
  it: 12 for monthly, 7 for daily, 52 for weekly, 24 for hourly. Weekly data on Mondays is `W-MON`, not `W`. Daily
  data needs calendar features (`dayofweek`, `month`).
- **MAPE breaks near zero.** One actual close to 0 can dominate the average, and an actual of 0 has no percentage
  error at all. Report MASE too: it is safe with zeros and comparable across series.

## When something goes wrong

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The notebook or terminal is not using the `nixtla` environment: `conda activate nixtla`, or pick the **Python 3.12 (nixtla)** kernel |
| `Library not loaded: @rpath/libomp.dylib` (Mac) | `brew install libomp` (step 3 above) |
| `LSTM with projections is not currently supported with MPS` (Mac) | Add `accelerator="cpu"` to the LSTM |
| A network never finishes, or the kernel dies, after other models ran (Mac) | `import torch; torch.set_num_threads(1)` in the first cell, then restart the kernel |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card (Windows) | `pip uninstall torch -y`, then step 2 |
