# Nixtla (final project)

**Nixtla documentation:** [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io) · [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast) · [MLForecast](https://nixtlaverse.nixtla.io/mlforecast) · [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast) · [utilsforecast](https://nixtlaverse.nixtla.io/utilsforecast)

Nixtla's forecasting libraries (StatsForecast, MLForecast, NeuralForecast and utilsforecast), at the three horizons we
use all semester: one step ahead, multi-step and multi-output.

| What | Where |
|---|---|
| The guide: the three horizons, the Nixtla docs behind each, the cheat sheet | [`full_pipeline/README.md`](full_pipeline/README.md) |
| One module per library, the code behind the app | [`full_pipeline/`](full_pipeline) |
| The course modules redone with Nixtla (ETS, ARIMA, ML, MLP, RNN/LSTM) | [`individual models/`](individual%20models) |
| An app to try every model at every horizon | `streamlit_app.py` (with `sample_data.py`) |
| The packages | [`requirements.txt`](requirements.txt) |

The rest of this page sets it up on your computer.

---

# Setup on Mac and Windows

One conda environment, `nixtla`, runs everything in this folder: the three `full_pipeline` modules, the Streamlit
app and the notebooks in `individual models`. It takes about five minutes and 2 GB.

Tested on 2026-12-01 with Python 3.12: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0,
utilsforecast 0.2.17, scikit-learn 1.9.1, PyTorch 2.15 (Mac: Apple Silicon, macOS; Windows: CPU). Pages and
versions change: if something here no longer works, ask your coding agent to set it up (give it this page and your
operating system).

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
cd ..
```

Each prints three examples (one step ahead, multi-step, multi-output) in a few seconds. Then the app:

```bash
streamlit run streamlit_app.py
```

It opens in your browser at http://localhost:8501. Pick **Sample Dataset**, a module, a model and a strategy, then
**Run Forecast**. Stop it with `Ctrl+C` in the terminal.

## When something goes wrong

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The notebook or terminal is not using the `nixtla` environment: `conda activate nixtla`, or pick the **Python 3.12 (nixtla)** kernel |
| `Library not loaded: @rpath/libomp.dylib` (Mac) | `brew install libomp` (step 3 above) |
| `LSTM with projections is not currently supported with MPS` (Mac) | Add `accelerator="cpu"` to the LSTM |
| A network never finishes, or the kernel dies, after other models ran (Mac) | `import torch; torch.set_num_threads(1)` in the first cell, then restart the kernel |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card (Windows) | `pip uninstall torch -y`, then step 2 |
