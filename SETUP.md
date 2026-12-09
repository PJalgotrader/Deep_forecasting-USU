# Setting up the course on your own computer

The short version is in the [README](README.md#-getting-started). This page has every step.

## uv (recommended, Modules 2–5)

The repository root **is** the course environment: one `pyproject.toml`, one `uv.lock`, Python 3.13. `uv` downloads the right Python, creates an isolated `.venv`, and installs the exact package versions recorded in `uv.lock`. It is about 1.3 GB.

New to uv? Start with [`Platforms and tools/uv/`](Platforms%20and%20tools/uv/): a quick start, the [Conda → uv student cheatsheet (PDF)](Platforms%20and%20tools/uv/conda_to_uv_student_cheatsheet.pdf) ([HTML](Platforms%20and%20tools/uv/conda_to_uv_student_cheatsheet.html)), and a ten-second test project. The same folder, and the same commands, are used in the Machine Learning and Deep Learning course repositories.

### Step 1: Install uv

On **macOS or Linux**, open Terminal and run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On **Windows**, open PowerShell and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal, then verify with `uv --version`.

### Step 2: Download the course repository

Clone into a normal local folder such as `C:\dev` on Windows or your home folder on a Mac, **not** inside Google Drive, OneDrive or Dropbox. Synced folders break git and slow uv down, especially on Windows. Your homework can still be backed up to Drive (see [`my_hw/`](#your-homework-folder-my_hw)).

```bash
git clone https://github.com/PJalgotrader/Deep_forecasting-USU.git
cd Deep_forecasting-USU
```

If you already cloned the repository, update it with `git pull`.

Optional, before the real install: the ten-second test.

```bash
cd "Platforms and tools/uv/simple_test"
uv sync
uv run python main.py
cd ../../..
```

It prints your Python version, your pandas version, and **uv is working!**. That is the whole uv workflow on a tiny project.

### Step 3: Install the course environment

From the repository root:

```bash
uv sync
```

Then check it:

```bash
uv run python scripts/check_environment.py
```

If the check ends with **Your course environment is ready**, you are done. It confirms Python 3.13, PyCaret, the forecasting libraries, and trains a small model.

### Step 4: Start JupyterLab

```bash
uv run jupyter lab
```

Open a notebook and run its cells from top to bottom. You do not need to activate anything or run `pip install`.

### Use notebooks in VS Code

Register the environment once as a named Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name deep-forecasting --display-name "Python 3.13 (Deep Forecasting)"
```

Then open the repository in VS Code (`code .`, or **File → Open Folder**), open a notebook, click **Select Kernel** in the upper-right corner, and choose **Python 3.13 (Deep Forecasting)**. VS Code remembers the kernel per notebook. To confirm, run `import sys; print(sys.executable)` in a cell: the path should contain the repository's `.venv`.

### Updating later

```bash
git pull
uv sync
```

Your own work is not touched by `git pull` as long as it lives in [`my_hw/`](#your-homework-folder-my_hw).

## Conda (alternative, Modules 2–5)

If you already use Anaconda or Miniconda:

```bash
conda env create -f python_migration/conda/environment.yml
conda activate df_pycaret
python scripts/check_environment.py
python -m jupyter lab
```

This creates the same Python 3.13 environment. In VS Code, pick **df_pycaret** under **Select Kernel → Python Environments**.

## Module 8 (optional): Prophet and NeuralProphet

Run it on Colab, or locally in a small environment of its own. NeuralProphet requires Python 3.12 or older and NumPy below 2, which is why it is kept out of the course environment:

```bash
conda create -n df-prophet python=3.11 -y
conda activate df-prophet
python -m pip install prophet neuralprophet jupyterlab
python -m jupyter lab
```

## Why PyCaret is installed as `pycaret-core`

The official `pycaret` 3.3.2 package refuses to import on Python 3.12 or newer, and Google Colab is on Python 3.13. The course uses the community fork `pycaret-core`, which keeps the same API. What broke, what was tested, and the one temporary pin (`statsmodels<0.15`) are explained in [`python_migration/`](python_migration/) and its [tutorial](python_migration/tutorial.html).

## Quick troubleshooting

- **`uv: command not found`** or **`'uv' is not recognized`**: either uv is not installed yet (Step 1) or the terminal was opened before the install. Close and reopen Terminal or PowerShell, then try `uv --version` again.
- **`git clone` fails inside Google Drive, OneDrive or Dropbox** (`cannot lock ref 'HEAD'`, `Invalid argument`, `Unlink of file ... failed`): answer `n`, delete the half-made folder, and clone into a normal local folder instead (Step 2).
- **Two notebooks show as modified right after cloning on Windows** (`Predicting_stock_price_PyCaret.ipynb` and `Predictiong_stock_price_PyCaret.ipynb`): a line-ending artifact, not a real change. Ignore it; `git pull` still works.
- **Wrong Python version**: run `uv run python --version` from the repository root. It should report Python 3.13.
- **Environment feels broken**: delete the `.venv` folder and run `uv sync` again. Nothing is lost; the recipe lives in `pyproject.toml` and `uv.lock`.
- **PyCaret import error** saying *Pycaret only supports python 3.9, 3.10, 3.11*: you installed the old official package. Use `pycaret-core` (see [`python_migration/`](python_migration/)).
- **`Estimator catboost_cds_dt Not Available`** on Colab: the runtime was reused. Runtime → Disconnect and delete runtime, then run the install cell first.
- **Windows: DLL errors when importing packages in a notebook**: the environment was probably built on an Anaconda Python. This repository tells uv to use its own managed Python; delete `.venv` and run `uv sync` again.
- **Windows: `Failed to persist temporary file ... os error 3`**: the folder path is too long. Move the repository to a short path such as `C:\dev\Deep_forecasting-USU`.
- **`code: command not found`**: install the VS Code shell command from the Command Palette, or open the repository with **File → Open Folder**.
- **Local setup is taking too long**: use the notebook's Colab badge instead.

For additional `uv` help, see the official [`uv` installation guide](https://docs.astral.sh/uv/getting-started/installation/) and [Jupyter integration guide](https://docs.astral.sh/uv/guides/integration/jupyter/).

---

## Your homework folder: `my_hw/`

If you work locally, keep your homework inside a folder named `my_hw` at the repository root. Create it once:

```bash
mkdir my_hw
```

The name has to be exactly `my_hw`. The repository's [`.gitignore`](.gitignore) ignores that folder and everything inside it, which gives you three things:

- **`git pull` stays clean.** Git never looks inside `my_hw/`, so pulling new course material cannot conflict with your work or overwrite it.
- **Your work stays private.** Nothing in `my_hw/` can be committed or pushed by accident, even if you fork the repository.
- **Same environment.** The folder sits inside the repository, so your notebooks use the course `.venv` and the **Python 3.13 (Deep Forecasting)** kernel with no extra setup.

A layout like this works well:

```text
Deep_forecasting-USU/
├── Lectures and codes/
├── data/
└── my_hw/              <- yours, ignored by git
    ├── hw1/
    ├── hw2/
    └── final_project/
```

Two habits to pick up:

- **Copy, don't edit.** To experiment with a lecture notebook, copy it into `my_hw/` and work on the copy. Editing the original is what causes `git pull` conflicts later. From a notebook in `my_hw/hw1/`, the course datasets are at `../../data/`.
- **Back it up yourself.** Because git ignores `my_hw/`, it is not on GitHub and `git pull` will not restore it. Keep a copy in OneDrive, Google Drive, or Box. Deleting `.venv` is safe; deleting the repository folder deletes your homework with it.

Submit homework the way the assignment asks (the repository is not a submission channel). Working on Colab instead? Save your notebooks to Google Drive with **File → Save a copy in Drive**; `my_hw/` only matters for local work.
