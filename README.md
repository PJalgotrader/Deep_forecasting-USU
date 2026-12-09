![DF cover](https://user-images.githubusercontent.com/19335954/210499919-b5000dda-b46c-42b9-b274-fe06116c8260.png)

# Deep Forecasting - Fall 2026
### Advanced Time Series Analysis and Forecasting with Deep Learning
**Utah State University | Huntsman School of Business**

[![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?style=flat-square&logo=googlecolab)](https://colab.research.google.com)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

> [!IMPORTANT]
> **How to run the course:** Modules 2–5 run locally in **one** environment (`uv sync` at the repo root, or Conda) or on Google Colab. Modules 6–7 run on **Google Colab** (they need a GPU). Module 8 is optional and runs on Colab or in its own small local environment. If you are unsure, begin with Google Colab.
>
> **PyCaret changed in 2026.** The official `pycaret` package no longer runs on Colab's Python. The course now uses the community fork `pycaret-core`; the notebooks already carry the right install cell. Read [`python_migration/`](python_migration/) and its [tutorial](python_migration/tutorial.html) if you want the details.

---

## 📚 Course Overview

Time series forecasting from classical statistical methods to deep learning, hands-on, on real data.

---

## 📋 Prerequisites

- **Programming**: Basic Python proficiency (variables, loops, functions)
- **Mathematics**: College-level statistics and linear algebra
- **Software**: Google account for Colab access (no local installation required; an optional one-command local setup is described below)

For students needing a refresher, we provide a comprehensive [Python Crash Course](Lectures%20and%20codes/Module%202-%20Setting%20up%20DF%20environment/Python_Crash_course_2020/) covering:
- Python basics, NumPy, Pandas
- Data visualization (Matplotlib, Seaborn)
- Time series data manipulation

---

## 🗂️ Course Modules

### Module 1: Demystifying Time Series Data and Modeling
- Time series components and patterns
- Stationarity and transformations
- Autocorrelation and partial autocorrelation

### Module 2: Setting up Deep Forecasting Environment
- Python environment configuration
- Essential libraries and tools
- Google Colab setup and best practices

### Module 3: Exponential Smoothing Methods
- Simple, Holt's, and Holt-Winters methods
- ETS (Error, Trend, Seasonal) models
- Model selection and validation

### Module 4: SARIMAX Models
- AR, MA, and ARMA processes
- ARIMA, SARIMA, and SARIMAX
- Exogenous regressors and Box-Jenkins methodology

### Module 5: Machine Learning for Time Series
- Feature engineering for time series
- Tree-based methods (Random Forest, XGBoost, LightGBM)
- Cross-validation strategies

### Module 6: Deep Neural Networks
- Feedforward networks for time series
- Backpropagation and optimization
- TensorFlow/Keras implementation

### Module 7: Deep Sequence Modeling
- Recurrent Neural Networks (RNN)
- Long Short-Term Memory (LSTM) networks
- Bidirectional and stacked architectures

### Optional Module 8: Prophet and NeuralProphet
- Forecasting at scale
- Handling seasonality and holidays
- Uncertainty quantification

---

## 🛠️ Tools and Platforms

- **[PyCaret](Platforms%20and%20tools/PyCaret/)**: AutoML for time series, installed as [`pycaret-core`](python_migration/) since 2026
- **[Nixtla](https://nixtlaverse.nixtla.io/)**: Statistical, machine-learning, and neural forecasting libraries
- **[TensorFlow/Keras](https://www.tensorflow.org/)**: Deep learning
- **[Prophet/NeuralProphet](https://facebook.github.io/prophet/)**: Scalable forecasting
- **[Streamlit](Platforms%20and%20tools/streamlit/)**: Interactive dashboards
- **[Google Colab](Platforms%20and%20tools/Google%20Colab/)**: Cloud-based Jupyter notebooks

---

## 📊 Datasets

The course includes various real-world datasets:
- **Airline Passengers**: Classic time series dataset
- **Retail Sales**: Rossmann store sales data
- **Economic Indicators**: US GDP and macroeconomic data
- **Stock Market**: Financial time series examples
- **Custom Projects**: Students can bring their own data

All datasets are available in the [`data/`](data/) directory.

---

## 💻 Getting Started

### Which setup for which module?

| Modules | Where to run | Setup |
|---|---|---|
| **2 – 5** (time-series basics, ETS, ARIMA, ML forecasting, PyCaret) | Google Colab **or** your computer | Colab: nothing to install. Local: the **one** course environment below (`uv` or Conda) |
| **6 – 7** (deep neural networks, RNN/LSTM) | **Google Colab** | Nothing to install. Use a GPU runtime (Runtime → Change runtime type → GPU) |
| **8** (Prophet / NeuralProphet, optional) | Google Colab, or a small local environment of its own | [SETUP.md](SETUP.md#module-8-optional-prophet-and-neuralprophet) |
| Nixtla material (final project) | Its own conda environment, Mac or Windows | [`miscellaneous/nixtla/README.md`](Lectures%20and%20codes/miscellaneous/nixtla/README.md) (uses [`requirements.txt`](Lectures%20and%20codes/miscellaneous/nixtla/requirements.txt)) |

### Option 1: Google Colab — easiest

1. Open a notebook on GitHub.
2. Click its **Open in Colab** badge.
3. Sign in with your Google account.
4. Run cells from top to bottom with `Shift+Enter`.

Package-install cells inside notebooks are intended for Colab and run only there.

For the PyCaret notebooks (Modules 3, 4, 5 and the stock-market examples), always start from **Runtime → Disconnect and delete runtime** and run the install cell first. PyCaret decides which model libraries exist the moment it is imported, so installing after importing leaves models missing.

### Option 2: your own computer (Modules 2–5)

The repository root is the course environment (Python 3.13). With [uv](Platforms%20and%20tools/uv/):

```bash
git clone https://github.com/PJalgotrader/Deep_forecasting-USU.git
cd Deep_forecasting-USU
uv sync
uv run jupyter lab
```

Step by step (installing uv, Conda instead of uv, VS Code, Module 8, troubleshooting): **[SETUP.md](SETUP.md)**.

---

## 📝 Your Homework Folder: `my_hw/`

Working locally? Keep your homework in a folder named exactly `my_hw` at the repository root. Git ignores it, so
`git pull` never touches your work and nothing in it is pushed by accident. Back it up yourself (OneDrive, Google
Drive or Box). Details in [SETUP.md](SETUP.md#your-homework-folder-my_hw).

---

## 📖 Additional Resources

### Video Tutorials
- 📺 [Python Crash Course Playlist](https://www.youtube.com/playlist?list=PL2GWo47BFyUPsqzaOdIdZlAwQmrXkSJxX)
- 📺 [Google Colab Tutorial](https://www.youtube.com/playlist?list=PL2GWo47BFyUOsj5rxrF9s6vRn0HCBEhpW)
- 📺 [PyCaret Time Series](https://youtube.com/playlist?list=PL2GWo47BFyUOqCAj_16yeNspfeM0nfA6q)

### Recommended Reading
- *Forecasting: Principles and Practice* by Hyndman & Athanasopoulos
- *Deep Learning* by Goodfellow, Bengio, and Courville
- Course papers in [`Lectures and codes/`](Lectures%20and%20codes/)

### Useful Links
- [Analytics Solutions Center](https://huntsman.usu.edu/asc/index)
- [Huntsman School of Business](https://huntsman.usu.edu/)

---

## 👨‍🏫 Instructor

**Pedram Jahangiry, PhD, CFA**  
Professional Practice Associate Professor  
Data Analytics and Information Systems  
Huntsman School of Business, Utah State University

- 📧 Email: pedram.jahangiry@usu.edu
- 🔗 [LinkedIn](https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a)
- 📺 [YouTube Channel](https://www.youtube.com/channel/UCNDElcuuyX-2pSatVBDpJJQ)
- 🐦 [Twitter/X](https://x.com/pjalgo)

**Office Hours**: By appointment

### Background
Dr. Jahangiry brings extensive industry experience from his role as a Research Associate in the Financial Modeling Group at BlackRock NYC. His research focuses on machine learning, deep learning, and time series forecasting applications in finance and business analytics. He mentors students at the Analytics Solutions Center, providing hands-on experience with real corporate analytics projects.

---

## 📄 License

This course material is freely available for educational purposes. All rights reserved by Dr. Pedram Jahangiry and Utah State University.

---

<div align="center">
  <img src="images/Jahangirylogo.png" width="150" alt="Course Logo">
  
  **Fall 2026 | Utah State University**

</div>
