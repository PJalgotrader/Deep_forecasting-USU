# Track 1 template: a forecasting app built from scratch

A Streamlit app that forecasts one time series with statsmodels and scikit-learn. It already runs end to end:

1. Upload a CSV (or pick one of the three samples), choose the date column and the column to forecast.
2. The app detects the frequency, averages duplicate dates, adds back missing periods and tells you what it did.
3. The last `horizon` periods are held out. Every model is fit on the rest.
4. Holt-Winters and a random forest are compared against two benchmarks, naive and seasonal naive, with RMSE, MAE, MAPE and MASE in one table and a chart for every model.
5. Every model is refit on all the data and forecasts past the last date.

The template is the floor, not the project. **Your grade is about what you add to it.**

## Run it

From this folder, in the class conda environment (`nixtla`, see the [Nixtla setup](../../Lectures%20and%20codes/miscellaneous/nixtla/README.md)) or any environment with `requirements.txt` installed:

```bash
streamlit run streamlit_app.py
```

## The files

| File | What it does |
|---|---|
| `forecasting.py` | All the forecasting logic, no Streamlit: data preparation, the holdout split, the models, scoring. Test it or reuse it in a notebook. |
| `streamlit_app.py` | Only the user interface: sidebar settings, the Data, Results and About tabs. |
| `*.csv` | Sample data: airline passengers (monthly), US macro (quarterly and monthly). |

To add a model, write a function in `forecasting.py` that takes the training series and a horizon and returns that many forecasts, then add it to `MODEL_FUNCTIONS`. The scoring, charts and table pick it up.

## What you add

Pick what interests you. A few things you could build on top of this:

- **ARIMA or SARIMA** (statsmodels), with your own orders next to an automatic search.
- **A second machine learning model** (gradient boosting, SVR) on the same features, or better features.
- **A rolling backtest**: several holdout windows instead of one, averaged, with the spread across windows. One window can't tell two close models apart.
- **Prediction intervals** and how often the actuals fall inside them.
- **EDA**: decomposition, ACF and PACF, ADF and KPSS with a plain-language verdict.
- **Transformations**: log, Box-Cox or differencing, with the series before and after.
- **Residual diagnostics** for the best model.
- Anything from the creativity menu on the Canvas page, or your own idea.

## Common pitfalls (from past projects)

Every one of these showed up in real final projects. The template avoids them; keep it that way as you extend it.

- **Compare apples to apples.** Every model must forecast the same test periods the same way. If one model sees the true previous value at every test step (one step ahead) while another forecasts the whole horizon blind, they can't share a table without a label.
- **Always beat a benchmark, and the harder one.** On a trending series plain naive can be much harder to beat than seasonal naive. A model that loses to both isn't useful, however fancy it is.
- **A small gap is not a winner.** One holdout window can't separate two models a few percent apart. Show the spread over several windows before you call a winner.
- **Leakage hides in preprocessing.** Filling gaps with interpolation, fitting a scaler or a transform, or building lag features on the full series lets the test period leak into training. Split first, then use only what was known before each forecast origin.
- **Let the data tell you its frequency.** A monthly default once turned a quarterly dataset into hundreds of made-up months. Tie lags and season length to the detected frequency.
- **Pick features on purpose.** Don't feed every other CSV column to the model. Build features from the target's past and the calendar.
- **MAPE breaks near zero.** It divides by the actual value. Report MASE too.
- **Keep results on screen.** Store them in `st.session_state` so touching a widget doesn't wipe them, and cache slow steps with `st.cache_data`.
- **Ship it.** Check your app link from a logged-out browser, keep the README in sync with the code, add a `.gitignore`, and pin your requirements.
