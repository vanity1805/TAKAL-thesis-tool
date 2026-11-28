# TAKAL — How, What & Why

**Time-Series Analysis & Knowledge Attribution for Local Rice (TAKAL)** is a tool
that **forecasts weekly retail rice prices in Metro Manila (NCR) and explains
*why* each prediction was made** — turning a "black-box" AI model into a
transparent decision-support instrument for food-security planning.

> One line: *TAKAL predicts next-week rice prices from economic indicators and
> shows which forces (fuel, exchange rate, stockpiles, imports, harvests, and
> recent prices) drove each forecast.*

---

## What it is

TAKAL has two parts working together:

1. **A forecasting engine** (offline Python pipeline) that learns from six years
   of weekly data and predicts the retail price of Regular-Milled rice.
2. **An interactive dashboard** (the Streamlit app you open in a browser) that
   displays those forecasts and their explanations.

### The two models
- **Multivariate model** *(the main model)* — uses six economic indicators to
  forecast the price.
- **Univariate model** *(the baseline)* — uses only the rice price's own recent
  history. It exists so we can test whether the economic indicators actually help.

### What the dashboard shows
By default the dashboard opens on a plain-language **Overview**. Switching on
**View Technical Details** in the sidebar opens four tabs, and a sidebar selector
switches every view between the multivariate and univariate models. **Export
report** downloads the selected sections as a PDF or Excel file.

| Tab | What you see |
|-----|--------------|
| **Forecast & Overview** | Predicted vs. actual prices across the held-out test period, with quick summary cards. |
| **12-Week Forecast** | The forward-looking forecast for the 12 weeks after the last observed week, with its SHAP drivers. It is not evaluated against actual prices. |
| **Benchmarking / Metrics** | Accuracy scores (RMSE, MAE, MAPE, R²), a model-comparison table, and a statistical test of whether the difference between the models is significant. |
| **Explainability / SHAP** | Which factors matter most (SHAP), a per-week breakdown of *why* a given price was predicted, and how each factor influences the forecast. |

### Inputs and outputs
- **Input:** `THESIS-MASTER_DATASET.xlsx` — 330 weekly rows (Jan 2020 → Apr 2026)
  of rice prices and economic indicators.
- **Output:** `artifacts/results.json` — the predictions, accuracy scores, and
  explanations that the dashboard reads. It also holds the forward forecast
  (`future_forecast`: the 12 weeks after the last observed week, 2026-05-04 to
  2026-07-20, with its SHAP attributions) and a note (`meta.future_forecast_note`)
  listing inputs that fall outside the training range.

---

## Why it matters

**Rice is a staple, and its price swings hurt people.** For low-income households
whose rice consumption barely changes with price, sudden increases force painful
budget trade-offs. Anticipating price movements helps agencies and planners react
before a spike becomes a crisis.

**Why use economic indicators (multivariate) instead of price history alone?**
Rice prices don't move in a vacuum — fuel costs, the peso's exchange rate,
harvest volumes, imports, and government stockpiles all push and pull them. The
multivariate model captures these forces; the univariate baseline shows how much
accuracy you *gain* by including them. In this build, the multivariate model is
**not statistically significantly more accurate** than the univariate baseline
(see results below).

**Why explainability (SHAP)?** A deep-learning model like an LSTM is a
"black box" — it can predict a price spike without telling you *why*. For
public-policy decisions, that is not enough. TAKAL uses **SHAP** to attribute
each forecast to specific drivers, so a stakeholder can see, for example, that a
predicted increase was driven mostly by the recent price trend and the exchange
rate. This transforms an opaque forecast into an **auditable, trustworthy**
recommendation.

---

## How it works

### The big picture
```
THESIS-MASTER_DATASET.xlsx
        │   (offline pipeline: the model/ folder)
        ▼
  clean → normalize → window → train two LSTMs → evaluate → explain (SHAP)
        │
        ▼   writes one file
   artifacts/results.json
        │   (loaded when the app starts)
        ▼
   app.py  →  the dashboard you view in a browser
```

The forecasting runs **once, offline** (it does not predict live). Whenever the
dataset changes, you re-run the pipeline and the dashboard automatically picks up
the new results.

### How to run it
From the `FINAL TOOL` folder:

```powershell
# 1. Install dependencies (first time only)
pip install -r requirements.txt          # dashboard: streamlit, plotly
pip install -r model/requirements.txt    # modelling: tensorflow, shap, ...

# 2. Train the models and generate results
python -m model.run_all

# 3. Open the dashboard
streamlit run app.py
```

`python -m model.run_all` trains both models, evaluates them, computes the SHAP
explanations, and writes `artifacts/results.json`. The current CPU run takes
about 2–3 minutes.

---

## Technical details

*This section is for developers and reviewers who want the methodology and code
layout. General readers can stop above.*

### Methodology (from the thesis, Chapter 3)
- **Model — Stacked LSTM:** three sequential LSTM layers (64 → 32 → 16 units),
  **Dropout 0.2** after the first two layers, a Dense(12) output, **Adam**
  optimizer, **MSE** loss, and **Early Stopping** on validation loss.
- **Target:** `rice_price_php_kg average` (the mean of local and imported price).
- **Multivariate features (6):** Diesel Fuel Price, USD/PHP Exchange Rate, Rice
  Stockpile Inventory, Rice Import Volume, Retail Rice Price Lag (the price's own
  recent values), and Palay Production. The univariate model uses the price only.
- **Preprocessing:** **Min-Max normalization** fit on the **training set only**
  (no look-ahead), then a sliding **lookback window** turns the series into
  supervised `(samples, timesteps, features)` tensors that directly predict the
  next 12 prices. Validation windows are separated from training windows by an
  11-origin purge; all their targets remain before the first test row.
- **Split:** **80/20 chronological** (no shuffling) — the last ~66 weeks are the
  held-out test targets. Each horizon uses the same 66 target dates, with the
  corresponding earlier observed history as its input.
- **Lookback window `L`:** *lightly tuned* over `{2, 3, 4, 6, 8, 12}`; the value with
  the lowest validation loss is chosen and used for **both** models (kept constant
  for a controlled comparison). The grid and choice are recorded in the results
  file (`meta.lookback_L`, `meta.lookback_grid_val_loss`).
- **Metrics:** RMSE, MAE, MAPE, R² for each horizon, plus an overall row pooling
  the 12 × 66 errors, on the inverse-transformed (PHP/kg) test set.
- **Significance test:** horizon-specific squared-error Diebold-Mariano tests
  use h-step autocovariances and the HLN correction. The dashboard's H₀ result is
  the overall test on each test week's mean loss differential across 12 horizons.
- **Explainability — SHAP (`GradientExplainer`):** for the multivariate model,
  per-timestep attributions are aggregated across the lookback window into one
  value per feature ("**Vector SHAP**"); the univariate model keeps each lag
  (Price(t-1) … Price(t-L)) for local plots and also reports the aggregate price
  attribution. A scalar-output wrapper is explained separately for each horizon.
  SHAP values are converted from the model's normalized output to **PHP/kg**.

### Data handling
- `rice_import_mt` has no published value for the 13 weeks from 2026-02-02 to
  2026-04-27. In the master dataset these weeks are **filled** with the last known
  figure (433,711.9 MT, January 2026). Because the cells are already filled in the
  spreadsheet, the pipeline reads them as ordinary values and does not flag them in
  `meta.data_note`; the code's own trailing forward-fill only applies to blank cells.
  These weeks fall in the test set, so model *training* is unaffected.
- All six feature columns must be populated or the pipeline stops with a clear
  error.

### Results (current run)
| Model | h=1 RMSE | MAE | MAPE | R² | Overall RMSE | MAE | MAPE | R² |
|-------|---------:|----:|-----:|---:|-------------:|----:|-----:|---:|
| Multivariate | 1.1995 | 0.9169 | 2.2872% | 0.4901 | 1.7780 | 1.3885 | 3.4559% | -0.1203 |
| Univariate | 1.0049 | 0.7272 | 1.7640% | 0.6421 | 1.5953 | 1.2490 | 3.0743% | 0.0981 |

- **Chosen lookback `L` = 2** (lowest validation loss, 0.0230); the common test
  period is 66 weeks (2025-01-27 → 2026-04-27). Windows: 202 train / 38 validation / 66 test.
- **Overall Diebold-Mariano:** statistic = 0.6149, **p = 0.540779 (> 0.05)** →
  H₀ is retained: the multivariate model is **not** significantly better than the
  univariate baseline. No individual horizon (1–12 weeks) is significant either.
  The univariate model has the lower overall error, but the difference is not statistically significant.
- Results come from one training run (seed 42); retraining can give slightly different values.

*(Values come from `artifacts/results.json`; re-running the pipeline regenerates
them.)*

### Code layout (`model/`)
| File | Responsibility |
|------|----------------|
| `config.py` | Paths, feature list, split ratios, LSTM hyperparameters. |
| `data_prep.py` | Load dataset, verify target, forward-fill, validate. |
| `preprocessing.py` | Min-Max scaling, windowing, chronological split. |
| `train.py` | Build/train the Stacked LSTM; light lookback (`L`) tuning. |
| `evaluate.py` | RMSE/MAE/MAPE/R² and the Diebold-Mariano test. |
| `explain.py` | SHAP global / local / dependence outputs. |
| `export_results.py` | Assemble everything into `artifacts/results.json`. |
| `run_all.py` | One-command end-to-end runner. |

`app.py` (the dashboard) loads `results.json` through a cached loader keyed on the
file's modification time — so re-running the pipeline refreshes the UI with no
code changes.

---

## Limitations & notes
- **Small dataset (~330 weekly rows).** Deep models can overfit limited data; the
  architecture mitigates this with dropout and early stopping, but accuracy should
  be read with that in mind.
- **Offline, not live.** TAKAL forecasts from a pre-compiled dataset; it does not
  ingest real-time feeds. New data requires re-running `python -m model.run_all`.
- **Imputed imports.** The 13 weeks of import volume from 2026-02-02 to 2026-04-27
  are filled with the last known figure (see above) and are not flagged by the
  pipeline, so this note and the thesis text are the only record.
- **Data-quality caveat.** Recent diesel prices (Mar–Apr 2026, up to ~₱154/L) are
  unusually high versus a typical ₱50–70/L range — worth verifying at the source.