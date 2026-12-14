# Spotter Freight Rate Prediction Assessment

A reproducible CatBoost solution for the Spotter Machine Learning Engineer assessment. This repository includes the training pipeline, scorer, model artifact, generated predictions, report, chart, and run instructions. Original assessment input datasets are not redistributed; obtain them from Spotter's assessment email.

## Results

| Measure | Result |
|---|---:|
| Labeled development rows | 48,000 |
| Chronological holdout | 2025-09-01 to 2025-10-31 (61 days) |
| Holdout rows | 9,523 |
| MAE | $116.23 |
| RMSE | $635.52 |
| MAPE | 5.09% |
| R² | 0.827 |
| Final validation predictions | 12,000 |

These are historical backtest metrics, not the hidden evaluation score. Spotter calculates the official score after submission.

## Files

- `src/train_predict.py` — feature engineering, chronological backtest, final model fit, and prediction generation.
- `score.py` — validates the final CSVs and generates the December chart.
- `requirements.txt` — Python dependencies.
- `validation_predictions.csv` — completed 12,000-row validation output.
- `data/december_chart_inputs.csv` — completed 31-day December prediction input.
- `data/december_chart_inputs_template.csv` — original blank December template.
- `artifacts/freight_rate_catboost.cbm` — fitted CatBoost model.
- `artifacts/run_metadata.json` — model configuration and backtest metrics.
- `Spotter_Freight_Rate_Assessment_Report.docx` — written assessment report.
- `scorer_results/candidate_december.png` — generated December prediction chart.
- `LOOM_WALKTHROUGH.md` — suggested 2–3 minute camera-on walkthrough.

## Setup and run (Windows PowerShell)

Python 3.10+ is recommended. Download the original CSV attachments from Spotter and put the following three files in `data/`: `train_test.csv`, `validation.csv`, and `validation_predictions_template.csv`. They are intentionally excluded from this public repository.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The training script performs a 61-day chronological backtest, refits on all 48,000 labeled rows, and writes the validation and December prediction files. The scorer verifies the 12,000 IDs and all 31 fixed December rows, then writes `scorer_results/candidate_december.png`.

## Modeling approach

1. **Temporal validation:** train on 2025-01-01 through 2025-08-31 and hold out 2025-09-01 through 2025-10-31 to approximate the assessment's forward forecast horizon.
2. **Features:** pickup, delivery, route, equipment, distance, weight, coordinates, haversine distance, and cyclical calendar features. `market_index` and `quote_signal` are omitted because they are not included in the December inputs.
3. **Missing values:** rows are retained; CatBoost handles missing numeric weight values. For the December file, city coordinate averages are derived from labeled training records.
4. **Target transform:** predict `log(posted_rate / distance)`, then exponentiate and multiply by distance.
5. **Final fit:** after the backtest, refit the same configuration on all 48,000 labeled rows.

## Limitations

- Hidden November–December labels are unavailable, so the official evaluation metric cannot be reproduced locally.
- The 61-day historical backtest is a proxy and does not guarantee hidden-period performance.
- The December chart is a model forecast for the fixed Lexington–Fort Wayne lane, not a live quote.
