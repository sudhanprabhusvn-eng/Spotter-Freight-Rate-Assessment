# 2-3 minute Loom walkthrough

**Recording tip:** keep the camera on, show the repository and the report, and speak naturally. Target duration: about 2 minutes 30 seconds.

## Suggested script

**0:00-0:20 | Introduction**

"Hi, this is my solution for the Spotter Freight Rate Prediction assessment. The objective was to learn from the labeled freight loads, predict all 12,000 validation loads, and complete the December 2025 rate chart for the fixed Lexington-to-Fort Wayne lane."

**0:20-0:45 | Data review and quality**

"The labeled dataset contains 48,000 rows from January through October 2025. The prediction dataset contains 12,000 rows from November 1 through December 31. I found a small amount of missing weight and market-index data. I did not drop those rows. CatBoost handles missing numeric weight values natively. I excluded market_index and quote_signal from the model because they are not supplied in the December chart input, so I kept the same feature definition for both prediction tasks."

**0:45-1:20 | Validation and modeling**

"Because the assessment asks for future loads, I used a chronological split rather than a random split. I trained on January through August and held out September and October, matching the 61-day forecast horizon. The holdout contains 9,523 rows. The model is CatBoost and uses route, equipment, distance, weight, geographic coordinates, haversine distance, and calendar features. It predicts log rate per mile and then multiplies by distance to recover the load rate."

**1:20-1:50 | Results and data handling**

"On the 61-day backtest, the MAE is about 116 dollars, MAPE is 5.09 percent, RMSE is about 636 dollars, and R-squared is 0.827. For December, the input does not include coordinates, so I use the city coordinate averages learned from the training records. Lexington and Fort Wayne are both represented in the training data."

**1:50-2:20 | Deliverables and scorer**

"The final model is refit on all 48,000 labeled rows. The validation output preserves the template order and contains exactly the two required columns and all 12,000 load IDs. I also completed all 31 December predictions. I ran the supplied score.py successfully: it validated both files and generated candidate_december.png."

**2:20-2:35 | Close and limitation**

"The official hidden validation score is calculated by Spotter after submission, so the metrics I showed are from a separate historical backtest. Thank you for reviewing my assessment."

## What to show on screen

1. `README.md` project structure and run commands.
2. `src/train_predict.py` feature engineering, chronological backtest, and final fit.
3. The backtest metrics in `artifacts/run_metadata.json`.
4. The first rows of `validation_predictions.csv` and completed `data/december_chart_inputs.csv`.
5. `scorer_results/candidate_december.png` and the successful scorer output.
