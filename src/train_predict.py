"""Train a freight-rate CatBoost model, backtest it, and produce assessment files."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
EXPECTED_VALIDATION_ROWS = 12_000
CATEGORICAL_FEATURES = ["pickup", "delivery", "route", "equipment"]
FEATURE_NAMES = [
    "pickup", "delivery", "route", "equipment",
    "distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "log_distance", "coord_dlat", "coord_dlon", "haversine",
    "month", "day_of_week", "day_of_month", "day_of_year",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]
CAT_FEATURE_INDICES = [FEATURE_NAMES.index(name) for name in CATEGORICAL_FEATURES]
MODEL_PARAMS = {
    "iterations": 323,
    "depth": 8,
    "learning_rate": 0.05,
    "loss_function": "RMSE",
    "l2_leaf_reg": 6,
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 8,
}


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
        return rows, list(reader.fieldnames)


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: Any) -> float:
    if value is None or str(value).strip() == "":
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def build_city_coordinate_lookup(rows: list[dict[str, str]]) -> dict[str, tuple[float, float]]:
    """Build a robust city coordinate lookup from both pickup and delivery columns."""
    points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        for city_col, lat_col, lon_col in (
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ):
            lat, lon = to_float(row.get(lat_col)), to_float(row.get(lon_col))
            if row.get(city_col) and math.isfinite(lat) and math.isfinite(lon):
                points[row[city_col]].append((lat, lon))
    return {
        city: (float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs])))
        for city, pairs in points.items()
    }


def coordinates_for_row(
    row: dict[str, str], coordinate_lookup: dict[str, tuple[float, float]]
) -> tuple[float, float, float, float]:
    pickup_pair = coordinate_lookup.get(row.get("pickup", ""), (float("nan"), float("nan")))
    delivery_pair = coordinate_lookup.get(row.get("delivery", ""), (float("nan"), float("nan")))
    p_lat = to_float(row.get("pickup_lat"))
    p_lon = to_float(row.get("pickup_lon"))
    d_lat = to_float(row.get("delivery_lat"))
    d_lon = to_float(row.get("delivery_lon"))
    if not math.isfinite(p_lat):
        p_lat = pickup_pair[0]
    if not math.isfinite(p_lon):
        p_lon = pickup_pair[1]
    if not math.isfinite(d_lat):
        d_lat = delivery_pair[0]
    if not math.isfinite(d_lon):
        d_lon = delivery_pair[1]
    return p_lat, p_lon, d_lat, d_lon


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if not all(math.isfinite(v) for v in (lat1, lon1, lat2, lon2)):
        return float("nan")
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def make_feature_row(
    row: dict[str, str], coordinate_lookup: dict[str, tuple[float, float]]
) -> list[Any]:
    try:
        dt = date.fromisoformat(row["date"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid or missing date in row: {row}") from exc

    distance = to_float(row.get("distance"))
    weight = to_float(row.get("weight"))
    p_lat, p_lon, d_lat, d_lon = coordinates_for_row(row, coordinate_lookup)
    geo_distance = haversine_km(p_lat, p_lon, d_lat, d_lon)
    log_distance = math.log1p(max(0.0, distance)) if math.isfinite(distance) else float("nan")
    coord_dlat = d_lat - p_lat if math.isfinite(d_lat) and math.isfinite(p_lat) else float("nan")
    coord_dlon = d_lon - p_lon if math.isfinite(d_lon) and math.isfinite(p_lon) else float("nan")

    return [
        str(row.get("pickup", "")),
        str(row.get("delivery", "")),
        f"{row.get('pickup', '')}__{row.get('delivery', '')}",
        str(row.get("equipment", "")),
        distance,
        weight,
        p_lat,
        p_lon,
        d_lat,
        d_lon,
        log_distance,
        coord_dlat,
        coord_dlon,
        geo_distance,
        dt.month,
        dt.weekday(),
        dt.day,
        dt.timetuple().tm_yday,
        math.sin(2 * math.pi * dt.month / 12.0),
        math.cos(2 * math.pi * dt.month / 12.0),
        math.sin(2 * math.pi * dt.weekday() / 7.0),
        math.cos(2 * math.pi * dt.weekday() / 7.0),
    ]


def make_matrix(
    rows: list[dict[str, str]], coordinate_lookup: dict[str, tuple[float, float]]
) -> np.ndarray:
    return np.asarray([make_feature_row(r, coordinate_lookup) for r in rows], dtype=object)


def fit_model(
    train_rows: list[dict[str, str]],
    coordinate_lookup: dict[str, tuple[float, float]],
    iterations: int | None = None,
) -> CatBoostRegressor:
    X = make_matrix(train_rows, coordinate_lookup)
    distances = np.asarray([to_float(r.get("distance")) for r in train_rows], dtype=float)
    targets = np.asarray([to_float(r.get("posted_rate")) for r in train_rows], dtype=float)
    if np.any(~np.isfinite(distances)) or np.any(distances <= 0):
        raise ValueError("Training data has invalid/non-positive distance values")
    if np.any(~np.isfinite(targets)) or np.any(targets <= 0):
        raise ValueError("Training data has invalid/non-positive posted_rate values")
    labels = np.log(targets / distances)
    params = dict(MODEL_PARAMS)
    if iterations is not None:
        params["iterations"] = int(iterations)
    model = CatBoostRegressor(**params)
    model.fit(Pool(X, labels, cat_features=CAT_FEATURE_INDICES, feature_names=FEATURE_NAMES))
    return model


def predict_rates(
    model: CatBoostRegressor,
    rows: list[dict[str, str]],
    coordinate_lookup: dict[str, tuple[float, float]],
) -> np.ndarray:
    X = make_matrix(rows, coordinate_lookup)
    distances = np.asarray([to_float(r.get("distance")) for r in rows], dtype=float)
    if np.any(~np.isfinite(distances)) or np.any(distances <= 0):
        raise ValueError("Prediction inputs have invalid/non-positive distance values")
    log_rate_per_mile = model.predict(
        Pool(X, cat_features=CAT_FEATURE_INDICES, feature_names=FEATURE_NAMES)
    )
    predictions = np.exp(log_rate_per_mile) * distances
    if np.any(~np.isfinite(predictions)) or np.any(predictions <= 0):
        raise ValueError("Model produced invalid/non-positive predictions")
    return predictions


def run_temporal_backtest(
    training_rows: list[dict[str, str]], coordinate_lookup: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    # Match the hidden forecast horizon: train through August, then predict Sep-Oct (61 days).
    fit_rows = [r for r in training_rows if r["date"] < "2025-09-01"]
    holdout_rows = [r for r in training_rows if "2025-09-01" <= r["date"] <= "2025-10-31"]
    if not fit_rows or not holdout_rows:
        raise ValueError("Expected Jan-Aug training rows and Sep-Oct 2025 holdout rows")
    model = fit_model(fit_rows, coordinate_lookup, iterations=323)
    predictions = predict_rates(model, holdout_rows, coordinate_lookup)
    actual = np.asarray([float(r["posted_rate"]) for r in holdout_rows], dtype=float)
    relative_abs_error = np.abs(predictions - actual) / actual
    return {
        "split": "Train: 2025-01-01 through 2025-08-31; holdout: 2025-09-01 through 2025-10-31 (61 days)",
        "train_rows": len(fit_rows),
        "holdout_rows": len(holdout_rows),
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(mean_squared_error(actual, predictions) ** 0.5),
        "mape": float(mean_absolute_percentage_error(actual, predictions)),
        "r2": float(r2_score(actual, predictions)),
        "absolute_percentage_error_percentiles": {
            "median": float(np.percentile(relative_abs_error, 50) * 100),
            "p75": float(np.percentile(relative_abs_error, 75) * 100),
            "p90": float(np.percentile(relative_abs_error, 90) * 100),
            "p95": float(np.percentile(relative_abs_error, 95) * 100),
        },
    }


def build_validation_output(
    template_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    predictions: np.ndarray,
) -> list[dict[str, str]]:
    if len(validation_rows) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_ROWS:,} validation rows, found {len(validation_rows):,}")
    by_id = {r["load_id"]: float(p) for r, p in zip(validation_rows, predictions)}
    if len(by_id) != len(validation_rows):
        raise ValueError("Validation load_id values are not unique")
    template_ids = [r["load_id"] for r in template_rows]
    if len(template_ids) != EXPECTED_VALIDATION_ROWS or len(set(template_ids)) != EXPECTED_VALIDATION_ROWS:
        raise ValueError("Prediction template has missing/duplicate IDs or wrong row count")
    if set(template_ids) != set(by_id):
        raise ValueError("Prediction template IDs do not match validation.csv IDs")
    return [{"load_id": load_id, "predicted_rate": f"{by_id[load_id]:.2f}"} for load_id in template_ids]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-backtest", action="store_true", help="Skip the October temporal backtest")
    args = parser.parse_args()

    train_rows, train_columns = read_csv(DATA_DIR / "train_test.csv")
    validation_rows, _ = read_csv(DATA_DIR / "validation.csv")
    template_rows, template_columns = read_csv(DATA_DIR / "validation_predictions_template.csv")
    december_source = DATA_DIR / "december_chart_inputs_template.csv"
    if not december_source.exists():
        december_source = DATA_DIR / "december_chart_inputs.csv"
    december_rows, december_columns = read_csv(december_source)
    if "posted_rate" not in train_columns:
        raise ValueError("train_test.csv must contain posted_rate")
    if template_columns != ["load_id", "predicted_rate"]:
        raise ValueError("Validation template must have exactly load_id,predicted_rate")
    if december_columns != ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]:
        raise ValueError("December input columns or order do not match the supplied scorer")

    coordinate_lookup = build_city_coordinate_lookup(train_rows)
    metrics = None if args.skip_backtest else run_temporal_backtest(train_rows, coordinate_lookup)

    final_model = fit_model(train_rows, coordinate_lookup, iterations=323)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(ARTIFACT_DIR / "freight_rate_catboost.cbm"))

    validation_predictions = predict_rates(final_model, validation_rows, coordinate_lookup)
    validation_output = build_validation_output(template_rows, validation_rows, validation_predictions)
    write_csv(ROOT / "validation_predictions.csv", ["load_id", "predicted_rate"], validation_output)

    december_predictions = predict_rates(final_model, december_rows, coordinate_lookup)
    december_output = []
    for row, prediction in zip(december_rows, december_predictions):
        completed = dict(row)
        completed["predicted_rate"] = f"{float(prediction):.2f}"
        december_output.append(completed)
    write_csv(DATA_DIR / "december_chart_inputs.csv", december_columns, december_output)

    metadata = {
        "model": "CatBoostRegressor",
        "target_transform": "log(posted_rate / distance); prediction = exp(prediction) * distance",
        "feature_names": FEATURE_NAMES,
        "categorical_features": CATEGORICAL_FEATURES,
        "model_parameters": MODEL_PARAMS,
        "training_rows": len(train_rows),
        "validation_prediction_rows": len(validation_output),
        "december_prediction_rows": len(december_output),
        "validation_prediction_min": float(validation_predictions.min()),
        "validation_prediction_median": float(np.median(validation_predictions)),
        "validation_prediction_max": float(validation_predictions.max()),
        "december_prediction_min": float(december_predictions.min()),
        "december_prediction_mean": float(december_predictions.mean()),
        "december_prediction_max": float(december_predictions.max()),
        "temporal_backtest": metrics,
    }
    (ARTIFACT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Trained on {len(train_rows):,} labeled rows.")
    print(f"Wrote {len(validation_output):,} validation predictions: {ROOT / 'validation_predictions.csv'}")
    print(f"Completed {len(december_output)} December rows: {DATA_DIR / 'december_chart_inputs.csv'}")
    if metrics:
        print("61-day temporal holdout:")
        print(json.dumps(metrics, indent=2))
    print(f"December rate range: ${december_predictions.min():,.2f} - ${december_predictions.max():,.2f}")


if __name__ == "__main__":
    main()
