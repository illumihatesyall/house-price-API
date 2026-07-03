import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train house price prediction model")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data for testing (default: 0.2)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees (default: 200)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=15,
        help="Maximum tree depth (default: 15)",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=3,
        help="Minimum samples per leaf (default: 3)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODELS_DIR),
        help=f"Model output directory (default: {MODELS_DIR})",
    )
    parser.add_argument(
        "--data-home",
        type=str,
        default=None,
        help="Directory for caching the dataset (default: None = scikit-learn default)",
    )
    return parser.parse_args()


def validate_metrics(mae: float, r2: float, mae_threshold: float = 1.0, r2_threshold: float = 0.5) -> None:
    if r2 < r2_threshold:
        logger.warning("R² score %.4f is below threshold %.2f", r2, r2_threshold)
    if mae > mae_threshold:
        logger.warning("MAE %.4f is above threshold %.2f", mae, mae_threshold)
    logger.info("Validation passed — MAE=%.4f, R²=%.4f", mae, r2)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading California Housing dataset...")
    try:
        data = fetch_california_housing(data_home=args.data_home)
    except Exception as e:
        logger.error("Failed to load dataset: %s", e)
        sys.exit(1)

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="MedHouseVal")
    feature_names = list(data.feature_names)
    logger.info("Dataset loaded: %d samples, %d features", X.shape[0], X.shape[1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    logger.info("Train: %d rows, Test: %d rows", len(X_train), len(X_test))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=-1,
        random_state=args.random_state,
    )
    logger.info(
        "Training RandomForest (n_estimators=%d, max_depth=%d, min_samples_leaf=%d)...",
        args.n_estimators,
        args.max_depth,
        args.min_samples_leaf,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    logger.info("MAE: $%.0f", mae * 100000)
    logger.info("R²: %.4f", r2)

    validate_metrics(mae, r2)

    try:
        joblib.dump(model, output_dir / "model.pkl")
        joblib.dump(scaler, output_dir / "scaler.pkl")
        joblib.dump(feature_names, output_dir / "feature_names.pkl")
    except Exception as e:
        logger.error("Failed to save model artifacts: %s", e)
        sys.exit(1)

    logger.info("Model artifacts saved to %s", output_dir)


if __name__ == "__main__":
    main()
