# Hyperparameter tuning

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
)
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_FILE = DATA_DIR / "train_master.csv"
VALIDATION_FILE = DATA_DIR / "validation_master.csv"

OUTPUT_DIR = BASE_DIR / "xgb_hyperparameter_results"
MODEL_DIR = OUTPUT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATE_COLUMN = "target_date"
TARGET_COLUMN = "fire_next_7d"

TRAIN_SAMPLE_ROWS = 2_000_000
VALIDATION_SAMPLE_ROWS = 1_000_000
RANDOM_SEED = 42

MAX_ESTIMATORS = 3000
EARLY_STOPPING_ROUNDS = 150
LEARNING_RATE = 0.05

# Settings we will test for both local and rings 1-4
CONFIGURATIONS = {
    "Shallow": {
        "max_depth": 3,
        "min_child_weight": 5,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "Baseline": {
        "max_depth": 4,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "Regularized": {
        "max_depth": 4,
        "min_child_weight": 5,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "Deep": {
        "max_depth": 5,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
}

WEATHER_FEATURES = [
    "weather_station_distance_km",
    "prcp_mm", "tmax_c", "tmin_c", "temp_range_c",
    "prcp_7d_sum_mm", "tmax_7d_avg_c", "tmin_7d_avg_c", "dry_days_7d",
    "prcp_30d_sum_mm", "tmax_30d_avg_c", "tmin_30d_avg_c", "dry_days_30d",
    "prcp_60d_sum_mm", "tmax_60d_avg_c", "tmin_60d_avg_c", "dry_days_60d",
    "prcp_90d_sum_mm", "tmax_90d_avg_c", "tmin_90d_avg_c", "dry_days_90d",
]
DROUGHT_FEATURES = [
    "drought_value", "drought_4wk_avg", "drought_8wk_avg",
    "drought_12wk_avg", "weeks_d1_plus_12wk", "weeks_d2_plus_12wk",
    "weeks_d3_plus_12wk", "max_drought_12wk",
]
FIRE_HISTORY_FEATURES = [
    "fire_count_30d", "fire_count_90d", "fire_count_365d",
    "fire_count_3yr", "days_since_last_fire",
]
LOCAL_GRID_FEATURES = [
    "pop_count_5km_local", "pop_density_5k_local",
    "water_ice_pct_local", "developed_pct_local", "barren_pct_local",
    "forest_pct_local", "shrub_pct_local", "grassland_pct_local",
    "pasture_pct_local", "cropland_pct_local", "wetland_pct_local",
]
CALENDAR_FEATURES = ["day_of_year_sin", "day_of_year_cos"]
LOCAL_FEATURES = (
    WEATHER_FEATURES + DROUGHT_FEATURES + FIRE_HISTORY_FEATURES
    + LOCAL_GRID_FEATURES + CALENDAR_FEATURES
)

def ring_features(ring: int) -> list[str]:
    return [
        f"pop_count_5km_ring{ring}",
        f"pop_density_5k_ring{ring}",
        f"water_ice_pct_ring{ring}",
        f"developed_pct_ring{ring}",
        f"barren_pct_ring{ring}",
        f"forest_pct_ring{ring}",
        f"shrub_pct_ring{ring}",
        f"grassland_pct_ring{ring}",
        f"pasture_pct_ring{ring}",
        f"cropland_pct_ring{ring}",
        f"wetland_pct_ring{ring}",
    ]

RINGS_1_4_FEATURES = list(LOCAL_FEATURES)
for ring_n in range(1, 5):
    RINGS_1_4_FEATURES += ring_features(ring_n)

FEATURE_SETS = {
    "Local": list(LOCAL_FEATURES),
    "Rings 1-4": list(RINGS_1_4_FEATURES),
}

def read_master_file(path: Path, features: list[str], sample_rows: int | None,
                     seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path}. Place exported train_master and "
            "validation_master CSV/Parquet files in the data folder or "
            "change the file paths at the top of this script."
        )

    wanted = set(features + [DATE_COLUMN, TARGET_COLUMN])
    if path.suffix.lower() in (".parquet", ".pq"):
        frame = pd.read_parquet(path, columns=list(wanted))
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(
            path,
            usecols=lambda col: col in wanted,
            dtype={c: np.float32 for c in features if c not in CALENDAR_FEATURES},
            low_memory=False,
        )
    else:
        raise ValueError("Input must be CSV or Parquet.")

    if DATE_COLUMN not in frame or TARGET_COLUMN not in frame:
        raise ValueError(f"{path.name} must contain {DATE_COLUMN} and {TARGET_COLUMN}.")

    missing = [
        c for c in features
        if c not in CALENDAR_FEATURES and c not in frame.columns
    ]
    if missing:
        raise ValueError(f"{path.name} is missing feature columns: {missing}")

    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        raise ValueError(f"{path.name} has invalid {DATE_COLUMN} values.")

    day = frame[DATE_COLUMN].dt.dayofyear.astype(np.float32)
    angle = (2 * np.pi * day / 365.25).astype(np.float32)
    if "day_of_year_sin" not in frame:
        frame["day_of_year_sin"] = np.sin(angle).astype(np.float32)
    if "day_of_year_cos" not in frame:
        frame["day_of_year_cos"] = np.cos(angle).astype(np.float32)

    for col in features:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(np.float32)
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    frame = frame.loc[frame[TARGET_COLUMN].isin([0, 1])].copy()

    if sample_rows is not None and len(frame) > sample_rows:
        frame = frame.sample(n=sample_rows, random_state=seed)

    X = frame.loc[:, features].copy()
    y = frame[TARGET_COLUMN].astype(np.int8).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError(f"{path.name} sample does not contain both target classes.")

    print(
        f"{path.name}: {len(frame):,} rows, {len(features)} features, "
        f"positive rate={y.mean():.4f}"
    )
    return X, y


def evaluate(model: XGBClassifier, X: pd.DataFrame, y: np.ndarray) -> dict:
    probability = model.predict_proba(X)[:, 1]
    ap = average_precision_score(y, probability)
    precision, recall, _ = precision_recall_curve(y, probability)
    pr_auc = auc(recall, precision)
    roc = roc_auc_score(y, probability)
    best_iteration = getattr(model, "best_iteration", None)
    return {
        "validation_ap": float(ap),
        "validation_pr_auc_trapezoidal": float(pr_auc),
        "validation_roc_auc": float(roc),
        "best_iteration": (
            int(best_iteration) if best_iteration is not None else None
        ),
    }


def main() -> None:
    all_features = list(RINGS_1_4_FEATURES)
    X_train_all, y_train = read_master_file(
        TRAIN_FILE, all_features, TRAIN_SAMPLE_ROWS, RANDOM_SEED
    )
    X_valid_all, y_valid = read_master_file(
        VALIDATION_FILE, all_features, VALIDATION_SAMPLE_ROWS, RANDOM_SEED + 1
    )

    all_results = []
    best_models = {}

    for feature_set_name, features in FEATURE_SETS.items():
        X_train = X_train_all.loc[:, features]
        X_valid = X_valid_all.loc[:, features]

        for config_name, config in CONFIGURATIONS.items():
            print("\n" + "-" * 76)
            print(
                f"{feature_set_name} | {config_name} | "
                f"{len(features)} features"
            )
            print("-" * 76)

            params = dict(config)
            params.update({
                "n_estimators": MAX_ESTIMATORS,
                "learning_rate": LEARNING_RATE,
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "n_jobs": -1,
                "random_state": RANDOM_SEED,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            })

            model = XGBClassifier(**params)
            started = time.perf_counter()
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_valid, y_valid)],
                verbose=100,
            )
            elapsed_minutes = (time.perf_counter() - started) / 60.0

            metrics = evaluate(model, X_valid, y_valid)
            row = {
                "feature_set": feature_set_name,
                "configuration": config_name,
                "n_features": len(features),
                **metrics,
                "training_minutes": elapsed_minutes,
                **config,
            }
            all_results.append(row)
            best_models[(feature_set_name, config_name)] = (model, metrics["validation_ap"])

            print(
                f"AP={metrics['validation_ap']:.6f}; "
                f"PR-AUC={metrics['validation_pr_auc_trapezoidal']:.6f}; "
                f"ROC-AUC={metrics['validation_roc_auc']:.6f}; "
                f"best_iteration={metrics['best_iteration']}"
            )

    results = pd.DataFrame(all_results)
    results.to_csv(OUTPUT_DIR / "xgb_hyperparameter_results.csv", index=False)

    # Save the best model for future use
    for feature_set_name in FEATURE_SETS:
        subset = results[results["feature_set"] == feature_set_name]
        best_row = subset.loc[subset["validation_ap"].idxmax()]
        best_model, _ = best_models[
            (feature_set_name, best_row["configuration"])
        ]
        output_name = (
            "xgb_best_local.json"
            if feature_set_name == "Local"
            else "xgb_best_rings14.json"
        )
        best_model.save_model(MODEL_DIR / output_name)
        print(
            f"Best {feature_set_name}: {best_row['configuration']} "
            f"(AP={best_row['validation_ap']:.6f})"
        )

    # Plot results
    pivot = results.pivot(
        index="configuration", columns="feature_set", values="validation_ap"
    ).reindex(["Shallow", "Baseline", "Regularized", "Deep"])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_xlabel("XGBoost configuration")
    ax.set_ylabel("Validation Average Precision")
    ax.set_title("XGBoost Hyperparameter Comparison")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Feature set")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "xgb_hyperparameter_validation_comparison.png",
        dpi=300,
    )
    plt.close(fig)

    (OUTPUT_DIR / "run_configuration.json").write_text(
        json.dumps({
            "train_file": str(TRAIN_FILE),
            "validation_file": str(VALIDATION_FILE),
            "train_sample_rows": TRAIN_SAMPLE_ROWS,
            "validation_sample_rows": VALIDATION_SAMPLE_ROWS,
            "max_estimators": MAX_ESTIMATORS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
            "configurations": CONFIGURATIONS,
        }, indent=2),
        encoding="utf-8",
    )

    del best_models, X_train_all, X_valid_all
    gc.collect()
    print(f"\nSaved hyperparameter results to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
