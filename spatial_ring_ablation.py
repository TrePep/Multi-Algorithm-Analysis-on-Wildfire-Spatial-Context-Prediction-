# Spatial ring ablination scrip in order to ascertain the importance of each spatial ring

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
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_FILE = DATA_DIR / "train_master.csv"
VALIDATION_FILE = DATA_DIR / "validation_master.csv"

OUTPUT_DIR = BASE_DIR / "xgb_ring_ablation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COLUMN = "target_date"
TARGET_COLUMN = "fire_next_7d"

# For my 16 gb of ram
TRAIN_SAMPLE_ROWS = 2_000_000
VALIDATION_SAMPLE_ROWS = 1_000_000
RANDOM_SEED = 42

XGB_PARAMS = {
    "n_estimators": 700,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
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
    WEATHER_FEATURES
    + DROUGHT_FEATURES
    + FIRE_HISTORY_FEATURES
    + LOCAL_GRID_FEATURES
    + CALENDAR_FEATURES
)

def ring_features(ring_number: int) -> list[str]:
    return [
        f"pop_count_5km_ring{ring_number}",
        f"pop_density_5k_ring{ring_number}",
        f"water_ice_pct_ring{ring_number}",
        f"developed_pct_ring{ring_number}",
        f"barren_pct_ring{ring_number}",
        f"forest_pct_ring{ring_number}",
        f"shrub_pct_ring{ring_number}",
        f"grassland_pct_ring{ring_number}",
        f"pasture_pct_ring{ring_number}",
        f"cropland_pct_ring{ring_number}",
        f"wetland_pct_ring{ring_number}",
    ]

FEATURE_SETS = {"Local only": list(LOCAL_FEATURES)}
_accumulated = list(LOCAL_FEATURES)
for _ring in range(1, 6):
    _accumulated += ring_features(_ring)
    FEATURE_SETS[f"Local + Ring 1-{_ring}"] = list(_accumulated)

def read_master_file(path: Path, features: list[str], sample_rows: int | None,
                     seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            "Can't find file"
        )

    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        frame = pd.read_parquet(path, columns=list(set(
            features + [DATE_COLUMN, TARGET_COLUMN]
        )))
    elif suffix == ".csv":
        wanted = set(features + [DATE_COLUMN, TARGET_COLUMN])
        frame = pd.read_csv(
            path,
            usecols=lambda col: col in wanted,
            dtype={c: np.float32 for c in features if c not in CALENDAR_FEATURES},
            low_memory=False,
        )
    else:
        raise ValueError(f"Unsupported data format: {path.suffix}. Use CSV or Parquet.")

    missing_core = [
        c for c in features
        if c not in CALENDAR_FEATURES and c not in frame.columns
    ]
    for c in missing_core:
        raise ValueError(f"{path.name} is missing required feature column: {c}")

    if DATE_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} is missing {DATE_COLUMN}.")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} is missing {TARGET_COLUMN}.")

    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        raise ValueError(f"{path.name} contains invalid dates in {DATE_COLUMN}.")

    day = frame[DATE_COLUMN].dt.dayofyear.astype(np.float32)
    angle = (2.0 * np.pi * day / 365.25).astype(np.float32)
    if "day_of_year_sin" not in frame.columns:
        frame["day_of_year_sin"] = np.sin(angle).astype(np.float32)
    if "day_of_year_cos" not in frame.columns:
        frame["day_of_year_cos"] = np.cos(angle).astype(np.float32)

    for col in features:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(np.float32)
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    frame[TARGET_COLUMN] = pd.to_numeric(
        frame[TARGET_COLUMN], errors="coerce"
    )
    frame = frame.loc[frame[TARGET_COLUMN].isin([0, 1])].copy()

    if sample_rows is not None and len(frame) > sample_rows:
        frame = frame.sample(n=sample_rows, random_state=seed)

    X = frame.loc[:, features].copy()
    y = frame[TARGET_COLUMN].astype(np.int8).to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{path.name} sample does not contain both classes. "
            "Increase the sample size or check the target column."
        )
    return X, y

def main() -> None:
    all_features = FEATURE_SETS["Local + Ring 1-5"]

    print("Loading training and validation files...")
    X_train_all, y_train = read_master_file(
        TRAIN_FILE, all_features, TRAIN_SAMPLE_ROWS, RANDOM_SEED
    )
    X_valid_all, y_valid = read_master_file(
        VALIDATION_FILE, all_features, VALIDATION_SAMPLE_ROWS, RANDOM_SEED + 1
    )

    records = []
    for label, features in FEATURE_SETS.items():
        print("\n" + "=" * 72)
        print(f"Training {label}: {len(features)} features")
        print("=" * 72)

        model = XGBClassifier(**XGB_PARAMS)
        started = time.perf_counter()
        model.fit(
            X_train_all.loc[:, features],
            y_train,
            eval_set=[(X_valid_all.loc[:, features], y_valid)],
            verbose=100,
        )
        fit_minutes = (time.perf_counter() - started) / 60.0

        pred = model.predict_proba(X_valid_all.loc[:, features])[:, 1]
        ap = average_precision_score(y_valid, pred)
        roc = roc_auc_score(y_valid, pred)

        slug = label.lower().replace(" + ", "_").replace(" ", "_").replace("-", "_")
        model_path = OUTPUT_DIR / f"xgb_{slug}.json"
        model.save_model(model_path)

        records.append({
            "feature_set": label,
            "n_features": len(features),
            "validation_ap": ap,
            "validation_roc_auc": roc,
            "training_minutes": fit_minutes,
            "model_file": model_path.name,
        })

        del model, pred
        gc.collect()

    results = pd.DataFrame(records)
    local_ap = float(
        results.loc[results["feature_set"] == "Local only", "validation_ap"].iloc[0]
    )
    results["ap_gain_vs_local"] = results["validation_ap"] - local_ap
    results.to_csv(OUTPUT_DIR / "spatial_ring_ablation_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        results["feature_set"], results["validation_ap"],
        marker="o", linewidth=2
    )
    ax.set_xlabel("Feature set")
    ax.set_ylabel("Validation Average Precision")
    ax.set_title("Cumulative Spatial-Ring XGBoost Ablation")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "spatial_ring_ablation_validation_ap.png", dpi=300)
    plt.close(fig)

    (OUTPUT_DIR / "run_configuration.json").write_text(
        json.dumps({
            "train_file": str(TRAIN_FILE),
            "validation_file": str(VALIDATION_FILE),
            "train_sample_rows": TRAIN_SAMPLE_ROWS,
            "validation_sample_rows": VALIDATION_SAMPLE_ROWS,
            "random_seed": RANDOM_SEED,
            "xgb_parameters": XGB_PARAMS,
            "feature_sets": {k: len(v) for k, v in FEATURE_SETS.items()},
        }, indent=2),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
