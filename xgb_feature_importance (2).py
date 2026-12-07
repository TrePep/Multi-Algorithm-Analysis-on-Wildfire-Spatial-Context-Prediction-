# Feature importance

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "xgb_final_artifacts" / "xgb_best_rings14.json"
OUTPUT_FILE = BASE_DIR / "xgb_feature_importance_by_group.png"


LOCAL_COLOR = "blue"
RING_COLOR = "red"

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


FALLBACK_FEATURES = LOCAL_FEATURES + [
    feature for ring in range(1, 5) for feature in ring_features(ring)
]

# Group features into overarcing buckets
GROUP_ORDER = [
    "Historical Fire Activity",
    "Weather",
    "Drought",
    "Land Cover",
    "Population",
    "Calendar Seasonality",
]

def classify_feature(feature: str) -> tuple[str, str]:
    name = feature.lower()
    is_ring = re.search(r"_ring[1-4]$", name) is not None
    source = "Surrounding Rings 1-4 Features" if is_ring else "Local Cell and Date Features"

    if any(term in name for term in (
        "fire_count", "days_since_last_fire", "fire_history",
        "wildfire", "ignition",
    )):
        category = "Historical Fire Activity"
    elif any(term in name for term in (
        "drought", "weeks_d1", "weeks_d2", "weeks_d3", "max_drought",
    )):
        category = "Drought"
    elif any(term in name for term in (
        "prcp", "precip", "tmax", "tmin", "temp", "dry_days",
        "weather", "station", "wind", "humidity", "vpd",
    )):
        category = "Weather"
    elif "pop_count" in name or "pop_density" in name or name.startswith("pop_"):
        category = "Population"
    elif any(term in name for term in (
        "water_ice", "developed", "barren", "forest", "shrub",
        "grassland", "pasture", "cropland", "wetland",
    )):
        category = "Land Cover"
    elif any(term in name for term in (
        "day_of_year", "doy", "season", "month",
    )):
        category = "Calendar Seasonality"
    else:
        raise ValueError(
            f"Feature '{feature}' does not fit one of the six chart buckets. "
            "Review the feature name and add an explicit classification rather "
            "than silently excluding it."
        )

    return source, category


def load_model_and_features():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained Rings 1-4 model not found:\n{MODEL_FILE}\n\n"
            "Place xgb_best_rings14.json in the xgb_final_artifacts folder, "
            "or change MODEL_FILE at the top of this script."
        )

    model = XGBClassifier()
    model.load_model(str(MODEL_FILE))

    feature_names = model.get_booster().feature_names
    if feature_names is None:
        if model.get_booster().num_features() != len(FALLBACK_FEATURES):
            raise ValueError(
                "The model has no stored feature names and its feature count "
                f"({model.get_booster().num_features()}) does not match the "
                f"documented fallback schema ({len(FALLBACK_FEATURES)})."
            )
        feature_names = FALLBACK_FEATURES
    else:
        feature_names = [str(name) for name in feature_names]

    if len(feature_names) != 91:
        raise ValueError(
            f"Expected the Local + Rings 1-4 model to have 91 features; "
            f"found {len(feature_names)}. Confirm that the correct model is loaded."
        )

    return model, feature_names


def get_total_gain(model: XGBClassifier, feature_names: list[str]) -> dict[str, float]:
    raw_gain = model.get_booster().get_score(importance_type="total_gain")
    gains = {name: 0.0 for name in feature_names}

    for key, value in raw_gain.items():
        if key in gains:
            gains[key] = float(value)
        else:
            match = re.fullmatch(r"f(\d+)", str(key))
            if match:
                index = int(match.group(1))
                if index < len(feature_names):
                    gains[feature_names[index]] = float(value)

    return gains


def main():
    model, feature_names = load_model_and_features()
    gains = get_total_gain(model, feature_names)
    total_gain = sum(gains.values())
    if not np.isfinite(total_gain) or total_gain <= 0:
        raise RuntimeError("The trained model contains no positive total split gain.")

    records = []
    for feature in feature_names:
        source, category = classify_feature(feature)
        records.append({
            "feature": feature,
            "source": source,
            "category": category,
            "gain": gains[feature],
        })

    feature_table = pd.DataFrame(records)
    source_order = [
        "Local Cell and Date Features",
        "Surrounding Rings 1-4 Features",
    ]

    grouped = feature_table.groupby(["category", "source"])["gain"].sum()
    rows = []
    for category in GROUP_ORDER:
        local_gain = float(grouped.get((category, source_order[0]), 0.0))
        ring_gain = float(grouped.get((category, source_order[1]), 0.0))
        category_total = local_gain + ring_gain
        if category_total > 0:
            rows.append({
                "category": category,
                "local_pct": 100.0 * local_gain / total_gain,
                "ring_pct": 100.0 * ring_gain / total_gain,
                "total_pct": 100.0 * category_total / total_gain,
            })

    summary = pd.DataFrame(rows).sort_values("total_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    y = np.arange(len(summary))
    local = summary["local_pct"].to_numpy()
    rings = summary["ring_pct"].to_numpy()
    totals = summary["total_pct"].to_numpy()

    ax.barh(
        y, local, color=LOCAL_COLOR, height=0.58,
        label="Local Cell and Date Features",
    )
    ax.barh(
        y, rings, left=local, color=RING_COLOR, height=0.58,
        label="Surrounding Rings 1-4 Features",
    )

    max_total = float(totals.max())
    for yi, local_value, ring_value, total_value in zip(y, local, rings, totals):
        if local_value >= 2.5:
            ax.text(
                local_value / 2, yi, f"{local_value:.1f}%",
                ha="center", va="center", color="white",
                fontsize=10, fontweight="bold",
            )
        if ring_value >= 2.5:
            ax.text(
                local_value + ring_value / 2, yi, f"{ring_value:.1f}%",
                ha="center", va="center", color="white",
                fontsize=10, fontweight="bold",
            )
        ax.text(
            total_value + max_total * 0.015, yi, f"{total_value:.1f}%",
            ha="left", va="center", color="#171717",
            fontsize=10, fontweight="bold",
        )

    labels = [
        "Calendar Seasonality\n(Sine and Cosine Day of Year)"
        if category == "Calendar Seasonality" else category
        for category in summary["category"]
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel(
        "Share of Total XGBoost Split Gain (%)",
        fontsize=11, fontweight="bold", labelpad=10,
    )
    ax.set_title(
        "XGBoost Feature Importance by Group",
        fontsize=15, fontweight="bold", loc="left", pad=16,
    )
    ax.set_xlim(0, max_total * 1.16)
    ax.set_xticks(np.arange(0, np.ceil(max_total / 10) * 10 + 1, 10))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right", frameon=True, fontsize=9,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
