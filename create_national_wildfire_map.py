# Creates image of fires actoss lower 48 for power point

from __future__ import annotations

from getpass import getpass
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import psycopg2
from psycopg2 import sql

DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "postgres"
DB_USER = "postgres"

FIRE_SCHEMA = "raw"
FIRE_TABLE = "fires"

GRID_SCHEMA = "processed"
GRID_TABLE = "grid_5km"

MIN_FIRE_SIZE = 0.5
START_YEAR = 2000
END_YEAR = 2023
BIN_SIZE_DEGREES = 0.25
PROJECTED_CRS = 5070

# Geographic envelope used only to identify the lower-48 grid extent.
CONUS_LON_MIN, CONUS_LON_MAX = -125.0, -66.0
CONUS_LAT_MIN, CONUS_LAT_MAX = 24.0, 50.0

EXCLUDED_CAUSES = (
    r"recreation|ceremony|debris|open burning|"
    r"missing|undefined|undetermined|unknown"
)

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "historical_wildfire_locations_conus.png"
)

def get_geometry_column(
    cursor,
    schema: str,
    table: str,
    preferred_type: str | None = None,
) -> tuple[str, int]:
    cursor.execute(
        """
        SELECT f_geometry_column, srid, type
        FROM geometry_columns
        WHERE f_table_schema = %s
          AND f_table_name = %s
        """,
        (schema, table),
    )
    rows = cursor.fetchall()

    if not rows:
        raise RuntimeError(
            f"No PostGIS geometry column found for {schema}.{table}."
        )

    if preferred_type:
        for column, srid, geometry_type in rows:
            if geometry_type.upper() == preferred_type.upper():
                return column, int(srid)

    column, srid, _ = rows[0]
    return column, int(srid)


def get_columns(cursor, schema: str, table: str) -> dict[str, str]:
    cursor.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        """,
        (schema, table),
    )
    return {row[0].lower(): row[0] for row in cursor.fetchall()}


def find_column(
    columns: dict[str, str],
    candidates: list[str],
    description: str,
) -> str:
    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]

    raise RuntimeError(
        f"Could not identify {description}.\n"
        f"Available columns: {list(columns.values())}"
    )

def load_fire_bins(connection) -> pd.DataFrame:
    with connection.cursor() as cursor:
        fire_geom, fire_srid = get_geometry_column(
            cursor, FIRE_SCHEMA, FIRE_TABLE, preferred_type="POINT"
        )
        fire_columns = get_columns(cursor, FIRE_SCHEMA, FIRE_TABLE)

        size_col = find_column(
            fire_columns, ["fire_size"], "fire size column"
        )
        year_col = find_column(
            fire_columns, ["fire_year"], "fire year column"
        )
        cause_col = find_column(
            fire_columns,
            ["nwcg_general_cause", "stat_cause_descr"],
            "fire cause column",
        )

    print(
        f"Reading {FIRE_SCHEMA}.{FIRE_TABLE} "
        f"(geometry={fire_geom}, SRID={fire_srid})"
    )

    # aggregate it to the center of its 0.25-degree bin.
    query = sql.SQL(
        """
        WITH qualifying_fires AS
        (
            SELECT
                ST_X(ST_Transform(f.{geom}, 4326)) AS lon,
                ST_Y(ST_Transform(f.{geom}, 4326)) AS lat
            FROM {schema}.{table} AS f
            WHERE f.{size} > %s
              AND f.{year} BETWEEN %s AND %s
              AND f.{cause} IS NOT NULL
              AND LOWER(f.{cause}::text) !~ %s
              AND f.{geom} IS NOT NULL
        )
        SELECT
            (
                FLOOR(lon / %s) * %s + %s / 2.0
            )::double precision AS lon,
            (
                FLOOR(lat / %s) * %s + %s / 2.0
            )::double precision AS lat,
            COUNT(*)::bigint AS fire_count
        FROM qualifying_fires
        WHERE lon BETWEEN %s AND %s
          AND lat BETWEEN %s AND %s
        GROUP BY 1, 2
        """
    ).format(
        geom=sql.Identifier(fire_geom),
        schema=sql.Identifier(FIRE_SCHEMA),
        table=sql.Identifier(FIRE_TABLE),
        size=sql.Identifier(size_col),
        year=sql.Identifier(year_col),
        cause=sql.Identifier(cause_col),
    )

    params = (
        MIN_FIRE_SIZE,
        START_YEAR,
        END_YEAR,
        EXCLUDED_CAUSES,
        BIN_SIZE_DEGREES,
        BIN_SIZE_DEGREES,
        BIN_SIZE_DEGREES,
        BIN_SIZE_DEGREES,
        BIN_SIZE_DEGREES,
        BIN_SIZE_DEGREES,
        CONUS_LON_MIN,
        CONUS_LON_MAX,
        CONUS_LAT_MIN,
        CONUS_LAT_MAX,
    )

    bins = pd.read_sql_query(query.as_string(connection), connection, params=params)

    if bins.empty:
        raise RuntimeError(
            "No qualifying fires were returned. Check the filters and table."
        )

    bins["fire_count"] = bins["fire_count"].astype(np.int64)
    print(f"Occupied 0.25-degree bins: {len(bins):,}")
    print(f"Qualifying fire records in plotted extent: {bins['fire_count'].sum():,}")
    return bins


def load_conus_grid_bounds(connection) -> tuple[float, float, float, float]:
    with connection.cursor() as cursor:
        grid_geom, grid_srid = get_geometry_column(
            cursor, GRID_SCHEMA, GRID_TABLE
        )

    print(
        f"Reading lower-48 map extent from "
        f"{GRID_SCHEMA}.{GRID_TABLE} (SRID={grid_srid})"
    )

    query = sql.SQL(
        """
        WITH conus_cells AS
        (
            SELECT
                ST_Transform(
                    ST_PointOnSurface({geom}),
                    4326
                ) AS point_4326
            FROM {schema}.{table}
        )
        , projected_cells AS
        (
            SELECT ST_Transform(point_4326, %s) AS point_projected
            FROM conus_cells
            WHERE ST_X(point_4326) BETWEEN %s AND %s
              AND ST_Y(point_4326) BETWEEN %s AND %s
        )
        SELECT
            MIN(ST_X(point_projected)) AS xmin,
            MIN(ST_Y(point_projected)) AS ymin,
            MAX(ST_X(point_projected)) AS xmax,
            MAX(ST_Y(point_projected)) AS ymax
        FROM projected_cells
        """
    ).format(
        geom=sql.Identifier(grid_geom),
        schema=sql.Identifier(GRID_SCHEMA),
        table=sql.Identifier(GRID_TABLE),
    )

    params = (
        PROJECTED_CRS,
        CONUS_LON_MIN,
        CONUS_LON_MAX,
        CONUS_LAT_MIN,
        CONUS_LAT_MAX,
    )
    bounds = pd.read_sql_query(query.as_string(connection), connection, params=params)

    if bounds.empty or bounds.iloc[0].isna().any():
        raise RuntimeError(
            "Could not calculate contiguous-U.S. grid extent from PostGIS."
        )

    return tuple(float(bounds.iloc[0][k]) for k in ("xmin", "ymin", "xmax", "ymax"))



def create_map(
    bins: pd.DataFrame,
    bounds: tuple[float, float, float, float],
) -> None:
    points = gpd.GeoDataFrame(
        bins.copy(),
        geometry=gpd.points_from_xy(bins["lon"], bins["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=PROJECTED_CRS)

    counts = points["fire_count"].to_numpy(dtype=np.float64)
    vmax = float(counts.max())
    if vmax <= 1:
        raise RuntimeError("Logarithmic color scale requires bin counts > 1.")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
    })
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)

    scatter = ax.scatter(
        points.geometry.x,
        points.geometry.y,
        c=counts,
        cmap="YlOrRd",
        norm=LogNorm(vmin=1, vmax=vmax),
        s=7,
        alpha=0.82,
        linewidths=0,
        rasterized=True,
    )

    xmin, ymin, xmax, ymax = bounds
    margin_x = (xmax - xmin) * 0.035
    margin_y = (ymax - ymin) * 0.035
    ax.set_xlim(xmin - margin_x, xmax + margin_x)
    ax.set_ylim(ymin - margin_y, ymax + margin_y)

    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title(
        "Historical Wildfire Locations Across the Contiguous U.S.",
        pad=12,
        fontweight="bold",
    )

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
        fraction=0.035,
        pad=0.02,
    )
    colorbar.set_label("Fire records per 0.25° cell", rotation=90, labelpad=10)

    legend_handle = Line2D(
        [0], [0],
        marker="o",
        linestyle="none",
        markerfacecolor="#E76F51",
        markeredgecolor="none",
        markersize=5,
        label="Occupied 0.25° grid cell",
    )
    ax.legend(
        handles=[legend_handle],
        loc="lower left",
        frameon=True,
        framealpha=0.9,
        fontsize=8,
    )

    fig.subplots_adjust(left=0.02, right=0.92, top=0.91, bottom=0.04)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved map: {OUTPUT_PATH}")

def main() -> None:
    password = getpass(f"PostgreSQL password for {DB_USER}: ")
    connection = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=password,
    )

    try:
        bins = load_fire_bins(connection)
        bounds = load_conus_grid_bounds(connection)
    finally:
        connection.close()

    create_map(bins, bounds)


if __name__ == "__main__":
    main()
