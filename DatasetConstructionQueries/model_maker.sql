SET work_mem = '256MB';
SET maintenance_work_mem = '512MB';
SET max_parallel_workers_per_gather = 4;

--Creates Final Dataset
CREATE SCHEMA IF NOT EXISTS model;

CREATE INDEX IF NOT EXISTS fire_targets_date_idx
ON processed.fire_targets (target_date);

CREATE INDEX IF NOT EXISTS fire_targets_date_target_idx
ON processed.fire_targets (target_date, fire_next_7d);

CREATE INDEX IF NOT EXISTS yearly_weather_grid_year_idx
ON processed.grid_weather_stations_yearly
(
    grid_id,
    observation_year
);

CREATE INDEX IF NOT EXISTS yearly_weather_grid_year_distance_idx
ON processed.grid_weather_stations_yearly
(
    grid_id,
    observation_year,
    distance_meters
);

CREATE INDEX IF NOT EXISTS weather_daily_clean_station_date_idx
ON processed.weather_daily_clean (station_id, date);

ANALYZE processed.weather_daily_clean;

CREATE INDEX IF NOT EXISTS annual_grid_features_grid_year_idx
ON processed.annual_grid_features
(
    grid_id,
    year
);

CREATE INDEX IF NOT EXISTS drought_weekly_grid_date_idx
ON processed.drought_weekly
(
    grid_id,
    drought_date DESC
);

CREATE INDEX IF NOT EXISTS fire_targets_grid_fire_date_idx
ON processed.fire_targets (grid_id, fire_next_7d, target_date);

ANALYZE processed.fire_targets;

ANALYZE processed.fire_targets;
ANALYZE processed.grid_weather_stations_yearly;
ANALYZE raw.weather_daily;
ANALYZE processed.annual_grid_features;
ANALYZE processed.drought_weekly;


# Converts old drought maping to current grid
DROP TABLE IF EXISTS model.current_to_old_grid;

CREATE TABLE model.current_to_old_grid AS
WITH ranked AS
(
    SELECT
        new_grid_id AS grid_id,
        old_grid_id,

        ROW_NUMBER() OVER
        (
            PARTITION BY new_grid_id
            ORDER BY
                overlap_m2 DESC,
                old_grid_id
        ) AS rn

    FROM processed.grid_5km_landcover_mapping

    WHERE overlap_m2 > 0
)

SELECT
    grid_id,
    old_grid_id
FROM ranked
WHERE rn = 1;

CREATE UNIQUE INDEX current_to_old_grid_pk
ON model.current_to_old_grid (grid_id);

CREATE INDEX current_to_old_grid_old_idx
ON model.current_to_old_grid (old_grid_id);

ANALYZE model.current_to_old_grid;

-- 3:1 random saple negatives:positives
DROP TABLE IF EXISTS model.sampled_targets;


CREATE TABLE model.sampled_targets AS

WITH

grid_ids AS
(
    SELECT ARRAY_AGG(grid_id ORDER BY grid_id) AS ids
    FROM processed.grid_5km
),

positives AS
(
    SELECT
        grid_id,
        target_date,
        1 AS fire_next_7d,

        CASE
            WHEN target_date BETWEEN DATE '2000-01-01'
                                 AND DATE '2016-12-31'
                THEN 'train'

            WHEN target_date BETWEEN DATE '2017-01-01'
                                 AND DATE '2020-12-31'
                THEN 'validation'

            WHEN target_date BETWEEN DATE '2021-01-01'
                                 AND DATE '2023-12-24'
                THEN 'test'
        END AS split

    FROM processed.fire_targets

    WHERE target_date BETWEEN DATE '2000-01-01'
                          AND DATE '2023-12-24'
),

positive_counts AS
(
    SELECT
        split,
        COUNT(*) AS positive_count
    FROM positives
    WHERE split IS NOT NULL
    GROUP BY split
),


-- Generate negatives
negative_candidates AS
(
    SELECT
        pc.split,

        (
            gi.ids[
                1 + FLOOR(
                    RANDOM()
                    * ARRAY_LENGTH(
                        gi.ids,
                        1
                    )
                )::INT
            ]
        )::BIGINT AS grid_id,

        (
            CASE pc.split

                WHEN 'train' THEN
                    DATE '2000-01-01'
                    +
                    FLOOR(
                        RANDOM()
                        *
                        (
                            DATE '2016-12-31'
                            - DATE '2000-01-01'
                            + 1
                        )
                    )::INT

                WHEN 'validation' THEN
                    DATE '2017-01-01'
                    +
                    FLOOR(
                        RANDOM()
                        *
                        (
                            DATE '2020-12-31'
                            - DATE '2017-01-01'
                            + 1
                        )
                    )::INT

                WHEN 'test' THEN
                    DATE '2021-01-01'
                    +
                    FLOOR(
                        RANDOM()
                        *
                        (
                            DATE '2023-12-24'
                            - DATE '2021-01-01'
                            + 1
                        )
                    )::INT

            END
        )::DATE AS target_date,

        gs.n AS candidate_number

    FROM positive_counts pc

    CROSS JOIN grid_ids gi

    CROSS JOIN LATERAL generate_series(
        1,
        CEIL(
            pc.positive_count * 3.05
        )::BIGINT
    ) AS gs(n)
),


-- Remove Positives from the negatives
valid_negatives AS
(
    SELECT
        n.split,
        n.grid_id,
        n.target_date,
        n.candidate_number

    FROM negative_candidates n

    WHERE NOT EXISTS
    (
        SELECT 1

        FROM processed.fire_targets f

        WHERE f.grid_id = n.grid_id
          AND f.target_date = n.target_date
    )
),


-- Remove negatives from the negatives
unique_negatives AS
(
    SELECT
        split,
        grid_id,
        target_date,
        MIN(candidate_number) AS first_candidate

    FROM valid_negatives

    GROUP BY
        split,
        grid_id,
        target_date
),


-- Ensure exactly 3 negatives per positive
selected_negatives AS
(
    SELECT
        n.split,
        n.grid_id,
        n.target_date,
        0 AS fire_next_7d,

        ROW_NUMBER() OVER
        (
            PARTITION BY n.split
            ORDER BY n.first_candidate
        ) AS negative_rank,

        pc.positive_count

    FROM unique_negatives n

    JOIN positive_counts pc
        ON n.split = pc.split
)

-- Make into one dataset
SELECT
    grid_id,
    target_date,
    fire_next_7d,
    split

FROM positives

UNION ALL

SELECT
    grid_id,
    target_date,
    fire_next_7d,
    split

FROM selected_negatives

WHERE negative_rank <= positive_count * 3;

-- Index
CREATE UNIQUE INDEX sampled_targets_pk
ON model.sampled_targets
(
    grid_id,
    target_date
);

CREATE INDEX sampled_targets_split_idx
ON model.sampled_targets
(
    split
);

ANALYZE model.sampled_targets;

SELECT
    split,
    COUNT(*) AS total_rows,

    COUNT(*) FILTER (
        WHERE fire_next_7d = 1
    ) AS positives,

    COUNT(*) FILTER (
        WHERE fire_next_7d = 0
    ) AS negatives,

    ROUND(
        COUNT(*) FILTER (
            WHERE fire_next_7d = 0
        )::NUMERIC
        /
        NULLIF(
            COUNT(*) FILTER (
                WHERE fire_next_7d = 1
            ),
            0
        ),
        4
    ) AS negative_positive_ratio

FROM model.sampled_targets

GROUP BY split

ORDER BY
    CASE split
        WHEN 'train' THEN 1
        WHEN 'validation' THEN 2
        WHEN 'test' THEN 3
    END;


-- Select a weather station for every target
DROP TABLE IF EXISTS model.target_weather_station;

CREATE TABLE model.target_weather_station AS
SELECT
    t.grid_id,
    t.target_date,
    ws.station_id,
    ws.distance_km

FROM model.sampled_targets t

JOIN LATERAL
(
    SELECT
        gws.station_id,
        gws.distance_km

    FROM processed.grid_weather_stations_yearly gws

    JOIN processed.weather_daily_clean w
        ON w.station_id = gws.station_id
       AND w.date = t.target_date

    WHERE gws.grid_id = t.grid_id
      AND gws.observation_year = EXTRACT(YEAR FROM t.target_date)::INT
      AND w.prcp_mm IS NOT NULL
      AND w.tmax_c IS NOT NULL
      AND w.tmin_c IS NOT NULL

    ORDER BY
        gws.distance_meters,
        gws.station_id

    LIMIT 1
) ws
ON TRUE;

CREATE UNIQUE INDEX target_weather_station_pk
ON model.target_weather_station (grid_id, target_date);

CREATE INDEX target_weather_station_station_date_idx
ON model.target_weather_station (station_id, target_date);

ANALYZE model.target_weather_station;


-- Create weather features
DROP TABLE IF EXISTS model.weather_features;

CREATE TABLE model.weather_features AS

SELECT
    t.grid_id,
    t.target_date,
    tws.station_id,
    tws.distance_km AS weather_station_distance_km,

    -- Prediction day
    current_day.prcp_mm,
    current_day.tmax_c,
    current_day.tmin_c,
    (current_day.tmax_c - current_day.tmin_c) AS temp_range_c,

    -- 7 days
    hist.prcp_7d_sum_mm,
    hist.tmax_7d_avg_c,
    hist.tmin_7d_avg_c,
    hist.dry_days_7d,

    -- 30 days
    hist.prcp_30d_sum_mm,
    hist.tmax_30d_avg_c,
    hist.tmin_30d_avg_c,
    hist.dry_days_30d,

    -- 60 days
    hist.prcp_60d_sum_mm,
    hist.tmax_60d_avg_c,
    hist.tmin_60d_avg_c,
    hist.dry_days_60d,

    -- 90 days
    hist.prcp_90d_sum_mm,
    hist.tmax_90d_avg_c,
    hist.tmin_90d_avg_c,
    hist.dry_days_90d

FROM model.sampled_targets t

-- Find closest complete station
JOIN LATERAL
(
    SELECT
        gws.station_id,
        gws.distance_km

    FROM processed.grid_weather_stations_yearly gws

    JOIN processed.weather_daily_clean w
        ON w.station_id = gws.station_id
       AND w.date = t.target_date

    WHERE gws.grid_id = t.grid_id
      AND gws.observation_year = EXTRACT(YEAR FROM t.target_date)::INT
      AND w.prcp_mm IS NOT NULL
      AND w.tmax_c IS NOT NULL
      AND w.tmin_c IS NOT NULL

    ORDER BY
        gws.distance_meters,
        gws.station_id

    LIMIT 1
) tws
ON TRUE

-- todays weather
JOIN LATERAL
(
    SELECT
        w.prcp_mm,
        w.tmax_c,
        w.tmin_c
    FROM processed.weather_daily_clean w
    WHERE w.station_id = tws.station_id
      AND w.date = t.target_date
    LIMIT 1
) current_day
ON TRUE

-- compute historical weather windows
JOIN LATERAL
(
    SELECT
        -- 7 days
        SUM(w.prcp_mm) FILTER (WHERE w.date >= t.target_date - 6) AS prcp_7d_sum_mm,
        AVG(w.tmax_c)  FILTER (WHERE w.date >= t.target_date - 6) AS tmax_7d_avg_c,
        AVG(w.tmin_c)  FILTER (WHERE w.date >= t.target_date - 6) AS tmin_7d_avg_c,
        COUNT(*)       FILTER (WHERE w.date >= t.target_date - 6 AND w.prcp_mm = 0) AS dry_days_7d,

        -- 30 days
        SUM(w.prcp_mm) FILTER (WHERE w.date >= t.target_date - 29) AS prcp_30d_sum_mm,
        AVG(w.tmax_c)  FILTER (WHERE w.date >= t.target_date - 29) AS tmax_30d_avg_c,
        AVG(w.tmin_c)  FILTER (WHERE w.date >= t.target_date - 29) AS tmin_30d_avg_c,
        COUNT(*)       FILTER (WHERE w.date >= t.target_date - 29 AND w.prcp_mm = 0) AS dry_days_30d,

        -- 60 days
        SUM(w.prcp_mm) FILTER (WHERE w.date >= t.target_date - 59) AS prcp_60d_sum_mm,
        AVG(w.tmax_c)  FILTER (WHERE w.date >= t.target_date - 59) AS tmax_60d_avg_c,
        AVG(w.tmin_c)  FILTER (WHERE w.date >= t.target_date - 59) AS tmin_60d_avg_c,
        COUNT(*)       FILTER (WHERE w.date >= t.target_date - 59 AND w.prcp_mm = 0) AS dry_days_60d,

        -- 90 days
        SUM(w.prcp_mm) AS prcp_90d_sum_mm,
        AVG(w.tmax_c)  AS tmax_90d_avg_c,
        AVG(w.tmin_c)  AS tmin_90d_avg_c,
        COUNT(*)       FILTER (WHERE w.prcp_mm = 0) AS dry_days_90d

    FROM processed.weather_daily_clean w
    WHERE w.station_id = tws.station_id
      AND w.date BETWEEN t.target_date - 89 AND t.target_date
) hist
ON TRUE;

CREATE UNIQUE INDEX weather_features_pk
ON model.weather_features (grid_id, target_date);

CREATE INDEX weather_features_station_date_idx
ON model.weather_features (station_id, target_date);

ANALYZE model.weather_features;


-- Create Dourght Features
DROP TABLE IF EXISTS model.drought_features;

CREATE TABLE model.drought_features AS
SELECT
    t.grid_id,
    t.target_date,

    COALESCE(d.drought_value, 0)        AS drought_value,
    COALESCE(d.drought_4wk_avg, 0.0)    AS drought_4wk_avg,
    COALESCE(d.drought_8wk_avg, 0.0)    AS drought_8wk_avg,
    COALESCE(d.drought_12wk_avg, 0.0)   AS drought_12wk_avg,
    COALESCE(d.weeks_d1_plus_12wk, 0)  AS weeks_d1_plus_12wk,
    COALESCE(d.weeks_d2_plus_12wk, 0)  AS weeks_d2_plus_12wk,
    COALESCE(d.weeks_d3_plus_12wk, 0)  AS weeks_d3_plus_12wk,
    COALESCE(d.max_drought_12wk, 0)     AS max_drought_12wk

FROM model.sampled_targets t

LEFT JOIN LATERAL
(
    SELECT
        MAX(CASE WHEN x.rn = 1 THEN x.drought_val END) AS drought_value,
        ROUND(AVG(x.drought_val) FILTER (WHERE x.rn <= 4), 4)  AS drought_4wk_avg,
        ROUND(AVG(x.drought_val) FILTER (WHERE x.rn <= 8), 4)  AS drought_8wk_avg,
        ROUND(AVG(x.drought_val) FILTER (WHERE x.rn <= 12), 4) AS drought_12wk_avg,
        COUNT(*) FILTER (WHERE x.rn <= 12 AND x.drought_val >= 1) AS weeks_d1_plus_12wk,
        COUNT(*) FILTER (WHERE x.rn <= 12 AND x.drought_val >= 2) AS weeks_d2_plus_12wk,
        COUNT(*) FILTER (WHERE x.rn <= 12 AND x.drought_val >= 3) AS weeks_d3_plus_12wk,
        MAX(x.drought_val) FILTER (WHERE x.rn <= 12) AS max_drought_12wk

    FROM
    (
        SELECT
            dw.drought_date,
            GREATEST(dw.drought_value, 0) AS drought_val,
            ROW_NUMBER() OVER (ORDER BY dw.drought_date DESC) AS rn
        FROM processed.drought_weekly dw
        WHERE dw.grid_id = t.grid_id
          AND dw.drought_date <= t.target_date
        ORDER BY dw.drought_date DESC
        LIMIT 12
    ) x
) d ON TRUE;

-- Create primary key index and gather table statistics for optimized ML joins
CREATE UNIQUE INDEX drought_features_pk ON model.drought_features (grid_id, target_date);
ANALYZE model.drought_features;

-- Create Fire History Features
DROP TABLE IF EXISTS model.fire_history_features;

CREATE TABLE model.fire_history_features AS
SELECT
    t.grid_id,
    t.target_date,

    COALESCE(fh.fire_count_30d, 0)   AS fire_count_30d,
    COALESCE(fh.fire_count_90d, 0)   AS fire_count_90d,
    COALESCE(fh.fire_count_365d, 0)  AS fire_count_365d,
    COALESCE(fh.fire_count_3yr, 0)   AS fire_count_3yr,
    fh.days_since_last_fire

FROM model.sampled_targets t

LEFT JOIN LATERAL
(
    SELECT
        COUNT(*) FILTER (WHERE ft.target_date >= t.target_date - 30)   AS fire_count_30d,
        COUNT(*) FILTER (WHERE ft.target_date >= t.target_date - 90)   AS fire_count_90d,
        COUNT(*) FILTER (WHERE ft.target_date >= t.target_date - 365)  AS fire_count_365d,
        COUNT(*) FILTER (WHERE ft.target_date >= t.target_date - 1095) AS fire_count_3yr,
        (t.target_date - MAX(ft.target_date))::INT                     AS days_since_last_fire

    FROM processed.fire_targets ft

    WHERE ft.grid_id = t.grid_id
      AND ft.fire_next_7d = 1
      AND ft.target_date < t.target_date - 6

) fh
ON TRUE;

CREATE UNIQUE INDEX fire_history_features_pk
ON model.fire_history_features (grid_id, target_date);

ANALYZE model.fire_history_features;

-- Create master train table
DROP TABLE IF EXISTS model.train_master;

CREATE TABLE model.train_master AS
SELECT
    t.grid_id,
    t.target_date,
    t.fire_next_7d,

    -- Weather Features
    w.weather_station_distance_km,
    w.prcp_mm,
    w.tmax_c,
    w.tmin_c,
    w.temp_range_c,
    w.prcp_7d_sum_mm,
    w.tmax_7d_avg_c,
    w.tmin_7d_avg_c,
    w.dry_days_7d,
    w.prcp_30d_sum_mm,
    w.tmax_30d_avg_c,
    w.tmin_30d_avg_c,
    w.dry_days_30d,
    w.prcp_60d_sum_mm,
    w.tmax_60d_avg_c,
    w.tmin_60d_avg_c,
    w.dry_days_60d,
    w.prcp_90d_sum_mm,
    w.tmax_90d_avg_c,
    w.tmin_90d_avg_c,
    w.dry_days_90d,

    -- Drought Features
    d.drought_value,
    d.drought_4wk_avg,
    d.drought_8wk_avg,
    d.drought_12wk_avg,
    d.weeks_d1_plus_12wk,
    d.weeks_d2_plus_12wk,
    d.weeks_d3_plus_12wk,
    d.max_drought_12wk,

    -- Fire History Features 
    f.fire_count_30d,
    f.fire_count_90d,
    f.fire_count_365d,
    f.fire_count_3yr,
    f.days_since_last_fire,

    -- Annual Grid & K-Ring Features
    g.pop_count_5km_local, 
    g.pop_density_5k_local, 
    g.water_ice_pct_local, 
    g.developed_pct_local, 
    g.barren_pct_local, 
    g.forest_pct_local, 
    g.shrub_pct_local, 
    g.grassland_pct_local, 
    g.pasture_pct_local, 
    g.cropland_pct_local, 
    g.wetland_pct_local, 
    g.pop_count_5km_ring1, 
    g.pop_density_5k_ring1, 
    g.pop_count_5km_ring2, 
    g.pop_density_5k_ring2, 
    g.pop_count_5km_ring3, 
    g.pop_density_5k_ring3, 
    g.pop_count_5km_ring4, 
    g.pop_density_5k_ring4, 
    g.pop_count_5km_ring5, 
    g.pop_density_5k_ring5, 
    g.water_ice_pct_ring1, 
    g.developed_pct_ring1, 
    g.barren_pct_ring1, 
    g.forest_pct_ring1, 
    g.shrub_pct_ring1, 
    g.grassland_pct_ring1, 
    g.pasture_pct_ring1, 
    g.cropland_pct_ring1, 
    g.wetland_pct_ring1, 
    g.water_ice_pct_ring2, 
    g.developed_pct_ring2, 
    g.barren_pct_ring2, 
    g.forest_pct_ring2, 
    g.shrub_pct_ring2, 
    g.grassland_pct_ring2, 
    g.pasture_pct_ring2, 
    g.cropland_pct_ring2, 
    g.wetland_pct_ring2, 
    g.water_ice_pct_ring3, 
    g.developed_pct_ring3, 
    g.barren_pct_ring3, 
    g.forest_pct_ring3, 
    g.shrub_pct_ring3, 
    g.grassland_pct_ring3, 
    g.pasture_pct_ring3, 
    g.cropland_pct_ring3, 
    g.wetland_pct_ring3, 
    g.water_ice_pct_ring4, 
    g.developed_pct_ring4, 
    g.barren_pct_ring4, 
    g.forest_pct_ring4, 
    g.shrub_pct_ring4, 
    g.grassland_pct_ring4, 
    g.pasture_pct_ring4, 
    g.cropland_pct_ring4, 
    g.wetland_pct_ring4, 
    g.water_ice_pct_ring5, 
    g.developed_pct_ring5, 
    g.barren_pct_ring5, 
    g.forest_pct_ring5, 
    g.shrub_pct_ring5, 
    g.grassland_pct_ring5, 
    g.pasture_pct_ring5, 
    g.cropland_pct_ring5, 
    g.wetland_pct_ring5

FROM model.sampled_targets t

LEFT JOIN model.weather_features w
    ON w.grid_id = t.grid_id 
   AND w.target_date = t.target_date

LEFT JOIN model.drought_features d
    ON d.grid_id = t.grid_id 
   AND d.target_date = t.target_date

LEFT JOIN model.fire_history_features f
    ON f.grid_id = t.grid_id 
   AND f.target_date = t.target_date

LEFT JOIN processed.annual_grid_features g
    ON g.grid_id = t.grid_id 
   AND g.year = EXTRACT(YEAR FROM t.target_date)::INT

WHERE t.split = 'train';

CREATE UNIQUE INDEX train_master_pk ON model.train_master (grid_id, target_date);
ANALYZE model.train_master;


-- Create final validation table
DROP TABLE IF EXISTS model.validation_master;

CREATE TABLE model.validation_master AS
SELECT
    t.grid_id,
    t.target_date,
    t.fire_next_7d,

    -- Weather Features
    w.weather_station_distance_km,
    w.prcp_mm,
    w.tmax_c,
    w.tmin_c,
    w.temp_range_c,
    w.prcp_7d_sum_mm,
    w.tmax_7d_avg_c,
    w.tmin_7d_avg_c,
    w.dry_days_7d,
    w.prcp_30d_sum_mm,
    w.tmax_30d_avg_c,
    w.tmin_30d_avg_c,
    w.dry_days_30d,
    w.prcp_60d_sum_mm,
    w.tmax_60d_avg_c,
    w.tmin_60d_avg_c,
    w.dry_days_60d,
    w.prcp_90d_sum_mm,
    w.tmax_90d_avg_c,
    w.tmin_90d_avg_c,
    w.dry_days_90d,

    -- Drought Features
    d.drought_value,
    d.drought_4wk_avg,
    d.drought_8wk_avg,
    d.drought_12wk_avg,
    d.weeks_d1_plus_12wk,
    d.weeks_d2_plus_12wk,
    d.weeks_d3_plus_12wk,
    d.max_drought_12wk,

    -- Fire History Features
    f.fire_count_30d,
    f.fire_count_90d,
    f.fire_count_365d,
    f.fire_count_3yr,
    f.days_since_last_fire,

    -- Annual Grid & K-Ring Features
    g.pop_count_5km_local, 
    g.pop_density_5k_local, 
    g.water_ice_pct_local, 
    g.developed_pct_local, 
    g.barren_pct_local, 
    g.forest_pct_local, 
    g.shrub_pct_local, 
    g.grassland_pct_local, 
    g.pasture_pct_local, 
    g.cropland_pct_local, 
    g.wetland_pct_local, 
    g.pop_count_5km_ring1, 
    g.pop_density_5k_ring1, 
    g.pop_count_5km_ring2, 
    g.pop_density_5k_ring2, 
    g.pop_count_5km_ring3, 
    g.pop_density_5k_ring3, 
    g.pop_count_5km_ring4, 
    g.pop_density_5k_ring4, 
    g.pop_count_5km_ring5, 
    g.pop_density_5k_ring5, 
    g.water_ice_pct_ring1, 
    g.developed_pct_ring1, 
    g.barren_pct_ring1, 
    g.forest_pct_ring1, 
    g.shrub_pct_ring1, 
    g.grassland_pct_ring1, 
    g.pasture_pct_ring1, 
    g.cropland_pct_ring1, 
    g.wetland_pct_ring1, 
    g.water_ice_pct_ring2, 
    g.developed_pct_ring2, 
    g.barren_pct_ring2, 
    g.forest_pct_ring2, 
    g.shrub_pct_ring2, 
    g.grassland_pct_ring2, 
    g.pasture_pct_ring2, 
    g.cropland_pct_ring2, 
    g.wetland_pct_ring2, 
    g.water_ice_pct_ring3, 
    g.developed_pct_ring3, 
    g.barren_pct_ring3, 
    g.forest_pct_ring3, 
    g.shrub_pct_ring3, 
    g.grassland_pct_ring3, 
    g.pasture_pct_ring3, 
    g.cropland_pct_ring3, 
    g.wetland_pct_ring3, 
    g.water_ice_pct_ring4, 
    g.developed_pct_ring4, 
    g.barren_pct_ring4, 
    g.forest_pct_ring4, 
    g.shrub_pct_ring4, 
    g.grassland_pct_ring4, 
    g.pasture_pct_ring4, 
    g.cropland_pct_ring4, 
    g.wetland_pct_ring4, 
    g.water_ice_pct_ring5, 
    g.developed_pct_ring5, 
    g.barren_pct_ring5, 
    g.forest_pct_ring5, 
    g.shrub_pct_ring5, 
    g.grassland_pct_ring5, 
    g.pasture_pct_ring5, 
    g.cropland_pct_ring5, 
    g.wetland_pct_ring5

FROM model.sampled_targets t

LEFT JOIN model.weather_features w
    ON w.grid_id = t.grid_id 
   AND w.target_date = t.target_date

LEFT JOIN model.drought_features d
    ON d.grid_id = t.grid_id 
   AND d.target_date = t.target_date

LEFT JOIN model.fire_history_features f
    ON f.grid_id = t.grid_id 
   AND f.target_date = t.target_date

LEFT JOIN processed.annual_grid_features g
    ON g.grid_id = t.grid_id 
   AND g.year = EXTRACT(YEAR FROM t.target_date)::INT

WHERE t.split = 'validation';

CREATE UNIQUE INDEX validation_master_pk ON model.validation_master (grid_id, target_date);
ANALYZE model.validation_master;


-- Create final test master table
DROP TABLE IF EXISTS model.test_master;

CREATE TABLE model.test_master AS
SELECT
    t.grid_id,
    t.target_date,
    t.fire_next_7d,

    -- Weather Features
    w.weather_station_distance_km,
    w.prcp_mm,
    w.tmax_c,
    w.tmin_c,
    w.temp_range_c,
    w.prcp_7d_sum_mm,
    w.tmax_7d_avg_c,
    w.tmin_7d_avg_c,
    w.dry_days_7d,
    w.prcp_30d_sum_mm,
    w.tmax_30d_avg_c,
    w.tmin_30d_avg_c,
    w.dry_days_30d,
    w.prcp_60d_sum_mm,
    w.tmax_60d_avg_c,
    w.tmin_60d_avg_c,
    w.dry_days_60d,
    w.prcp_90d_sum_mm,
    w.tmax_90d_avg_c,
    w.tmin_90d_avg_c,
    w.dry_days_90d,

    -- Drought Features
    d.drought_value,
    d.drought_4wk_avg,
    d.drought_8wk_avg,
    d.drought_12wk_avg,
    d.weeks_d1_plus_12wk,
    d.weeks_d2_plus_12wk,
    d.weeks_d3_plus_12wk,
    d.max_drought_12wk,

    -- Fire History Features
    f.fire_count_30d,
    f.fire_count_90d,
    f.fire_count_365d,
    f.fire_count_3yr,
    f.days_since_last_fire,

    -- Annual Grid & K-Ring Features
    g.pop_count_5km_local, 
    g.pop_density_5k_local, 
    g.water_ice_pct_local, 
    g.developed_pct_local, 
    g.barren_pct_local, 
    g.forest_pct_local, 
    g.shrub_pct_local, 
    g.grassland_pct_local, 
    g.pasture_pct_local, 
    g.cropland_pct_local, 
    g.wetland_pct_local, 
    g.pop_count_5km_ring1, 
    g.pop_density_5k_ring1, 
    g.pop_count_5km_ring2, 
    g.pop_density_5k_ring2, 
    g.pop_count_5km_ring3, 
    g.pop_density_5k_ring3, 
    g.pop_count_5km_ring4, 
    g.pop_density_5k_ring4, 
    g.pop_count_5km_ring5, 
    g.pop_density_5k_ring5, 
    g.water_ice_pct_ring1, 
    g.developed_pct_ring1, 
    g.barren_pct_ring1, 
    g.forest_pct_ring1, 
    g.shrub_pct_ring1, 
    g.grassland_pct_ring1, 
    g.pasture_pct_ring1, 
    g.cropland_pct_ring1, 
    g.wetland_pct_ring1, 
    g.water_ice_pct_ring2, 
    g.developed_pct_ring2, 
    g.barren_pct_ring2, 
    g.forest_pct_ring2, 
    g.shrub_pct_ring2, 
    g.grassland_pct_ring2, 
    g.pasture_pct_ring2, 
    g.cropland_pct_ring2, 
    g.wetland_pct_ring2, 
    g.water_ice_pct_ring3, 
    g.developed_pct_ring3, 
    g.barren_pct_ring3, 
    g.forest_pct_ring3, 
    g.shrub_pct_ring3, 
    g.grassland_pct_ring3, 
    g.pasture_pct_ring3, 
    g.cropland_pct_ring3, 
    g.wetland_pct_ring3, 
    g.water_ice_pct_ring4, 
    g.developed_pct_ring4, 
    g.barren_pct_ring4, 
    g.forest_pct_ring4, 
    g.shrub_pct_ring4, 
    g.grassland_pct_ring4, 
    g.pasture_pct_ring4, 
    g.cropland_pct_ring4, 
    g.wetland_pct_ring4, 
    g.water_ice_pct_ring5, 
    g.developed_pct_ring5, 
    g.barren_pct_ring5, 
    g.forest_pct_ring5, 
    g.shrub_pct_ring5, 
    g.grassland_pct_ring5, 
    g.pasture_pct_ring5, 
    g.cropland_pct_ring5, 
    g.wetland_pct_ring5

FROM model.sampled_targets t

LEFT JOIN model.weather_features w
    ON w.grid_id = t.grid_id 
   AND w.target_date = t.target_date

LEFT JOIN model.drought_features d
    ON d.grid_id = t.grid_id 
   AND d.target_date = t.target_date

LEFT JOIN model.fire_history_features f
    ON f.grid_id = t.grid_id 
   AND f.target_date = t.target_date

LEFT JOIN processed.annual_grid_features g
    ON g.grid_id = t.grid_id 
   AND g.year = EXTRACT(YEAR FROM t.target_date)::INT

WHERE t.split = 'test';

CREATE UNIQUE INDEX test_master_pk ON model.test_master (grid_id, target_date);
ANALYZE model.test_master;

-- Final Checks
SELECT
    'train' AS dataset,

    COUNT(*) AS rows,

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 1
    ) AS positives,

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 0
    ) AS negatives,

    ROUND
    (
        COUNT(*) FILTER
        (
            WHERE fire_next_7d = 0
        )::NUMERIC
        /
        NULLIF
        (
            COUNT(*) FILTER
            (
                WHERE fire_next_7d = 1
            ),
            0
        ),
        4
    ) AS negative_positive_ratio

FROM model.train_master

UNION ALL

SELECT
    'validation',

    COUNT(*),

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 1
    ),

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 0
    ),

    ROUND
    (
        COUNT(*) FILTER
        (
            WHERE fire_next_7d = 0
        )::NUMERIC
        /
        NULLIF
        (
            COUNT(*) FILTER
            (
                WHERE fire_next_7d = 1
            ),
            0
        ),
        4
    )

FROM model.validation_master

UNION ALL

SELECT
    'test',

    COUNT(*),

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 1
    ),

    COUNT(*) FILTER
    (
        WHERE fire_next_7d = 0
    ),

    ROUND
    (
        COUNT(*) FILTER
        (
            WHERE fire_next_7d = 0
        )::NUMERIC
        /
        NULLIF
        (
            COUNT(*) FILTER
            (
                WHERE fire_next_7d = 1
            ),
            0
        ),
        4
    )

FROM model.test_master;


-- Wether and drought check
SELECT
    'train' AS dataset,

    COUNT(*) AS rows,

    COUNT(*) FILTER
    (
        WHERE prcp_mm IS NOT NULL
          AND tmax_c IS NOT NULL
          AND tmin_c IS NOT NULL
    ) AS complete_weather,

    COUNT(*) FILTER
    (
        WHERE drought_value IS NOT NULL
    ) AS drought_available

FROM model.train_master

UNION ALL

SELECT
    'validation',

    COUNT(*),

    COUNT(*) FILTER
    (
        WHERE prcp_mm IS NOT NULL
          AND tmax_c IS NOT NULL
          AND tmin_c IS NOT NULL
    ),

    COUNT(*) FILTER
    (
        WHERE drought_value IS NOT NULL
    )

FROM model.validation_master

UNION ALL

SELECT
    'test',

    COUNT(*),

    COUNT(*) FILTER
    (
        WHERE prcp_mm IS NOT NULL
          AND tmax_c IS NOT NULL
          AND tmin_c IS NOT NULL
    ),

    COUNT(*) FILTER
    (
        WHERE drought_value IS NOT NULL
    )

FROM model.test_master;

SELECT
    AVG(prcp_7d_sum_mm) AS avg_prcp_7d,
    MAX(prcp_7d_sum_mm) AS max_prcp_7d,

    AVG(tmax_7d_avg_c) AS avg_tmax_7d,
    AVG(tmin_7d_avg_c) AS avg_tmin_7d,

    AVG(dry_days_7d) AS avg_dry_days_7d,

    AVG(drought_12wk_avg) AS avg_drought_12wk,

    MAX(max_drought_12wk) AS max_drought_12wk

FROM model.train_master;