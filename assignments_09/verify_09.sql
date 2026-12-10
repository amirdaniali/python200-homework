-- Amir Daniali
-- https://github.com/amirdaniali
-- Code The Dream  PyAICC 26.4
-- Week 9

-- Query 1: Row count and date range
SELECT
    COUNT(*)  AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- | total_rows | earliest_date | latest_date |
-- | ---------- | ------------- | ----------- |
-- | 367        | 2023-01-01    | 2026-12-09  |


-- Query 2: Missing values
SELECT
    COUNT(*) AS rows_with_nulls
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- | rows_with_nulls |
-- | --------------- |
-- | 0               |


-- Questions
--
-- 1. Do my SQL results match my Python results from Step 4?
-- Yes, because both read the same table. The Python verify step
-- prints the total row count and the earliest and latest dates, which are the
-- same three values Query 1 returns (COUNT, MIN, MAX of date).
-- "Total rows in weather_raw", "Earliest date in weather_raw" and "Latest date
-- in weather_raw" all match the results I got back in the python terminal.
--
-- 2. Is the row count exactly what I expected for one year of daily data? Is
--    the latest date what I expected?
-- One year of daily data for 2023 should be 365 rows (2023 is not a leap
-- year), with the latest date 2023-12-31. But weather_raw is not only written
-- by project_09.py. Looking back at every place I wrote rows to it:
--   * warmup_09.py, CRUD Q1 (insert_test_record) inserted a row for 2026-12-09.
--   * warmup_09.py, CRUD Q3 (safe_upsert) upserted rows for 2026-12-09
--     (updating that same row) and 2026-12-08 (a new row).
--   * project_09.py upserted the 365 rows for 2023-01-01 to 2023-12-31, on
--     every run, updating them in place without adding new rows.
-- So the table holds 365 + 2 = 367 rows, and the latest date is 2026-12-09,
-- not 2023-12-31, because the two warmup rows were never deleted. The earliest
-- date is still 2023-01-01. If I had deleted those two warmup rows first, I
-- would see exactly 365 rows and a latest date of 2023-12-31.
-- As the query 1 demonstrated, this is true. We have 367 rows with the same dates visible here as well.