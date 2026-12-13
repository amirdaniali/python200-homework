-- Amir Daniali
-- https://github.com/amirdaniali
-- Code The Dream  PyAICC 26.4
-- Week 11


-- Query 1: Raw table summary
SELECT
    COUNT(*)        AS total_rows,
    MAX(loaded_at)  AS latest_loaded_at
FROM weather_raw;


-- I expect 367 rows (365 days from 2023, plus the two warmup rows).
-- Result:
-- | total_rows | latest_loaded_at              |
-- | ---------- | ----------------------------- |
-- | 367        | 2026-12-09 23:57:15.132328+00 |

-- Query 2: Enriched table summary
SELECT
    COUNT(*)           AS total_rows,
    MAX(enriched_at)   AS latest_enriched_at,
    ROUND(
        (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true) * 100.0
        / COUNT(*),
        1
    ) AS pct_good_days
FROM weather_enriched;

-- I expect 367 rows. The foreign key means weather_enriched cannot have more
-- rows than weather_raw. In Week 10, 122 of 367 days were good, which gives
-- 122 * 100.0 / 367 = 33.2 percent.

-- Result:
-- | total_rows | latest_enriched_at            | pct_good_days |
-- | ---------- | ----------------------------- | ------------- |
-- | 367        | 2026-12-13 18:17:22.181963+00 | 33.2          |


-- Questions
--
-- 1. Are the most recent loaded_at and enriched_at timestamps from the
--    pipeline run I just finished?
-- I expect no. Both columns use DEFAULT now(). The default fills in the
-- value only when a row is first inserted. The upsert in load_raw does not
-- send a loaded_at value, so a row that already exists keeps its old
-- loaded_at. All 365 weather rows were first inserted in Week 9, and the two
-- warmup rows in the Week 9 warmup. So the latest loaded_at should still be
-- from the Week 9 project run.
-- The enriched_at column works the same way. The transform task read the
-- dates already in weather_enriched and skipped them. All 367 dates were
-- enriched in Week 10, so this run had nothing new to process and wrote no new
-- rows. The latest enriched_at should be from the Week 10 run.
-- If the timestamps show the time of this run instead, then the upsert did
-- update them, and this explanation is wrong.
-- latest_enriched_at is 2026-12-13 which is today when I edited the tables but latest_loaded_at is  2026-12-09 which is
-- when the table was populated for week 9.
-- Pipeline printed "Records to transform" is 0 which matches out expectations of 0, and skipping 365.
--
-- 2. Is my percentage of good days for running what I expected for my city?
-- Yes. The output directly matches what we could calculate from last week's assignment results.