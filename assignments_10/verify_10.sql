-- Amir Daniali
-- https://github.com/amirdaniali
-- Code The Dream  PyAICC 26.4
-- Week 10

-- Query 1: Dates with no enrichment
SELECT r.date
FROM weather_raw AS r
LEFT JOIN weather_enriched AS e ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Result BEFORE running transform_10.py:
-- Expected: one row for every date in weather_raw, because weather_enriched
-- is still empty. That is 367 rows (365 days from 2023, plus the two rows
-- 2026-12-08 and 2026-12-09 from warmup_09.py). The first date should be
-- 2023-01-01 and the last date should be 2026-12-09.
-- The result: 367 rows with multiple dates attached.
-- Supabase tells me that "Results are automatically limited to preserve browser performance,
-- in particular if your query returns an exceptionally large number of rows.
-- You may change or remove this limit from the toolbar above."
-- So I had to change the limit to No Limits and run again which produced the correct number of rows.
-- The results can be found in the csv file Query_1_results_before.csv

-- Result AFTER running transform_10.py:
-- Expected: 0 rows, because every row in weather_raw now has a matching row in
-- weather_enriched. (A date would still appear if the script skipped it
-- because of missing weather values.)
-- Actual return: 0 rows. This matches our expectations.


-- Query 2: Good vs. not good
SELECT
    good_for_running,
    COUNT(*) AS day_count
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running DESC;

-- Result:
-- | good_for_running | day_count |
-- | ---------------- | --------- |
-- | true             | 122       |
-- | false            | 245       |


-- Questions
--
-- 1. How did the result of Query 1 change between the two runs? What does
--    that tell me about the incremental processing in Step 1?
-- Before the transform, Query 1 listed every date in weather_raw, because
-- nothing was enriched. After the transform, it should list no dates. The
-- Step 1 code does the same check in Python: it reads the dates in
-- weather_enriched and processes only the dates that are not there. The
-- empty result after the run shows that every raw date now has an enriched
-- row. It also means a second run would find 0 records to process. It would
-- make no LLM calls.
-- Initially the row counts were 367. After running the transform file it changed to 0.
-- Running transform.py a second time prints: "To process this run" as 0 which is the correct behavior.
-- Results for second time: 11:46:59.682 | INFO    | Task run 'read_unprocessed_records-7d5' - Raw records in weather_raw: 367
-- 11:46:59.684 | INFO    | Task run 'read_unprocessed_records-7d5' - Already enriched: 367
-- 11:46:59.688 | INFO    | Task run 'read_unprocessed_records-7d5' - To process this run: 0

--
-- 2. Does the result of Query 2 match the good-day count my Python code
--    printed in Step 5?
-- It does match. Both point to the same table. The Python line "Days classified
-- as good for running" counts the rows where good_for_running is true. That
-- is the day_count in the true row of Query 2. As indicated on the results section above, both good days are 122.
-- This matches our terminal output which indicated 122 days classified as good for running. The bad days count also
-- checks out because 367 (total) - 122 (true) is 245 (false).
