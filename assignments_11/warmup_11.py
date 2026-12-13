# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 11

from prefect import task
from prefect.logging import get_run_logger

# --- Prefect Orchestration ---

# Prefect Question 1
# A task is one focused unit of work, such as an API call or a database write.
# Prefect tracks each task by itself. It has its own state (Completed,
# Failed), its own logs, and its own retry settings.
# A flow is the function that calls the tasks in order. It sets the order of
# the steps and passes data from one task to the next. Prefect tracks the
# whole run as one flow run.
#
# The Celsius to Fahrenheit helper: I would not use @task on it.
# It is a pure calculation in memory. It has no I/O, so it cannot fail for a
# short-term reason, and it never needs a retry. It runs in a tiny fraction
# of a second. A task adds tracking overhead and fills the UI with a task run
# that tells me nothing. A normal Python function is the better choice. I would
# call it from inside a task or a flow.


# Prefect Question 2
# The answer is the decorator line. The function below is a stub, so the file
# can run.
@task(retries=3, retry_delay_seconds=30)
def call_api(): ...


# Prefect Question 3
# I would open the Prefect UI (run "prefect server start", then go to
# http://localhost:4200). I would open the failed flow run, click the
# transform task run, and open its Logs tab.
# I expect to find:
#   - The Python traceback. It shows the exception type, the message, and the
#     line in my code where the task stopped. This is the main clue.
#   - The print output from before the failure, for example "Records to
#     transform" or LLM errors. This shows how far the task got.
#   - The task state "Failed" with the error message. If the task has retries,
#     the logs show each attempt.
#   - The start time, the end time, and the run time. A very short run points
#     to a quick error. A very long run can point to a timeout.
# The extract and load_raw tasks show Completed, so their data is already in
# weather_raw. The load_enriched task never ran, because it needs the output
# of the transform task. The flow run state is Failed.


# --- Production Patterns ---

# Production Question 1
# raise_for_status() checks the HTTP status code of the response. If the code
# is 4xx or 5xx, it raises an exception (requests.HTTPError). If the code is
# fine, it does nothing.
# The if/print version only prints a message. The code keeps running. The
# print also does not stop anything or trigger a retry.
#
# When the API returns a 500 error:
#   - With raise_for_status(): the task fails right there. Prefect marks it as
#     Failed and retries it if retries are set. The error is in the logs.
#     The downstream tasks do not run. No bad data is written.
#   - With if/print: the task keeps going with the error response. It may fail
#     later with a confusing error, such as a KeyError, that hides the real
#     cause. Or it may return an empty list and end as Completed. Then the
#     downstream tasks run on empty or bad data. The pipeline looks like it
#     worked, but the data is wrong.
# A visible failure is safer than bad data that nobody notices.

# Production Question 2
# upsert protects me from duplicate rows and from errors on rows that already
# exist.
# In this case, the crash happened in the transform step. By then, load_raw
# had already written all 365 rows to weather_raw. When I re-run from the
# beginning, extract and load_raw run again with the same dates.
# With upsert and on_conflict="date", each row with an existing date is
# updated in place. The table stays at 365 rows, and the pipeline moves on to
# the transform step.
# With plain insert, the rows already exist. My weather_raw table has date as
# the primary key, so the database rejects the insert with a duplicate key
# error (code 23505), the same error I saw in Week 9. The load_raw task would
# fail, and the pipeline would stop before it reaches the transform step. I
# would have to delete the rows by hand. If the table had no primary key, the
# insert would instead add 365 duplicate rows, for 730 in total.


# Production Question 3
@task
def report_enriched_upserts(enrichment_records: list) -> None:
    logger = get_run_logger()
    logger.info(f"Upserted {len(enrichment_records)} enrichment records")


# Production Question 4
# The incremental check reads the dates that are already in weather_enriched.
# The transform task then processes only the rows with dates that are not
# there. This makes the pipeline idempotent. If I run it again after it has
# finished, it finds nothing new to do. The table stays in the same state,
# and the finished rows are left alone.
#
# If I removed the check, every run would send all 365 records through the ML
# model and the LLM. The results would be:
#   - Cost: I would pay for 365 LLM calls on every run, even when no new data
#     arrived.
#   - Time: the LLM step is the slowest part. In my Week 10 run, it took about
#     6 minutes for 367 records. Every re-run would wait that long again.
#   - Data correctness: the LLM does not give the same text each time. The
#     summaries already in the table would be replaced with new wording for no
#     reason. If an LLM call failed in the re-run, a good summary could be
#     replaced by the fallback text.
