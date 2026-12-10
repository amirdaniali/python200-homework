# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 9


import os
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client

BASE_DIR = Path(__file__).parent

# Load variables from a .env file that sits next to this script.
# The .env file should contain SUPABASE_URL and SUPABASE_KEY (never commit it).
load_dotenv(BASE_DIR / ".env")

# The weather_raw table has one row per day. Its columns are:
#   date (primary key), temperature_2m_max, temperature_2m_min,
#   precipitation_sum, wind_speed_10m_max, loaded_at (filled in automatically).
# The four weather columns are listed here for reference.
WEATHER_COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


# --- Supabase Connection ---

# Q1
# supabase-py needs two pieces of information to connect to a project:
#   1. The project URL (looks like https://abcdefgh.supabase.co). This tells
#      the library WHICH Supabase project to talk to.
#   2. An API key (the "anon" / public key, or the "service_role" key). This
#      tells Supabase WHO is making the request and what they may do.
# Both are found in the Supabase dashboard under Project Settings -> API
# (newer dashboards split this into "Data API" for the URL and "API Keys" for
# the keys; the menu names change a little over time).
# They should never be hardcoded in a script because the script gets
# committed to Git and shared. Anyone who finds the key can read, change, or
# delete the data in the database (the service_role key bypasses all
# security), and a leaked key that is hardcoded is painful to rotate because
# it is baked into every copy of the code. Keeping them in a .env file
# (which is listed in .gitignore) keeps secrets out of version control.


# Q2
def get_client() -> Client:
    """Load credentials from the environment and return a Supabase client."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    # Collect every missing variable so the error message is complete.
    missing = []
    if not url:
        missing.append("SUPABASE_URL")
    if not key:
        missing.append("SUPABASE_KEY")
    if missing:
        raise ValueError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            f"Add them to the .env file at {BASE_DIR / '.env'}."
        )

    return create_client(url, key)


# Q3
# Row Level Security (RLS) is a PostgreSQL feature where you write policies
# that decide, row by row, which rows each user is allowed to select, insert,
# update, or delete. The database itself enforces the rules, so even if
# someone has your API URL and the public key, they only see the rows the
# policies allow.
# I disabled it on my tables for this course because our scripts connect with
# a single key and there are no logged-in users. With RLS enabled and no
# policies written, Supabase would block (or return zero rows for) our
# reads and writes, so turning it off keeps the exercises simple.
# In a real application with many users I would keep it enabled, for example
# a banking app, a health-records app, or a notes / to-do app where each user
# must only ever see their own rows. There the public key is exposed in the
# browser or mobile app, so RLS is the only thing stopping one user from
# reading another user's data.


# --- supabase-py CRUD ---


# CRUD Q1
def insert_test_record(supabase):
    """Insert one row into weather_raw using today's date and made-up values."""
    record = {
        "date": date.today().isoformat(),
        # Temperatures and precipitation come from the 2026-04-14 hourly data in
        # weather_raw.json; wind speed is not in that file, so it is a made-up value.
        "temperature_2m_max": 29.0,
        "temperature_2m_min": 15.0,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 14.0,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    return response.data


# Q1 comment (running it twice):
# In my weather_raw table, date is the primary key, so the second run fails
# with a duplicate-key error (Postgres code 23505) because a row for today
# already exists. (Without that constraint it would silently insert a second
# row for the same day instead.)
# To make the call safe to run many times, replace .insert(record) with
# .upsert(record, on_conflict="date"), so a row for an existing date is
# updated instead of duplicated or rejected.
# First run: the insert worked. Supabase returned the new row for 2026-12-09
# (temperature_2m_max 29.0, temperature_2m_min 15.0, precipitation_sum 0.0,
# wind_speed_10m_max 14.0) with a loaded_at timestamp filled in by the database.
# When running insert_test_record for a second time, we get this error:
# postgrest.exceptions.APIError: {'message': 'duplicate key value violates unique constraint "weather_raw_pkey"', 'code': '23505', 'hint': None, 'details': 'Key (date)=(2026-12-09) already exists.'}


# CRUD Q2
def get_records_by_date_range(supabase, start, end):
    """Return all weather_raw rows where start <= date <= end (ISO strings)."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)  # date >= start
        .lte("date", end)  # date <= end
        .execute()
    )
    return response.data  # a list of row dictionaries


# CRUD Q3
# insert vs upsert in supabase-py:
#   - insert() always tries to add brand-new rows. If a row with the same
#     unique key (here, date) already exists, the request fails with a
#     duplicate-key error, or creates a duplicate if no unique constraint
#     exists.
#   - upsert() means "update or insert". It adds the row if the key is new,
#     and overwrites the existing row if the key already exists (you tell it
#     which column to check with on_conflict).
# Choose insert when the data is always new and a duplicate would signal a
# bug, e.g. logging each button click or each order in an events table.
# Choose upsert when the same record may arrive more than once or be
# corrected later, e.g. re-running a daily weather load, where the row for
# 2026-12-09 should be refreshed rather than duplicated.
def safe_upsert(supabase, records):
    """Upsert a list of records into weather_raw, keyed on date."""
    response = (
        supabase.table("weather_raw").upsert(records, on_conflict="date").execute()
    )
    # response.data holds the rows that were inserted or updated.
    print(f"safe_upsert: {len(response.data)} row(s) affected")
    # Result: safe_upsert: 2 row(s) affected
    # (response.data returns both inserted and updated rows, so this count does
    # not say which was which. Here, today's row was updated and yesterday's
    # row was newly inserted).
    return response.data


# --- Idempotency ---

# Idempotency Q1
# Idempotency means running an operation many times gives the same final
# result as running it once. It matters for data pipelines because pipelines
# fail and get re-run all the time (network drops, API timeouts, a laptop
# going to sleep, a scheduler retrying a job). If the pipeline is idempotent,
# the fix for any failure is simply "run it again". If it is not, every
# retry can corrupt the data, and someone has to clean up by hand.
# Example of what goes wrong: a non-idempotent script uses insert() to load
# 1,000 daily weather rows and crashes after row 600. When I restart it, it
# inserts all 1,000 rows again, so the first 600 days now exist twice (or the
# restart crashes immediately on duplicate-key errors, leaving the other 400
# rows never loaded). Averages and totals computed from the table are now
# wrong, and I cannot tell which rows are the duplicates. Using upsert() with
# date as the conflict key makes the restart safe: the 600 existing rows are
# just overwritten with the same values and the remaining 400 are added.


if __name__ == "__main__":
    supabase = get_client()

    # --- supabase-py CRUD ---

    # CRUD Q1
    inserted = insert_test_record(supabase)
    print("Q1 inserted:", inserted)
    # Result: Q1 inserted: [{'date': '2026-12-09', 'temperature_2m_max': 29.0, 'temperature_2m_min': 15.0, 'precipitation_sum': 0.0, 'wind_speed_10m_max': 14.0, 'loaded_at': '2026-12-09T23:42:03.538514+00:00'}]

    # CRUD Q2
    start = (date.today() - timedelta(days=1)).isoformat()
    end = date.today().isoformat()
    rows = get_records_by_date_range(supabase, start, end)
    print(f"Q2 rows between {start} and {end}:", rows)
    # Result: Q2 rows between 2026-12-08 and 2026-12-09: [{'date': '2026-12-09', 'temperature_2m_max': 29.0, 'temperature_2m_min': 15.0, 'precipitation_sum': 0.0, 'wind_speed_10m_max': 14.0, 'loaded_at': '2026-12-09T23:42:03.538514+00:00'}]
    # (Only today's row came back: the range 2026-12-08 to 2026-12-09 contains
    # the row from Q1, and no row for 2026-12-08 existed yet at that point.)

    # CRUD Q3
    test_records = [
        {
            "date": date.today().isoformat(),
            "temperature_2m_max": 29.5,  # changed slightly so the upsert visibly updates the row
            "temperature_2m_min": 15.0,
            "precipitation_sum": 0.0,
            "wind_speed_10m_max": 14.0,
        },
        {
            "date": (date.today() - timedelta(days=1)).isoformat(),
            # Temperatures and precipitation come from the 2026-04-13 hourly data in
            # weather_raw.json; wind speed is a made-up value.
            "temperature_2m_max": 25.5,
            "temperature_2m_min": 13.2,
            "precipitation_sum": 0.0,
            "wind_speed_10m_max": 12.0,
        },
    ]
    safe_upsert(supabase, test_records)

    # When I reviewed the results in the supabase dashboard, I could see today's result has a temperature_2m_max of
    # 29.5 and yesterday's is 25.5. Just as it should be.
