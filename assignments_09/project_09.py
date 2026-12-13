# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 9

# Video Link: https://amirdaniali.com/videos/Python200-Week9.mp4
import os
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv
from supabase import Client, create_client

BASE_DIR = Path(__file__).parent

# Load SUPABASE_URL and SUPABASE_KEY from the .env file next to this script.
load_dotenv(BASE_DIR / ".env")

# City of my choice: Charlotte, NC (same location the Week 4 classifier used).
CITY = "Charlotte, NC"
LATITUDE = 35.23
LONGITUDE = -80.84

START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

API_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def get_client() -> Client:
    """Load credentials from the environment and return a Supabase client."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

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


# --- Extract ---
def extract():
    """Fetch daily 2023 weather data for the chosen city from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": DAILY_VARIABLES,
        "timezone": "America/New_York",
    }

    # timeout is an addition to the lesson code: it stops the script from
    # hanging forever if the server never answers.
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()  # stop immediately on a 4xx / 5xx response
    data = response.json()

    # Print a summary of the response.
    daily = data["daily"]
    print(f"City: {CITY} (lat {data.get('latitude')}, lon {data.get('longitude')})")
    print("Timezone:", data.get("timezone"))
    print("Top-level keys in response:", list(data.keys()))
    print("Daily variables returned:", list(daily.keys()))
    print("Daily units:", data.get("daily_units"))
    print(f"Fetched {len(daily['time'])} daily records from Open-Meteo")
    print(f"Date range in response: {daily['time'][0]} to {daily['time'][-1]}")
    return daily


# --- Transform ---
def transform(daily):
    """Convert the columnar API response into a list of row dictionaries.

    The keys exactly match the column names in the weather_raw table. The API
    calls the date field "time", so it is renamed to "date" here.
    """
    records = [
        {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]

    # I keep incomplete records (None becomes NULL in Postgres), so no days are
    # dropped. Count them so any missing values are visible.
    incomplete = [r for r in records if any(v is None for v in r.values())]

    print(f"Prepared {len(records)} records")
    print("First record:", records[0])
    print("Last record: ", records[-1])
    print(f"Records with at least one missing (None) value: {len(incomplete)}")
    return records


# Step 2 question: how many records do I expect for a full year, and how many
# did I get? If they differ, what might explain it?
# For a full year of daily data I expect 365 records, because 2023 is not a
# leap year (a leap year such as 2024 would give 366). Each calendar day from
# 2023-01-01 to 2023-12-31 should appear exactly once.


# Results:
# Prepared 365 records.

# The number of results match my expectations. If the number I got were different, the likely explanations are: the API
# skipped some days; I accidentally filtered rows out (for example by dropping
# records that contain None values, which this script does not do); or the
# start_date / end_date in the request were not the full year.


# --- Load ---
def load(supabase, records):
    """Upsert all records into weather_raw, using date as the conflict key."""
    before = supabase.table("weather_raw").select("date", count="exact").execute()
    print(f"Rows in weather_raw before this load: {before.count}")

    response = (
        supabase.table("weather_raw").upsert(records, on_conflict="date").execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")

    after = supabase.table("weather_raw").select("date", count="exact").execute()
    print(f"Rows in weather_raw after this load: {after.count}")


# Step 3 question: I ran the script a second time. What does it tell me about
# idempotency?
# An idempotent operation gives the same end result no matter how many times
# it runs. Because the load uses upsert with on_conflict="date", a second run
# finds that each date already exists and updates that row in place instead
# of adding a new one. So the row count after the second run should equal the
# count after the first run: the table ends up in the same state whether the
# script ran once or many times. That makes the pipeline safe to re-run after
# a crash or a retry, which a plain insert would not be (it would fail on the
# primary key, or create duplicates without one).

# Results when running the script for the first successful time:
# Records with at least one missing (None) value: 0
# Rows in weather_raw before this load: 2
# Upserted 365 rows into weather_raw
# Rows in weather_raw after this load: 367
# Total rows in weather_raw:

# Results when ran a second time:
# Rows in weather_raw before this load: 367
# Upserted 365 rows into weather_raw
# Rows in weather_raw after this load: 367
# Total rows in weather_raw: 367


# --- Verify ---
def find_row_for_date(supabase, target_date):
    """Return the weather_raw row for target_date, or the nearest date's row."""
    exact = supabase.table("weather_raw").select("*").eq("date", target_date).execute()
    if exact.data:
        return exact.data[0]

    # Date is missing: look at the closest row on each side and pick the nearer.
    before = (
        supabase.table("weather_raw")
        .select("*")
        .lte("date", target_date)
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    after = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", target_date)
        .order("date")
        .limit(1)
        .execute()
    )
    candidates = before.data + after.data
    if not candidates:
        return None

    target = date.fromisoformat(target_date)
    return min(
        candidates,
        key=lambda row: abs((date.fromisoformat(row["date"]) - target).days),
    )


def verify(supabase):
    """Check the load with Python: row count, date range, one spot-check row."""
    count_response = (
        supabase.table("weather_raw").select("date", count="exact").execute()
    )
    print(f"Total rows in weather_raw: {count_response.count}")

    earliest = (
        supabase.table("weather_raw").select("date").order("date").limit(1).execute()
    )
    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )
    print("Earliest date in weather_raw:", earliest.data[0]["date"])
    print("Latest date in weather_raw:  ", latest.data[0]["date"])

    spot_check = find_row_for_date(supabase, "2023-07-04")
    print("Row for 2023-07-04 (or nearest date):", spot_check)


# Step 4 note: the total will probably not be exactly 365, they should be 367 because we had 2 rows from running the
# the warmup file first.
# weather_raw already holds two rows that warmup_09.py wrote on 2026-12-09:
# one for 2026-12-09 and one for 2026-12-08 (yesterday). This pipeline never deletes rows,
# so they are still there. Expected after a successful load: 365 + 2 = 367 rows,
# earliest date 2023-01-01, latest date 2026-12-09 (not 2023-12-31).

# Results:
# Total rows in weather_raw: 367
# Earliest date in weather_raw: 2023-01-01
# Latest date in weather_raw:   2026-12-09
# Row for 2023-07-04 (or nearest date): {'date': '2023-07-04', 'temperature_2m_max': 33.7, 'temperature_2m_min': 22.9, 'precipitation_sum': 0.3, 'wind_speed_10m_max': 10.8, 'loaded_at': '2026-12-09T23:57:15.132328+00:00'}

# The results match our expectations. The number of results and first and last dates are all valid too.


def main():
    supabase = get_client()

    # --- Extract ---
    daily = extract()

    # --- Transform ---
    records = transform(daily)

    # --- Load ---
    load(supabase, records)

    # --- Verify ---
    verify(supabase)


if __name__ == "__main__":
    main()
