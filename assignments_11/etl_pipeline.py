# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 11
# Part 2 Video Link: https://amirdaniali.com/videos/Python200-Week11.mp4

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import Client, create_client

BASE_DIR = Path(__file__).parent

# Look for the .env file in this folder first, then in the folder above it.
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

MODEL_PATH = BASE_DIR / "models" / "weather_classifier.pkl"
assert (
    MODEL_PATH.exists()
), f"Model file not found. Copy weather_classifier.pkl from Week 4 to {MODEL_PATH}"
assert (
    BASE_DIR / "weather_model"
).exists(), f"weather_model folder not found. Copy the Week 4 package to {BASE_DIR / 'weather_model'}"

# This import comes after the asserts so a missing folder gives a clear message.
from weather_model import WeatherClassifier

# City: Charlotte, NC. Same city and year as Weeks 3, 4, and 9.
LATITUDE = 35.23
LONGITUDE = -80.84
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
API_URL = "https://archive-api.open-meteo.com/v1/archive"

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

LLM_MODEL = "gpt-4o-mini"
FALLBACK_SUMMARY = "Recommendation unavailable."

# Supabase returns at most 1000 rows per request, so we read in pages.
PAGE_SIZE = 1000

SYSTEM_PROMPT = (
    "You write a one-sentence running recommendation for a daily weather app. "
    "You get the weather for one day and a prediction about whether the day is "
    "good for running. Write exactly one sentence. Be direct and practical, and "
    "use the weather numbers. State the recommendation, not the prediction. "
    "Do not mention the classifier, the model, or a probability. "
    "Do not use bullet points, headings, or emojis."
)  # this results in clear and user-friendly responses.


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
            f"Add them to a .env file in {BASE_DIR} or {BASE_DIR.parent}."
        )

    return create_client(url, key)


def get_openai_client() -> OpenAI:
    """Return an OpenAI client. The key comes from the OPENAI_API_KEY variable."""
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "Missing environment variable: OPENAI_API_KEY. "
            f"Add it to a .env file in {BASE_DIR} or {BASE_DIR.parent}."
        )
    return OpenAI()


def fetch_all(supabase, table, columns):
    """Read every row of a table, one page at a time, sorted by date."""
    rows = []
    start = 0
    while True:
        response = (
            supabase.table(table)
            .select(columns)
            .order("date")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )
        rows.extend(response.data)
        if len(response.data) < PAGE_SIZE:
            break
        start += PAGE_SIZE
    return rows


def build_user_message(raw_row, record):
    """Build the user message for one day: weather features plus the ML result."""
    prediction = (
        "good for running" if record["good_for_running"] else "not good for running"
    )
    return (
        f"Date: {raw_row['date']}\n"
        f"High temperature: {raw_row['temperature_2m_max']} C\n"
        f"Low temperature: {raw_row['temperature_2m_min']} C\n"
        f"Precipitation: {raw_row['precipitation_sum']} mm\n"
        f"Maximum wind speed: {raw_row['wind_speed_10m_max']} km/h\n"
        f"Prediction: {prediction}\n"
    )


# --- Extract ---
@task(retries=2, retry_delay_seconds=10)
def extract() -> list:
    """Fetch 2023 daily weather from Open-Meteo. Return a list of row dicts."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": FEATURES,
        "timezone": "America/New_York",
    }
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()  # a 4xx or 5xx response stops the task here
    daily = response.json()["daily"]

    # The API returns parallel lists. Turn them into one dict per day.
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

    # For every "# Result:" comment in this file: the terminal also showed
    # Prefect log prefixes (time, INFO, flow and task names), "Finished in state
    # Completed()" lines, and lines about Prefect's temporary server. I left
    # those out. I ran the script twice and both runs printed the same lines.
    print(f"Extracted {len(records)} daily records from Open-Meteo")
    # Result: Extracted 365 daily records from Open-Meteo
    return records


# --- Load raw ---
@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list) -> None:
    """Upsert the raw records into weather_raw, using date as the key."""
    supabase = get_client()
    response = (
        supabase.table("weather_raw").upsert(records, on_conflict="date").execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")
    # Result: Upserted 365 rows into weather_raw


# --- Transform ---
@task
def transform(raw_records: list) -> list:
    """Classify and enrich the records that are not in weather_enriched yet."""
    supabase = get_client()

    # Incremental check: skip the dates that already have an enriched row.
    already_done = {
        row["date"] for row in fetch_all(supabase, "weather_enriched", "date")
    }
    to_process = [row for row in raw_records if row["date"] not in already_done]
    print(
        f"Records to transform: {len(to_process)} "
        f"(skipping {len(raw_records) - len(to_process)} already enriched)"
    )
    # Result: Records to transform: 0 (skipping 365 already enriched)
    # All 365 dates were already in weather_enriched from Week 10, so the
    # incremental check skipped every record.

    # The classifier cannot handle empty values, so skip rows that have them.
    complete = [row for row in to_process if all(row[f] is not None for f in FEATURES)]
    if len(complete) < len(to_process):
        print(
            f"Skipped because of missing weather values: {len(to_process) - len(complete)}"
        )
        # Result: not printed in my runs, because no rows were checked for this.
    to_process = complete

    if not to_process:
        print("Nothing to transform.")
        # Result: Nothing to transform.
        return []

    # ML step: classify all records in one call.
    classifier = WeatherClassifier(MODEL_PATH)
    days = [{feature: row[feature] for feature in FEATURES} for row in to_process]
    predictions = classifier.predict(days)
    good_count = sum(1 for prediction in predictions if prediction.label == "good")
    print(f"ML classification done. Good days: {good_count} of {len(predictions)}")
    # Result: not printed in my runs, because the task returned early.

    enrichment_records = [
        {
            "date": row["date"],
            "good_for_running": prediction.label == "good",
            "confidence": prediction.probability,
            "llm_summary": None,
        }
        for row, prediction in zip(to_process, predictions)
    ]

    # LLM step: one sentence for each record.
    client = get_openai_client()
    total = len(enrichment_records)
    fallback_count = 0
    for number, (row, record) in enumerate(
        zip(to_process, enrichment_records), start=1
    ):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(row, record)},
                ],
                temperature=0.2,
                max_tokens=80,
            )
            summary = (response.choices[0].message.content or "").strip()
        except Exception as error:
            print(f"LLM error on {record['date']}: {error}")
            # Result: not printed in my runs, because no LLM call was made.
            summary = ""

        # Use the fallback text if the call failed or the reply was empty.
        # The next run skips this date, so delete the row to redo it.
        if not summary:
            summary = FALLBACK_SUMMARY
            fallback_count += 1
        record["llm_summary"] = summary

        if number % 50 == 0:
            print(f"LLM enriched {number} of {total} records")
            # Result: not printed in my runs, because no LLM call was made.

    print(
        f"Transform complete: {total} records enriched, {fallback_count} with fallback text"
    )
    # Result: not printed in my runs, because the task returned early.
    return enrichment_records


# --- Load enriched ---
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list) -> None:
    """Upsert the enrichment records into weather_enriched, using date as the key."""
    if not enrichment_records:
        print("No new enrichment records to load.")
        # Result: No new enrichment records to load.
        return

    supabase = get_client()
    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_enriched")
    # Result: not printed in my runs, because the task returned early.


# --- Flow ---
@flow(log_prints=True)
def etl_pipeline():
    """Run extract, load_raw, transform, and load_enriched in order."""
    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)
    print("Pipeline complete.")
    # Result: Pipeline complete.


if __name__ == "__main__":
    etl_pipeline()
