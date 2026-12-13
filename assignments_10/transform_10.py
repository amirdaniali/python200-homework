# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 10
# Part 2 Video Link: https://amirdaniali.com/videos/Python200-Week10.mp4

import os
from pathlib import Path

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
from weather_model import WeatherClassifier  # noqa: E402

# Use exactly as written in the assignment.
LLM_MODEL = "gpt-4o-mini"

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

# Supabase returns at most 1000 rows per request, so we read in pages.
PAGE_SIZE = 1000

# Stored when an LLM call fails, so the run does not crash.
FALLBACK_SUMMARY = "Summary not available."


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


# --- Helper functions (plain Python, no network) ---


def build_enrichment_records(raw_rows, predictions):
    """Combine each raw row's date with its prediction. Same order as the input."""
    records = []
    for row, prediction in zip(raw_rows, predictions):
        records.append(
            {
                "date": row["date"],
                "good_for_running": prediction.label == "good",
                # This is the probability that the day is good for running.
                "confidence": prediction.probability,
            }
        )
    return records


SYSTEM_PROMPT = (
    "You are a running coach. You get the weather for one day and a "
    "prediction from a classifier. Write exactly one sentence. "
    "Give the recommendation and the main reason, using the day's weather numbers. "
    "You can use the classifier response in your judgement but don't expose that to the user. "
    "Do not use bullet points, headings, or emojis."
)


def build_user_message(raw_row, record):
    """Build the user message for one day: weather features plus the ML result."""
    prediction = "good for running" if record["good_for_running"] else "skip"
    return (
        f"Date: {raw_row['date']}\n"
        f"High temperature: {raw_row['temperature_2m_max']} C\n"
        f"Low temperature: {raw_row['temperature_2m_min']} C\n"
        f"Precipitation: {raw_row['precipitation_sum']} mm\n"
        f"Maximum wind speed: {raw_row['wind_speed_10m_max']} km/h\n"
        f"Classifier prediction: {prediction}\n"
        f"Classifier probability that the day is good: {record['confidence']:.2f}\n"
    )


# --- Step 1: Incremental Read ---
@task
def read_unprocessed_records():
    """Return the weather_raw rows that have no row in weather_enriched yet."""
    supabase = get_client()

    raw_rows = fetch_all(supabase, "weather_raw", ",".join(["date"] + FEATURES))
    enriched_dates = {
        row["date"] for row in fetch_all(supabase, "weather_enriched", "date")
    }

    unprocessed = [row for row in raw_rows if row["date"] not in enriched_dates]

    # The classifier cannot handle empty values, so skip rows that have them.
    complete = [row for row in unprocessed if all(row[f] is not None for f in FEATURES)]
    skipped = len(unprocessed) - len(complete)

    # Note for every "# Result:" comment in this file: the terminal also showed
    # Prefect log prefixes (time, INFO, flow and task names), "Finished in state
    # Completed()" lines, and lines about Prefect's temporary server. I left
    # those out. After the flow ended, Windows also printed an asyncio
    # ConnectionResetError (WinError 10054) just before Prefect stopped its
    # temporary server. I left that out too. The flow had already finished in
    # the Completed state, and the data was already in the table.
    print(f"Raw records in weather_raw: {len(raw_rows)}")
    # Result: Raw records in weather_raw: 367
    print(f"Already enriched: {len(enriched_dates)}")
    # Result: Already enriched: 0
    print(f"To process this run: {len(complete)}")
    # Result: To process this run: 367
    if skipped:
        print(f"Skipped because of missing weather values: {skipped}")
        # Result: not printed in my run, because no rows were skipped.
    return complete


# --- Step 2: ML Transform ---
@task
def classify_records(raw_rows):
    """Run the WeatherClassifier on the raw rows. Return enrichment records."""
    if not raw_rows:
        print("Nothing to classify.")
        # Result: not printed in my run, because there were rows to classify.
        return []

    classifier = WeatherClassifier(MODEL_PATH)
    days = [{feature: row[feature] for feature in FEATURES} for row in raw_rows]
    predictions = classifier.predict(days)
    records = build_enrichment_records(raw_rows, predictions)

    good_count = sum(1 for record in records if record["good_for_running"])
    confidences = [record["confidence"] for record in records]
    print(f"Classified {len(records)} days")
    # Result: Classified 367 days
    print(f"Days classified as good for running: {good_count}")
    # Result: Days classified as good for running: 122
    print(f"Confidence range: {min(confidences):.3f} to {max(confidences):.3f}")
    # Result: Confidence range: 0.000 to 0.903
    # Confidence is the probability that the day is good. The lowest value is
    # near 0, so the model is very sure about some skip days. The highest value
    # is 0.903, so the model was never more than about 90% sure that a day is good.
    return records


# --- Step 3: LLM Transform ---
@task
def enrich_with_llm(raw_rows, records):
    """Add an llm_summary field to each enrichment record."""
    if not records:
        print("Nothing to enrich.")
        # Result: not printed in my run, because there were records to enrich.
        return []

    client = get_openai_client()
    raw_by_date = {row["date"]: row for row in raw_rows}
    total = len(records)
    fallback_count = 0
    enriched = []

    for number, record in enumerate(records, start=1):
        user_message = build_user_message(raw_by_date[record["date"]], record)
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.2,  # low value, so the wording changes less between runs
                max_tokens=80,  # one sentence needs few tokens
            )
            summary = (response.choices[0].message.content or "").strip()
        except Exception as error:
            print(f"LLM call failed for {record['date']}: {error}")
            # Result: not printed in my run, because no LLM call failed.
            summary = ""

        # Use the fallback text when the call failed or the reply was empty.
        # Caution: the next run skips this date, because it is now in
        # weather_enriched. To redo it, delete that row in Supabase first.
        if not summary:
            summary = FALLBACK_SUMMARY
            fallback_count += 1

        new_record = dict(record)
        new_record["llm_summary"] = summary
        enriched.append(new_record)

        if number % 50 == 0:
            print(f"Enriched {number} of {total} records")
            # Result: Enriched 50 of 367 records
            # Result: Enriched 100 of 367 records
            # Result: Enriched 150 of 367 records
            # Result: Enriched 200 of 367 records
            # Result: Enriched 250 of 367 records
            # Result: Enriched 300 of 367 records
            # Result: Enriched 350 of 367 records

    print(f"Finished {total} records. Fallback text used for {fallback_count}.")
    # Result: Finished 367 records. Fallback text used for 0.
    return enriched


# --- Step 4: Load ---
@task
def load_enriched(records):
    """Upsert the finished records into weather_enriched, using date as the key."""
    if not records:
        print("No records to load.")
        # Result: not printed in my run, because there were records to load.
        return 0

    supabase = get_client()
    response = (
        supabase.table("weather_enriched").upsert(records, on_conflict="date").execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_enriched")
    # Result: Upserted 367 rows into weather_enriched
    return len(response.data)


# --- Step 5: Verify ---
def verify_load():
    """Check weather_enriched with Python: total, five sample rows, good days."""
    supabase = get_client()

    total = supabase.table("weather_enriched").select("date", count="exact").execute()
    print(f"Total rows in weather_enriched: {total.count}")
    # Result: Total rows in weather_enriched: 367

    sample = (
        supabase.table("weather_enriched")
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .limit(5)
        .execute()
    )
    print("Five sample rows:")
    # Result: Five sample rows:
    for row in sample.data:
        print(row)
        # Result (row 1): {'date': '2023-01-01', 'good_for_running': True, 'confidence': 0.6140472435035651, 'llm_summary': "Given the mild high of 15.3°C and low of 7.1°C with minimal precipitation and a manageable wind speed of 11.6 km/h, I agree with the classifier's prediction that it is a good day for running."}
        # Result (row 2): {'date': '2023-01-02', 'good_for_running': True, 'confidence': 0.5423641064367541, 'llm_summary': "Given the pleasant high of 18.5 C, low of 6.8 C, and no precipitation, I agree with the classifier's prediction that it's a good day for running, as the favorable weather conditions will enhance your running experience."}
        # Result (row 3): {'date': '2023-01-03', 'good_for_running': False, 'confidence': 0.0067205083687914184, 'llm_summary': "Given the high temperature of 20.4 C, low temperature of 11.7 C, and significant precipitation of 14.8 mm, I recommend skipping your run today, aligning with the classifier's prediction, as the weather conditions are not conducive for outdoor activity."}
        # Result (row 4): {'date': '2023-01-04', 'good_for_running': False, 'confidence': 6.700367002841966e-06, 'llm_summary': 'Given the high chance of rain with 33.4 mm of precipitation and a classifier prediction to skip, it is advisable to forgo running today to avoid wet and uncomfortable conditions.'}
        # Result (row 5): {'date': '2023-01-05', 'good_for_running': True, 'confidence': 0.7069570463742889, 'llm_summary': 'Given the pleasant high of 17.2°C, no precipitation, and a classifier prediction of 71% probability that the day is good for running, I recommend you go for a run to take advantage of the favorable weather conditions.'}

    good = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .execute()
    )
    print(f"Days classified as good for running: {good.count}")
    # Result: Days classified as good for running: 122
    # This matches the 122 that the classify step printed.


# Step 5 question: do the LLM summaries match the weather and the prediction?
# A summary is accurate when it agrees with the label and uses the real
# numbers from the row. A summary can be weaker for these reasons:
#   - The probability is close to 0.5, so the day is borderline and the
#     sentence sounds unsure.
#   - The LLM names a weather fact that is not in the input, or rounds a
#     number the wrong way.
#   - The LLM picks a minor reason and skips the main one. For example, it
#     talks about wind when the real reason to skip is the rain.
# What I saw in the five sample rows (2023-01-01 to 2023-01-05):
# Good example: 2023-01-01. The label is good (confidence 0.61). The summary
# gives a high of 15.3 C, a low of 7.1 C, little rain, and wind of 11.6 km/h.
# I checked these against the first record that project_09.py printed for
# 2023-01-01 (15.3, 7.1, 0.2 mm, 11.6 km/h). They match, and the advice agrees
# with the label.
# Weaker example: 2023-01-04. The label is skip, which fits 33.4 mm of rain.
# But the summary says "high chance of rain". The data has the amount of rain,
# not a chance. The LLM changed what the number means. It also gives the
# classifier prediction as part of the reason, not only the weather.
# Another weak spot: 2023-01-05 uses the classifier's 71% as the reason to run.
# The prompt gives the probability, and the LLM repeats it.
# Pattern: all five summaries mention the classifier, and two say "I agree
# with the classifier". My system prompt says "Agree with the classifier
# prediction", and the LLM turns that into text. A user does not necessarily need to read that all the time.
# This can be an optional improvement in the production version.


# --- Step 7: Orchestrate with Prefect ---
@flow(name="weather-double-transform", log_prints=True)
def weather_transform_flow():
    """Run read, classify, enrich, and load in order, then verify."""
    raw_rows = read_unprocessed_records()
    records = classify_records(raw_rows)
    enriched_records = enrich_with_llm(raw_rows, records)
    load_enriched(enriched_records)
    verify_load()


# Step 7 result: the flow run "glittering-ostrich" ended with "Finished in
# state Completed()". All four tasks (read_unprocessed_records,
# classify_records, enrich_with_llm, load_enriched) also showed "Finished in
# state Completed()". The whole run took about 7 minutes, and most of that
# time was the LLM step.


# --- Step 8: Reflect ---
# 1. Different city. I trained the model in Week 3 on Charlotte, NC (latitude
# 35.23, longitude -80.84) for 2023. In Week 9 I loaded the same city and the
# same year into weather_raw. So I did not use a different city. The
# classifier is scoring the same kind of days it learned from. In fact, most
# of these days were in its training data. So I expect the predictions to be
# about as accurate as the saved test numbers: accuracy 0.8767 and F1 0.8421.
# That is good but not perfect. About 1 day in 8 can still be wrong. The
# numbers above also come from a test split, so they are a fairer guide than
# the results on the training rows.
# If I had loaded a different city, I would expect weaker results. The
# good/skip label comes from a rule on the four weather numbers. The rule does
# not name a city, so the model can still work elsewhere. But the model only
# knows the range of weather it saw in Charlotte in 2023. The deployment
# lesson says it saw few very cold days. A city with a very different climate
# has more days outside that range, and the model can be wrong on them.
#
# 2. Can the LLM override the classifier? No. It is purely additive. It
# gets the label and the probability as text in the prompt. The code stores
# the label from the classifier, and nothing reads the LLM text to change it.
# The prompt also tells the LLM to agree with the prediction. The effect is
# that a classifier mistake goes straight into the table. It also gets a
# friendly sentence that supports the mistake. The LLM can also write a
# reason that is wrong, or a sentence that does not match the label, and
# nothing checks for that. The stored label and the summary can disagree. A
# check that the summary says "skip" for a skip day would catch some of this.
#
# 3. 50,000 records. My main concern is latency, then cost. The script sends
# one LLM call at a time. In my run, 50 calls took about 46 seconds, which is
# about 0.9 seconds per call. At that speed, 50,000 calls take about 13 hours.
# Rate limits can also slow or stop the run. Cost grows
# in a straight line with the number of calls, and I would check the bill.
# Another problem is that all results are kept in memory and loaded at the end,
# so a crash after hours of work loses everything. I would send calls in
# parallel with a limit, load the results in batches of a few hundred rows,
# keep the incremental read so finished rows are not repeated, and use a
# Prefect retry for calls that fail for a short time (Week 11).


if __name__ == "__main__":
    weather_transform_flow()
