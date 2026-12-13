# Amir Daniali
# https://github.com/amirdaniali
# Code The Dream  PyAICC 26.4
# Week 10


import time

# Set the model by name. Default models can be removed later.
MODEL = "gpt-4o-mini"

# Seconds to wait between retry attempts.
RETRY_WAIT_SECONDS = 2


# --- ML vs. LLM in Pipelines ---

# ML/LLM Question 1
# The ML classifier gives a label for each day: good for running, or skip.
# It also gives a confidence number. It learned this from labeled weather data.
# The same input gives the same answer each time. It is fast and cheap.
# I can measure how accurate it is.
#
# The LLM gives one sentence in plain language. It turns the numbers and the
# label into text that a person can read.
#
# If the LLM makes the good/skip choice, there are problems.
# It did not learn from my labels. It guesses from general knowledge.
# The answer can change from run to run. It gives no real confidence number.
# It costs money for each row. I cannot measure it the same way as the model.
#
# If the ML model writes the recommendation, it cannot do the job.
# It can only output a label or a number. It cannot write a sentence.
# I would need fixed text templates, and then I would not need the model.

# ML/LLM Question 2
# Date string to day-of-week: deterministic code. The rule is exact, and
# Python's datetime gives the right answer every time.
# Job posting to entry-level, mid-level, or senior: an LLM. The text is free
# form, and there is no labeled data to train a model.
# Churn from 15 numeric features with labeled data: a trained ML model. This
# is the standard case for supervised learning, and I can measure the result.
# City name cleanup (NYC, New York City, New York, NY): deterministic code with
# a lookup dictionary. It is exact. An LLM can handle names that are not in
# the dictionary.
# Sum of a revenue column: deterministic code. Math must be exact.

# ML/LLM Question 3
# Incremental processing means each run handles only the new rows. Here, that
# is the rows in weather_raw that have no matching date in weather_enriched.
#
# This matters because each row needs a classifier call and an LLM call.
# If the script re-processed all 365 records each run:
#   - Cost: I would pay for 365 LLM calls each time, even if only one new day
#     arrived. The run would be slow. I could hit rate limits.
#   - Correctness: the LLM does not give the same text each time. The old
#     summaries would be replaced with new wording for no reason. The
#     enriched_at time would change on rows that did not change. A failed call
#     could replace a good summary with an empty one.
# With incremental processing, the cost follows the amount of new data. Rows
# that are done stay as they are.


# --- Prompt Design ---

# Prompt Question 1
TWO_SENTENCE_SYSTEM_PROMPT = (
    "You are a running coach. You get the weather for one day and a "
    "prediction from a classifier. Write exactly two sentences. "
    "The first sentence states the prediction: good day to run, or skip. "
    "The second sentence gives the reason, using the weather numbers. "
    "Do not use bullet points, headings, or emojis."
)

# Changes to the validation logic for two sentences:
#   - If the check counts sentence endings, change the expected count from
#     one to two.
#   - Raise the maximum length or max_tokens limit. Two sentences are longer.
#   - Check that the first sentence matches the classifier label. It must say
#     good for a good day, and skip for a skip day.
#   - Split sentences with care. A number such as 7.5 has a period but is not
#     the end of a sentence.
#   - If the reply does not have exactly two sentences, reject it. Then ask
#     again or mark the row.


# Prompt Question 2
def call_with_retry(client, messages, max_retries=3):
    """Call the chat API. Try up to max_retries times, then return None."""
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(model=MODEL, messages=messages)
        except Exception as error:
            print(f"Attempt {attempt} of {max_retries} failed: {error}")
            # Result (demo 1): Attempt 1 of 3 failed: simulated network error
            # Result (demo 1): Attempt 2 of 3 failed: simulated network error
            # Result (demo 2): Attempt 1 of 3 failed: simulated network error
            # Result (demo 2): Attempt 2 of 3 failed: simulated network error
            # Result (demo 2): Attempt 3 of 3 failed: simulated network error
            # Wait only if there is another attempt.
            if attempt < max_retries:
                time.sleep(RETRY_WAIT_SECONDS)
    return None


# Use in a production pipeline:
# I would use this for any call to an outside service that can fail for a
# short time. The LLM call in the transform step is one example. Network
# errors, timeouts, rate limit errors (429), and server errors (5xx) often
# work again a few seconds later. A retry keeps one small failure from
# stopping a run of hundreds of rows. If all attempts fail, the function
# returns None. The pipeline can then skip that row or mark it and continue.
# Retries do not help with errors that never go away, such as a wrong API key
# or a bad request. In production I would retry only the short-term errors,
# wait longer after each failure, and log every failure.


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    """Acts like client.chat.completions. Fails a set number of times first."""

    def __init__(self, failures_before_success):
        self.failures_left = failures_before_success

    def create(self, model, messages):
        if self.failures_left > 0:
            self.failures_left -= 1
            raise ConnectionError("simulated network error")
        return FakeResponse("Good day to run: mild and dry.")


class FakeChat:
    def __init__(self, failures_before_success):
        self.completions = FakeCompletions(failures_before_success)


class FakeClient:
    """Acts like an OpenAI client so the demo runs offline."""

    def __init__(self, failures_before_success):
        self.chat = FakeChat(failures_before_success)


if __name__ == "__main__":
    # --- Prompt Design ---

    # Prompt Question 1
    print("Prompt Q1 system prompt:", TWO_SENTENCE_SYSTEM_PROMPT)
    # Result: Prompt Q1 system prompt: You are a running coach. You get the weather for one day and a prediction from a classifier. Write exactly two sentences. The first sentence states the prediction: good day to run, or skip. The second sentence gives the reason, using the weather numbers. Do not use bullet points, headings, or emojis.

    # Prompt Question 2
    test_messages = [{"role": "user", "content": "Is it a good day to run?"}]

    # Demo 1: fails twice, then works on the third attempt.
    flaky_client = FakeClient(failures_before_success=2)
    reply = call_with_retry(flaky_client, test_messages)
    print("Prompt Q2 demo 1 reply:", reply.choices[0].message.content)
    # Result: Prompt Q2 demo 1 reply: Good day to run: mild and dry.
    # Two attempts failed and the third worked, so the reply came back.

    # Demo 2: always fails. After 3 attempts the function returns None.
    broken_client = FakeClient(failures_before_success=99)
    reply = call_with_retry(broken_client, test_messages)
    print("Prompt Q2 demo 2 reply:", reply)
    # Result: Prompt Q2 demo 2 reply: None
    # All 3 attempts failed, so the function returned None.
