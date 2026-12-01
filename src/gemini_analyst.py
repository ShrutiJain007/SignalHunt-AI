
import os
import socket
import pandas as pd

from dotenv import load_dotenv

# -----------------------------------
# FORCE IPV4
# -----------------------------------

original_getaddrinfo = socket.getaddrinfo


def ipv4_getaddrinfo(*args, **kwargs):
    results = original_getaddrinfo(*args, **kwargs)
    return [r for r in results if r[0] == socket.AF_INET]


socket.getaddrinfo = ipv4_getaddrinfo

from google import genai
from google.genai import types

load_dotenv()


# -----------------------------------
# GEMINI CLIENT
# -----------------------------------

def get_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found in .env")

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30000,
            retry_options=types.HttpRetryOptions(attempts=1)
        )
    )


# -----------------------------------
# HELPER: PREPARE REVIEW EVIDENCE
# -----------------------------------

def prepare_reviews(data, limit=10):

    if data.empty:
        return []

    sample = data.sort_values(
        "prediction_strength",
        ascending=False
    ).head(limit)

    evidence = []

    for _, row in sample.iterrows():

        evidence.append({
            "rating": int(row["rating"]),
            "title": str(row["title"]),
            "review": str(row["text"])[:500],
            "prediction_strength": round(
                float(row["prediction_strength"]), 3
            )
        })

    return evidence


# -----------------------------------
# FEATURE 1: COMPLAINT ANALYSIS
# -----------------------------------

def generate_topic_analysis(topic, topic_reviews):

    if topic_reviews.empty:
        return "No customer reviews available for this topic."

    review_evidence = prepare_reviews(topic_reviews, limit=10)

    prompt = f"""
You are a customer feedback intelligence analyst.

Analyse the following customer complaint topic.

TOPIC:
{topic}

TOTAL REVIEWS IN THIS TOPIC:
{len(topic_reviews)}

REPRESENTATIVE CUSTOMER REVIEWS:
{review_evidence}

Prepare a structured business analysis:

1. Complaint Summary
2. Possible Reasons
3. Customer Evidence
4. Business Recommendations
5. Confidence and Limitations

Important:
- Base your analysis only on the supplied evidence.
- Do not invent reasons or statistics.
- Clearly distinguish evidence from hypotheses.
- Mention that reviews are a sample.
- Prediction strength is a clustering confidence measure,
  not proof that a review belongs to the topic.
"""

    client = get_gemini_client()

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text or "Gemini returned an empty response."

    finally:
        client.close()


# -----------------------------------
# FEATURE 2: TREND EXPLANATION
# -----------------------------------

def generate_trend_explanation(topic, topic_reviews, comparison_row):

    if topic_reviews.empty:
        return "No customer reviews available for this topic."

    # Convert dates to datetime
    data = topic_reviews.copy()

    data["review_date"] = pd.to_datetime(
        data["review_date"],
        errors="coerce"
    )

    data = data.dropna(subset=["review_date"])

    # Previous six-month period:
    # April 2022 - September 2022
    previous_period = data[
        (data["review_date"] >= "2022-04-01") &
        (data["review_date"] < "2022-10-01")
    ]

    # Latest six-month period:
    # October 2022 - March 2023
    latest_period = data[
        (data["review_date"] >= "2022-10-01") &
        (data["review_date"] < "2023-04-01")
    ]

    # Prepare representative evidence from both periods
    previous_evidence = prepare_reviews(
        previous_period,
        limit=5
    )

    latest_evidence = prepare_reviews(
        latest_period,
        limit=5
    )

    if previous_period.empty or latest_period.empty:
        return (
            "Insufficient dated customer reviews are available "
            "to compare both periods."
        )

    # Extract measured trend statistics
    previous_share = float(
        comparison_row["previous_6m_avg_share"]
    )

    latest_share = float(
        comparison_row["latest_6m_avg_share"]
    )

    change = float(
        comparison_row["change_percentage_points"]
    )

    previous_count = int(
        comparison_row["previous_6m_reviews"]
    )

    latest_count = int(
        comparison_row["latest_6m_reviews"]
    )

    prompt = f"""
You are a customer feedback intelligence analyst.

Investigate the following potential historical complaint trend.

COMPLAINT TOPIC:
{topic}

COMPARISON PERIODS:

Previous period: April 2022 - September 2022
Latest period: October 2022 - March 2023

MEASURED TREND STATISTICS:

Previous six-month average share: {previous_share:.4f}%
Latest six-month average share: {latest_share:.4f}%
Change in share: {change:+.4f} percentage points

Assigned complaint reviews:
Previous period: {previous_count}
Latest period: {latest_count}

REVIEWS FROM PREVIOUS PERIOD:
{previous_evidence}

REVIEWS FROM LATEST PERIOD:
{latest_evidence}

Prepare a structured analysis with these sections:

1. Trend Summary
Explain what changed between the two periods using the supplied statistics.

2. Customer Complaint Patterns
Identify the recurring problems visible in the previous period's reviews.

3. What Changed?
Compare the previous and latest period reviews.
Identify any similarities, differences, or newly visible complaint patterns.
If there is no clear difference, say so.

4. Supporting Customer Evidence
Use actual short excerpts from the supplied reviews.
Identify which period each excerpt comes from.

5. Possible Business Explanations
Suggest plausible reasons that a business could investigate.
Clearly label these as hypotheses, not established causes.

6. Recommended Business Actions
Suggest practical actions based on the evidence.

7. Confidence and Limitations
Discuss sample size, clustering uncertainty, and data limitations.

IMPORTANT RULES:

- The measured percentage-point change is the statistical result.
- Do not confuse percentage points with percentage growth.
- The supplied reviews are representative samples, not all reviews.
- Do not claim that the sample proves why a trend changed.
- Do not invent product defects, causes, or statistics.
- A rise in review share does not prove a market-wide problem.
- Clearly distinguish measured results, observed review themes,
  and possible explanations.
- The dataset has historical coverage only.
"""

    client = get_gemini_client()

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text or "Gemini returned an empty response."

    finally:
        client.close()
