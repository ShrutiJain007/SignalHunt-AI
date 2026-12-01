
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.gemini_analyst import (
    generate_topic_analysis,
    generate_trend_explanation
)

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SignalHunt AI",
    page_icon="🔎",
    layout="wide"
)

# -----------------------------------
# PATHS AND DATA LOADING
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


@st.cache_data
def load_data():

    trends = pd.read_csv(
        DATA_DIR / "monthly_topic_shares.csv",
        index_col=0
    )

    counts = pd.read_csv(
        DATA_DIR / "monthly_topic_counts.csv",
        index_col=0
    )

    comparison = pd.read_csv(
        DATA_DIR / "final_trend_comparison.csv",
        index_col=0
    )

    complaints = pd.read_csv(
        DATA_DIR / "validated_candidate_complaints.csv"
    )

    return trends, counts, comparison, complaints


try:

    monthly_shares, monthly_counts, comparison, complaints = load_data()

except Exception as e:

    st.error(f"Unable to load project data: {e}")
    st.stop()


# -----------------------------------
# TITLE
# -----------------------------------

st.title("🔎 SignalHunt AI")

st.subheader("Customer Feedback Intelligence Platform")

st.markdown(
    """
    Discover recurring customer complaints, monitor historical trends,
    and identify potential emerging product issues using NLP and machine learning.
    """
)

st.divider()


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Complaint Explorer",
        "Trend Analysis",
        "Emerging Signals",
        "Data Quality"
    ]
)


# -----------------------------------
# OVERVIEW
# -----------------------------------

if section == "Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Reviews Analysed",
        "452,031"
    )

    col2.metric(
        "Candidate Complaint Reviews",
        f"{len(complaints):,}"
    )

    col3.metric(
        "Complaint Categories",
        complaints["topic"].nunique()
    )

    st.divider()

    st.subheader("Complaint Category Distribution")

    topic_counts = (
        complaints["topic"]
        .value_counts()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    topic_counts.plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Number of Reviews")
    ax.set_ylabel("Complaint Category")
    ax.set_title("Distribution of Candidate Complaint Topics")

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Dataset: Amazon Reviews 2023 — Health and Personal Care. "
        "Historical review coverage: January 2015 to September 2023."
    )


# -----------------------------------
# COMPLAINT EXPLORER
# -----------------------------------

elif section == "Complaint Explorer":

    st.header("Complaint Explorer")

    topics = sorted(
        complaints["topic"].dropna().unique()
    )

    selected_topic = st.selectbox(
        "Select a complaint category",
        topics
    )

    topic_data = complaints[
        complaints["topic"] == selected_topic
    ].copy()

    st.metric(
        "Reviews in Selected Category",
        f"{len(topic_data):,}"
    )

    st.subheader("Representative Customer Reviews")

    display_columns = [
        col for col in [
            "rating",
            "title",
            "text",
            "prediction_strength"
        ]
        if col in topic_data.columns
    ]

    st.dataframe(
        topic_data[display_columns].head(20),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------
    # GEMINI COMPLAINT ANALYSIS
    # -----------------------------------

    st.subheader("🤖 AI-Powered Complaint Analysis")

    st.write(
        "Generate an AI-powered business analysis of customer complaints."
    )

    if st.button(
        "✨ Generate AI Analysis",
        key="complaint_analysis_button",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Gemini is analysing customer feedback..."
            ):

                analysis = generate_topic_analysis(
                    selected_topic,
                    topic_data
                )

                st.session_state["ai_analysis"] = analysis

                st.session_state["ai_analysis_topic"] = selected_topic

        except Exception as e:

            st.error(
                f"Unable to generate AI analysis: {type(e).__name__}: {e}"
            )

    if (
        st.session_state.get("ai_analysis_topic") == selected_topic
        and st.session_state.get("ai_analysis")
    ):

        st.subheader("AI Analysis Results")

        st.markdown(
            st.session_state["ai_analysis"]
        )

        st.caption(
            "AI-generated analysis based on representative customer reviews. "
            "Validate findings before making business decisions."
        )


# -----------------------------------
# TREND ANALYSIS
# -----------------------------------

elif section == "Trend Analysis":

    st.header("Historical Complaint Trends")

    st.caption(
        "Monthly share of all reviews (%) for each candidate complaint category."
    )

    selected_topics = st.multiselect(
        "Select topics to display",
        monthly_shares.columns.tolist(),
        default=monthly_shares.columns.tolist()
    )

    if selected_topics:

        fig, ax = plt.subplots(figsize=(14, 6))

        for topic in selected_topics:

            ax.plot(
                monthly_shares.index.astype(str),
                monthly_shares[topic],
                label=topic
            )

        ax.set_xlabel("Month")
        ax.set_ylabel("Share of All Reviews (%)")
        ax.set_title("Monthly Complaint Prevalence")

        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Historical Period Comparison")

    st.dataframe(
        comparison.style.format({
            "previous_6m_avg_share": "{:.4f}%",
            "latest_6m_avg_share": "{:.4f}%",
            "change_percentage_points": "{:+.4f} pp"
        }),
        use_container_width=True
    )


# -----------------------------------
# EMERGING SIGNALS
# -----------------------------------

elif section == "Emerging Signals":

    st.header("Potential Emerging Complaint Signals")

    st.warning(
        "These are candidate signals based on historical review patterns, "
        "not confirmed predictions of future product problems."
    )

    st.caption(
        "Comparison: April–September 2022 versus October 2022–March 2023."
    )

    sorted_signals = comparison.sort_values(
        "change_percentage_points",
        ascending=False
    )

    for topic, row in sorted_signals.iterrows():

        with st.container(border=True):

            st.subheader(
                topic.replace("_", " ").title()
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Previous Period Share",
                f"{row['previous_6m_avg_share']:.4f}%"
            )

            col2.metric(
                "Latest Period Share",
                f"{row['latest_6m_avg_share']:.4f}%"
            )

            col3.metric(
                "Change",
                f"{row['change_percentage_points']:+.4f} pp"
            )

            col4, col5 = st.columns(2)

            col4.metric(
                "Previous Period Reviews",
                int(row["previous_6m_reviews"])
            )

            col5.metric(
                "Latest Period Reviews",
                int(row["latest_6m_reviews"])
            )

            if row["change_percentage_points"] > 0:

                st.success(
                    "Potential increase — requires further validation."
                )

            else:

                st.info(
                    "No increase observed in the comparison period."
                )

            # -----------------------------------
            # GEMINI TREND EXPLANATION
            # -----------------------------------

            if st.button(
                "🤖 Explain This Trend",
                key=f"trend_{topic}"
            ):

                try:

                    topic_reviews = complaints[
                        complaints["topic"] == topic
                    ].copy()

                    with st.spinner(
                        "Gemini is investigating this historical trend..."
                    ):

                        explanation = generate_trend_explanation(
                            topic,
                            topic_reviews,
                            row
                        )

                    st.session_state[
                        f"trend_analysis_{topic}"
                    ] = explanation

                except Exception as e:

                    st.error(
                        f"Unable to generate explanation: "
                        f"{type(e).__name__}: {e}"
                    )

            # Display previously generated explanation

            analysis_key = f"trend_analysis_{topic}"

            if analysis_key in st.session_state:

                st.divider()

                st.markdown(
                    st.session_state[analysis_key]
                )

                st.caption(
                    "AI-generated historical interpretation. "
                    "Possible explanations are hypotheses, not proven causes."
                )


# -----------------------------------
# DATA QUALITY
# -----------------------------------

elif section == "Data Quality":

    st.header("Dataset Coverage and Quality")

    st.warning(
        "Review volume drops sharply after March 2023. "
        "Trend comparisons therefore exclude April–August 2023."
    )

    st.write("Monthly review coverage")

    total_reviews = (
        monthly_counts.sum(axis=1)
        if len(monthly_counts.columns) > 0
        else pd.Series(dtype=float)
    )

    if not total_reviews.empty:

        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(
            total_reviews.index.astype(str),
            total_reviews.values
        )

        ax.axvline(
            x=len(total_reviews) - 6,
            linestyle="--",
            label="Coverage decline period"
        )

        ax.set_title("Monthly Review Volume")
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of Reviews")

        ax.tick_params(axis="x", rotation=45)

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Analysis Limitations")

    st.markdown(
        """
        - Topic categories are provisional cluster interpretations.
        - HDBSCAN prediction strength is not semantic accuracy.
        - Trend analysis is based on historical data.
        - Review prevalence does not establish causation.
        - Review volume and dataset coverage can affect observed trends.
        """
    )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "SignalHunt AI | NLP • Machine Learning • Customer Feedback Intelligence"
)
