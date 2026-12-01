# SignalHunt AI — Customer Feedback Intelligence

SignalHunt AI is a data science project that analyses customer reviews to identify recurring complaints, discover shared product issues, and monitor potential emerging trends using Natural Language Processing, machine learning, and Generative AI.

## Key Features

- **Customer Complaint Discovery:** Uses sentence embeddings, UMAP, and HDBSCAN to group similar customer complaints.
- **Topic Analysis:** Identifies recurring complaint categories across product reviews.
- **Trend Monitoring:** Compares complaint shares across historical time periods to identify potential rising signals.
- **AI-Powered Insights:** Uses Google's Gemini API to generate evidence-based complaint summaries, possible explanations, and business recommendations.
- **Interactive Dashboard:** Explores complaint categories, representative reviews, historical trends, and data quality through Streamlit.

## Tech Stack

- Python
- Pandas and NumPy
- Sentence Transformers
- UMAP and HDBSCAN
- Scikit-learn
- Streamlit
- Google Gemini API
- Matplotlib

## Project Workflow

1. Load and clean Amazon customer review data.
2. Generate semantic embeddings using `all-MiniLM-L6-v2`.
3. Reduce embedding dimensions using UMAP.
4. Discover complaint clusters using HDBSCAN.
5. Inspect and label selected complaint clusters.
6. Analyse monthly complaint shares and compare historical periods.
7. Generate AI-assisted explanations using Gemini.
8. Present the results through an interactive Streamlit dashboard.

## Dataset

The project uses the Amazon Reviews'23 Health and Personal Care dataset.

The working dataset contains approximately 452,031 reviews covering January 2015 to September 2023.

Large raw datasets and embedding files are excluded from this repository because of their size. The processed analysis outputs required by the dashboard are included.

## Running the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SignalHunt-AI
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit your actual API key.

### 5. Run the dashboard

```bash
streamlit run app.py
```

## Important Limitations

- The dataset contains historical reviews and ends in September 2023; it does not represent current market conditions.
- Complaint clusters are machine-generated and selected topic labels are provisional.
- Clustering prediction strength measures assignment confidence, not semantic correctness.
- Rising complaint shares are potential historical signals, not proof of market-wide problems or future predictions.
- Generative AI explanations are based on sampled customer reviews and should be interpreted as analytical assistance rather than verified causes.

## Future Improvements

- Improve cluster quality and topic validation.
- Add support for more product categories.
- Explore automated monitoring of newly arriving reviews.
- Improve trend detection with statistical significance and confidence intervals.

---

**SignalHunt AI** — Turning customer feedback into actionable insights.