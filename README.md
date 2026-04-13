# 2022 Review Improvement Dashboard

This Streamlit prototype demonstrates how a descriptive 2022-style child support review framework can be improved with:

- a Labor Capacity Index
- a dual-household affordability floor
- an elastic support function
- a binding affordability cap
- a simple predictive compliance/default-risk layer
- a mock equity decomposition view

## Important note
This app is a strategy and policy prototype. It is **not** the official Minnesota child support calculator.

## Files
- `app.py` — main Streamlit application
- `requirements.txt` — Python dependencies
- `data/mock_population_notes.csv` — optional notes describing the mock population design

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud
1. Upload the folder to GitHub.
2. In Streamlit Cloud, create a new app.
3. Point it to `app.py`.
4. Add packages from `requirements.txt` automatically.

## Suggested next upgrades
- connect to PRISM or exported county-level data
- add county filters and judicial district views
- add downloadable PDF summaries
- add scenario save/load features
- add RAG policy flags for affordability and compliance
