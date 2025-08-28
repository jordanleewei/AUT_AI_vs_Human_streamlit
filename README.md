# Interactive AUT Scatter App

This repo contains a Streamlit app that visualizes AI-predicted vs human target originality scores with interactive filters and hoverable responses.

## Contents
- `streamlit_app.py` – Streamlit entrypoint
- `AI_Labelled_With_Response.csv` – data file the app reads
- `requirements.txt` – Python dependencies

## Local run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud
1. Push this folder to a new GitHub repository.
2. Go to https://share.streamlit.io and connect your GitHub.
3. Create a new app and set:
   - Repository: your repo
   - Branch: main
   - Main file path: `streamlit_app.py`
4. Ensure the data file `AI_Labelled_With_Response.csv` is included in the repo (kept under 100 MB).
5. Deploy.

## Notes
- Use the sidebar to filter by `src` (study) and `prompt`.
- Toggle trendline and faceting for alternative views.
