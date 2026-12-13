# PhishGuard AI — Pre-Click Phishing URL Scanner (Web App)

A standalone FastAPI + HTML/JS web application built in a separate `web_app/` folder for real-time pre-click phishing URL detection using our PhiUSIIL-trained LightGBM lexical classifier (`21` shortcut-ablated URL features, zero HTML fetching).

## Folder Structure
```text
web_app/
├── app.py                              # FastAPI server (/api/scan, /api/health, UI)
├── train_web_model.py                  # Trains & exports LightGBM + training priors
├── url_features.py                     # Deterministic 21-feature URL lexical extractor
├── artifacts/phishing_url_bundle.joblib
└── static/index.html                   # Interactive SOC scanner UI with TreeSHAP explanations
```

## Run Locally
From `ML Final Project/`:
```powershell
.\.venv\Scripts\uvicorn.exe web_app.app:app --host 127.0.0.1 --port 8050
```
Then open `http://127.0.0.1:8050` in your browser.
