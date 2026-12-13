"""FastAPI backend for the Pre-Click Phishing URL & Malicious Domain Detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web_app.url_features import extract_url_features

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
BUNDLE_PATH = APP_DIR / "artifacts" / "phishing_url_bundle.joblib"

app = FastAPI(
    title="Phishing URL & Malicious Domain Detector",
    description="ESILV A4 (CCC2) Pre-Click Lexical URL Security Scanner",
    version="1.1.0",
)

bundle = joblib.load(BUNDLE_PATH)
PRIORS = bundle["priors"]
MODES: dict[str, dict[str, Any]] = bundle["modes"]


class ScanRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="URL or domain to scan")
    mode: Literal["scheme_agnostic", "strict_https"] = Field(
        default="scheme_agnostic",
        description="Scoring mode: scheme_agnostic (no HTTP transport bias) or strict_https",
    )


@app.get("/")
def read_root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "default_mode": "scheme_agnostic",
        "modes": {
            k: {
                "label": v["label"],
                "n_features": len(v["feature_order"]),
                "test_metrics": v["test_metrics"],
            }
            for k, v in MODES.items()
        },
    }


@app.post("/api/scan")
def scan_url(req: ScanRequest) -> dict[str, Any]:
    try:
        features, meta = extract_url_features(req.url, PRIORS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mode_cfg = MODES[req.mode]
    model = mode_cfg["model"]
    feature_order: list[str] = mode_cfg["feature_order"]

    x_row = np.asarray([[features[k] for k in feature_order]], dtype=np.float32)
    prob_phishing = float(model.predict_proba(x_row)[0, 1])

    # Exact TreeSHAP contributions from LightGBM (last column is expected bias)
    contribs = model.predict(x_row, pred_contrib=True)[0][:-1]
    explanations = [
        {
            "feature": name,
            "value": features[name],
            "shap_contribution": round(float(val), 4),
            "direction": "phishing_risk" if val > 0 else "legitimate_signal",
        }
        for name, val in zip(feature_order, contribs)
    ]
    explanations.sort(key=lambda item: abs(item["shap_contribution"]), reverse=True)

    if prob_phishing >= 0.70:
        verdict = "PHISHING"
    elif prob_phishing >= 0.35:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LEGITIMATE"

    has_path_or_query = meta["path"] not in {"", "/"} or features["NoOfQMarkInURL"] > 0
    return {
        "input_url": req.url,
        "mode": req.mode,
        "mode_label": mode_cfg["label"],
        "verdict": verdict,
        "phishing_probability": round(prob_phishing, 5),
        "legitimate_probability": round(1.0 - prob_phishing, 5),
        "parsed": meta,
        "has_path_shift_note": has_path_or_query,
        "top_explanations": explanations[:8],
        "features": {k: features[k] for k in feature_order},
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
