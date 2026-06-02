"""
Inference wrapper.

Given raw campaign parameters (the things a user can actually supply), this:
  1. derives the engineered features the model expects,
  2. derives the `persona` from the fitted segmenter (NOT hand-picked by the
     user — that would re-introduce the circular-logic flaw),
  3. returns the predicted performance tier + class probabilities.
"""

from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features.engineer import MODEL_CAT_FULL, MODEL_NUM_FEATURES
from src.modeling.segment import assign_personas, load_segmenter

BASE_DIR   = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "classifier.pkl"
META_PATH  = BASE_DIR / "models" / "model_meta.pkl"


def derive_features(age_group, gender, interest_id, impressions, clicks, spend_usd) -> pd.DataFrame:
    """Build the model input row (incl. derived persona) from raw inputs."""
    ctr = clicks / impressions    if impressions > 0 else 0.0
    cpc = spend_usd / clicks      if clicks > 0      else 0.0
    spi = spend_usd / impressions if impressions > 0 else 0.0

    row = pd.DataFrame([{
        "age_group": age_group, "gender": gender, "interest_id": interest_id,
        "impressions": impressions, "clicks": clicks, "spend_usd": spend_usd,
        "ctr": ctr, "cpc": cpc, "spend_per_impression": spi,
    }])
    row["persona"] = assign_personas(row, load_segmenter())
    return row


def predict(model, meta, row: pd.DataFrame) -> dict:
    X = row[MODEL_CAT_FULL + MODEL_NUM_FEATURES]
    proba = model.predict_proba(X)[0]
    pred  = int(model.predict(X)[0])
    return {
        "tier":    meta["inv_tier_map"][pred],
        "confidence": float(proba[pred]),
        "proba":   {meta["inv_tier_map"][i]: float(p) for i, p in enumerate(proba)},
        "persona": row["persona"].iloc[0],
    }


def load():
    return joblib.load(MODEL_PATH), joblib.load(META_PATH)
