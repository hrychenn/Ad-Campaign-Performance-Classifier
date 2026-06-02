"""
Feature engineering for the Ad Campaign Performance Classifier.

Pure functions that operate on a campaigns DataFrame. Mirrors the logic in
notebooks/02_feature_engineering.ipynb so the same transforms can be reused by
the training scripts and the live dashboard.

Design note — leakage:
    `conv_rate` and `approval_rate` are *outcome* variables (they require the
    conversion counts that are only known after a campaign runs). They are used
    to BUILD THE TARGET, so they must never be fed to the model as features, and
    must never be used to derive any feature the model sees (e.g. the persona).
    See `MODEL_FEATURES` and `src/modeling/segment.py`.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# Features safe to expose to the model. Deliberately EXCLUDES conv_rate,
# approval_rate and cpa (all outcome-derived → target leakage).
MODEL_NUM_FEATURES = [
    "interest_id", "impressions", "clicks",
    "spend_usd", "ctr", "cpc", "spend_per_impression",
]
MODEL_CAT_BLIND = ["age_group", "gender"]
MODEL_CAT_FULL  = ["age_group", "gender", "persona"]

TIER_MAP     = {"no_conversion": 0, "low_converter": 1, "high_converter": 2}
INV_TIER_MAP = {v: k for k, v in TIER_MAP.items()}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived ratio features. Uses np.where to return 0 (not inf/NaN)
    when a denominator is genuinely zero."""
    df = df.copy()
    df["ctr"] = np.where(df["impressions"] > 0,
                         df["clicks"] / df["impressions"], 0.0)
    # outcome features (used ONLY for the target + persona profiling, never the model)
    df["conv_rate"] = np.where(df["clicks"] > 0,
                               df["approved_conversions"] / df["clicks"], 0.0)
    df["approval_rate"] = np.where(df["total_conversions"] > 0,
                                   df["approved_conversions"] / df["total_conversions"], 0.0)
    df["cpc"] = np.where(df["clicks"] > 0,
                         df["spend_usd"] / df["clicks"], 0.0)
    df["cpa"] = np.where(df["approved_conversions"] > 0,
                         df["spend_usd"] / df["approved_conversions"], 0.0)
    df["spend_per_impression"] = np.where(df["impressions"] > 0,
                                          df["spend_usd"] / df["impressions"], 0.0)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create `performance_tier` with 3 natural classes:

        no_conversion  — conv_rate == 0 (ad never produced an approved conversion)
        low_converter  — non-zero conv_rate, bottom half (≤ median of converters)
        high_converter — non-zero conv_rate, top half    (> median of converters)

    All three boundaries are real and data-driven:
      - zero vs non-zero is a genuine behavioural split
      - median split among converters separates weak from strong performers

    This replaces the previous rank-based qcut across all rows, which forced
    630 identical-zero rows into two different buckets (low and mid) based
    purely on row order — a meaningless distinction.
    """
    df = df.copy()
    median_nonzero = df.loc[df["conv_rate"] > 0, "conv_rate"].median()

    df["performance_tier"] = pd.Categorical(
        np.where(
            df["conv_rate"] == 0, "no_conversion",
            np.where(df["conv_rate"] <= median_nonzero, "low_converter", "high_converter")
        ),
        categories=["no_conversion", "low_converter", "high_converter"],
        ordered=True,
    )
    return df


if __name__ == "__main__":
    """Produce campaigns_labeled.csv and campaigns_encoded.csv from BigQuery.

    Run from project root:
        python -m src.features.engineer
    """
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from src.ingestion.bq_client import fetch_raw

    load_dotenv()
    BASE_DIR     = Path(__file__).resolve().parents[2]
    LABELED_PATH = BASE_DIR / "data" / "processed" / "campaigns_labeled.csv"
    ENCODED_PATH = BASE_DIR / "data" / "processed" / "campaigns_encoded.csv"

    project = os.getenv("GCP_PROJECT_ID")
    print(f"Fetching raw data from BigQuery (project: {project}) ...")
    df = fetch_raw(project)
    print(f"Fetched {len(df):,} rows")

    df = add_features(df)
    df = add_target(df)
    df.to_csv(LABELED_PATH, index=False)
    print(f"Saved → {LABELED_PATH}")

    # One-hot encoded version (used for ad-hoc analysis in notebooks)
    df_encoded = df.copy()
    for col in ["age_group", "gender"]:
        dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=False)
        df_encoded = pd.concat([df_encoded.drop(columns=col), dummies], axis=1)
    df_encoded["performance_tier_enc"] = df_encoded["performance_tier"].map(TIER_MAP)
    df_encoded.to_csv(ENCODED_PATH, index=False)
    print(f"Saved → {ENCODED_PATH}")

    print(f"\nTarget distribution:")
    print(df["performance_tier"].value_counts())
