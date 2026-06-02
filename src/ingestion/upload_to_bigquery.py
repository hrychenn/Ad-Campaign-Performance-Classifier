"""
Phase 1 — Load ad campaign data via kagglehub and upload to BigQuery.

Dataset: https://www.kaggle.com/datasets/loveall/clicks-conversion-tracking
1,143 rows of real Facebook ad campaign data with spend, clicks, and conversions.

Prerequisites:
  pip install kagglehub google-cloud-bigquery pyarrow
  gcloud auth application-default login

Usage:
  python src/ingestion/upload_to_bigquery.py --project YOUR_GCP_PROJECT_ID
"""

import argparse
import glob
import os
import pandas as pd
import kagglehub
from google.cloud import bigquery
from dotenv import load_dotenv

load_dotenv()

KAGGLE_DATASET = "loveall/clicks-conversion-tracking"

# ── Column rename map: Kaggle names → clean snake_case BigQuery names ─────────
COLUMN_MAP = {
    "ad_id":               "ad_id",
    "xyz_campaign_id":     "campaign_id",
    "fb_campaign_id":      "fb_campaign_id",
    "age":                 "age_group",
    "gender":              "gender",
    "interest":            "interest_id",
    "Impressions":         "impressions",
    "Clicks":              "clicks",
    "Spent":               "spend_usd",
    "Total_Conversion":    "total_conversions",
    "Approved_Conversion": "approved_conversions",
}

# ── BigQuery schema ────────────────────────────────────────────────────────────
SCHEMA = [
    bigquery.SchemaField("ad_id",               "INT64",   mode="REQUIRED"),
    bigquery.SchemaField("campaign_id",          "INT64"),
    bigquery.SchemaField("fb_campaign_id",       "INT64"),
    bigquery.SchemaField("age_group",            "STRING"),
    bigquery.SchemaField("gender",               "STRING"),
    bigquery.SchemaField("interest_id",          "INT64"),
    bigquery.SchemaField("impressions",          "INT64"),
    bigquery.SchemaField("clicks",               "INT64"),
    bigquery.SchemaField("spend_usd",            "FLOAT64"),
    bigquery.SchemaField("total_conversions",    "INT64"),
    bigquery.SchemaField("approved_conversions", "INT64"),
]


def load_from_kaggle() -> pd.DataFrame:
    print(f"Downloading dataset: {KAGGLE_DATASET}")
    path = kagglehub.dataset_download(KAGGLE_DATASET)

    csv_files = glob.glob(os.path.join(path, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in downloaded dataset at {path}")

    csv_path = csv_files[0]
    print(f"Reading: {csv_path}")
    df = pd.read_csv(csv_path)

    print(f"Raw columns: {df.columns.tolist()}")

    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})

    expected = [f.name for f in SCHEMA]
    available = [c for c in expected if c in df.columns]
    missing = [c for c in expected if c not in df.columns]

    if missing:
        print(f"Warning — columns not found, will be skipped: {missing}")

    df = df[available]
    print(f"Loaded {len(df):,} rows, {len(available)} columns")
    return df


def upload(df: pd.DataFrame, project: str, dataset: str, table: str) -> None:
    client = bigquery.Client(project=project)

    ds_ref = bigquery.Dataset(f"{project}.{dataset}")
    ds_ref.location = "US"
    client.create_dataset(ds_ref, exists_ok=True)
    print(f"Dataset `{dataset}` ready")

    available_cols = df.columns.tolist()
    schema = [f for f in SCHEMA if f.name in available_cols]

    table_ref = f"{project}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
    job.result()
    print(f"Uploaded {job.output_rows:,} rows → `{table_ref}`")
    print(f"\nView in BigQuery: https://console.cloud.google.com/bigquery?project={project}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getenv("GCP_PROJECT_ID"))
    parser.add_argument("--dataset", default=os.getenv("BQ_DATASET", "ad_performance"))
    parser.add_argument("--table",   default=os.getenv("BQ_TABLE",   "raw_campaigns"))
    args = parser.parse_args()

    df = load_from_kaggle()
    upload(df, args.project, args.dataset, args.table)
