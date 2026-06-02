"""
Helpers to pull data from BigQuery into pandas DataFrames.
Used by notebooks and src/ modules throughout the project.

Usage:
    from src.ingestion.bq_client import fetch_raw, run_query

    df = fetch_raw(project="my-gcp-project")
"""

import pandas as pd
from google.cloud import bigquery


def get_client(project: str) -> bigquery.Client:
    return bigquery.Client(project=project)


def run_query(sql: str, project: str) -> pd.DataFrame:
    """Run arbitrary SQL and return a DataFrame."""
    client = get_client(project)
    return client.query(sql).to_dataframe()


def fetch_raw(project: str, dataset: str = "ad_performance", table: str = "raw_campaigns") -> pd.DataFrame:
    """Pull the full raw campaigns table."""
    sql = f"SELECT * FROM `{project}.{dataset}.{table}`"
    return run_query(sql, project)


def fetch_labeled(project: str, dataset: str = "ad_performance") -> pd.DataFrame:
    """Pull the feature-engineered + labeled table (created in Phase 2)."""
    sql = f"SELECT * FROM `{project}.{dataset}.campaigns_labeled`"
    return run_query(sql, project)
