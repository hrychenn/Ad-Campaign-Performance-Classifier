"""
Audience segmentation — de-leaked.

Personas are clustered on ENGAGEMENT / COST ratios only:
    ctr, cpc, spend_per_impression

These are observable while a campaign runs and are NOT derived from conversion
counts, so the resulting `persona` label does not leak the target
(`performance_tier`, which is built from conv_rate). Critically, all three
clustering features can be recomputed from the same inputs a user supplies in
the prediction tool, so persona is *derivable at inference time* — no need to
ask the user to hand-pick it.

Zero-click ads (clicks == 0) cannot be meaningfully clustered, so they are
assigned a rule-based "Inactive" persona.

The fitted scaler + KMeans + cluster->name map are persisted to
models/segmenter.pkl and reused by src/modeling/predict.py.
"""

from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["ctr", "cpc", "spend_per_impression"]
INACTIVE_PERSONA = "Inactive"
N_CLUSTERS = 3
RANDOM_STATE = 42

BASE_DIR       = Path(__file__).resolve().parents[2]
SEGMENTER_PATH = BASE_DIR / "models" / "segmenter.pkl"


def _name_clusters(km: KMeans, scaler: StandardScaler) -> dict[int, str]:
    """Rank clusters by mean CTR (in original units) and give engagement-tier
    names. Deterministic, so personas stay stable across re-runs."""
    centers = scaler.inverse_transform(km.cluster_centers_)
    ctr_idx = CLUSTER_FEATURES.index("ctr")
    order = np.argsort(centers[:, ctr_idx])          # low -> high CTR
    names = ["Low Engagement", "Mid Engagement", "High Engagement"]
    return {int(cluster): names[rank] for rank, cluster in enumerate(order)}


def fit_segmenter(df: pd.DataFrame) -> dict:
    """Fit scaler + KMeans on active ads and return a serialisable segmenter."""
    active = df[df["clicks"] > 0]
    scaler = StandardScaler().fit(active[CLUSTER_FEATURES])
    X = scaler.transform(active[CLUSTER_FEATURES])
    km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10).fit(X)
    return {
        "scaler": scaler,
        "kmeans": km,
        "cluster_features": CLUSTER_FEATURES,
        "name_map": _name_clusters(km, scaler),
        "inactive_persona": INACTIVE_PERSONA,
    }


def assign_personas(df: pd.DataFrame, segmenter: dict) -> pd.Series:
    """Assign a persona to every row using a fitted segmenter.
    Zero-click ads -> Inactive; everyone else -> nearest cluster's name."""
    feats   = segmenter["cluster_features"]
    scaler  = segmenter["scaler"]
    km      = segmenter["kmeans"]
    namemap = segmenter["name_map"]

    persona = pd.Series(segmenter["inactive_persona"], index=df.index, dtype=object)
    active_mask = df["clicks"] > 0
    if active_mask.any():
        Xa = scaler.transform(df.loc[active_mask, feats])
        clusters = km.predict(Xa)
        persona.loc[active_mask] = [namemap[int(c)] for c in clusters]
    return persona


def save_segmenter(segmenter: dict, path: Path = SEGMENTER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(segmenter, path)


def load_segmenter(path: Path = SEGMENTER_PATH) -> dict:
    return joblib.load(path)


if __name__ == "__main__":
    # Refit segmentation on the labelled data and write the segmented CSV.
    labeled_path   = BASE_DIR / "data" / "processed" / "campaigns_labeled.csv"
    segmented_path = BASE_DIR / "data" / "processed" / "campaigns_segmented.csv"

    df = pd.read_csv(labeled_path)
    seg = fit_segmenter(df)
    df["persona"] = assign_personas(df, seg)
    save_segmenter(seg)
    df.to_csv(segmented_path, index=False)

    print(f"Segmenter saved → {SEGMENTER_PATH}")
    print(f"Segmented data  → {segmented_path}")
    print("\nPersona counts:")
    print(df["persona"].value_counts())
    print("\nCluster CTR/CPC/SPI profiles (active ads):")
    # conv_rate shown here for profiling only — it was NEVER a clustering feature
    print(df[df["clicks"] > 0]
          .groupby("persona")[CLUSTER_FEATURES + ["conv_rate"]]
          .mean().round(5))
