# Ad Campaign Performance Classifier

**End-to-end ML pipeline** that flags whether a Facebook ad campaign is trending toward a high, mid, or low performer from its early engagement signals. Covers the full analytics workflow: cloud data warehousing, feature engineering, unsupervised segmentation, classification modeling, explainability, and a live stakeholder-facing dashboard.

**[Live dashboard →](#)** *(Streamlit Community Cloud — link added after deployment)*

---

## The problem

Growth and marketing teams run dozens of ad campaigns simultaneously across Meta, TikTok, and Instagram. Spotting which campaigns are tracking toward strong vs. weak conversion — early enough to reallocate budget — is largely guesswork today. This project builds a model that classifies campaign performance tier from early engagement and cost signals, and delivers those predictions through a live dashboard any non-technical stakeholder can use.

---

## What it does

### 1. Data ingestion into BigQuery (GCP)
Raw Facebook ad data (1,143 rows across 3 campaigns) is loaded from a Kaggle CSV into Google BigQuery via a Python ingestion script. BigQuery acts as the project's cloud data warehouse throughout.

### 2. Feature engineering
Six derived performance features are engineered from raw campaign metrics:

| Feature | Formula | Used by model? |
|---|---|---|
| `ctr` | clicks / impressions | ✅ |
| `cpc` | spend_usd / clicks | ✅ |
| `spend_per_impression` | spend_usd / impressions | ✅ |
| `conv_rate` | approved_conversions / clicks | ❌ builds the target |
| `approval_rate` | approved_conversions / total_conversions | ❌ outcome-derived |
| `cpa` | spend_usd / approved_conversions | ❌ outcome-derived |

The **target label** (`performance_tier`) uses 3 natural classes based on `conv_rate`:

| Class | Condition | Count |
|---|---|---|
| `no_conversion` | `conv_rate == 0` | 630 (55%) |
| `low_converter` | non-zero, ≤ median of converters | 261 (23%) |
| `high_converter` | non-zero, > median of converters | 252 (22%) |

All three boundaries are real and data-driven — zero vs non-zero is a genuine behavioural split, and the median split among converters separates weak from strong performers. Class imbalance is handled with balanced sample weights during training.

> **Why not equal-frequency bins?** The original design forced 630 identical-zero `conv_rate` rows into two different buckets (low and mid) based purely on row order — a meaningless distinction. The new labelling only creates boundaries where real differences exist.

> **Avoiding leakage:** `conv_rate`, `approval_rate`, and `cpa` are all *outcome* variables — they require the conversion counts that are only known after a campaign runs. They are used to build the target but are **never fed to the model** (and never used to derive any feature the model sees). Only engagement/cost features are exposed.

### 3. Audience segmentation (K-Means)
K-Means clustering on **engagement/cost ratios only** (`ctr`, `cpc`, `spend_per_impression`) identifies four audience personas. Zero-click ads are assigned a rule-based `Inactive` label.

| Persona | Description |
|---|---|
| **Inactive** | Zero clicks — never ran meaningfully |
| **Low Engagement** | Clicks at low CTR / weak cost efficiency |
| **Mid Engagement** | Middle-of-the-pack engagement |
| **High Engagement** | Highest CTR / best cost efficiency |

Clustering deliberately avoids conversion-based features so the persona **does not leak the target** and can be recomputed at prediction time from the same inputs a user supplies.

### 4. Classification model
Three classifiers are trained and compared — Logistic Regression, Random Forest, and XGBoost — evaluated on accuracy, macro F1, precision/recall per class, and confusion matrix. XGBoost is deployed (within CV noise of the others, chosen for native feature-importance interpretability) and tuned with stratified 5-fold CV + grid search.

**Honest performance:** test macro F1 ≈ **0.64** on a balanced 3-class problem (0.33 random baseline). The de-leaked persona adds only marginal CV F1 over a blind metadata-only model — see the limitations note below.

### 5. Explainability
The modeling notebook (`05_shap_analysis.ipynb`) uses SHAP to attribute predictions; the dashboard's Insights page surfaces feature-importance rankings and per-segment takeaways framed for a marketing audience.

### 6. Streamlit dashboard
A three-page interactive app (Plotly charts) deployed on Streamlit Community Cloud:

- **Overview** — KPI cards, campaign/age breakdowns, persona distribution, spend-vs-conversion scatter
- **Prediction tool** — enter campaign parameters; persona is derived automatically and a tier + confidence is returned in real time
- **Insights** — feature-importance rankings, blind-vs-pipeline comparison, honest performance framing

### 7. HubSpot CRM handoff
Audience segment CSVs are imported into HubSpot as contacts with custom properties (`segment`, `predicted_tier`, `ctr_bucket`) to simulate a real growth analytics handoff from model to CRM pipeline.

---

## Tech stack

| Layer | Tool |
|---|---|
| Cloud data warehouse | Google BigQuery (GCP) |
| Data wrangling | Python, pandas, numpy |
| Audience segmentation | scikit-learn K-Means |
| Classification | scikit-learn, XGBoost |
| Explainability | SHAP |
| Dashboard & deployment | Streamlit, Streamlit Community Cloud |
| CRM simulation | HubSpot (free tier) |

---

## Dataset

[Clicks Conversion Tracking — Kaggle](https://www.kaggle.com/datasets/loveall/clicks-conversion-tracking)

Real Facebook ad campaign data: 1,143 rows, 3 campaigns, fields including `age_group`, `gender`, `interest_id`, `impressions`, `clicks`, `spend_usd`, `total_conversions`, and `approved_conversions`.

> **Note on dataset selection:** The project originally used a 300k-row social media ads dataset that was dropped after EDA revealed perfectly uniform distributions with no predictive signal — a sign of synthetic data. The replacement dataset is smaller but real.

---

## Project structure

```
ad_performance_classifier/
├── data/
│   ├── raw/                  # Original Kaggle CSV (not committed)
│   └── processed/            # Feature-engineered, labeled CSVs
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_segmentation.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_shap_analysis.ipynb
├── src/
│   ├── ingestion/
│   │   ├── upload_to_bigquery.py   # Load CSV → BigQuery
│   │   └── bq_client.py            # BigQuery query helpers
│   ├── features/
│   │   └── engineer.py             # Feature + target engineering (leakage-aware)
│   ├── modeling/
│   │   ├── segment.py              # De-leaked K-Means personas (fit + assign)
│   │   ├── train.py                # Train + evaluate classifiers → artifacts
│   │   └── predict.py              # Inference wrapper (derives persona)
│   └── dashboard/
│       └── app.py                  # Streamlit app entry point
├── models/                         # classifier.pkl, model_meta.pkl, segmenter.pkl
├── outputs/                        # Charts, SHAP plots
├── requirements.txt
└── README.md
```

Reproduce the model from scratch:

```bash
python -m src.features.engineer   # fetch from BigQuery → campaigns_labeled.csv (needs GCP auth)
python -m src.modeling.segment    # refit personas → campaigns_segmented.csv + segmenter.pkl
python -m src.modeling.train      # retrain + evaluate → classifier.pkl + model_meta.pkl
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Authenticate with GCP
```bash
gcloud auth application-default login
```

### 3. Upload data to BigQuery
```bash
python src/ingestion/upload_to_bigquery.py \
    --csv data/raw/clicks_conversion_tracking.csv \
    --project YOUR_GCP_PROJECT_ID
```

### 4. Run notebooks in order
```
notebooks/01_eda.ipynb → 02 → 03 → 04 → 05
```

### 5. Launch dashboard locally
```bash
streamlit run src/dashboard/app.py
```

---

## Limitations & honest framing

A few things I'd want an interviewer to know I'm aware of:

- **Features are observed, not pre-launch.** `impressions` and `clicks` are recorded *while* a campaign runs, so this is best framed as an **early-signal / mid-flight** predictor ("is this campaign trending toward a strong converter?"), not a true pre-spend forecaster.
- **`high_converter` is the hardest class to predict.** Without knowing conversion counts, engagement signals alone can't reliably identify high converters (F1 ≈ 0.54). The model is most useful as a `no_conversion` filter — it catches ads that will never convert with high confidence (recall 0.58, precision 0.77).
- **Segmentation adds little once de-leaked.** An earlier version clustered personas on `conv_rate` and saw CV F1 jump from 0.62 → 0.88 — but that was **target leakage**, since the target is built from `conv_rate`. With personas clustered on engagement/cost ratios instead, the honest gain is marginal. The persona still earns its place for the audience/CRM narrative, not as a predictive lever.
- **Only 3 campaigns.** Generalization across campaigns can't be claimed from this data; a random row split leaks campaign-level effects.

These don't sink the project — they're the difference between a demo and a defensible analysis.

---

## Author

**Henry Chen**
