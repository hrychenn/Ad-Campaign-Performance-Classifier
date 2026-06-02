"""
Ad Campaign Performance Classifier — Streamlit Dashboard
Phase 5 of the portfolio project.

Run from project root:
    streamlit run src/dashboard/app.py
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BASE_DIR))   # allow `from src...` imports when run via streamlit

from src.modeling.predict import derive_features, predict as run_predict
MODEL_PATH = BASE_DIR / 'models' / 'classifier.pkl'
META_PATH  = BASE_DIR / 'models' / 'model_meta.pkl'
DATA_PATH  = BASE_DIR / 'data' / 'processed' / 'campaigns_segmented.csv'

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ad Campaign Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global styles ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #2d3748;
    border-right: 1px solid #4a5568;
}
[data-testid="stSidebar"] * {
    color: #ffffff !important;
}
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.9rem;
    padding: 6px 0;
}
[data-testid="stSidebar"] .st-emotion-cache-6qob1r,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #ffffff !important;
}

/* ── KPI card ── */
.kpi-card {
    background: #ffffff;
    border: 1px solid #e8eaed;
    border-radius: 14px;
    padding: 20px 24px 16px;
    margin-bottom: 4px;
    box-shadow: 0 1px 4px rgba(0,0,0,.06);
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: .04em;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #111827;
    line-height: 1.1;
}
.kpi-delta-pos { color: #16a34a; font-size: 0.82rem; font-weight: 600; }
.kpi-delta-neg { color: #dc2626; font-size: 0.82rem; font-weight: 600; }

/* ── Section header ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #111827;
    margin-bottom: 4px;
}
.section-sub {
    font-size: 0.82rem;
    color: #6b7280;
    margin-bottom: 16px;
}

/* ── Result badge ── */
.result-badge {
    border-radius: 12px;
    padding: 24px 28px;
    text-align: center;
    margin-bottom: 16px;
}
.result-badge h2 { margin: 0 0 4px; font-size: 2rem; }
.result-badge p  { margin: 0; font-size: 0.9rem; opacity: .75; }

/* ── Insight callout ── */
.callout {
    background: #f0f9ff;
    border-left: 4px solid #0ea5e9;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.88rem;
    color: #0c4a6e;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Plotly theme ───────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=12, color="#374151"),
    margin=dict(l=0, r=0, t=36, b=0),
    xaxis=dict(showgrid=True, gridcolor="#f3f4f6", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#f3f4f6", zeroline=False),
)
TIER_COLORS  = {"no_conversion": "#ef4444", "low_converter": "#f59e0b", "high_converter": "#10b981"}
TIER_EMOJI   = {"no_conversion": "🔴", "low_converter": "🟡", "high_converter": "🟢"}
PERSONA_COLORS = px.colors.qualitative.Pastel


# ── Load resources ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta  = joblib.load(META_PATH)
    return model, meta

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model, meta = load_model()
df = load_data()

# meta['inv_tier_map'] = {0: 'no_conversion', 1: 'low_converter', 2: 'high_converter'}


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Ad Campaign\nClassifier")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Overview", "Prediction Tool", "Insights"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Model info**")
    st.markdown(f"Model: **{meta['model_name']}**")
    st.markdown(f"Test F1 (macro): **{meta['test_f1_macro']}**")
    st.markdown(f"CV F1 (blind): **{meta['blind_cv_f1']}**")
    st.caption("3-class problem · 0.33 random baseline")
    st.markdown("---")
    st.markdown("1,143 real Facebook ads · 3 campaigns")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":

    st.markdown("## 📈 Campaign Overview")
    st.markdown(
        '<p class="section-sub">Real Facebook ad campaign data — 1,143 ads across 3 campaigns</p>',
        unsafe_allow_html=True,
    )

    # ── KPI cards ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)

    def kpi(col, label, value, delta=None, delta_pos=True):
        delta_html = ""
        if delta is not None:
            css = "kpi-delta-pos" if delta_pos else "kpi-delta-neg"
            arrow = "↑" if delta_pos else "↓"
            delta_html = f'<div class="{css}">{arrow} {delta}</div>'
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>""", unsafe_allow_html=True)

    kpi(k1, "Total Ads",       f"{len(df):,}")
    kpi(k2, "Avg CTR",         f"{df['ctr'].mean():.4f}",     delta="real FB data", delta_pos=True)
    kpi(k3, "Avg Conv Rate",   f"{df['conv_rate'].mean():.4f}")
    kpi(k4, "Avg Spend (USD)", f"${df['spend_usd'].mean():.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")

    # ── Row 1: Persona distribution + Tier by persona ──────────────────────────
    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        st.markdown('<p class="section-header">Persona distribution</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">K-Means audience segments</p>', unsafe_allow_html=True)

        counts = df['persona'].value_counts().reset_index()
        counts.columns = ['persona', 'count']
        fig = px.bar(
            counts, x='persona', y='count',
            color='persona', color_discrete_sequence=PERSONA_COLORS,
            text='count',
        )
        fig.update_traces(textposition='outside', marker_line_width=0)
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False,
                          xaxis_title="", yaxis_title="Ad count")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<p class="section-header">Performance tier by persona</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Share of high / mid / low within each segment</p>', unsafe_allow_html=True)

        tier_persona = (
            pd.crosstab(df['persona'], df['performance_tier'], normalize='index')
              .round(3)
              .reset_index()
              .melt(id_vars='persona', var_name='tier', value_name='share')
        )
        fig = px.bar(
            tier_persona, x='persona', y='share', color='tier',
            color_discrete_map=TIER_COLORS, barmode='stack',
            text_auto='.0%',
        )
        fig.update_traces(textposition='inside', textfont_size=11)
        fig.update_layout(**PLOTLY_LAYOUT, xaxis_title="",
                          yaxis_title="Share", yaxis_tickformat=".0%",
                          legend_title="Tier")
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 2: Conv rate breakdowns ────────────────────────────────────────────
    col_l2, col_r2 = st.columns(2, gap="large")

    with col_l2:
        st.markdown('<p class="section-header">Avg conv rate by age group</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Which age segments convert best?</p>', unsafe_allow_html=True)

        age_stats = (
            df.groupby('age_group')['conv_rate']
              .mean()
              .sort_values()
              .reset_index()
        )
        fig = px.bar(
            age_stats, x='conv_rate', y='age_group', orientation='h',
            color='conv_rate', color_continuous_scale='Blues', text_auto='.4f',
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False,
                          xaxis_title="Avg conversion rate", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with col_r2:
        st.markdown('<p class="section-header">Avg conv rate by campaign</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Performance gap across campaigns</p>', unsafe_allow_html=True)

        camp_stats = (
            df.groupby('campaign_id')['conv_rate']
              .mean()
              .sort_values()
              .reset_index()
        )
        camp_stats['campaign_id'] = camp_stats['campaign_id'].astype(str)
        fig = px.bar(
            camp_stats, x='conv_rate', y='campaign_id', orientation='h',
            color='conv_rate', color_continuous_scale='Oranges', text_auto='.4f',
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False,
                          xaxis_title="Avg conversion rate", yaxis_title="Campaign ID")
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Scatter — spend vs conv rate ────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="section-header">Spend vs conversion rate</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Does higher spend drive better performance?</p>', unsafe_allow_html=True)

    fig = px.scatter(
        df, x='spend_usd', y='conv_rate',
        color='performance_tier', color_discrete_map=TIER_COLORS,
        hover_data=['age_group', 'gender', 'persona'],
        opacity=0.7, size_max=8,
    )
    fig.update_layout(**PLOTLY_LAYOUT,
                      xaxis_title="Spend (USD)", yaxis_title="Conversion rate",
                      legend_title="Tier")
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Prediction Tool
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Prediction Tool":

    st.markdown("## 🎯 Predict Campaign Performance")
    st.markdown(
        '<p class="section-sub">Enter campaign parameters to get a predicted performance tier with confidence score.</p>',
        unsafe_allow_html=True,
    )

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown('<p class="section-header">Campaign parameters</p>', unsafe_allow_html=True)

        age_group   = st.selectbox("Age group",   sorted(df['age_group'].dropna().unique()))
        gender      = st.selectbox("Gender",      sorted(df['gender'].dropna().unique()))
        interest_id = st.slider(
            "Interest category ID",
            int(df['interest_id'].min()),
            int(df['interest_id'].max()),
            int(df['interest_id'].median()),
        )
        impressions = st.number_input("Impressions",  min_value=0,   value=10000, step=1000)
        clicks      = st.number_input("Clicks",       min_value=0,   value=50,    step=10)
        spend_usd   = st.number_input("Spend (USD)",  min_value=0.0, value=50.0,  step=5.0,
                                      format="%.2f")
        st.caption("Audience persona is derived automatically from these inputs — "
                   "it is not hand-picked, to avoid leaking the outcome.")
        predict_btn = st.button("Predict →", type="primary", use_container_width=True)

    with col_result:
        st.markdown('<p class="section-header">Result</p>', unsafe_allow_html=True)

        if predict_btn:
            # Input validation
            if clicks > impressions:
                st.error(f"Clicks ({clicks:,}) cannot exceed impressions ({impressions:,}). Please fix your inputs.")
                st.stop()
            if impressions == 0:
                st.error("Impressions must be greater than 0.")
                st.stop()

            row    = derive_features(age_group, gender, interest_id,
                                     impressions, clicks, spend_usd)
            result = run_predict(model, meta, row)

            tier  = result['tier']
            conf  = result['confidence']
            proba = result['proba']           # dict {tier: p}
            ctr                  = row['ctr'].iloc[0]
            cpc                  = row['cpc'].iloc[0]
            spend_per_impression = row['spend_per_impression'].iloc[0]

            bg = {"no_conversion": "#fef2f2", "low_converter": "#fffbeb", "high_converter": "#f0fdf4"}[tier]
            bc = {"no_conversion": "#fca5a5", "low_converter": "#fcd34d", "high_converter": "#86efac"}[tier]

            st.markdown(f"""
            <div class="result-badge" style="background:{bg}; border:2px solid {bc};">
                <h2>{TIER_EMOJI[tier]} {tier.upper()} PERFORMER</h2>
                <p>Confidence: <strong>{conf:.1%}</strong></p>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"**Derived audience persona:** `{result['persona']}`")

            # Probability gauge chart
            tiers_ordered = ['no_conversion', 'low_converter', 'high_converter']
            proba_vals    = [proba['no_conversion'], proba['low_converter'], proba['high_converter']]
            colors        = [TIER_COLORS[t] for t in tiers_ordered]

            fig = go.Figure(go.Bar(
                x=tiers_ordered,
                y=proba_vals,
                marker_color=colors,
                text=[f"{v:.1%}" for v in proba_vals],
                textposition='outside',
            ))
            fig.update_layout(**PLOTLY_LAYOUT)
            fig.update_layout(
                title="Probability across all tiers",
                yaxis=dict(range=[0, 1.15], tickformat=".0%",
                           showgrid=True, gridcolor="#f3f4f6"),
                xaxis_title="", yaxis_title="Probability",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("**Derived features from your inputs:**")
            ca, cb, cc = st.columns(3)
            ca.metric("CTR",               f"{ctr:.5f}")
            cb.metric("CPC (USD)",         f"${cpc:.2f}")
            cc.metric("Spend/impression",  f"${spend_per_impression:.5f}")

        else:
            st.info("👈 Fill in the campaign parameters and click **Predict →**")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Insights
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Insights":

    st.markdown("## 🔍 Model Insights")

    tab_imp, tab_perf = st.tabs(["Feature Importance", "Model Performance"])

    # ── Tab 1: Feature importances ─────────────────────────────────────────────
    with tab_imp:
        st.markdown('<p class="section-header">Top feature importances</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Which features drive the model\'s predictions?</p>',
                    unsafe_allow_html=True)

        clf = model.named_steps['clf']
        if hasattr(clf, 'feature_importances_'):
            ohe_names = (
                model.named_steps['pre']
                     .named_transformers_['cat']
                     .get_feature_names_out(meta['cat_features'])
                     .tolist()
            )
            feature_names = meta['num_features'] + ohe_names
            importances   = pd.Series(clf.feature_importances_, index=feature_names)
            top15         = (
                importances.sort_values(ascending=False)
                           .head(15)
                           .reset_index()
            )
            top15.columns = ['feature', 'importance']
            top15 = top15.sort_values('importance')

            fig = px.bar(
                top15, x='importance', y='feature', orientation='h',
                color='importance', color_continuous_scale='Blues',
                text_auto='.3f',
            )
            fig.update_traces(textposition='outside')
            fig.update_layout(
                **PLOTLY_LAYOUT,
                title=f"{meta['model_name']} — top 15 features",
                coloraxis_showscale=False,
                xaxis_title="Importance score", yaxis_title="",
                height=480,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown("### Key takeaways")
        for text in [
            "**Engagement & reach metrics carry the signal** — `impressions`, `clicks`, `ctr` and `cpc` are the strongest predictors. None of them require knowing conversions, so the model is honest about what it can see before outcomes are in.",
            "**Persona is de-leaked** — segments are clustered on engagement/cost ratios (`ctr`, `cpc`, `spend_per_impression`), *not* conversion rate. So persona no longer encodes the answer; it adds only marginal predictive value (see Model Performance tab).",
            "**Demographics contribute little** — age group and gender have low importance, suggesting *how the ad engages* matters more than *who* is targeted.",
            "**Honest performance** — test F1 ≈ 0.64 on a balanced 3-class problem (0.33 baseline). Modest, but it reflects real out-of-sample signal rather than leakage.",
        ]:
            st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)

    # ── Tab 2: Model performance ───────────────────────────────────────────────
    with tab_perf:
        st.markdown('<p class="section-header">Performance summary</p>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model",                meta['model_name'])
        c2.metric("Test F1 (macro)",      f"{meta['test_f1_macro']:.4f}")
        c3.metric("CV F1 — blind",        f"{meta['blind_cv_f1']:.4f}")
        c4.metric("CV F1 — pipeline",     f"{meta['pipeline_cv_f1']:.4f}")

        st.markdown("---")

        gap = meta['pipeline_cv_f1'] - meta['blind_cv_f1']

        # Grouped bar — comparing the three F1 scores
        scores_df = pd.DataFrame({
            'Version':  ['Blind (no persona)', 'Pipeline (with persona)', 'Test set'],
            'F1 Macro': [meta['blind_cv_f1'], meta['pipeline_cv_f1'], meta['test_f1_macro']],
            'Color':    ['#60a5fa', '#10b981', '#f59e0b'],
        })
        fig = px.bar(
            scores_df, x='Version', y='F1 Macro',
            color='Version', color_discrete_sequence=['#60a5fa', '#10b981', '#f59e0b'],
            text='F1 Macro', text_auto='.4f',
        )
        fig.add_hline(y=0.33, line_dash='dash', line_color='#9ca3af',
                      annotation_text="Random baseline (0.33)", annotation_position="top left")
        fig.update_traces(textposition='outside')
        fig.update_layout(**PLOTLY_LAYOUT)
        fig.update_layout(
            title="F1 macro across evaluation strategies",
            yaxis=dict(range=[0, 1.0], showgrid=True, gridcolor="#f3f4f6"),
            showlegend=False, xaxis_title="", yaxis_title="F1 Macro",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
| Version | CV F1 macro | Description |
|---|---|---|
| Blind (no persona) | `{meta['blind_cv_f1']}` | Campaign metadata only |
| Pipeline (with persona) | `{meta['pipeline_cv_f1']}` | Adds the de-leaked engagement persona |
| **Gap** | **`{gap:+.4f}`** | **Marginal value added by segmentation** |

> **Honest framing:** the persona is clustered on engagement/cost ratios only
> (`ctr`, `cpc`, `spend_per_impression`) — never on conversion rate, which builds the
> target. Once de-leaked, the segment label adds only `{gap:+.4f}` F1: useful for the
> audience/CRM narrative, but not a major predictive lever. An earlier version of this
> project clustered on `conv_rate` and saw a much larger gap — that gap was **target
> leakage, not signal.** The numbers above are the honest out-of-sample results.
        """)
