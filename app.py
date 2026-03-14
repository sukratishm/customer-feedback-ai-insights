"""Streamlit app for Customer Feedback Analyzer."""
from __future__ import annotations

from pathlib import Path
import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import AppConfig, DEFAULT_CONFIG
from src.data_loader import ingest_csv
from src.evaluation import evaluate_clustering
from src.llm_insights import (
    detect_product_risks,
    extract_feature_requests,
    generate_executive_summary,
    interpret_theme,
    is_llm_enabled,
)
from src.prioritization import prioritize_themes
from src.reporting import build_executive_summary, build_markdown_report
from src.utils import compute_trends, run_pipeline, theme_details


st.set_page_config(page_title="Customer Feedback Analyzer", layout="wide")

st.markdown(
    """
<style>
.kpi-card {background: #f7f7f9; border: 1px solid #e6e6ea; padding: 12px 16px; border-radius: 12px;}
.section-title {margin-top: 6px; margin-bottom: 2px;}
.subtle {color: #6b7280;}
.metric-card {border: 1px solid rgba(0,0,0,0.08); padding: 12px 14px; border-radius: 12px; background: rgba(0,0,0,0.03);}
.metric-label {font-size: 0.85rem; color: rgba(0,0,0,0.6); margin-bottom: 6px;}
.metric-value {font-size: 1.2rem; font-weight: 600; line-height: 1.25; word-break: break-word; white-space: normal; color: inherit;}
.metric-sub {font-size: 0.85rem; color: rgba(0,0,0,0.6); margin-top: 6px;}
@media (prefers-color-scheme: dark) {
  .metric-card {border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.04);}
  .metric-label, .metric-sub {color: rgba(255,255,255,0.72);}
}
</style>
""",
    unsafe_allow_html=True,
)

title_col, export_col = st.columns([3, 1])
with title_col:
    st.title("Customer Feedback Analyzer")
    st.caption("Upload customer feedback to uncover themes, sentiment, and roadmap priorities.")
with export_col:
    st.markdown("")
    st.markdown("")
    export_placeholder = st.empty()

how_it_works = st.empty()


@st.cache_data(show_spinner=False)
def load_sample_csv() -> pd.DataFrame:
    sample_path = Path("sample_data/synthetic_feedback.csv")
    return pd.read_csv(sample_path)


@st.cache_data(show_spinner=False)
def cached_pipeline(df: pd.DataFrame, config: AppConfig) -> dict:
    return run_pipeline(df, config)


filter_sources = []
filter_segments = []
filter_dates = []

with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Upload CSV", type=["csv"])
    reset_sample = st.button("Use sample dataset")
    st.download_button(
        "Download sample CSV",
        load_sample_csv().to_csv(index=False),
        file_name="synthetic_feedback.csv",
    )
    st.divider()
    show_how = st.button("How This Works")

    st.divider()
    filters_container = st.container()

    st.divider()
    clustering_container = st.container()

    st.divider()
    ai_container = st.container()

with clustering_container:
    st.markdown("**Clustering**")
    st.caption(
        "Controls how feedback is grouped into themes. "
        "Use defaults unless themes feel too broad or too fragmented."
    )
    min_cluster = st.slider("Min cluster size", 5, 50, DEFAULT_CONFIG.hdbscan_min_cluster_size)
    st.caption("Smaller = more themes. Larger = fewer, broader themes.")
    distance_threshold = st.slider(
        "Distance threshold (fallback)", 0.4, 1.2, DEFAULT_CONFIG.clustering_distance_threshold
    )
    st.caption("Used only if HDBSCAN can’t form clusters; higher merges more items.")

with ai_container:
    st.markdown("**AI Insights**")
    enable_ai = st.toggle("Enable AI Insights", value=True)

if "show_how" not in st.session_state:
    st.session_state["show_how"] = False
if show_how:
    st.session_state["show_how"] = not st.session_state["show_how"]
if st.session_state["show_how"]:
    with how_it_works.container():
        st.markdown("**How This App Works**")
        st.markdown(
            """
This app turns raw customer feedback into themes, sentiment trends, and roadmap signals.

**1) Ingest**
- Upload a CSV (or use the built-in sample).
- The app expects a text field (e.g., `feedback` or `text`) and optional metadata like `date`, `source`, `segment`, `rating`.

**2) Clean + Deduplicate**
- Text is normalized and lightly cleaned.
- Near-duplicate feedback is removed to avoid skewed themes.

**3) Embed + Cluster**
- Each comment is converted to an embedding using a local sentence-transformer model.
- HDBSCAN groups comments into themes. If it can’t find stable clusters, it falls back to a distance-based clustering method.

**4) Label Themes**
- Themes are named with a local heuristic labeler (no LLM required).
- If AI Insights is enabled and a key is set, the model can generate richer summaries.

**5) Sentiment + Trends**
- Sentiment is scored with VADER and aggregated by theme.
- Trends are computed over time when dates are available.

**6) Prioritize**
- Themes are scored by frequency, sentiment, severity, and recency to suggest roadmap priority.

**7) Report**
- You can export summaries, theme tables, and executive insights from the sidebar.
            """
        )


base_df = pd.DataFrame()

if "data_mode" not in st.session_state:
    st.session_state["data_mode"] = "sample"

sample_df = load_sample_csv()

if upload is not None:
    result = ingest_csv(upload)
    base_df = result.df
    st.session_state["data_mode"] = "upload"
elif reset_sample:
    st.session_state.pop("generated_df", None)
    st.session_state["data_mode"] = "sample"
    base_df = sample_df
else:
    base_df = sample_df

config = AppConfig(
    min_text_length=DEFAULT_CONFIG.min_text_length,
    max_sample_quotes=DEFAULT_CONFIG.max_sample_quotes,
    embedding_model_name=DEFAULT_CONFIG.embedding_model_name,
    hdbscan_min_cluster_size=min_cluster,
    hdbscan_min_samples=DEFAULT_CONFIG.hdbscan_min_samples,
    clustering_distance_threshold=distance_threshold,
    dedupe_similarity_threshold=DEFAULT_CONFIG.dedupe_similarity_threshold,
)

pipeline = cached_pipeline(base_df, config)
feedback = pipeline["feedback"]
themes = pipeline["themes"]

if not feedback.empty:
    with filters_container:
        st.markdown("**Filters**")
        with st.expander("Filter feedback", expanded=True):
            col_a, col_b = st.columns(2)
            with col_a:
                filter_sources = st.multiselect(
                    "Source",
                    sorted(feedback["source"].dropna().unique()),
                    placeholder="All sources",
                    key="filter_sources",
                )
            with col_b:
                filter_segments = st.multiselect(
                    "Customer segment",
                    sorted(feedback["customer_segment"].dropna().unique()),
                    placeholder="All segments",
                    key="filter_segments",
                )
            min_date = None
            max_date = None
            if feedback["date"].notna().any():
                min_date = feedback["date"].min()
                max_date = feedback["date"].max()
                if "filter_dates" not in st.session_state:
                    st.session_state["filter_dates"] = [min_date, max_date]
                filter_dates = st.date_input("Date range", key="filter_dates")
            def _clear_filters():
                st.session_state["filter_sources"] = []
                st.session_state["filter_segments"] = []
                if min_date and max_date:
                    st.session_state["filter_dates"] = [min_date, max_date]

            st.button("Clear filters", on_click=_clear_filters)
            active = []
            if filter_sources:
                active.append(f"Sources: {len(filter_sources)}")
            if filter_segments:
                active.append(f"Segments: {len(filter_segments)}")
            if filter_dates and len(filter_dates) == 2:
                active.append("Date range set")
            st.caption("Active filters: " + ", ".join(active) if active else "Active filters: none")

filtered = feedback.copy()
if filter_sources:
    filtered = filtered[filtered["source"].isin(filter_sources)]
if filter_segments:
    filtered = filtered[filtered["customer_segment"].isin(filter_segments)]
if filter_dates and len(filter_dates) == 2:
    start, end = pd.to_datetime(filter_dates[0]), pd.to_datetime(filter_dates[1])
    if "date" in filtered.columns:
        filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]

if filtered.empty:
    st.warning("No data available after filters. Adjust filters or upload more feedback.")
    st.stop()

export_csv = filtered.to_csv(index=False)
with export_placeholder:
    st.download_button(
        "Export CSV",
        export_csv,
        file_name="clustered_feedback_filtered.csv",
        use_container_width=True,
    )

def _bar_chart(data: pd.DataFrame, x: str, y: str, height: int = 260):
    fig = px.bar(data, x=x, y=y, height=height)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


def _line_chart(data: pd.DataFrame, x: str, y: str, color: str | None = None, height: int = 260):
    fig = px.line(data, x=x, y=y, color=color, markers=True, height=height)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


trend_data = compute_trends(filtered)
fastest_rising = "N/A"
if not trend_data.empty:
    recent = (
        filtered.dropna(subset=["date"])
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .groupby([pd.Grouper(key="date", freq="W"), "theme"])
        .size()
        .reset_index(name="count")
    )
    if not recent.empty:
        latest_week = recent["date"].max()
        prev_weeks = recent[recent["date"] < latest_week].groupby("theme")["count"].mean()
        latest_counts = recent[recent["date"] == latest_week].set_index("theme")["count"]
        deltas = (latest_counts - prev_weeks).sort_values(ascending=False)
        if not deltas.empty:
            fastest_rising = deltas.index[0]

tabs = st.tabs(["Overview", "Themes", "Roadmap", "AI Insights"])

# Overview
with tabs[0]:
    st.subheader("Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("<div class='kpi-card'>", unsafe_allow_html=True)
        st.metric("Total feedback", len(filtered))
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='kpi-card'>", unsafe_allow_html=True)
        st.metric("Unique themes", filtered["theme"].nunique())
        st.markdown("</div>", unsafe_allow_html=True)
    neg_pct = (filtered["sentiment"] == "negative").mean() * 100
    with col3:
        st.markdown("<div class='kpi-card'>", unsafe_allow_html=True)
        st.metric("Negative sentiment", f"{neg_pct:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    with col4:
        fastest_label = html.escape(str(fastest_rising))
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Fastest-rising theme</div>
              <div class="metric-value">{fastest_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pain_points = (
        filtered[filtered["request_type"] == "pain_point"]["theme"].value_counts().head(5).index.tolist()
    )
    feature_requests = (
        filtered[filtered["request_type"] == "feature_request"]["theme"].value_counts().head(5).index.tolist()
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Top pain points**")
        st.write(pain_points or "None")
    with col_b:
        st.markdown("**Top feature requests**")
        st.write(feature_requests or "None")

    if not trend_data.empty:
        st.markdown("**Sentiment trends**")
        st.plotly_chart(
            _line_chart(trend_data, x="date", y="count", color="sentiment", height=260),
            use_container_width=True,
        )

    metrics = evaluate_clustering(filtered)
    if metrics:
        with st.expander("Synthetic Evaluation"):
            st.write(metrics)

# Themes
with tabs[1]:
    st.subheader("Theme Ranking")
    selected_from_table = None
    if not themes.empty:
        theme_table = themes.copy()
        total_count = theme_table["count"].sum()
        theme_table["share"] = (theme_table["count"] / max(total_count, 1)).round(3)
        theme_table["sentiment"] = (theme_table["neg_share"] * 100).round(1).astype(str) + "% negative"
        theme_table = theme_table[["theme", "share", "count", "sentiment", "priority", "recency"]]
        # Top metrics for Themes tab
        top_theme = themes.sort_values("count", ascending=False).iloc[0]
        most_negative = themes.sort_values("neg_share", ascending=False).iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Themes</div>
              <div class="metric-value">{len(themes)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m2.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Total Feedback</div>
              <div class="metric-value">{int(total_count)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        top_theme_label = html.escape(str(top_theme["theme"]))
        most_negative_label = html.escape(str(most_negative["theme"]))
        m3.markdown(
            f"""
            <div class="metric-card" title="{top_theme_label}">
              <div class="metric-label">Top Theme</div>
              <div class="metric-value">{top_theme_label}</div>
              <div class="metric-sub">{int(top_theme['count'])} mentions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m4.markdown(
            f"""
            <div class="metric-card" title="{most_negative_label}">
              <div class="metric-label">Most Negative</div>
              <div class="metric-value">{most_negative_label}</div>
              <div class="metric-sub">{(most_negative['neg_share'] * 100):.1f}% negative</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(theme_table, use_container_width=True, hide_index=True)

    st.markdown("**Theme Detail**")
    theme_options = sorted(filtered["theme"].unique())
    default_index = 0
    if selected_from_table and selected_from_table in theme_options:
        default_index = theme_options.index(selected_from_table)
    selected_theme = st.selectbox("Select theme", theme_options, index=default_index, key="theme_select")

    if selected_theme:
        details = theme_details(filtered, selected_theme)
        left, right = st.columns([2, 1])

        with left:
            st.markdown(f"**Theme summary:** {selected_theme}")
            theme_subset = filtered[filtered["theme"] == selected_theme]
            why = f"{len(theme_subset)} mentions, {((theme_subset['sentiment']== 'negative').mean()*100):.1f}% negative"
            st.markdown(f"**Why it matters:** {why}")
            st.markdown("**Representative quotes**")
            st.dataframe(details.get("quotes", pd.DataFrame()), use_container_width=True, height=260)

        with right:
            st.markdown("**Source distribution**")
            src_df = details.get("sources", pd.DataFrame())
            if not src_df.empty:
                st.plotly_chart(_bar_chart(src_df, x="source", y="count", height=240), use_container_width=True)
            st.markdown("**Segment distribution**")
            seg_df = details.get("segments", pd.DataFrame())
            if not seg_df.empty:
                st.plotly_chart(_bar_chart(seg_df, x="segment", y="count", height=240), use_container_width=True)

        st.markdown("**Theme trend**")
        trend_df = details.get("trend", pd.DataFrame())
        if not trend_df.empty:
            st.plotly_chart(_line_chart(trend_df, x="date", y="count", height=240), use_container_width=True)

# Roadmap
with tabs[2]:
    st.subheader("Roadmap Recommendations")
    if not themes.empty:
        st.caption(
            "Ranked themes based on frequency, negative sentiment, recency, severity, and segment weight."
        )
        st.caption(
            "Use this to decide what to fix now, what to explore next, and what to monitor based on user feedback."
        )
        with st.expander("Priority tuning"):
            st.caption("Adjust thresholds to better fit your data distribution.")
            fix_now_t = st.slider("Fix now threshold", 0.0, 1.0, 0.75, 0.01)
            explore_t = st.slider("Explore next threshold", 0.0, 1.0, 0.55, 0.01)
            monitor_t = st.slider("Monitor threshold", 0.0, 1.0, 0.35, 0.01)
            st.caption("Nice-to-have is anything below the Monitor threshold.")
            if not (fix_now_t >= explore_t >= monitor_t):
                st.warning("Ensure thresholds are descending: Fix now ≥ Explore next ≥ Monitor.")

        def _bucket_tuned(score: float) -> str:
            if score >= fix_now_t:
                return "Fix now"
            if score >= explore_t:
                return "Explore next"
            if score >= monitor_t:
                return "Monitor"
            return "Nice-to-have"

        tuned_themes = themes.copy()
        tuned_themes["priority"] = tuned_themes["priority_score"].map(_bucket_tuned)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Themes", f"{len(tuned_themes)}")
        r2.metric("Fix Now", f"{(tuned_themes['priority'] == 'Fix now').sum()}")
        r3.metric("Explore Next", f"{(tuned_themes['priority'] == 'Explore next').sum()}")
        r4.metric("Nice-to-have", f"{(tuned_themes['priority'] == 'Nice-to-have').sum()}")

        with st.expander("How prioritization works"):
            st.markdown(
                """
We compute a weighted priority score for each theme:

- Frequency: how common the theme is
- Negative sentiment share
- Recency: how recent the mentions are
- Severity keywords in the text
- Segment weight (if provided)

The score is bucketed into `Fix now`, `Explore next`, `Monitor`, and `Nice-to-have`.
                """
            )

        priority_order = ["Fix now", "Explore next", "Monitor", "Nice-to-have"]
        available_priorities = [p for p in priority_order if p in tuned_themes["priority"].unique().tolist()]
        if not available_priorities:
            available_priorities = priority_order
        bucket_filter = st.multiselect(
            "Filter by priority",
            available_priorities,
            default=available_priorities,
        )

        filtered_themes = tuned_themes.copy()
        if bucket_filter:
            filtered_themes = tuned_themes[tuned_themes["priority"].isin(bucket_filter)].copy()

        quick_wins = tuned_themes[tuned_themes["priority"] == "Fix now"].head(5)["theme"].tolist()
        major_risks = tuned_themes.sort_values(["neg_share", "severity"], ascending=False).head(5)["theme"].tolist()
        opportunities = tuned_themes.sort_values(["frequency", "neg_share"], ascending=[False, True]).head(5)["theme"].tolist()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Quick wins**")
            st.write(quick_wins or "None")
        with col2:
            st.markdown("**Major risks**")
            st.write(major_risks or "None")
        with col3:
            st.markdown("**Strategic opportunities**")
            st.write(opportunities or "None")

        st.markdown("**Priority table**")
        if filtered_themes.empty:
            st.info("No themes match the selected priorities.")
        else:
            table = filtered_themes.copy()
            table["neg_pct"] = (table["neg_share"] * 100).round(1)
            table["priority_score"] = table["priority_score"].round(3)
            table = table[
                ["theme", "priority", "priority_score", "count", "neg_pct", "recency", "severity", "frequency"]
            ].rename(columns={"neg_pct": "neg %"})
            st.dataframe(table, use_container_width=True, hide_index=True, height=320)

        st.markdown("**Top priorities chart**")
        chart_df = filtered_themes.head(10).copy()
        if not chart_df.empty:
            chart_df = chart_df.sort_values("priority_score", ascending=True)
            st.plotly_chart(
                _bar_chart(chart_df, x="priority_score", y="theme", height=320),
                use_container_width=True,
            )
        else:
            st.info("No data to chart for the current filter.")

# AI Insights
with tabs[3]:
    st.subheader("AI Insights")
    if enable_ai:
        if not is_llm_enabled():
            st.warning("OPENAI_API_KEY not set. AI Insights are disabled.")
        else:
            top_theme_rows = themes.head(5) if not themes.empty else pd.DataFrame()
            theme_insights = []
            for _, row in top_theme_rows.iterrows():
                theme_name = row["theme"]
                subset = filtered[filtered["theme"] == theme_name]
                comments = subset["original_text"].dropna().head(10).tolist()
                sentiment_dist = subset["sentiment"].value_counts().to_dict()
                theme_insights.append(
                    interpret_theme(
                        {
                            "theme_name": theme_name,
                            "comments": comments,
                            "frequency": int(row["count"]),
                            "sentiment_distribution": sentiment_dist,
                        }
                    )
                )

            st.markdown("**Highlights**")
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Themes Analyzed", f"{len(themes)}")
            h2.metric("Insights Generated", f"{len(theme_insights)}")
            h3.metric("Top Themes Shown", f"{len(top_theme_rows)}")
            h4.metric("Feedback Used", f"{len(filtered)}")

            st.divider()
            tab_themes, tab_summary, tab_requests, tab_risks = st.tabs(
                ["Theme Insights", "Executive Summary", "Feature Requests", "Product Risks"]
            )

            with tab_themes:
                if theme_insights:
                    for insight, (_, row) in zip(theme_insights, top_theme_rows.iterrows()):
                        with st.expander(row["theme"], expanded=False):
                            st.markdown("**Summary**")
                            st.write(insight.get("summary", ""))
                            st.markdown("**Why It Matters**")
                            st.write(insight.get("why_it_matters", ""))
                            st.markdown("**Recommended Action**")
                            st.write(insight.get("recommended_action", ""))
                else:
                    st.info("No theme insights available.")

            with tab_summary:
                theme_payload = themes[["theme", "count", "neg_share", "priority"]].head(10).to_dict("records")
                summary = generate_executive_summary(theme_payload)
                st.info(summary or "No summary available.")

            with tab_requests:
                request_comments = (
                    filtered[filtered["request_type"] == "feature_request"]["original_text"]
                    .dropna()
                    .head(10)
                    .tolist()
                )
                if not request_comments:
                    request_comments = filtered["original_text"].dropna().head(10).tolist()
                requests = extract_feature_requests(request_comments)
                st.info(requests or "No feature requests detected.")

            with tab_risks:
                risk_comments = (
                    filtered[filtered["sentiment"] == "negative"]["original_text"].dropna().head(10).tolist()
                )
                if not risk_comments:
                    risk_comments = filtered["original_text"].dropna().head(10).tolist()
                risks = detect_product_risks(risk_comments)
                st.info(risks or "No product risks detected.")
    else:
        st.write("Enable AI Insights from the sidebar to see LLM-powered interpretations.")

# Export handled in sidebar export container
