"""
AI Resume Ranker - Main Application

A Streamlit web application that ranks resumes based on their semantic similarity
to a job description using Sentence Transformers.
"""

import html
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Avoid stalled Xet downloads when fetching models from HuggingFace Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from src.document_processor import DocumentProcessor
from src.embedding_model import EmbeddingModel
from src.similarity_analyzer import SimilarityAnalyzer
from src.utils import (
    cleanup_temp_files,
    create_temp_directory,
    display_results_summary,
    format_file_size,
    format_similarity_score,
    get_confidence_color,
    get_file_icon,
    log_usage_stats,
    save_uploaded_file,
    setup_logging,
    validate_file_upload,
)

EXAMPLES_DIR = Path(__file__).parent / "examples"

MODEL_OPTIONS = {
    "all-MiniLM-L6-v2": "Fast & lightweight (384-dim, recommended)",
    "all-mpnet-base-v2": "Higher semantic accuracy (768-dim, slower)",
    "multi-qa-MiniLM-L6-cos-v1": "Optimized for query-to-document matching",
}

CONFIDENCE_ORDER = [
    "Excellent Match",
    "Good Match",
    "Moderate Match",
    "Weak Match",
    "Poor Match",
]

st.set_page_config(
    page_title="AI Resume Ranker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_logging()

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.5rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #DBEAFE;
            margin: 0;
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #1E3A8A;
            padding: 0.65rem 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            font-size: 0.92rem;
        }
        .candidate-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-top: 0.5rem;
        }
        .confidence-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.35rem;
            margin-bottom: 0.75rem;
        }
        .chip {
            display: inline-block;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
        }
        .chip-match {
            background: #DCFCE7;
            color: #166534;
            border: 1px solid #BBF7D0;
        }
        .chip-missing {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .chip-neutral {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    defaults = {
        "results": None,
        "summary": None,
        "comparison_df": None,
        "jd_text": "",
        "sample_resume_paths": [],
        "last_run_info": None,
        "max_file_size": 10,
        "batch_size": 32,
        "model_name": "all-MiniLM-L6-v2",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str) -> EmbeddingModel:
    """Load and cache the SentenceTransformer embedding model across reruns."""
    return EmbeddingModel(model_name)


def clean_display_filename(filename: str) -> str:
    """Strip the timestamp prefix added by save_uploaded_file for cleaner display."""
    return re.sub(r"^\d{8}_\d{6}_", "", filename)


def render_chips(items: list[str], variant: str = "neutral") -> str:
    """Build safe HTML pill chips for keywords/tags."""
    if not items:
        return '<span style="color:#64748B;font-size:0.88rem;">None detected</span>'
    chips = "".join(
        f'<span class="chip chip-{variant}">{html.escape(item)}</span>'
        for item in items
    )
    return f'<div class="chip-row">{chips}</div>'


def load_sample_into_state() -> None:
    """Populate session state with bundled sample job description and resumes."""
    jd_path = EXAMPLES_DIR / "sample_job_description.txt"
    resume_paths = [
        EXAMPLES_DIR / "sample_resume_1.txt",
        EXAMPLES_DIR / "sample_resume_2.txt",
    ]
    if jd_path.exists():
        st.session_state.jd_text = jd_path.read_text(encoding="utf-8")
    st.session_state.sample_resume_paths = [str(p) for p in resume_paths if p.exists()]


def build_markdown_report(results_df: pd.DataFrame, summary: dict, run_info: dict | None) -> str:
    """Generate a downloadable Markdown summary report."""
    model_used = (run_info or {}).get("model_name", "N/A")
    lines = [
        "# AI Resume Ranker — Analysis Report",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Embedding Model:** `{model_used}`",
        f"- **Total Resumes Analyzed:** {summary.get('total_resumes', 0)}",
        f"- **Average Similarity:** {summary.get('average_similarity', 0):.1%}",
        f"- **Best Match Score:** {summary.get('max_similarity', 0):.1%}",
        "",
        "## Ranked Candidates",
        "",
        "| Rank | Candidate | Score | Confidence | Matched JD Keywords | Missing JD Keywords |",
        "|---:|---|---:|---|---|---|",
    ]
    for _, row in results_df.iterrows():
        lines.append(
            f"| {int(row['rank'])} | {row['file_name']} | "
            f"{format_similarity_score(row['similarity_score'])} | {row['confidence_level']} | "
            f"{row.get('matched_keywords', '') or '—'} | {row.get('missing_keywords', '') or '—'} |"
        )
    return "\n".join(lines) + "\n"


def render_sidebar() -> None:
    """Render sidebar configuration and active session controls."""
    with st.sidebar:
        st.header("⚙️ Settings")

        model_name = st.selectbox(
            "Embedding Model",
            list(MODEL_OPTIONS.keys()),
            index=list(MODEL_OPTIONS.keys()).index(st.session_state.model_name),
            help="Choose the Sentence Transformer model used for semantic embeddings",
        )
        st.session_state.model_name = model_name
        st.caption(MODEL_OPTIONS[model_name])

        with st.expander("Advanced Options"):
            st.session_state.max_file_size = st.slider(
                "Max File Size (MB)",
                min_value=1,
                max_value=20,
                value=st.session_state.max_file_size,
                help="Maximum allowed size per uploaded file",
            )
            st.session_state.batch_size = st.slider(
                "Batch Size",
                min_value=8,
                max_value=64,
                value=st.session_state.batch_size,
                help="Batch size used when encoding resume embeddings",
            )

        if st.session_state.results is not None:
            st.divider()
            st.subheader("📌 Current Session")
            info = st.session_state.last_run_info or {}
            st.caption(
                f"**{len(st.session_state.results)}** candidates ranked in "
                f"**{info.get('duration', 0):.2f}s** using `{info.get('model_name', model_name)}`"
            )
            if st.button("🗑️ Clear Results", width="stretch"):
                st.session_state.results = None
                st.session_state.summary = None
                st.session_state.comparison_df = None
                st.session_state.last_run_info = None
                st.rerun()

        st.divider()
        st.header("ℹ️ About")
        st.info(
            "Ranks resumes by semantic similarity against a job description using "
            "HuggingFace Sentence Transformers.\n\n"
            "**Supported formats:** PDF, DOCX, TXT"
        )


def main() -> None:
    """Main application entry point."""
    init_session_state()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🤖 AI Resume Ranker</div>
            <p class="hero-subtitle">
                Semantic candidate screening, keyword gap inspection, and visual analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_sidebar()

    if st.session_state.results is not None and st.session_state.last_run_info:
        info = st.session_state.last_run_info
        best = st.session_state.results.iloc[0]
        st.markdown(
            f"""
            <div class="status-strip">
                <span>
                    ✅ <strong>{len(st.session_state.results)}</strong> resumes ranked
                    &nbsp;•&nbsp; Top match: <strong>{html.escape(str(best['file_name']))}</strong>
                    ({format_similarity_score(best['similarity_score'])})
                </span>
                <span>Model: <code>{html.escape(info['model_name'])}</code> &nbsp;•&nbsp; {info['duration']:.2f}s</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(["📝 Upload & Analyze", "📊 Results", "📈 Analytics"])

    with tab1:
        upload_and_analyze_tab()
    with tab2:
        results_tab()
    with tab3:
        analytics_tab()


def upload_and_analyze_tab() -> None:
    """Handle job description input, resume uploads, and ranking execution."""
    model_name = st.session_state.model_name
    max_file_size = st.session_state.max_file_size
    batch_size = st.session_state.batch_size

    action_col1, action_col2 = st.columns([3, 1])
    with action_col1:
        st.caption("Provide a job description and one or more resumes, or load bundled examples to test.")
    with action_col2:
        if st.button("✨ Load Sample Data", width="stretch"):
            load_sample_into_state()
            st.toast("Loaded sample job description and 2 resumes.", icon="✅")

    left_col, right_col = st.columns(2, gap="large")

    # --- Left Column: Job Description ---
    with left_col:
        st.subheader("📋 Job Description")
        input_method = st.radio(
            "Input method",
            ["Text Input", "File Upload"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_method == "File Upload":
            uploaded_jd = st.file_uploader(
                "Upload Job Description",
                type=["txt", "pdf", "docx"],
                help=f"Supported: TXT, PDF, DOCX (max {max_file_size}MB)",
            )
            if uploaded_jd:
                is_valid, error_msg = validate_file_upload(uploaded_jd, max_size_mb=max_file_size)
                if not is_valid:
                    st.error(error_msg)
                else:
                    temp_dir = create_temp_directory()
                    jd_file_path = save_uploaded_file(uploaded_jd, temp_dir)
                    try:
                        doc_processor = DocumentProcessor()
                        jd_data = doc_processor.extract_text(jd_file_path)
                        st.session_state.jd_text = jd_data["cleaned_text"]
                        st.success(f"Extracted text from {uploaded_jd.name}")
                    except Exception as e:
                        st.error(f"Error processing job description: {e}")
                    finally:
                        cleanup_temp_files([jd_file_path])

        st.session_state.jd_text = st.text_area(
            "Job description text (editable)",
            value=st.session_state.jd_text,
            height=290,
            placeholder="Paste the complete job description including responsibilities, required skills, and qualifications...",
        )
        jd_words = len(st.session_state.jd_text.split()) if st.session_state.jd_text.strip() else 0
        st.caption(f"{jd_words} words • {len(st.session_state.jd_text)} characters")

    # --- Right Column: Resumes ---
    with right_col:
        st.subheader("📄 Candidate Resumes")
        uploaded_resumes = st.file_uploader(
            "Upload Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help=f"Upload one or more resumes (PDF, DOCX, TXT up to {max_file_size}MB each)",
        )

        file_rows = []
        if uploaded_resumes:
            for file in uploaded_resumes:
                ext = os.path.splitext(file.name)[1].lower()
                is_valid, err = validate_file_upload(file, max_size_mb=max_file_size)
                file_rows.append(
                    {
                        "File": f"{get_file_icon(ext)} {file.name}",
                        "Size": format_file_size(file.size),
                        "Type": ext.lstrip(".").upper(),
                        "Status": "✅ Ready" if is_valid else f"❌ {err}",
                    }
                )

        if st.session_state.sample_resume_paths:
            for sample_path in st.session_state.sample_resume_paths:
                p = Path(sample_path)
                if p.exists():
                    file_rows.append(
                        {
                            "File": f"📄 {p.name} (sample)",
                            "Size": format_file_size(p.stat().st_size),
                            "Type": p.suffix.lstrip(".").upper(),
                            "Status": "✅ Ready",
                        }
                    )

        if file_rows:
            st.dataframe(pd.DataFrame(file_rows), width="stretch", hide_index=True)
            if st.session_state.sample_resume_paths:
                if st.button("Clear sample resumes", type="secondary"):
                    st.session_state.sample_resume_paths = []
                    st.rerun()
        else:
            st.info("Upload PDF, DOCX, or TXT resumes above, or click **Load Sample Data**.")

    st.divider()
    if st.button("🔍 Analyze & Rank Resumes", type="primary", width="stretch"):
        job_description = st.session_state.jd_text.strip()
        if not job_description:
            st.error("Please provide a job description before running analysis.")
            return

        if not uploaded_resumes and not st.session_state.sample_resume_paths:
            st.error("Please upload at least one resume (or load sample data).")
            return

        temp_files_to_cleanup: list[str] = []
        valid_files: list[str] = []
        temp_dir = create_temp_directory()

        for file in uploaded_resumes or []:
            is_valid, error_msg = validate_file_upload(file, max_size_mb=max_file_size)
            if not is_valid:
                st.error(f"{file.name}: {error_msg}")
                continue
            try:
                saved_path = save_uploaded_file(file, temp_dir)
                valid_files.append(saved_path)
                temp_files_to_cleanup.append(saved_path)
            except Exception as e:
                st.error(f"Error saving {file.name}: {e}")

        for sample_path in st.session_state.sample_resume_paths:
            if os.path.exists(sample_path):
                valid_files.append(sample_path)

        if not valid_files:
            st.error("No valid resume files to process.")
            return

        with st.spinner(f"Loading `{model_name}` (cached after first run)..."):
            try:
                embedding_model = load_embedding_model(model_name)
                document_processor = DocumentProcessor()
                analyzer = SimilarityAnalyzer(embedding_model, document_processor)
            except Exception as e:
                cleanup_temp_files(temp_files_to_cleanup)
                st.error(f"Error initializing model: {e}")
                return

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            start_time = time.time()
            status_text.text("Extracting text and generating embeddings...")
            progress_bar.progress(30)

            results_df = analyzer.analyze_resumes(
                job_description, valid_files, batch_size=batch_size
            )
            results_df["file_name"] = results_df["file_name"].apply(clean_display_filename)

            progress_bar.progress(70)
            status_text.text("Computing summary & candidate similarity matrix...")

            summary = analyzer.get_analysis_summary(results_df)
            comparison_df = None
            if len(valid_files) >= 2:
                comparison_df = analyzer.compare_resumes(valid_files)
                comparison_df.index = [clean_display_filename(idx) for idx in comparison_df.index]
                comparison_df.columns = [clean_display_filename(col) for col in comparison_df.columns]

            duration = time.time() - start_time
            progress_bar.progress(100)
            status_text.text("Complete!")

            st.session_state.results = results_df
            st.session_state.summary = summary
            st.session_state.comparison_df = comparison_df
            st.session_state.last_run_info = {
                "model_name": model_name,
                "duration": duration,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

            log_usage_stats(len(job_description), len(valid_files), duration, model_name)
            st.success(
                f"Ranked {len(results_df)} resumes in {duration:.2f}s. "
                "Open the **📊 Results** or **📈 Analytics** tab above."
            )
        except Exception as e:
            st.error(f"Error during analysis: {e}")
            logging.error(f"Analysis error: {e}")
        finally:
            cleanup_temp_files(temp_files_to_cleanup)
            progress_bar.empty()
            status_text.empty()


def results_tab() -> None:
    """Display ranked results, filters, candidate inspector, and exports."""
    st.header("📊 Analysis Results")

    if st.session_state.results is None:
        st.info("Upload resumes and run analysis in the **📝 Upload & Analyze** tab to view results.")
        return

    results_df = st.session_state.results.copy()

    if st.session_state.summary:
        display_results_summary(st.session_state.summary)

    st.divider()

    # --- Filters ---
    filter_col1, filter_col2, filter_col3 = st.columns([1.2, 1.5, 1.3])
    with filter_col1:
        min_score_pct = st.slider("Minimum Score (%)", 0, 100, 0, step=5)
    with filter_col2:
        available_tiers = [
            tier for tier in CONFIDENCE_ORDER if tier in results_df["confidence_level"].unique()
        ]
        selected_tiers = st.multiselect(
            "Confidence Tiers",
            options=available_tiers,
            default=available_tiers,
        )
    with filter_col3:
        search_query = st.text_input("Search candidate or keyword", placeholder="e.g. python, fastapi")

    filtered_df = results_df[results_df["similarity_score"] >= (min_score_pct / 100.0)]
    if selected_tiers:
        filtered_df = filtered_df[filtered_df["confidence_level"].isin(selected_tiers)]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered_df["file_name"].str.lower().str.contains(q, na=False)
            | filtered_df["keywords"].str.lower().str.contains(q, na=False)
            | filtered_df.get("matched_keywords", pd.Series(dtype=str))
            .str.lower()
            .str.contains(q, na=False)
        )
        filtered_df = filtered_df[mask]

    st.subheader(f"📋 Ranked Candidates ({len(filtered_df)} of {len(results_df)})")

    if filtered_df.empty:
        st.warning("No candidates match the current filters.")
        return

    table_df = filtered_df.copy()
    table_df["score_pct"] = (table_df["similarity_score"] * 100).round(1)
    display_cols = [
        "rank",
        "file_name",
        "score_pct",
        "confidence_level",
        "matched_keywords",
        "word_count",
        "sections_found",
        "email_addresses",
    ]
    display_cols = [c for c in display_cols if c in table_df.columns]

    st.dataframe(
        table_df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
            "file_name": st.column_config.TextColumn("Candidate"),
            "score_pct": st.column_config.ProgressColumn(
                "Match Score",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "confidence_level": st.column_config.TextColumn("Confidence"),
            "matched_keywords": st.column_config.TextColumn("Matched JD Keywords"),
            "word_count": st.column_config.NumberColumn("Words", width="small"),
            "sections_found": st.column_config.TextColumn("Sections"),
            "email_addresses": st.column_config.TextColumn("Email"),
        },
    )

    # --- Candidate Inspector ---
    st.subheader("🔎 Candidate Inspector")
    candidate_labels = [
        f"#{int(row['rank'])} — {row['file_name']} ({format_similarity_score(row['similarity_score'])})"
        for _, row in filtered_df.iterrows()
    ]
    selected_idx = st.selectbox(
        "Select a candidate to inspect",
        range(len(filtered_df)),
        format_func=lambda idx: candidate_labels[idx],
    )
    candidate = filtered_df.iloc[selected_idx]
    badge_color = get_confidence_color(candidate["confidence_level"])

    matched_list = [k.strip() for k in str(candidate.get("matched_keywords", "")).split(",") if k.strip()]
    missing_list = [k.strip() for k in str(candidate.get("missing_keywords", "")).split(",") if k.strip()]
    top_resume_kws = [k.strip() for k in str(candidate.get("keywords", "")).split(",") if k.strip()]

    st.markdown(
        f"""
        <div class="candidate-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <h3 style="margin:0;">#{int(candidate['rank'])} {html.escape(str(candidate['file_name']))}</h3>
                <span class="confidence-badge" style="background:{badge_color};">
                    {html.escape(str(candidate['confidence_level']))} • {format_similarity_score(candidate['similarity_score'])}
                </span>
            </div>
            <p style="color:#475569;margin:0.5rem 0 0.75rem 0;font-size:0.9rem;">
                <strong>Words:</strong> {int(candidate['word_count'])}
                &nbsp;|&nbsp; <strong>Sections:</strong> {html.escape(str(candidate.get('sections_found') or 'None detected'))}
                &nbsp;|&nbsp; <strong>Email:</strong> {html.escape(str(candidate.get('email_addresses') or 'Not found'))}
            </p>
            <div style="font-weight:600;font-size:0.88rem;color:#166534;">Matched JD Keywords</div>
            {render_chips(matched_list, 'match')}
            <div style="font-weight:600;font-size:0.88rem;color:#92400E;">Missing JD Keywords</div>
            {render_chips(missing_list, 'missing')}
            <div style="font-weight:600;font-size:0.88rem;color:#334155;">Top Resume Terms</div>
            {render_chips(top_resume_kws, 'neutral')}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if candidate.get("preview_text"):
        with st.expander("📄 Extracted Resume Text Preview"):
            st.text(candidate["preview_text"])

    # --- Export ---
    st.divider()
    st.subheader("💾 Export Results")
    export_df = results_df.drop(columns=[c for c in ["preview_text", "file_path"] if c in results_df.columns])
    csv_data = export_df.to_csv(index=False)
    md_report = build_markdown_report(
        export_df,
        st.session_state.summary or {},
        st.session_state.last_run_info,
    )

    dl_col1, dl_col2 = st.columns(2)
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    with dl_col1:
        st.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name=f"resume_rankings_{timestamp_tag}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="📄 Download Markdown Report",
            data=md_report,
            file_name=f"resume_report_{timestamp_tag}.md",
            mime="text/markdown",
            width="stretch",
        )


def analytics_tab() -> None:
    """Display interactive charts and keyword insights."""
    st.header("📈 Analytics")

    if st.session_state.results is None:
        st.info("Run an analysis first to explore score distributions and keyword trends.")
        return

    results_df = st.session_state.results.copy()
    results_df["score_pct"] = (results_df["similarity_score"] * 100).round(1)

    color_discrete_map = {tier: get_confidence_color(tier) for tier in CONFIDENCE_ORDER}

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        bar_df = results_df.sort_values("similarity_score", ascending=True)
        fig_rank = px.bar(
            bar_df,
            x="score_pct",
            y="file_name",
            orientation="h",
            color="confidence_level",
            color_discrete_map=color_discrete_map,
            title="Candidate Similarity Ranking (%)",
            labels={"score_pct": "Match Score (%)", "file_name": "Candidate", "confidence_level": "Tier"},
            text="score_pct",
        )
        fig_rank.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_rank.update_layout(xaxis_range=[0, 105], legend_title_text="")
        st.plotly_chart(fig_rank, width="stretch")

    with chart_col2:
        confidence_counts = results_df["confidence_level"].value_counts().reset_index()
        confidence_counts.columns = ["confidence_level", "count"]
        fig_pie = px.pie(
            confidence_counts,
            values="count",
            names="confidence_level",
            color="confidence_level",
            color_discrete_map=color_discrete_map,
            hole=0.45,
            title="Match Quality Breakdown",
        )
        st.plotly_chart(fig_pie, width="stretch")

    # Resume-to-Resume Similarity Heatmap (when 2+ resumes were analyzed)
    if st.session_state.comparison_df is not None:
        st.subheader("🔁 Candidate-to-Candidate Similarity Matrix")
        fig_heat = px.imshow(
            st.session_state.comparison_df.round(3),
            text_auto=".2f",
            color_continuous_scale="Blues",
            aspect="auto",
            title="Pairwise Cosine Similarity Between Resumes",
        )
        st.plotly_chart(fig_heat, width="stretch")

    # Top Keywords across top matches
    st.subheader("🔑 Most Frequent Keywords Across Top Matches")
    try:
        model_name = st.session_state.get("model_name", "all-MiniLM-L6-v2")
        analyzer = SimilarityAnalyzer(load_embedding_model(model_name), DocumentProcessor())
        top_keywords = analyzer.get_top_keywords(results_df, top_n=12)

        if top_keywords:
            keywords_df = pd.DataFrame(top_keywords, columns=["Keyword", "Frequency"])
            fig_kw = px.bar(
                keywords_df,
                x="Keyword",
                y="Frequency",
                title="Top Extracted Terms",
                color="Frequency",
                color_continuous_scale="Blues",
            )
            fig_kw.update_xaxes(tickangle=35)
            fig_kw.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_kw, width="stretch")

            st.markdown(
                render_chips([f"{kw} ({freq})" for kw, freq in top_keywords], "neutral"),
                unsafe_allow_html=True,
            )
        else:
            st.info("No keywords extracted.")
    except Exception as e:
        st.error(f"Error generating keyword analysis: {e}")


if __name__ == "__main__":
    main()
