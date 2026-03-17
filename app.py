"""
Clinical Genomics NGS Pipeline Dashboard
South West Genomic Laboratory Hub (SWGLH) — Bristol Genetics Laboratory
Simulates in-service clinical bioinformatics pipeline operations for
rare disease and cancer genomics services.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sample_data import generate_all

st.set_page_config(
    page_title="Clinical Genomics NGS Pipeline Dashboard",
    page_icon="🧬",
    layout="wide",
)

@st.cache_data
def load_data():
    return generate_all(n_samples=400, seed=42)

data = load_data()
samples    = data["samples"]
qc         = data["qc"]
variants   = data["variants"]
run_sum    = data["run_summary"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🧬 SWGLH NGS Pipeline")
st.sidebar.caption("Clinical Genomics Dashboard — Bristol Genetics Laboratory")
cohort_filter = st.sidebar.selectbox("Cohort", ["All", "Rare Disease", "Cancer"])
year_filter   = st.sidebar.multiselect("Year", sorted(samples["year"].unique()), default=sorted(samples["year"].unique()))

if cohort_filter == "Rare Disease":
    mask = samples["cohort"] == "rare_disease"
elif cohort_filter == "Cancer":
    mask = samples["cohort"] == "cancer"
else:
    mask = pd.Series([True] * len(samples))
mask = mask & samples["year"].isin(year_filter)

s_filt = samples[mask]
qc_filt = qc[qc["sample_id"].isin(s_filt["sample_id"])]
var_filt = variants[variants["sample_id"].isin(s_filt["sample_id"])]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Sample Overview",
    "✅ QC Pipeline",
    "🔬 Variant Classification",
    "📊 Run-Level QC",
])

# ── Tab 1: Sample Overview ────────────────────────────────────────────────────
with tab1:
    st.header("Sample Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", len(s_filt))
    col2.metric("Rare Disease", int((s_filt["cohort"] == "rare_disease").sum()))
    col3.metric("Cancer", int((s_filt["cohort"] == "cancer").sum()))
    qc_pass_rate = qc_filt["qc_pass"].mean() * 100 if len(qc_filt) > 0 else 0
    col4.metric("QC Pass Rate", f"{qc_pass_rate:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(s_filt, names="cohort", title="Cohort Distribution",
                     color_discrete_map={"rare_disease": "#003366", "cancer": "#CC0000"})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        ind_counts = s_filt["indication"].value_counts().reset_index()
        ind_counts.columns = ["indication", "count"]
        fig = px.bar(ind_counts, x="count", y="indication", orientation="h",
                     title="Samples by Clinical Indication", color_discrete_sequence=["#003366"])
        fig.update_layout(yaxis_title="", xaxis_title="Number of Samples")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sequencing Type Distribution")
    seq_counts = s_filt.groupby(["cohort", "seq_type"]).size().reset_index(name="count")
    fig = px.bar(seq_counts, x="seq_type", y="count", color="cohort",
                 color_discrete_map={"rare_disease": "#003366", "cancer": "#CC0000"},
                 title="Samples by Sequencing Type and Cohort")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Timeline")
    year_counts = s_filt.groupby(["year", "cohort"]).size().reset_index(name="count")
    fig = px.bar(year_counts, x="year", y="count", color="cohort",
                 color_discrete_map={"rare_disease": "#003366", "cancer": "#CC0000"},
                 title="Samples Received by Year")
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 2: QC Pipeline ────────────────────────────────────────────────────────
with tab2:
    st.header("QC Pipeline — Automated Quality Control")
    st.caption("QC thresholds: Coverage ≥30x | Mapping ≥90% | Duplication ≤25% | Bases ≥20x ≥80% | On-target ≥80%")

    total = len(qc_filt)
    passed = int(qc_filt["qc_pass"].sum())
    failed = total - passed

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Samples", total)
    c2.metric("QC Pass", passed, delta=f"{passed/total*100:.1f}%" if total > 0 else "N/A")
    c3.metric("QC Fail", failed, delta=f"-{failed/total*100:.1f}%" if total > 0 else "N/A", delta_color="inverse")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(qc_filt, x="mean_coverage", color="qc_pass",
                           color_discrete_map={True: "#2CA02C", False: "#D62728"},
                           nbins=40, title="Mean Coverage Distribution",
                           labels={"mean_coverage": "Mean Coverage (x)", "qc_pass": "QC Pass"})
        fig.add_vline(x=30, line_dash="dash", line_color="black", annotation_text="Threshold 30x")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(qc_filt, x="mapping_rate", color="qc_pass",
                           color_discrete_map={True: "#2CA02C", False: "#D62728"},
                           nbins=40, title="Mapping Rate Distribution",
                           labels={"mapping_rate": "Mapping Rate", "qc_pass": "QC Pass"})
        fig.add_vline(x=0.90, line_dash="dash", line_color="black", annotation_text="Threshold 90%")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(qc_filt, x="dup_rate", color="qc_pass",
                           color_discrete_map={True: "#2CA02C", False: "#D62728"},
                           nbins=40, title="Duplication Rate Distribution",
                           labels={"dup_rate": "Duplication Rate", "qc_pass": "QC Pass"})
        fig.add_vline(x=0.25, line_dash="dash", line_color="black", annotation_text="Threshold 25%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(qc_filt, x="pct_bases_20x", color="qc_pass",
                           color_discrete_map={True: "#2CA02C", False: "#D62728"},
                           nbins=40, title="% Bases ≥20x Coverage",
                           labels={"pct_bases_20x": "% Bases ≥20x", "qc_pass": "QC Pass"})
        fig.add_vline(x=80, line_dash="dash", line_color="black", annotation_text="Threshold 80%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Failed Samples — QC Report")
    failed_df = qc_filt[~qc_filt["qc_pass"]][["sample_id", "cohort", "seq_type", "run_id",
                                                "mean_coverage", "mapping_rate", "dup_rate",
                                                "pct_bases_20x", "on_target_rate", "fail_reason"]]
    if len(failed_df) > 0:
        st.dataframe(failed_df.reset_index(drop=True), use_container_width=True)
    else:
        st.success("All samples passed QC in the current filter selection.")


# ── Tab 3: Variant Classification ─────────────────────────────────────────────
with tab3:
    st.header("Variant Classification Dashboard")
    st.caption("ACMG/AMP 5-tier classification: Pathogenic (Class 5) → Benign (Class 1)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Variants", len(var_filt))
    path_count = int((var_filt["variant_class"].isin(["Pathogenic", "Likely Pathogenic"])).sum())
    c2.metric("Pathogenic / LP", path_count)
    vus_count = int((var_filt["variant_class"] == "VUS").sum())
    c3.metric("VUS", vus_count)

    c1, c2 = st.columns(2)
    class_order = ["Pathogenic", "Likely Pathogenic", "VUS", "Likely Benign", "Benign"]
    class_colors = {
        "Pathogenic": "#D62728", "Likely Pathogenic": "#FF7F0E",
        "VUS": "#BCBD22", "Likely Benign": "#17BECF", "Benign": "#2CA02C",
    }
    with c1:
        vc = var_filt["variant_class"].value_counts().reindex(class_order).fillna(0).reset_index()
        vc.columns = ["class", "count"]
        fig = px.bar(vc, x="class", y="count", color="class",
                     color_discrete_map=class_colors,
                     title="Variant Classification Counts",
                     labels={"class": "ACMG Class", "count": "Count"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.pie(var_filt, names="variant_class",
                     color="variant_class", color_discrete_map=class_colors,
                     title="Variant Classification Distribution",
                     category_orders={"variant_class": class_order})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Genes by Pathogenic / LP Variants")
    path_vars = var_filt[var_filt["variant_class"].isin(["Pathogenic", "Likely Pathogenic"])]
    gene_counts = path_vars["gene"].value_counts().head(15).reset_index()
    gene_counts.columns = ["gene", "count"]
    fig = px.bar(gene_counts, x="count", y="gene", orientation="h",
                 title="Top 15 Genes — Pathogenic/LP Variants",
                 color_discrete_sequence=["#D62728"])
    fig.update_layout(yaxis_title="", xaxis_title="Variant Count")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Allele Frequency vs Depth — Pathogenic/LP")
    if len(path_vars) > 0:
        fig = px.scatter(path_vars, x="allele_freq", y="depth",
                         color="variant_class", symbol="cohort",
                         color_discrete_map=class_colors,
                         title="Allele Frequency vs Sequencing Depth",
                         labels={"allele_freq": "Allele Frequency", "depth": "Read Depth"},
                         hover_data=["gene", "sample_id", "acmg_tier"])
        st.plotly_chart(fig, use_container_width=True)


# ── Tab 4: Run-Level QC ───────────────────────────────────────────────────────
with tab4:
    st.header("Run-Level QC Metrics")
    st.caption("Aggregated per-run quality control metrics for accreditation reporting")

    run_filt = run_sum[run_sum["year"].isin(year_filter)]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Runs", len(run_filt))
    c2.metric("Mean Coverage (all runs)", f"{run_filt['mean_cov'].mean():.1f}x")
    c3.metric("Avg Pass Rate", f"{run_filt['pass_rate'].mean()*100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(run_filt.sort_values("pass_rate"), x="run_id", y="pass_rate",
                     color="instrument", title="QC Pass Rate per Run",
                     labels={"pass_rate": "Pass Rate", "run_id": "Run ID"})
        fig.add_hline(y=0.90, line_dash="dash", line_color="red", annotation_text="90% target")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(run_filt, x="instrument", y="mean_cov",
                     title="Coverage Distribution by Instrument",
                     color="instrument",
                     labels={"mean_cov": "Mean Coverage (x)", "instrument": "Instrument"})
        fig.add_hline(y=30, line_dash="dash", line_color="red", annotation_text="Min 30x")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Run QC Summary Table")
    display_cols = ["run_id", "instrument", "year", "total_samples", "passed",
                    "pass_rate", "mean_cov", "mean_map"]
    st.dataframe(
        run_filt[display_cols].sort_values("pass_rate", ascending=False).reset_index(drop=True),
        use_container_width=True,
    )
