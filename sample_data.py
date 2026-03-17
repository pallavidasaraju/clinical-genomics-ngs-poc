"""
Synthetic clinical NGS dataset generator for the Clinical Genomics NGS Pipeline Dashboard.
Simulates a South West Genomic Laboratory Hub-style WES/panel sequencing service
covering rare disease and cancer cohorts.
"""
import random
import numpy as np
import pandas as pd

# ── Cohort constants ──────────────────────────────────────────────────────────
RARE_DISEASE_PANELS = [
    "Intellectual Disability", "Epilepsy & Seizure Disorders",
    "Cardiomyopathy", "Connective Tissue Disorders", "Rare Metabolic Disorders",
    "Retinal Dystrophies", "Primary Immunodeficiencies",
]
CANCER_TYPES = [
    "Colorectal Cancer", "Breast Cancer (BRCA)", "Lung Adenocarcinoma",
    "Ovarian Cancer", "Haematological Malignancy", "Prostate Cancer",
]
SEQUENCING_TYPES = {
    "rare_disease": ["WES", "Gene Panel (200-gene)", "Gene Panel (50-gene)"],
    "cancer":       ["Tumour WES", "Somatic Panel (500-gene)", "ctDNA Panel"],
}
VARIANT_CLASSES = ["Pathogenic", "Likely Pathogenic", "VUS", "Likely Benign", "Benign"]
VARIANT_CLASS_WEIGHTS = [0.08, 0.12, 0.35, 0.25, 0.20]
CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
GENES_RARE = [
    "BRCA2", "PTEN", "TSC1", "TSC2", "FBN1", "COL3A1", "PKD1", "PKD2",
    "CFTR", "HBB", "GBA", "HEXA", "RB1", "TP53", "MLH1", "MSH2",
    "APC", "MUTYH", "PALB2", "CHEK2", "ATM", "BRIP1", "RAD51C", "RAD51D",
]
GENES_CANCER = [
    "TP53", "KRAS", "PIK3CA", "EGFR", "BRAF", "CDH1", "PTEN", "RB1",
    "APC", "SMAD4", "CDKN2A", "MET", "ERBB2", "ALK", "RET", "NTRK1",
]
RUN_INSTRUMENTS = ["NovaSeq 6000", "NextSeq 550", "MiSeq"]
REFERRERS = [
    "Bristol Royal Infirmary", "Southmead Hospital", "Royal Devon & Exeter",
    "Bath Royal United Hospital", "Great Western Hospital Swindon",
]


def generate_samples(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic NGS sample metadata."""
    random.seed(seed)
    np.random.seed(seed)

    cohort_split = int(n * 0.55)  # 55% rare disease, 45% cancer
    records = []

    for i in range(1, n + 1):
        cohort = "rare_disease" if i <= cohort_split else "cancer"
        if cohort == "rare_disease":
            indication = random.choice(RARE_DISEASE_PANELS)
        else:
            indication = random.choice(CANCER_TYPES)
        seq_type = random.choice(SEQUENCING_TYPES[cohort])
        year = random.choice([2023, 2024, 2025])
        run_id = f"NGS-{year}-{random.randint(1000, 9999)}"
        records.append({
            "sample_id":    f"SWGLH-{i:05d}",
            "cohort":       cohort,
            "indication":   indication,
            "seq_type":     seq_type,
            "instrument":   random.choice(RUN_INSTRUMENTS),
            "referrer":     random.choice(REFERRERS),
            "run_id":       run_id,
            "year":         year,
            "sex":          random.choice(["Male", "Female"]),
            "age_at_test":  int(np.clip(np.random.normal(45, 18), 1, 90)),
        })

    return pd.DataFrame(records)


def generate_qc_metrics(samples: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate per-sample NGS QC metrics with realistic pass/fail distribution."""
    random.seed(seed)
    np.random.seed(seed)

    records = []
    for _, row in samples.iterrows():
        # WES targets higher coverage; panels vary
        if "WES" in row["seq_type"]:
            mean_cov = np.random.normal(85, 20)
        elif "500-gene" in row["seq_type"]:
            mean_cov = np.random.normal(500, 80)
        else:
            mean_cov = np.random.normal(200, 40)

        # ~8% of samples deliberately fail QC
        fail_flag = random.random() < 0.08
        if fail_flag:
            mean_cov *= random.uniform(0.2, 0.55)

        mean_cov = max(5.0, round(mean_cov, 1))
        mapping_rate = round(min(1.0, max(0.50, np.random.normal(0.965 if not fail_flag else 0.72, 0.015))), 4)
        dup_rate = round(min(0.60, max(0.01, np.random.normal(0.12 if not fail_flag else 0.38, 0.04))), 4)
        pct_20x = round(min(100.0, max(0.0, np.random.normal(93 if not fail_flag else 55, 5)), ), 1)
        on_target = round(min(1.0, max(0.50, np.random.normal(0.92 if not fail_flag else 0.65, 0.04))), 4)
        insert_size = int(np.clip(np.random.normal(175, 20), 80, 350))

        qc_pass = (
            mean_cov >= 30
            and mapping_rate >= 0.90
            and dup_rate <= 0.25
            and pct_20x >= 80
            and on_target >= 0.80
        )

        records.append({
            "sample_id":      row["sample_id"],
            "cohort":         row["cohort"],
            "seq_type":       row["seq_type"],
            "run_id":         row["run_id"],
            "year":           row["year"],
            "mean_coverage":  mean_cov,
            "mapping_rate":   mapping_rate,
            "dup_rate":       dup_rate,
            "pct_bases_20x":  pct_20x,
            "on_target_rate": on_target,
            "insert_size_bp": insert_size,
            "qc_pass":        qc_pass,
            "fail_reason":    _fail_reason(mean_cov, mapping_rate, dup_rate, pct_20x, on_target) if not qc_pass else "",
        })

    return pd.DataFrame(records)


def _fail_reason(cov, map_r, dup_r, p20x, on_t) -> str:
    reasons = []
    if cov < 30:      reasons.append(f"Low coverage ({cov:.0f}x < 30x)")
    if map_r < 0.90:  reasons.append(f"Low mapping rate ({map_r:.1%})")
    if dup_r > 0.25:  reasons.append(f"High duplication ({dup_r:.1%})")
    if p20x < 80:     reasons.append(f"Low bases ≥20x ({p20x:.0f}%)")
    if on_t < 0.80:   reasons.append(f"Low on-target ({on_t:.1%})")
    return "; ".join(reasons) if reasons else ""


def generate_variants(samples: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate per-sample variant call records (1-5 reportable variants per sample)."""
    random.seed(seed)
    np.random.seed(seed)

    records = []
    passing = samples[samples["sample_id"].isin(
        generate_qc_metrics(samples, seed=seed).query("qc_pass")["sample_id"]
    )]

    for _, row in passing.iterrows():
        n_variants = random.randint(1, 5)
        gene_pool = GENES_RARE if row["cohort"] == "rare_disease" else GENES_CANCER
        for _ in range(n_variants):
            chrom = random.choice(CHROMOSOMES)
            pos = random.randint(1_000_000, 248_000_000)
            ref = random.choice(["A", "C", "G", "T"])
            alt = random.choice([b for b in ["A", "C", "G", "T"] if b != ref])
            af = round(random.uniform(0.03, 1.0), 3)
            depth = random.randint(20, 800)
            v_class = random.choices(VARIANT_CLASSES, weights=VARIANT_CLASS_WEIGHTS)[0]
            records.append({
                "sample_id":     row["sample_id"],
                "cohort":        row["cohort"],
                "gene":          random.choice(gene_pool),
                "chrom":         chrom,
                "pos":           pos,
                "ref":           ref,
                "alt":           alt,
                "allele_freq":   af,
                "depth":         depth,
                "variant_class": v_class,
                "acmg_tier":     _acmg_tier(v_class),
                "seq_type":      row["seq_type"],
            })

    return pd.DataFrame(records)


def _acmg_tier(v_class: str) -> str:
    mapping = {
        "Pathogenic":       "Class 5",
        "Likely Pathogenic": "Class 4",
        "VUS":              "Class 3",
        "Likely Benign":    "Class 2",
        "Benign":           "Class 1",
    }
    return mapping.get(v_class, "Unknown")


def generate_run_summary(samples: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Aggregate run-level QC summary (one row per sequencing run)."""
    random.seed(seed)
    np.random.seed(seed)

    qc = generate_qc_metrics(samples, seed=seed)
    merged = samples.merge(qc[["sample_id", "qc_pass", "mean_coverage", "mapping_rate"]], on="sample_id")

    summary = (
        merged.groupby(["run_id", "instrument", "year"])
        .agg(
            total_samples=("sample_id", "count"),
            passed=("qc_pass", "sum"),
            mean_cov=("mean_coverage", "mean"),
            mean_map=("mapping_rate", "mean"),
        )
        .reset_index()
    )
    summary["pass_rate"] = (summary["passed"] / summary["total_samples"]).round(4)
    summary["mean_cov"] = summary["mean_cov"].round(1)
    summary["mean_map"] = summary["mean_map"].round(4)
    return summary


def generate_all(n_samples: int = 400, seed: int = 42) -> dict:
    """Return all DataFrames in a single dict."""
    random.seed(seed)
    np.random.seed(seed)

    samples = generate_samples(n_samples, seed=seed)
    qc = generate_qc_metrics(samples, seed=seed)
    variants = generate_variants(samples, seed=seed)
    run_summary = generate_run_summary(samples, seed=seed)
    return {
        "samples":     samples,
        "qc":          qc,
        "variants":    variants,
        "run_summary": run_summary,
    }
