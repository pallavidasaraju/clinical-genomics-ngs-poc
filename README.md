# Clinical Genomics NGS Pipeline Dashboard

An interactive Streamlit dashboard simulating a **South West Genomic Laboratory Hub (SWGLH)** — Bristol Genetics Laboratory clinical NGS bioinformatics pipeline for rare disease and cancer genomics.

## Overview

This proof-of-concept demonstrates in-service clinical bioinformatics pipeline operations — directly aligned with the Clinical Scientist (Bioinformatics) Band 7 role at North Bristol NHS Trust (BGL/SWGLH).

## Features

| Module | Description |
|--------|-------------|
| **Sample Overview** | Cohort metadata, clinical indication breakdown, sequencing type distribution, timeline analysis |
| **QC Pipeline** | Automated per-sample QC (coverage ≥30x, mapping rate ≥90%, duplication ≤25%, bases ≥20x ≥80%, on-target ≥80%), fail reason reporting |
| **Variant Classification** | ACMG/AMP 5-tier classification (Pathogenic–Benign), top genes by P/LP variants, allele frequency vs depth scatter |
| **Run-Level QC** | Aggregate run-level metrics, pass rate by instrument, accreditation-ready QC summary table |

## Synthetic Data Pipeline

```
generate_samples(400)          → 400 samples × 7 rare disease panels + 6 cancer types
generate_qc_metrics(samples)   → Per-sample QC metrics with realistic pass/fail (~8% fail rate)
generate_variants(samples)     → 1-5 reportable variants per QC-passed sample, ACMG-tiered
generate_run_summary(samples)  → Aggregated run-level QC (mean coverage, pass rate by instrument)
generate_all()                 → Returns all 4 DataFrames
```

**Rare Disease Panels (7):** Intellectual Disability, Epilepsy & Seizure Disorders, Cardiomyopathy, Connective Tissue Disorders, Rare Metabolic Disorders, Retinal Dystrophies, Primary Immunodeficiencies

**Cancer Types (6):** Colorectal Cancer, Breast Cancer (BRCA), Lung Adenocarcinoma, Ovarian Cancer, Haematological Malignancy, Prostate Cancer

**Sequencing Types:** WES, Gene Panel (200-gene), Gene Panel (50-gene), Tumour WES, Somatic Panel (500-gene), ctDNA Panel

**QC Thresholds (NHS diagnostic-grade):** Coverage ≥30x | Mapping ≥90% | Duplication ≤25% | Bases ≥20x ≥80% | On-target ≥80%

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Tech Stack

- **Python:** Pandas, NumPy, Streamlit, Plotly
- **Pipeline patterns:** Docker containerisation, Git version control, reproducible workflows
- **Domain:** Clinical Genomics, NHS National Genomics Test Directory, ACMG/AMP variant classification

## Relevance to BGL Clinical Scientist Role

This pipeline demonstrates:
- Clinical-grade NGS QC pipeline implementation with diagnostic threshold enforcement
- ACMG/AMP variant classification tiering for rare disease and cancer
- Run-level quality control metrics aligned with laboratory accreditation requirements
- Python-based bioinformatics pipeline design (Python, Pandas, modular architecture)
- Reproducible, version-controlled analysis outputs for audit-ready reporting

---
*Built as a portfolio POC for the Clinical Scientist (Bioinformatics) Band 7 role at Bristol Genetics Laboratory, South West Genomic Laboratory Hub — North Bristol NHS Trust.*
