"""
Tests for clinical-genomics-ngs-poc sample_data.py.
Covers: generate_samples, generate_qc_metrics, generate_variants,
        generate_run_summary, generate_all.
"""
import random
import numpy as np
import pytest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sample_data import (
    generate_samples,
    generate_qc_metrics,
    generate_variants,
    generate_run_summary,
    generate_all,
    RARE_DISEASE_PANELS,
    CANCER_TYPES,
    VARIANT_CLASSES,
)


class TestGenerateSamples:
    def test_default_row_count(self):
        df = generate_samples()
        assert len(df) == 400

    def test_custom_row_count(self):
        df = generate_samples(200)
        assert len(df) == 200

    def test_required_columns(self):
        df = generate_samples()
        required = {"sample_id", "cohort", "indication", "seq_type",
                    "instrument", "referrer", "run_id", "year", "sex", "age_at_test"}
        assert required.issubset(set(df.columns))

    def test_cohort_values(self):
        df = generate_samples()
        assert set(df["cohort"].unique()).issubset({"rare_disease", "cancer"})

    def test_cohort_split_roughly_55_45(self):
        df = generate_samples(400)
        rd = (df["cohort"] == "rare_disease").sum()
        ca = (df["cohort"] == "cancer").sum()
        # 55% rare disease → 220; allow ±20
        assert 200 <= rd <= 240
        assert 160 <= ca <= 200

    def test_sample_ids_unique(self):
        df = generate_samples()
        assert df["sample_id"].nunique() == len(df)

    def test_sample_id_prefix(self):
        df = generate_samples(5)
        assert all(sid.startswith("SWGLH-") for sid in df["sample_id"])

    def test_rare_disease_indications(self):
        df = generate_samples()
        rd_ind = df[df["cohort"] == "rare_disease"]["indication"].unique()
        assert all(ind in RARE_DISEASE_PANELS for ind in rd_ind)

    def test_cancer_indications(self):
        df = generate_samples()
        ca_ind = df[df["cohort"] == "cancer"]["indication"].unique()
        assert all(ind in CANCER_TYPES for ind in ca_ind)

    def test_year_values(self):
        df = generate_samples()
        assert set(df["year"].unique()).issubset({2023, 2024, 2025})

    def test_sex_values(self):
        df = generate_samples()
        assert set(df["sex"].unique()).issubset({"Male", "Female"})

    def test_age_range(self):
        df = generate_samples(400)
        assert df["age_at_test"].between(1, 90).all()

    def test_reproducibility(self):
        random.seed(42); np.random.seed(42)
        df1 = generate_samples(100, seed=42)
        random.seed(42); np.random.seed(42)
        df2 = generate_samples(100, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_single_sample(self):
        df = generate_samples(1)
        assert len(df) == 1

    def test_no_nulls(self):
        df = generate_samples()
        assert not df.isnull().any().any()


class TestGenerateQcMetrics:
    def setup_method(self):
        self.samples = generate_samples(200, seed=42)
        self.qc = generate_qc_metrics(self.samples, seed=42)

    def test_row_count_matches_samples(self):
        assert len(self.qc) == len(self.samples)

    def test_required_columns(self):
        required = {"sample_id", "cohort", "seq_type", "run_id", "year",
                    "mean_coverage", "mapping_rate", "dup_rate",
                    "pct_bases_20x", "on_target_rate", "insert_size_bp",
                    "qc_pass", "fail_reason"}
        assert required.issubset(set(self.qc.columns))

    def test_qc_pass_is_boolean(self):
        assert self.qc["qc_pass"].dtype == bool

    def test_mean_coverage_positive(self):
        assert (self.qc["mean_coverage"] > 0).all()

    def test_mapping_rate_bounded(self):
        assert self.qc["mapping_rate"].between(0.0, 1.0).all()

    def test_dup_rate_bounded(self):
        assert self.qc["dup_rate"].between(0.0, 1.0).all()

    def test_pct_bases_20x_bounded(self):
        assert self.qc["pct_bases_20x"].between(0.0, 100.0).all()

    def test_on_target_rate_bounded(self):
        assert self.qc["on_target_rate"].between(0.0, 1.0).all()

    def test_failed_samples_have_fail_reason(self):
        failed = self.qc[~self.qc["qc_pass"]]
        assert (failed["fail_reason"] != "").all()

    def test_passed_samples_have_empty_fail_reason(self):
        passed = self.qc[self.qc["qc_pass"]]
        assert (passed["fail_reason"] == "").all()

    def test_fail_rate_realistic(self):
        fail_rate = (~self.qc["qc_pass"]).mean()
        # Expect ~8% fail rate; allow 2%–25% range
        assert 0.02 <= fail_rate <= 0.25

    def test_qc_logic_consistent(self):
        """Verify that clearly passing / clearly failing samples are classified correctly."""
        clearly_fail = self.qc[
            (self.qc["mean_coverage"] < 14)
            | (self.qc["mapping_rate"] < 0.73)
            | (self.qc["dup_rate"] > 0.45)
        ]
        for _, row in clearly_fail.iterrows():
            assert not row["qc_pass"], (
                f"Expected fail: cov={row['mean_coverage']:.1f}, "
                f"map={row['mapping_rate']:.3f}, dup={row['dup_rate']:.3f}"
            )

        clearly_pass = self.qc[
            (self.qc["mean_coverage"] > 50)
            & (self.qc["mapping_rate"] > 0.95)
            & (self.qc["dup_rate"] < 0.10)
            & (self.qc["pct_bases_20x"] > 90)
            & (self.qc["on_target_rate"] > 0.90)
        ]
        for _, row in clearly_pass.iterrows():
            assert row["qc_pass"], (
                f"Expected pass: cov={row['mean_coverage']:.1f}, "
                f"map={row['mapping_rate']:.3f}, dup={row['dup_rate']:.3f}"
            )

    def test_insert_size_range(self):
        assert self.qc["insert_size_bp"].between(80, 350).all()


class TestGenerateVariants:
    def setup_method(self):
        self.samples = generate_samples(200, seed=42)
        self.variants = generate_variants(self.samples, seed=42)

    def test_returns_dataframe(self):
        assert isinstance(self.variants, pd.DataFrame)

    def test_required_columns(self):
        required = {"sample_id", "cohort", "gene", "chrom", "pos",
                    "ref", "alt", "allele_freq", "depth", "variant_class",
                    "acmg_tier", "seq_type"}
        assert required.issubset(set(self.variants.columns))

    def test_variant_class_values(self):
        assert set(self.variants["variant_class"].unique()).issubset(set(VARIANT_CLASSES))

    def test_acmg_tier_values(self):
        valid_tiers = {"Class 1", "Class 2", "Class 3", "Class 4", "Class 5"}
        assert set(self.variants["acmg_tier"].unique()).issubset(valid_tiers)

    def test_allele_freq_bounded(self):
        assert self.variants["allele_freq"].between(0.0, 1.0).all()

    def test_depth_positive(self):
        assert (self.variants["depth"] > 0).all()

    def test_ref_alt_single_base(self):
        valid_bases = {"A", "C", "G", "T"}
        assert set(self.variants["ref"].unique()).issubset(valid_bases)
        assert set(self.variants["alt"].unique()).issubset(valid_bases)

    def test_ref_ne_alt(self):
        assert (self.variants["ref"] != self.variants["alt"]).all()

    def test_chrom_valid(self):
        valid_chroms = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
        assert set(self.variants["chrom"].unique()).issubset(valid_chroms)

    def test_at_least_one_variant_returned(self):
        assert len(self.variants) > 0

    def test_variants_only_from_qc_passed_samples(self):
        qc = generate_qc_metrics(self.samples, seed=42)
        passed_ids = set(qc[qc["qc_pass"]]["sample_id"])
        variant_ids = set(self.variants["sample_id"].unique())
        assert variant_ids.issubset(passed_ids)


class TestGenerateRunSummary:
    def setup_method(self):
        self.samples = generate_samples(200, seed=42)
        self.run_sum = generate_run_summary(self.samples, seed=42)

    def test_returns_dataframe(self):
        assert isinstance(self.run_sum, pd.DataFrame)

    def test_required_columns(self):
        required = {"run_id", "instrument", "year", "total_samples",
                    "passed", "mean_cov", "mean_map", "pass_rate"}
        assert required.issubset(set(self.run_sum.columns))

    def test_total_samples_positive(self):
        assert (self.run_sum["total_samples"] > 0).all()

    def test_passed_lte_total(self):
        assert (self.run_sum["passed"] <= self.run_sum["total_samples"]).all()

    def test_pass_rate_bounded(self):
        assert self.run_sum["pass_rate"].between(0.0, 1.0).all()

    def test_mean_cov_positive(self):
        assert (self.run_sum["mean_cov"] > 0).all()

    def test_mean_map_bounded(self):
        assert self.run_sum["mean_map"].between(0.0, 1.0).all()


class TestGenerateAll:
    def setup_method(self):
        self.result = generate_all(200, seed=42)

    def test_returns_dict(self):
        assert isinstance(self.result, dict)

    def test_all_keys_present(self):
        assert set(self.result.keys()) == {"samples", "qc", "variants", "run_summary"}

    def test_all_values_are_dataframes(self):
        for key, val in self.result.items():
            assert isinstance(val, pd.DataFrame), f"{key} is not a DataFrame"

    def test_reproducibility(self):
        r1 = generate_all(100, seed=42)
        r2 = generate_all(100, seed=42)
        for key in r1:
            pd.testing.assert_frame_equal(r1[key], r2[key])
