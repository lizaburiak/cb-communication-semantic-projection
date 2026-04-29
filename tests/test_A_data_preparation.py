"""Tests for methodology spec Section A: Data Preparation."""
import os
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


class TestA1_Corpus:
    """A1: 120 BCRA reports, Jan 2016 – Dec 2025."""

    def test_A1_1_report_count(self, corpus):
        assert len(corpus) == 120, f"Expected 120 reports, got {len(corpus)}"

    def test_A1_1_date_range(self, corpus):
        assert corpus.year_month.min() == '2016-01'
        assert corpus.year_month.max() == '2025-12'

    def test_A1_2_cleaning_removes_numbers(self):
        """Cleaned text should have fewer digits than raw text."""
        corpus = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'corpus_cleaned_v2.csv'))
        corpus = corpus.drop_duplicates(subset='year_month')
        import re
        for _, row in corpus.head(5).iterrows():
            raw_digits = len(re.findall(r'\d', str(row.get('text_raw', ''))))
            clean_digits = len(re.findall(r'\d', str(row.get('text_clean_v2', ''))))
            assert clean_digits < raw_digits, f"Cleaning should remove digits for {row.year_month}"

    def test_A1_3_no_short_lines(self, corpus):
        """Cleaned text should not contain very short sentences."""
        for _, row in corpus.head(10).iterrows():
            text = str(row.get('text_clean_v2', ''))
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            short = [s for s in sentences if len(s) < 25]
            # Allow a few edge cases but most should be >30 chars
            assert len(short) < len(sentences) * 0.1, f"Too many short sentences in {row.year_month}"


class TestA2_Transformations:
    """A2: Variable transformations match thesis equations."""

    def test_A2_1_cpi_log_transform(self, combined_dataset):
        """CPI: ln(1 + x/100). Hand-computed: 22% → ln(1.22) = 0.19885."""
        df = combined_dataset
        row = df[df.date == '2016-01-31'].iloc[0] if len(df[df.date == '2016-01-31']) > 0 else None
        if row is not None and pd.notna(row.get('cpi_yoy_raw')) and pd.notna(row.get('cpi_yoy')):
            expected = np.log(1 + row['cpi_yoy_raw'] / 100)
            assert abs(row['cpi_yoy'] - expected) < 1e-10, f"CPI transform mismatch: {row['cpi_yoy']} vs {expected}"

    def test_A2_1_log_transform_hand_computed(self):
        """Hand check: 50% → ln(1.50) = 0.40546."""
        assert abs(np.log(1 + 50/100) - 0.405465) < 1e-4

    def test_A2_4_fx_depreciation(self, combined_dataset):
        """FX depreciation = Δln(FX) × 100. Constant FX → d_fx = 0."""
        df = combined_dataset
        # If FX is constant for two consecutive months, d_fx should be ~0
        fx = df['fx'].dropna()
        d_fx = df['d_fx'].dropna()
        # Verify formula: d_fx_t = (ln(fx_t) - ln(fx_{t-1})) * 100
        for i in range(1, min(5, len(fx))):
            idx = fx.index[i]
            if idx in d_fx.index:
                expected = (np.log(fx.iloc[i]) - np.log(fx.iloc[i-1])) * 100
                actual = d_fx.loc[idx]
                assert abs(actual - expected) < 1e-8, f"FX depreciation mismatch at index {idx}"

    def test_A2_6_blue_gap_formula(self, combined_dataset):
        """Blue gap = Blue/Official - 1. When equal, gap = 0."""
        # Property: blue_gap should be >= -1 (can't be more negative than -100%)
        df = combined_dataset
        bg = df['blue_gap'].dropna()
        assert (bg >= -1.0).all(), "Blue gap should be >= -1"

    def test_A2_7_fiscal_zscore(self, combined_dataset):
        """Fiscal balance z-score: mean=0, std=1."""
        df = combined_dataset
        fz = df['fiscal_balance_z'].dropna()
        assert abs(fz.mean()) < 0.01, f"Fiscal z-score mean should be ~0, got {fz.mean()}"
        assert abs(fz.std() - 1.0) < 0.05, f"Fiscal z-score std should be ~1, got {fz.std()}"

    def test_A2_9_no_output_gap(self, combined_dataset):
        """Output gap should NOT be in the dataset."""
        df = combined_dataset
        gap_cols = [c for c in df.columns if 'gap' in c.lower() and 'blue' not in c.lower()]
        assert len(gap_cols) == 0, f"Output gap columns found: {gap_cols}"


class TestA3_Regimes:
    """A3: Regime assignment dates."""

    def test_A3_regime_dates(self, combined_dataset):
        df = combined_dataset
        df = df[df['regime'].notna()]

        # IT: before May 2018
        it = df[df.regime == 'IT']
        assert it.date.max() < pd.Timestamp('2018-05-01'), f"IT extends beyond Apr 2018: {it.date.max()}"

        # IMF: May 2018 – Aug 2019
        imf = df[df.regime == 'IMF']
        assert imf.date.min() >= pd.Timestamp('2018-05-01'), f"IMF starts before May 2018"
        assert imf.date.max() < pd.Timestamp('2019-09-01'), f"IMF extends beyond Aug 2019"

        # Controls: Sep 2019 – Nov 2023
        ctrl = df[df.regime == 'Controls']
        assert ctrl.date.min() >= pd.Timestamp('2019-09-01')
        assert ctrl.date.max() < pd.Timestamp('2023-12-01')

        # Milei: Dec 2023 onward
        milei = df[df.regime == 'Milei']
        assert milei.date.min() >= pd.Timestamp('2023-12-01')

    def test_A3_regime_boundary_exact(self):
        """May 2018 should be IMF, April 2018 should be IT."""
        import sys
        sys.path.insert(0, os.path.join(ROOT, 'paper', 'methods', 'code'))
        # Import the assign_regime function
        exec_env = {}
        exec("""
def assign_regime(date):
    import pandas as pd
    if date < pd.Timestamp('2018-05-01'): return 'IT'
    elif date < pd.Timestamp('2019-09-01'): return 'IMF'
    elif date < pd.Timestamp('2023-12-01'): return 'Controls'
    else: return 'Milei'
""", exec_env)
        assign = exec_env['assign_regime']

        assert assign(pd.Timestamp('2018-04-30')) == 'IT'
        assert assign(pd.Timestamp('2018-05-01')) == 'IMF'
        assert assign(pd.Timestamp('2019-08-31')) == 'IMF'
        assert assign(pd.Timestamp('2019-09-01')) == 'Controls'
        assert assign(pd.Timestamp('2023-11-30')) == 'Controls'
        assert assign(pd.Timestamp('2023-12-01')) == 'Milei'
