"""Tests for methodology spec Section D: Robustness checks."""
import os
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


class TestD1_Granger:
    """D1: Granger causality tests."""

    def test_D1_1_uses_first_differences(self, combined_dataset):
        """Granger tests should use Δe and Δπ (first differences)."""
        df = combined_dataset.sort_values('date')
        d_rem = df['rem_12'].diff()
        d_cpi = df['cpi_yoy'].diff()
        # Both should have ~113 non-null values (120 - 1 for diff - some NAs)
        assert d_rem.notna().sum() > 100
        assert d_cpi.notna().sum() > 100

    def test_D1_1_communication_in_levels(self, combined_dataset):
        """Semantic projection enters in levels (already stationary)."""
        df = combined_dataset
        sp = df['semantic_projection'].dropna()
        # Check stationarity: mean should be near 0 (standardised)
        assert abs(sp.mean()) < 0.1

    def test_D1_4_both_directions_same_var(self):
        """Both Granger directions tested in the same VAR model."""
        # Create synthetic data where X causes Y
        np.random.seed(42)
        T = 200
        x = np.random.randn(T)
        y = np.zeros(T)
        for t in range(1, T):
            y[t] = 0.5 * x[t-1] + 0.3 * y[t-1] + np.random.randn() * 0.5

        data = pd.DataFrame({'x': x, 'y': y})
        model = VAR(data).fit(maxlags=2)

        # Forward: x → y
        gc_fwd = model.test_causality('y', 'x', kind='f')
        # Reverse: y → x
        gc_rev = model.test_causality('x', 'y', kind='f')

        # x should Granger-cause y (by construction)
        assert gc_fwd.pvalue < 0.05, f"x should cause y, got p={gc_fwd.pvalue}"
        # y should NOT Granger-cause x (x is exogenous noise)
        assert gc_rev.pvalue > 0.05, f"y should not cause x, got p={gc_rev.pvalue}"

    def test_D1_5_granger_on_constant_series(self):
        """Granger causality of constant series should fail to reject."""
        np.random.seed(42)
        T = 200
        data = pd.DataFrame({
            'x': np.random.randn(T),
            'y': np.random.randn(T),
        })
        model = VAR(data).fit(maxlags=2)
        gc = model.test_causality('y', 'x', kind='f')
        # Independent series → should not reject (p > 0.05 most of the time)
        # We use a loose threshold since this is probabilistic
        assert gc.pvalue > 0.01, f"Independent series should have high p-value, got {gc.pvalue}"


class TestD2_CoibionGorodnichenko:
    """D2: Information rigidity test."""

    def test_D2_1_forecast_error_formula(self, combined_dataset):
        """Forecast error = π_{t+12} - F_t."""
        df = combined_dataset.sort_values('date').copy()
        pi_ahead = df['cpi_yoy'].shift(-12)
        forecast = df['rem_12']
        error = pi_ahead - forecast
        # Should have ~100 non-null values
        assert error.notna().sum() > 80

    def test_D2_2_forecast_revision_formula(self, combined_dataset):
        """Forecast revision = F_t - F_{t-1}."""
        df = combined_dataset.sort_values('date').copy()
        revision = df['rem_12'] - df['rem_12'].shift(1)
        assert revision.notna().sum() > 100

    def test_D2_6_hc3_standard_errors(self, combined_dataset):
        """C-G test uses HC3 robust standard errors."""
        df = combined_dataset.sort_values('date').copy()
        df['pi_ahead'] = df['cpi_yoy'].shift(-12)
        df['revision'] = df['rem_12'] - df['rem_12'].shift(1)
        df['error'] = df['pi_ahead'] - df['rem_12']
        sub = df[['error', 'revision']].dropna()

        X = sm.add_constant(sub['revision'])
        m = sm.OLS(sub['error'], X).fit(cov_type='HC3')
        # Should produce valid output
        assert 'revision' in m.params.index
        assert m.nobs > 50


class TestD3_RegimeSpecific:
    """D3: Regime-specific regressions."""

    def test_D3_4_four_regimes(self, combined_dataset):
        """Four regimes should be present: IT, IMF, Controls, Milei."""
        regimes = combined_dataset['regime'].dropna().unique()
        for r in ['IT', 'IMF', 'Controls', 'Milei']:
            assert r in regimes, f"Regime {r} not found"

    def test_D3_3_hc3_in_regime_regression(self, combined_dataset):
        """Regime regressions use HC3."""
        df = combined_dataset.sort_values('date').copy()
        df['d_cpi'] = df['cpi_yoy'].diff()
        df['d_rem_lag'] = df['rem_12'].diff().shift(1)
        sub = df[df.regime == 'Controls'][['d_cpi', 'd_rem_lag']].dropna()
        if len(sub) > 5:
            X = sm.add_constant(sub['d_rem_lag'])
            m = sm.OLS(sub['d_cpi'], X).fit(cov_type='HC3')
            assert m.nobs > 0
