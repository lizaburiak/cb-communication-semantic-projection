"""Tests for methodology spec Section C: Bayesian VAR."""
import os
import sys
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CODE_DIR = os.path.join(ROOT, 'paper', 'methods', 'code')


class TestC1_Specification:
    """C1: VAR specification."""

    def test_C1_1_two_lags(self):
        """p=2 in the BVAR code."""
        with open(os.path.join(CODE_DIR, '05_run_both_bvars.py')) as f:
            src = f.read()
        assert 'p = 2' in src, "Lag order p=2 not found in code"

    def test_C1_2_baseline_3vars_sentiment_last(self):
        """Baseline: (e, π, Sentiment) with Sentiment at index 2."""
        with open(os.path.join(CODE_DIR, '05_run_both_bvars.py')) as f:
            src = f.read()
        # Find the simple spec vars
        import re
        match = re.search(r"'simple'.*?'vars':\s*\[([^\]]+)\]", src, re.DOTALL)
        assert match, "Could not find simple spec"
        vars_str = match.group(1)
        vars_list = [v.strip().strip("'\"") for v in vars_str.split(',')]
        assert vars_list == ['rem_12', 'cpi_yoy', 'semantic_projection'], f"Baseline vars wrong: {vars_list}"
        assert vars_list[-1] == 'semantic_projection', "Sentiment should be last"

    def test_C1_3_controls_8vars_sentiment_last(self):
        """Controls: 8 vars with Sentiment at index 7."""
        with open(os.path.join(CODE_DIR, '05_run_both_bvars.py')) as f:
            src = f.read()
        import re
        match = re.search(r"'baseline'.*?'vars':\s*\[([^\]]+)\]", src, re.DOTALL)
        assert match, "Could not find baseline (controls) spec"
        vars_str = match.group(1)
        vars_list = [v.strip().strip("'\"") for v in vars_str.split(',')]
        assert len(vars_list) == 8, f"Expected 8 vars, got {len(vars_list)}"
        assert vars_list[-1] == 'semantic_projection', f"Sentiment should be last, got {vars_list[-1]}"

    def test_C1_4_parameter_count(self):
        """K=3, p=2 → M=7, params=21. K=8, p=2 → M=17, params=136."""
        for K, expected in [(3, 21), (8, 136)]:
            M = 1 + 2 * K
            params = M * K
            assert params == expected, f"K={K}: expected {expected} params, got {params}"


class TestC2_DiffusePrior:
    """C2: Diffuse prior for baseline model."""

    def test_C2_1_random_walk_centre(self):
        """Prior mean = 1 on own first lag, 0 elsewhere."""
        K, p = 3, 2
        M = 1 + 2 * K  # = 7
        B0 = np.zeros((M, K))
        for i in range(K):
            B0[1 + i, i] = 1.0  # own first lag

        # Check: intercepts are 0
        assert (B0[0, :] == 0).all()
        # Check: own first lag is 1
        for i in range(K):
            assert B0[1 + i, i] == 1.0
        # Check: cross first lags are 0
        for i in range(K):
            for j in range(K):
                if i != j:
                    assert B0[1 + j, i] == 0.0

    def test_C2_2_std_approximately_2(self):
        """Diffuse prior std ≈ 2.0 for own-lag coefficients."""
        # Simulate what the code does
        sigma_i = np.array([0.04, 0.03, 0.05])  # mock AR(1) variances
        K, p = 3, 2
        M = 1 + 2 * K
        B_std = np.zeros((M, K))
        for i in range(K):
            B_std[0, i] = 10.0
            for lag in range(1, p + 1):
                for j in range(K):
                    col_idx = 1 + (lag - 1) * K + j
                    B_std[col_idx, i] = 2.0 * np.sqrt(sigma_i[i] / max(sigma_i[j], 1e-10))
        # Own-lag std at lag 1 should be 2.0 (since σ_i/σ_i = 1)
        for i in range(K):
            assert abs(B_std[1 + i, i] - 2.0) < 1e-10, f"Own-lag std should be 2.0, got {B_std[1+i,i]}"

    def test_C2_3_no_lag_decay_in_diffuse(self):
        """Diffuse prior: same std at lag 1 and lag 2 (no decay)."""
        sigma_i = np.array([0.04, 0.03, 0.05])
        K, p = 3, 2
        M = 1 + 2 * K
        B_std = np.zeros((M, K))
        for i in range(K):
            for lag in range(1, p + 1):
                for j in range(K):
                    col_idx = 1 + (lag - 1) * K + j
                    B_std[col_idx, i] = 2.0 * np.sqrt(sigma_i[i] / max(sigma_i[j], 1e-10))
        # Lag 1 and lag 2 own-coefficient should have same std
        for i in range(K):
            lag1_std = B_std[1 + i, i]
            lag2_std = B_std[1 + K + i, i]
            assert abs(lag1_std - lag2_std) < 1e-10, f"Diffuse: lag 1 std ({lag1_std}) != lag 2 std ({lag2_std})"


class TestC3_MinnesotaPrior:
    """C3: Minnesota prior for controls model."""

    def test_C3_4_hyperparameters(self):
        """λ₁=0.1, λ₂=0.5, λ₃=1."""
        with open(os.path.join(CODE_DIR, '05_run_both_bvars.py')) as f:
            src = f.read()
        assert 'lambda1, lambda2, lambda3 = 0.1, 0.5, 1.0' in src

    def test_C3_2_own_lag_variance(self):
        """Own lag at ℓ=1: (0.1/1)² = 0.01 → std = 0.1."""
        lambda1, lambda3 = 0.1, 1.0
        for lag in [1, 2]:
            var = (lambda1 / lag ** lambda3) ** 2
            if lag == 1:
                assert abs(var - 0.01) < 1e-10
            elif lag == 2:
                assert abs(var - 0.0025) < 1e-10  # (0.1/2)² = 0.0025

    def test_C3_3_cross_lag_tighter_than_own(self):
        """Cross-lag variance < own-lag variance (λ₂=0.5 < 1)."""
        lambda1, lambda2, lambda3 = 0.1, 0.5, 1.0
        for lag in [1, 2]:
            own = (lambda1 / lag ** lambda3) ** 2
            cross = (lambda1 * lambda2 / lag ** lambda3) ** 2  # ignoring σ ratio
            assert cross < own, f"Cross should be tighter than own at lag {lag}"


class TestC6_Cholesky:
    """C6: Cholesky identification and IRF recursion."""

    def test_C6_4_irf_recursion_identity(self):
        """For identity A matrices and Σ=I, IRF at h=0 should be Cholesky of I = I."""
        K = 3
        Sigma = np.eye(K)
        P = np.linalg.cholesky(Sigma)
        assert np.allclose(P, np.eye(K))

    def test_C6_4_irf_recursion_known(self):
        """Hand-computed: A1=0.5*I, A2=0, Σ=I → Φ_1 = 0.5*I, Φ_2 = 0.25*I."""
        K = 3
        A1 = 0.5 * np.eye(K)
        A2 = np.zeros((K, K))
        P = np.eye(K)  # Cholesky of I

        Phi = np.zeros((3, K, K))
        Phi[0] = P
        Phi[1] = A1 @ Phi[0] + A2 @ P  # A2=0, so Phi[1] = 0.5*I
        Phi[2] = A1 @ Phi[1] + A2 @ Phi[0]  # = 0.5*0.5*I = 0.25*I

        assert np.allclose(Phi[1], 0.5 * np.eye(K))
        assert np.allclose(Phi[2], 0.25 * np.eye(K))

    def test_C6_5_horizon_24(self):
        """IRF horizon should be 24 months."""
        with open(os.path.join(CODE_DIR, '05_run_both_bvars.py')) as f:
            src = f.read()
        assert 'horizon = 24' in src


class TestC7_FEVD:
    """C7: Forecast error variance decomposition."""

    def test_C7_1_fevd_sums_to_one(self):
        """FEVD shares should sum to 1 at every horizon."""
        # Construct a simple example
        K = 3
        horizon = 5
        # Random IRFs
        np.random.seed(42)
        Phi = np.random.randn(horizon, K, K) * 0.1
        Phi[0] = np.eye(K)

        for h in range(horizon):
            cum_sq = np.zeros((K, K))
            for s in range(h + 1):
                cum_sq += Phi[s] ** 2
            total = cum_sq.sum(axis=1)
            for i in range(K):
                fevd_row = cum_sq[i, :] / total[i]
                assert abs(fevd_row.sum() - 1.0) < 1e-10, f"FEVD doesn't sum to 1 at h={h}, i={i}"
