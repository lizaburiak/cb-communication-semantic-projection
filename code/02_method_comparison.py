"""
3.2 Communication and Expectations (Link 1) — Method Comparison
Tests which sentiment measure best predicts changes in inflation expectations.
Then runs Granger causality: Communication -> Expectations and reverse.

Inputs:
  - analysis/data/combined_dataset.csv
  - baseline_model/evaluating_credibility/output/sentiment_all_methods_complete.csv

Outputs:
  - methods/figures/method_comparison_table.tex
  - methods/figures/granger_comm_to_exp.tex
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
FIG_DIR = os.path.join(BASE, '..', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Load data
df = pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])
sent = pd.read_csv(os.path.join(ROOT, 'data', 'processed',
                                 'sentiment_all_methods_complete.csv'))
sent = sent.drop_duplicates(subset='year_month')
sent = sent.rename(columns={'embedding_sentiment': 'semantic_projection'})
# Drop any overlapping columns before merge
overlap_cols = [c for c in sent.columns if c in df.columns and c != 'year_month']
df = df.drop(columns=overlap_cols, errors='ignore')
df = df.merge(sent[['year_month', 'semantic_projection', 'policy_stance',
                      'confidence_index', 'transformer_sentiment']],
              on='year_month', how='left')

# Compute expectation changes
df = df.sort_values('date').reset_index(drop=True)
df['d_rem'] = df['rem_12'].diff()
df['d_rem_lag1'] = df['d_rem'].shift(1)

# Controls — all five macro controls, lagged
df['policy_rate_lag1'] = df['policy_rate'].shift(1)
df['blue_gap_lag1'] = df['blue_gap'].shift(1)
df['d_mb_lag1'] = df['d_monetary_base'].shift(1)
df['d_fx_lag1'] = df['d_fx'].shift(1)
df['fiscal_lag1'] = df['fiscal_balance_z'].shift(1)

# ── Step 1: Method comparison regressions ──
# Δe_t = α + β * Sentiment_{t-1} + γ * Δe_{t-1} + δ * X_{t-1} + ε_t
sentiment_vars = {
    'policy_stance': 'Dict: Hawkish-Dovish',
    'confidence_index': 'Dict: Confidence-Risk',
    'transformer_sentiment': 'BERT Score',
    'semantic_projection': 'Semantic Projection'
}

controls = ['d_rem_lag1', 'policy_rate_lag1', 'blue_gap_lag1', 'd_mb_lag1', 'd_fx_lag1', 'fiscal_lag1']

print("=" * 80)
print("METHOD COMPARISON: Which sentiment measure predicts Δe_t?")
print("Dep var: Δe_t (change in log expectations)")
print("=" * 80)

results_rows = []
for var, label in sentiment_vars.items():
    df[f'{var}_lag1'] = df[var].shift(1)

    # Without controls
    cols_simple = [f'{var}_lag1']
    sub_s = df[['d_rem'] + cols_simple].dropna()
    X_s = sm.add_constant(sub_s[cols_simple])
    model_s = sm.OLS(sub_s['d_rem'], X_s).fit(cov_type='HC3')

    # With controls
    cols_full = [f'{var}_lag1'] + controls
    sub_f = df[['d_rem'] + cols_full].dropna()
    X_f = sm.add_constant(sub_f[cols_full])
    model_f = sm.OLS(sub_f['d_rem'], X_f).fit(cov_type='HC3')

    beta_s = model_s.params[f'{var}_lag1']
    pval_s = model_s.pvalues[f'{var}_lag1']
    r2_s = model_s.rsquared

    beta_f = model_f.params[f'{var}_lag1']
    pval_f = model_f.pvalues[f'{var}_lag1']
    r2_f = model_f.rsquared

    def stars(p):
        if p < 0.01: return '***'
        elif p < 0.05: return '**'
        elif p < 0.10: return '*'
        return ''

    print(f"\n{label}:")
    print(f"  Simple:  β={beta_s:.4f}  p={pval_s:.3f}{stars(pval_s):4s}  R²={r2_s:.3f}  N={model_s.nobs:.0f}")
    print(f"  +Ctrls:  β={beta_f:.4f}  p={pval_f:.3f}{stars(pval_f):4s}  R²={r2_f:.3f}  N={model_f.nobs:.0f}")

    results_rows.append({
        'Measure': label,
        'beta_simple': beta_s, 'pval_simple': pval_s, 'r2_simple': r2_s,
        'beta_full': beta_f, 'pval_full': pval_f, 'r2_full': r2_f,
        'n_simple': int(model_s.nobs), 'n_full': int(model_f.nobs)
    })

# Baseline (controls only, no communication)
sub_b = df[['d_rem'] + controls].dropna()
X_b = sm.add_constant(sub_b[controls])
model_b = sm.OLS(sub_b['d_rem'], X_b).fit(cov_type='HC3')
print(f"\nBaseline (controls only): R²={model_b.rsquared:.3f}  N={model_b.nobs:.0f}")

# ── Step 2: Granger causality — Communication <-> Expectations ──
from statsmodels.tsa.api import VAR

print("\n" + "=" * 80)
print("GRANGER CAUSALITY: Communication <-> Expectations")
print("=" * 80)

# Use semantic projection (the winning method)
granger_df = df[['d_rem', 'semantic_projection', 'd_fx', 'gap']].dropna()

for maxlag in range(1, 7):
    # Bivariate: just d_rem and semantic_projection
    biv = granger_df[['d_rem', 'semantic_projection']].copy()
    try:
        model_biv = VAR(biv).fit(maxlags=maxlag)
        # Comm -> Expectations
        gc_fwd = model_biv.test_causality('d_rem', 'semantic_projection', kind='f')
        # Expectations -> Comm
        gc_rev = model_biv.test_causality('semantic_projection', 'd_rem', kind='f')
        print(f"  Lag {maxlag}:  Comm→Exp F={gc_fwd.test_statistic:.2f} p={gc_fwd.pvalue:.3f}  |  Exp→Comm F={gc_rev.test_statistic:.2f} p={gc_rev.pvalue:.3f}")
    except Exception as e:
        print(f"  Lag {maxlag}: Error - {e}")

# Multivariate: with FX and gap controls
print("\nWith controls (FX, gap):")
for maxlag in range(1, 7):
    mv = granger_df[['d_rem', 'semantic_projection', 'd_fx', 'gap']].copy()
    try:
        model_mv = VAR(mv).fit(maxlags=maxlag)
        gc_fwd = model_mv.test_causality('d_rem', 'semantic_projection', kind='f')
        gc_rev = model_mv.test_causality('semantic_projection', 'd_rem', kind='f')
        print(f"  Lag {maxlag}:  Comm→Exp F={gc_fwd.test_statistic:.2f} p={gc_fwd.pvalue:.3f}  |  Exp→Comm F={gc_rev.test_statistic:.2f} p={gc_rev.pvalue:.3f}")
    except Exception as e:
        print(f"  Lag {maxlag}: Error - {e}")

print("\nDone.")
