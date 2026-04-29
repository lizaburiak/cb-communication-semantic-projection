"""
Robustness checks:
  1. Granger causality E↔π — with macro controls and with extended controls
  2. Granger causality Comm↔E — with macro controls and with extended controls
  3. Coibion-Gorodnichenko — full sample and by regime
  4. Regime-specific Communication→Expectations transmission

Inputs:  analysis/data/combined_dataset.csv
Outputs: results/figures/
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
RES_FIG = os.path.join(BASE, '..', 'figures')
os.makedirs(RES_FIG, exist_ok=True)

df = pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

# Compute first differences (Δ) for all level variables
df['d_rem'] = df['rem_12'].diff()       # Δe_t
df['d_cpi'] = df['cpi_yoy'].diff()      # Δπ_t
df['d_rem_lag1'] = df['d_rem'].shift(1)
df['d_cpi_lag1'] = df['d_cpi'].shift(1)
df['sem_lag1'] = df['semantic_projection'].shift(1)

print("Using first differences for all Granger tests:")
print(f"  Δe_t (d_rem): N={df['d_rem'].notna().sum()}")
print(f"  Δπ_t (d_cpi): N={df['d_cpi'].notna().sum()}")

def star(p):
    if p < 0.01: return '***'
    elif p < 0.05: return '** '
    elif p < 0.10: return '*  '
    return '   '

# ═══════════════════════════════════════════════════════════════════════
# 1. GRANGER CAUSALITY: E ↔ π
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("1. GRANGER CAUSALITY: Expectations ↔ Inflation")
print("=" * 80)

macro_controls = ['policy_rate', 'blue_gap', 'd_monetary_base', 'd_fx', 'fiscal_balance_z']

specs = [
    ('Bivariate', ['d_rem', 'd_cpi']),
    ('+ Controls', ['d_rem', 'd_cpi'] + macro_controls),
]

for spec_name, var_list in specs:
    gc_data = df[var_list].dropna()
    print(f"\n{spec_name} (N={len(gc_data)}):")
    print(f"  {'Lag':>4s}  {'ΔE→Δπ F':>8s} {'p':>8s}  {'Δπ→ΔE F':>8s} {'p':>8s}")
    print("  " + "-" * 45)
    for lag in range(1, 7):
        try:
            m = VAR(gc_data).fit(maxlags=lag)
            fwd = m.test_causality('d_cpi', 'd_rem', kind='f')
            rev = m.test_causality('d_rem', 'd_cpi', kind='f')
            print(f"    {lag:2d}   {fwd.test_statistic:8.2f} {fwd.pvalue:7.3f}{star(fwd.pvalue)}  {rev.test_statistic:8.2f} {rev.pvalue:7.3f}{star(rev.pvalue)}")
        except Exception as e:
            print(f"    {lag:2d}   Error: {e}")

# ═══════════════════════════════════════════════════════════════════════
# 2. GRANGER CAUSALITY: Comm ↔ E
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("2. GRANGER CAUSALITY: Communication ↔ Expectations")
print("=" * 80)

specs_comm = [
    ('Bivariate', ['d_rem', 'semantic_projection']),
    ('+ Controls', ['d_rem', 'semantic_projection'] + macro_controls),
]

for spec_name, var_list in specs_comm:
    gc_data = df[var_list].dropna()
    print(f"\n{spec_name} (N={len(gc_data)}):")
    print(f"  {'Lag':>4s}  {'Comm→E F':>10s} {'p':>8s}  {'E→Comm F':>10s} {'p':>8s}")
    print("  " + "-" * 50)
    for lag in range(1, 7):
        try:
            m = VAR(gc_data).fit(maxlags=lag)
            fwd = m.test_causality('d_rem', 'semantic_projection', kind='f')
            rev = m.test_causality('semantic_projection', 'd_rem', kind='f')
            print(f"    {lag:2d}   {fwd.test_statistic:10.2f} {fwd.pvalue:7.3f}{star(fwd.pvalue)}  {rev.test_statistic:10.2f} {rev.pvalue:7.3f}{star(rev.pvalue)}")
        except Exception as e:
            print(f"    {lag:2d}   Error: {e}")

# ═══════════════════════════════════════════════════════════════════════
# 3. COIBION-GORODNICHENKO: full sample + by regime
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("3. COIBION-GORODNICHENKO TEST")
print("=" * 80)

df['pi_ahead_12'] = df['cpi_yoy'].shift(-12)
df['forecast_t'] = df['rem_12']
df['forecast_t_minus_1'] = df['rem_12'].shift(1)
df['forecast_error'] = df['pi_ahead_12'] - df['forecast_t']
df['forecast_revision'] = df['forecast_t'] - df['forecast_t_minus_1']

cg_df = df[['date', 'forecast_error', 'forecast_revision', 'regime']].dropna()

# Full sample
X = sm.add_constant(cg_df['forecast_revision'])
m = sm.OLS(cg_df['forecast_error'], X).fit(cov_type='HC3')
print(f"\nFull sample: β={m.params['forecast_revision']:.3f} (SE={m.bse['forecast_revision']:.3f}), p={m.pvalues['forecast_revision']:.3f}{star(m.pvalues['forecast_revision'])}, R²={m.rsquared:.3f}, N={int(m.nobs)}")

# By regime
print("\nBy regime:")
for regime in ['IT', 'IMF', 'Controls', 'Milei']:
    sub = cg_df[cg_df.regime == regime]
    if len(sub) < 5:
        print(f"  {regime:10s}: too few obs ({len(sub)})")
        continue
    X_r = sm.add_constant(sub['forecast_revision'])
    m_r = sm.OLS(sub['forecast_error'], X_r).fit(cov_type='HC3')
    print(f"  {regime:10s}: β={m_r.params['forecast_revision']:.3f} (SE={m_r.bse['forecast_revision']:.3f}), p={m_r.pvalues['forecast_revision']:.3f}{star(m_r.pvalues['forecast_revision'])}, N={int(m_r.nobs)}")

# C-G scatter plot
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.scatter(cg_df['forecast_revision'], cg_df['forecast_error'],
           alpha=0.5, s=30, color='#2471a3', edgecolor='white', linewidth=0.3)
x_range = np.linspace(cg_df['forecast_revision'].min(), cg_df['forecast_revision'].max(), 100)
y_hat = m.params['const'] + m.params['forecast_revision'] * x_range
ax.plot(x_range, y_hat, color='#c0392b', linewidth=2,
        label=f'$\\hat{{\\beta}}$ = {m.params["forecast_revision"]:.3f} (p = {m.pvalues["forecast_revision"]:.3f})')
ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
ax.set_xlabel('Forecast Revision ($F_t \\pi_{t+12} - F_{t-1} \\pi_{t+12}$)', fontsize=11)
ax.set_ylabel('Forecast Error ($\\pi_{t+12} - F_t \\pi_{t+12}$)', fontsize=11)
ax.set_title('Coibion-Gorodnichenko Information Rigidity Test', fontsize=12)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_FIG, 'coibion_gorodnichenko.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(RES_FIG, 'coibion_gorodnichenko.png'), dpi=300, bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════════════
# 4. REGIME-SPECIFIC: Communication → Expectations
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("4. REGIME-SPECIFIC: Communication → Expectations")
print("   Δe_t = α + β * Sentiment_{t-1} + γ * Δe_{t-1} + controls + ε")
print("=" * 80)

regime_order = ['IT', 'IMF', 'Controls', 'Milei']
regime_colors = {'Full': '#1a5276', 'IT': '#3498db', 'IMF': '#e74c3c', 'Controls': '#f39c12', 'Milei': '#2ecc71'}

# Baseline controls
ctrl_cols = ['d_rem_lag1', 'd_fx', 'gap']
# Make lagged controls
for c in ['d_fx', 'gap']:
    df[f'{c}_lag1'] = df[c].shift(1)
ctrl_lag_cols = ['d_rem_lag1']  # already lagged
# Use contemporaneous d_fx and gap as controls (following WS2 approach: X_{t-1})
# Actually let's use lagged versions for proper timing
df['d_fx_l1'] = df['d_fx'].shift(1)
df['blue_gap_l1'] = df['blue_gap'].shift(1)
df['policy_rate_l1'] = df['policy_rate'].shift(1)
df['d_mb_l1'] = df['d_monetary_base'].shift(1)
df['fiscal_l1'] = df['fiscal_balance_z'].shift(1)

ctrl_lag = ['d_rem_lag1', 'policy_rate_l1', 'blue_gap_l1', 'd_mb_l1', 'd_fx_l1', 'fiscal_l1']
reg_vars = ['d_rem', 'sem_lag1'] + ctrl_lag + ['regime']
reg_df = df[reg_vars].dropna()

results_comm = []

# Full sample — without controls
sub = reg_df[['d_rem', 'sem_lag1']].dropna()
X = sm.add_constant(sub['sem_lag1'])
m = sm.OLS(sub['d_rem'], X).fit(cov_type='HC3')
results_comm.append({'Regime': 'Full (no ctrls)', 'beta': m.params['sem_lag1'],
                     'se': m.bse['sem_lag1'], 'pval': m.pvalues['sem_lag1'],
                     'r2': m.rsquared, 'N': int(m.nobs)})
print(f"\nFull (no ctrls): β={m.params['sem_lag1']:.4f} (SE={m.bse['sem_lag1']:.4f}), p={m.pvalues['sem_lag1']:.4f}{star(m.pvalues['sem_lag1'])}, N={int(m.nobs)}")

# Full sample — with controls
sub = reg_df[['d_rem', 'sem_lag1'] + ctrl_lag].dropna()
X = sm.add_constant(sub[['sem_lag1'] + ctrl_lag])
m = sm.OLS(sub['d_rem'], X).fit(cov_type='HC3')
results_comm.append({'Regime': 'Full (+ctrls)', 'beta': m.params['sem_lag1'],
                     'se': m.bse['sem_lag1'], 'pval': m.pvalues['sem_lag1'],
                     'r2': m.rsquared, 'N': int(m.nobs)})
print(f"Full (+ctrls):   β={m.params['sem_lag1']:.4f} (SE={m.bse['sem_lag1']:.4f}), p={m.pvalues['sem_lag1']:.4f}{star(m.pvalues['sem_lag1'])}, N={int(m.nobs)}")

# By regime — with controls
print("\nBy regime (with controls):")
for regime in regime_order:
    sub = reg_df[reg_df.regime == regime][['d_rem', 'sem_lag1'] + ctrl_lag].dropna()
    if len(sub) < 8:
        print(f"  {regime:10s}: too few obs ({len(sub)})")
        results_comm.append({'Regime': regime, 'beta': np.nan, 'se': np.nan,
                             'pval': np.nan, 'r2': np.nan, 'N': len(sub)})
        continue
    X = sm.add_constant(sub[['sem_lag1'] + ctrl_lag])
    m = sm.OLS(sub['d_rem'], X).fit(cov_type='HC3')
    results_comm.append({'Regime': regime, 'beta': m.params['sem_lag1'],
                         'se': m.bse['sem_lag1'], 'pval': m.pvalues['sem_lag1'],
                         'r2': m.rsquared, 'N': int(m.nobs)})
    print(f"  {regime:10s}: β={m.params['sem_lag1']:.4f} (SE={m.bse['sem_lag1']:.4f}), p={m.pvalues['sem_lag1']:.4f}{star(m.pvalues['sem_lag1'])}, R²={m.rsquared:.3f}, N={int(m.nobs)}")

# By regime — without controls (simpler, more power)
print("\nBy regime (no controls):")
for regime in regime_order:
    sub = reg_df[reg_df.regime == regime][['d_rem', 'sem_lag1']].dropna()
    if len(sub) < 5:
        print(f"  {regime:10s}: too few obs ({len(sub)})")
        continue
    X = sm.add_constant(sub['sem_lag1'])
    m = sm.OLS(sub['d_rem'], X).fit(cov_type='HC3')
    print(f"  {regime:10s}: β={m.params['sem_lag1']:.4f} (SE={m.bse['sem_lag1']:.4f}), p={m.pvalues['sem_lag1']:.4f}{star(m.pvalues['sem_lag1'])}, R²={m.rsquared:.3f}, N={int(m.nobs)}")

# ── Figure: Regime-specific Communication→Expectations coefficients ──
res_df = pd.DataFrame(results_comm)
res_df = res_df.dropna(subset=['beta'])

fig, ax = plt.subplots(figsize=(8, 5))
colors = [regime_colors.get(r, '#1a5276') for r in res_df['Regime']]

for i, row in res_df.iterrows():
    ci_lo = row['beta'] - 1.96 * row['se']
    ci_hi = row['beta'] + 1.96 * row['se']
    ax.barh(i, row['beta'], xerr=[[row['beta'] - ci_lo], [ci_hi - row['beta']]],
            color=colors[i], alpha=0.8, edgecolor='black', linewidth=0.5, capsize=5, height=0.6)

ax.set_yticks(range(len(res_df)))
ax.set_yticklabels(res_df['Regime'])
ax.axvline(0, color='gray', linestyle='--', linewidth=0.7)
ax.set_xlabel(r'Communication effect $\hat{\beta}$ on $\Delta e_t$')
ax.set_title('Communication → Expectations: Regime-Specific Effect', fontsize=12)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_FIG, 'regime_communication.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(RES_FIG, 'regime_communication.png'), dpi=300, bbox_inches='tight')
plt.close()
print("\nSaved regime_communication figure.")

# Also keep the E→π regime transmission
print("\n" + "=" * 80)
print("5. REGIME-SPECIFIC: Expectations → Inflation (for reference)")
print("   Δπ_t = α + γ * Δe_{t-1} + ε_t")
print("=" * 80)

df['d_rem_lag1_v2'] = df['d_rem'].shift(1)
reg_df2 = df[['regime', 'd_cpi', 'd_rem_lag1_v2']].dropna()
for regime in ['Full'] + regime_order:
    if regime == 'Full':
        sub = reg_df2[['d_cpi', 'd_rem_lag1_v2']].dropna()
    else:
        sub = reg_df2[reg_df2.regime == regime][['d_cpi', 'd_rem_lag1_v2']].dropna()
    if len(sub) < 5:
        continue
    X = sm.add_constant(sub['d_rem_lag1_v2'])
    m = sm.OLS(sub['d_cpi'], X).fit(cov_type='HC3')
    print(f"  {regime:10s}: γ={m.params['d_rem_lag1_v2']:.3f} (SE={m.bse['d_rem_lag1_v2']:.3f}), p={m.pvalues['d_rem_lag1_v2']:.3f}{star(m.pvalues['d_rem_lag1_v2'])}, N={int(m.nobs)}")

# E→π regime figure
regime_results = []
for regime in ['Full'] + regime_order:
    if regime == 'Full':
        sub = reg_df2[['d_cpi', 'd_rem_lag1_v2']].dropna()
    else:
        sub = reg_df2[reg_df2.regime == regime][['d_cpi', 'd_rem_lag1_v2']].dropna()
    if len(sub) < 5:
        continue
    X = sm.add_constant(sub['d_rem_lag1_v2'])
    m = sm.OLS(sub['d_cpi'], X).fit(cov_type='HC3')
    regime_results.append({'Regime': regime, 'gamma': m.params['d_rem_lag1_v2'],
                           'se': m.bse['d_rem_lag1_v2'], 'pval': m.pvalues['d_rem_lag1_v2'], 'N': int(m.nobs)})

res_df2 = pd.DataFrame(regime_results)
fig, ax = plt.subplots(figsize=(8, 5))
colors2 = [regime_colors.get(r, '#1a5276') for r in res_df2['Regime']]
for i, row in res_df2.iterrows():
    ci_lo = row['gamma'] - 1.96 * row['se']
    ci_hi = row['gamma'] + 1.96 * row['se']
    ax.barh(i, row['gamma'], xerr=[[row['gamma'] - ci_lo], [ci_hi - row['gamma']]],
            color=colors2[i], alpha=0.8, edgecolor='black', linewidth=0.5, capsize=5, height=0.6)
ax.set_yticks(range(len(res_df2)))
ax.set_yticklabels(res_df2['Regime'])
ax.axvline(0, color='gray', linestyle='--', linewidth=0.7)
ax.set_xlabel(r'Transmission coefficient $\hat{\gamma}$')
ax.set_title('Expectations → Inflation: Regime-Specific Transmission', fontsize=12)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_FIG, 'regime_transmission.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(RES_FIG, 'regime_transmission.png'), dpi=300, bbox_inches='tight')
plt.close()

print("\nDone.")
