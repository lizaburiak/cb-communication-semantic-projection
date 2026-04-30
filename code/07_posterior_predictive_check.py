"""
Posterior Predictive Check for the Baseline BVAR(2).

Asks: can the estimated model reproduce data that looks like the real data?

Procedure:
  1. Load posterior draws (B, Σ) from the baseline 3-var BVAR
  2. For each draw, simulate a fake dataset of the same length
  3. Compute summary statistics on fake data (mean, std, autocorrelation, cross-correlation)
  4. Compare with the same statistics on real data
  5. Report: does the real data fall within the 90% posterior predictive interval?

Output: figures/posterior_predictive_check.pdf
"""

import os
import sys
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import pytensor.tensor as pt
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
RES_FIG = os.path.join(BASE, '..', 'figures')
os.makedirs(RES_FIG, exist_ok=True)

# Import run_bvar
exec_globals = {}
exec("""
import os, numpy as np, pandas as pd
import pymc as pm, arviz as az, pytensor.tensor as pt
import warnings; warnings.filterwarnings('ignore')
""", exec_globals)

with open(os.path.join(BASE, '05_run_both_bvars.py')) as f:
    source = f.read()
func_start = source.index("def run_bvar(")
func_lines = source[func_start:].split('\n')
func_body = []
for i, line in enumerate(func_lines):
    if i > 0 and len(line) > 0 and not line[0].isspace() and not line.startswith('#'):
        break
    func_body.append(line)
exec('\n'.join(func_body), exec_globals)
run_bvar = exec_globals['run_bvar']

# ── Load real data ──
df = pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)
# Re-time sentiment to publication month (see 05_run_both_bvars.py for rationale).
df['semantic_projection'] = df['semantic_projection'].shift(1)
df = df.dropna(subset=['semantic_projection']).reset_index(drop=True)
var_names = ['semantic_projection', 'rem_12', 'cpi_yoy']
var_labels = ['Sentiment', r'$e_t$', r'$\pi_t$']
bvar_df = df[['date'] + var_names].dropna().reset_index(drop=True)
Y_real = bvar_df[var_names].values
T, K = Y_real.shape
p = 2
print(f"Real data: T={T}, K={K}")

# ── Estimate BVAR (or use cached) ──
print("Estimating baseline BVAR...")
irfs, fevd, _, rhat, ess = run_bvar(Y_real, var_labels, 'ppc', 'diffuse', p=2, draws=2000, tune=1000)
print(f"R-hat: {rhat:.3f}, ESS: {ess:.0f}")

# We need the raw posterior draws of B and Σ — re-estimate to get the trace
print("Re-estimating to extract posterior draws...")

Y = Y_real[p:]
T_eff = Y.shape[0]
X = np.ones((T_eff, 1))
for lag in range(1, p + 1):
    X = np.hstack([X, Y_real[p - lag:T - lag]])
M = X.shape[1]

sigma_i = np.zeros(K)
for i in range(K):
    y_i = Y_real[1:, i]
    x_i = np.column_stack([np.ones(len(y_i)), Y_real[:-1, i]])
    b_i = np.linalg.lstsq(x_i, y_i, rcond=None)[0]
    sigma_i[i] = max(np.var(y_i - x_i @ b_i), 1e-10)

B_prior_mean = np.zeros((M, K))
B_prior_std = np.zeros((M, K))
for i in range(K):
    B_prior_mean[0, i] = 0.0
    B_prior_std[0, i] = 10.0
    for lag in range(1, p + 1):
        for j in range(K):
            col_idx = 1 + (lag - 1) * K + j
            if i == j and lag == 1:
                B_prior_mean[col_idx, i] = 1.0
            B_prior_std[col_idx, i] = 2.0 * np.sqrt(sigma_i[i] / max(sigma_i[j], 1e-10))

with pm.Model() as model:
    B = pm.Normal('B', mu=B_prior_mean, sigma=B_prior_std, shape=(M, K))
    chol, corr, stds = pm.LKJCholeskyCov(
        'chol_cov', n=K, eta=2.0,
        sd_dist=pm.HalfNormal.dist(sigma=np.sqrt(sigma_i) * 3),
        compute_corr=True)
    mu = pt.dot(X, B)
    obs = pm.MvNormal('obs', mu=mu, chol=chol, observed=Y, shape=(T_eff, K))

with model:
    trace = pm.sample(draws=2000, tune=1000, chains=2, cores=1,
                      target_accept=0.9, random_seed=42, progressbar=True,
                      return_inferencedata=True)

B_post = trace.posterior['B'].values.reshape(-1, M, K)
chol_post = trace.posterior['chol_cov'].values
n_total = B_post.shape[0]

if chol_post.ndim == 3:
    Sigma_flat = np.zeros((n_total, K, K))
    for d in range(n_total):
        L = np.zeros((K, K))
        idx = 0
        for ii in range(K):
            for jj in range(ii + 1):
                L[ii, jj] = chol_post.reshape(-1, chol_post.shape[-1])[d, idx]
                idx += 1
        Sigma_flat[d] = L @ L.T
else:
    chol_flat = chol_post.reshape(-1, K, K)
    Sigma_flat = np.array([L @ L.T for L in chol_flat])

print(f"Posterior draws: {n_total}")

# ── Simulate from posterior predictive ──
print("Simulating posterior predictive datasets...")
n_sim = 500
np.random.seed(42)
sim_indices = np.random.choice(n_total, n_sim, replace=False)

# Statistics to check
def compute_stats(Y_data):
    """Compute summary statistics for a T×K dataset."""
    stats = {}
    for i in range(K):
        series = Y_data[:, i]
        stats[f'mean_{i}'] = np.mean(series)
        stats[f'std_{i}'] = np.std(series)
        if len(series) > 1:
            stats[f'acf1_{i}'] = np.corrcoef(series[1:], series[:-1])[0, 1]
    # Cross-correlations
    for i in range(K):
        for j in range(i + 1, K):
            stats[f'xcorr_{i}_{j}'] = np.corrcoef(Y_data[:, i], Y_data[:, j])[0, 1]
    return stats

real_stats = compute_stats(Y_real)

sim_stats_list = []
for s, d in enumerate(sim_indices):
    B_d = B_post[d]
    Sigma_d = Sigma_flat[d]

    # Extract A1, A2 from B
    A0 = B_d[0, :]
    A1 = B_d[1:1+K, :].T
    A2 = B_d[1+K:1+2*K, :].T

    # Simulate
    Y_sim = np.zeros((T + 20, K))
    Y_sim[:p] = Y_real[:p]  # initialise with real data
    try:
        errors = np.random.multivariate_normal(np.zeros(K), Sigma_d, T + 20)
    except np.linalg.LinAlgError:
        continue

    for t in range(p, T + 20):
        Y_sim[t] = A0 + A1 @ Y_sim[t-1] + A2 @ Y_sim[t-2] + errors[t]
        # Check for explosions
        if np.any(np.abs(Y_sim[t]) > 100):
            break

    Y_sim = Y_sim[20:20+T]  # take same length as real
    if len(Y_sim) == T and np.all(np.isfinite(Y_sim)):
        sim_stats_list.append(compute_stats(Y_sim))

    if (s + 1) % 100 == 0:
        print(f"  {s+1}/{n_sim} simulations done")

print(f"Valid simulations: {len(sim_stats_list)}/{n_sim}")

# ── Compare real vs simulated ──
print("\n" + "=" * 60)
print("POSTERIOR PREDICTIVE CHECK")
print("=" * 60)

stat_names = list(real_stats.keys())
results = []

print(f"\n{'Statistic':20s} {'Real':>8s} {'Sim median':>10s} {'5%':>8s} {'95%':>8s} {'In 90% CI':>10s}")
print("-" * 65)

for name in stat_names:
    real_val = real_stats[name]
    sim_vals = [s[name] for s in sim_stats_list if name in s]
    if len(sim_vals) < 10:
        continue
    sim_arr = np.array(sim_vals)
    lo = np.percentile(sim_arr, 5)
    hi = np.percentile(sim_arr, 95)
    med = np.median(sim_arr)
    inside = lo <= real_val <= hi
    results.append({'name': name, 'real': real_val, 'median': med, 'lo': lo, 'hi': hi, 'inside': inside})
    mark = '✓' if inside else '✗'
    print(f"  {name:18s} {real_val:+8.3f} {med:+10.3f} {lo:+8.3f} {hi:+8.3f} {mark:>10s}")

n_inside = sum(r['inside'] for r in results)
n_total_stats = len(results)
coverage = n_inside / n_total_stats * 100
print(f"\nCoverage: {n_inside}/{n_total_stats} statistics inside 90% posterior predictive interval ({coverage:.0f}%)")

if coverage >= 70:
    print("✓ Model adequacy: the BVAR generates data consistent with observed statistics.")
else:
    print("⚠ Some statistics fall outside the posterior predictive interval — model may be misspecified.")

# ── Figure ──
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

stat_groups = [
    ([f'mean_{i}' for i in range(K)], 'Mean', var_labels),
    ([f'std_{i}' for i in range(K)], 'Std Dev', var_labels),
    ([f'acf1_{i}' for i in range(K)], 'AR(1) autocorrelation', var_labels),
]

for row, (stat_keys, title, xlabels) in enumerate(stat_groups):
    for col, (key, xlabel) in enumerate(zip(stat_keys, xlabels)):
        ax = axes[row, col] if row < 2 else None
        if ax is None:
            continue
        sim_vals = np.array([s[key] for s in sim_stats_list if key in s])
        real_val = real_stats[key]

        ax.hist(sim_vals, bins=30, alpha=0.6, color='#2471a3', edgecolor='white', density=True)
        ax.axvline(real_val, color='#c0392b', linewidth=2.5, label=f'Real: {real_val:.3f}')
        lo = np.percentile(sim_vals, 5)
        hi = np.percentile(sim_vals, 95)
        ax.axvline(lo, color='gray', linestyle='--', linewidth=1)
        ax.axvline(hi, color='gray', linestyle='--', linewidth=1)
        ax.set_title(f'{title}: {xlabel}', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

# Use bottom row for cross-correlations
xcorr_keys = [f'xcorr_{i}_{j}' for i in range(K) for j in range(i+1, K)]
xcorr_labels = [f'{var_labels[i]} × {var_labels[j]}' for i in range(K) for j in range(i+1, K)]
for col, (key, label) in enumerate(zip(xcorr_keys[:3], xcorr_labels[:3])):
    # Reuse empty axes or skip
    pass

plt.suptitle(f'Posterior Predictive Check — Baseline BVAR(2)\n'
             f'{len(sim_stats_list)} simulations, {coverage:.0f}% of statistics inside 90% CI',
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RES_FIG, 'posterior_predictive_check.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(RES_FIG, 'posterior_predictive_check.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved posterior_predictive_check figure.")
print("Done.")
