"""
Run two BVARs:
  1. Simple: π, e, Sentiment (3 vars, diffuse prior)
  2. Baseline: π, e, Sentiment, Δfx, gap, blue_gap (6 vars, Minnesota prior)

Each produces IRFs, FEVD, and convergence diagnostics.
"""

import os
import pandas as pd
import numpy as np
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

# Data switch. The synthetic CSV produced by synthetic_data.py has the
# same column names as combined_dataset.csv, so only the DATA_PATH
# changes. Output figures are redirected to a synthetic/ subfolder to
# avoid clobbering the real results.
#   default / BVAR_DATA=real  -> analysis/data/combined_dataset.csv
#   BVAR_DATA=synthetic       -> analysis/data/processed/synthetic_combined_dataset.csv
DATA_MODE = os.environ.get('BVAR_DATA', 'real').lower()
SYNTHETIC = (DATA_MODE == 'synthetic')

if SYNTHETIC:
    DATA_PATH = os.path.join(ROOT, 'data', 'processed', 'synthetic_combined_dataset.csv')
    OUT_DIR = os.path.join(BASE, '..', 'figures', 'synthetic')
    print(f"BVAR_DATA=synthetic -> {DATA_PATH}")
else:
    DATA_PATH = os.path.join(ROOT, 'data', 'combined_dataset.csv')
    OUT_DIR = os.path.join(BASE, '..', 'figures')

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

p = 2  # lags

# Cholesky ordering: e first, then π, then Sentiment last.
# The BCRA report for month t is published in early month t+1 (verified from
# statistical closure dates), so it CANNOT affect month-t expectations or prices
# contemporaneously. Placing Sentiment last is the conservative choice: all of
# communication's influence operates through lagged coefficients, not through
# the contemporaneous Cholesky structure.
specs = {
    'simple': {
        'vars': ['rem_12', 'cpi_yoy', 'semantic_projection'],
        'labels': [r'$e_t$', r'$\pi_t$', 'Sentiment'],
        'prior': 'diffuse',
    },
    'baseline': {
        'vars': ['rem_12', 'cpi_yoy', 'policy_rate', 'blue_gap', 'd_monetary_base', 'd_fx', 'fiscal_balance_z', 'semantic_projection'],
       'labels': [r'$e_t$', r'$\pi_t$', 'Rate', 'Blue Gap', r'$\Delta mb$', r'$\Delta fx$', 'Fiscal', 'Sentiment'],
        'prior': 'minnesota',
    },
    'robustness': {
        'vars': ['cpi_yoy', 'rem_12', 'semantic_projection'],
        'labels': [r'$\pi_t$', r'$e_t$', 'Sentiment'],
        'prior': 'diffuse',
    },
}


def run_bvar(Y_full, var_labels, spec_name, prior_type, p=2, draws=3000, tune=1500):
    T, K = Y_full.shape
    Y = Y_full[p:]
    T_eff = Y.shape[0]

    X = np.ones((T_eff, 1))
    for lag in range(1, p + 1):
        X = np.hstack([X, Y_full[p - lag:T - lag]])
    M = X.shape[1]

    # AR(1) residual variances (used for both prior types as scaling)
    sigma_i = np.zeros(K)
    for i in range(K):
        y_i = Y_full[1:, i]
        x_i = np.column_stack([np.ones(len(y_i)), Y_full[:-1, i]])
        b_i = np.linalg.lstsq(x_i, y_i, rcond=None)[0]
        sigma_i[i] = max(np.var(y_i - x_i @ b_i), 1e-10)

    # Build prior
    B_prior_mean = np.zeros((M, K))
    B_prior_std = np.zeros((M, K))

    if prior_type == 'diffuse':
        # Weakly informative: wide priors, still centred on random walk
        for i in range(K):
            B_prior_mean[0, i] = 0.0
            B_prior_std[0, i] = 10.0
            for lag in range(1, p + 1):
                for j in range(K):
                    col_idx = 1 + (lag - 1) * K + j
                    if i == j and lag == 1:
                        B_prior_mean[col_idx, i] = 1.0
                    # Wide std: let data determine everything
                    B_prior_std[col_idx, i] = 2.0 * np.sqrt(sigma_i[i] / max(sigma_i[j], 1e-10))

    elif prior_type == 'minnesota':
        lambda1, lambda2, lambda3 = 0.1, 0.5, 1.0
        for i in range(K):
            B_prior_mean[0, i] = 0.0
            B_prior_std[0, i] = 10.0
            for lag in range(1, p + 1):
                for j in range(K):
                    col_idx = 1 + (lag - 1) * K + j
                    if i == j and lag == 1:
                        B_prior_mean[col_idx, i] = 1.0
                    if i == j:
                        B_prior_std[col_idx, i] = lambda1 / (lag ** lambda3)
                    else:
                        B_prior_std[col_idx, i] = (lambda1 * lambda2 / (lag ** lambda3)) * np.sqrt(sigma_i[i] / sigma_i[j])

    # PyMC model
    with pm.Model() as model:
        B = pm.Normal('B', mu=B_prior_mean, sigma=B_prior_std, shape=(M, K))
        chol, corr, stds = pm.LKJCholeskyCov(
            'chol_cov', n=K, eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=np.sqrt(sigma_i) * 3),
            compute_corr=True)
        mu = pt.dot(X, B)
        obs = pm.MvNormal('obs', mu=mu, chol=chol, observed=Y, shape=(T_eff, K))

    with model:
        trace = pm.sample(draws=draws, tune=tune, chains=2, cores=1,
                          target_accept=0.9, random_seed=42,
                          progressbar=True, return_inferencedata=True)

    # Diagnostics
    summary = az.summary(trace, var_names=['B'], filter_vars='like')
    rhat = summary['r_hat'].max()
    ess = summary['ess_bulk'].min()
    print(f"  [{spec_name}] R-hat max: {rhat:.3f}, ESS min: {ess:.0f}")

    # Extract draws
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

    # IRFs
    horizon = 24
    n_irf = min(n_total, 3000)
    idx_sample = np.random.choice(n_total, n_irf, replace=False)
    irfs = np.zeros((n_irf, K, K, horizon))

    for i_draw, d in enumerate(idx_sample):
        try:
            P = np.linalg.cholesky(Sigma_flat[d])
            A = [B_post[d, 1 + lag * K:1 + (lag + 1) * K, :].T for lag in range(p)]
            Phi = np.zeros((horizon, K, K))
            Phi[0] = P
            for h in range(1, horizon):
                for lag in range(min(h, p)):
                    Phi[h] += A[lag] @ Phi[h - 1 - lag]
            irfs[i_draw] = Phi.transpose(1, 2, 0)
        except np.linalg.LinAlgError:
            irfs[i_draw] = np.nan

    valid = ~np.isnan(irfs[:, 0, 0, 0])
    irfs = irfs[valid]
    print(f"  [{spec_name}] Valid IRF draws: {irfs.shape[0]}/{n_irf}")

    # FEVD
    fevd = np.zeros((irfs.shape[0], K, K, horizon))
    for d in range(irfs.shape[0]):
        for h in range(horizon):
            cum_sq = sum(irfs[d, :, :, s] ** 2 for s in range(h + 1))
            total = cum_sq.sum(axis=1, keepdims=True)
            total[total == 0] = 1
            fevd[d, :, :, h] = cum_sq / total

    return irfs, fevd, var_labels, rhat, ess


# ═══════════════════════════════════════════════════════════════════════
# RUN BOTH
# ═══════════════════════════════════════════════════════════════════════
results = {}
for spec_name, spec in specs.items():
    print(f"\n{'='*60}")
    print(f"BVAR: {spec_name.upper()} ({len(spec['vars'])} vars, {spec['prior']} prior)")
    print(f"{'='*60}")

    bvar_df = df[['date'] + spec['vars']].dropna().reset_index(drop=True)
    Y = bvar_df[spec['vars']].values
    T = Y.shape[0]
    print(f"  T={T}, K={Y.shape[1]}, params={Y.shape[1]*(1+Y.shape[1]*p)}")

    irfs, fevd, labels, rhat, ess = run_bvar(
        Y, spec['labels'], spec_name, spec['prior'], p=p, draws=3000, tune=1500)

    results[spec_name] = {
        'irfs': irfs, 'fevd': fevd, 'labels': labels,
        'vars': spec['vars'], 'T': T, 'prior': spec['prior'],
        'rhat': rhat, 'ess': ess
    }


# ═══════════════════════════════════════════════════════════════════════
# PLOTS: IRFs
# ═══════════════════════════════════════════════════════════════════════

# For the simple model: show all 3x3 = 9 IRFs (it's only 3 vars)
# For the baseline: show the 4 key IRFs as before

# Simple: 3x3 grid
irfs_s = results['simple']['irfs']
labels_s = results['simple']['labels']
K_s = len(labels_s)
horizon = irfs_s.shape[-1]

med = np.median(irfs_s, axis=0)
lo68 = np.percentile(irfs_s, 16, axis=0)
hi68 = np.percentile(irfs_s, 84, axis=0)
lo90 = np.percentile(irfs_s, 5, axis=0)
hi90 = np.percentile(irfs_s, 95, axis=0)

fig, axes = plt.subplots(K_s, K_s, figsize=(12, 10))
h = np.arange(horizon)

# Transmission-chain panels (simple ordering e_t=0, pi_t=1, Sentiment=2):
#   (resp=0, shock=2)  Sentiment -> e            first link
#   (resp=1, shock=0)  e         -> pi           second link
#   (resp=1, shock=2)  Sentiment -> pi           indirect (chain composition)
TRANSMISSION_PANELS = {(0, 2), (1, 0), (1, 2)}

for resp in range(K_s):
    for shock in range(K_s):
        ax = axes[resp, shock]
        is_main = (resp, shock) in TRANSMISSION_PANELS
        # Shade non-transmission panels so the eye lands on the red-bordered ones
        band_alpha_90, band_alpha_68 = (0.15, 0.3) if is_main else (0.08, 0.15)
        line_color = '#0b2545' if is_main else '#7f8c8d'
        line_width = 2.0 if is_main else 1.2
        ax.fill_between(h, lo90[resp, shock], hi90[resp, shock],
                        alpha=band_alpha_90, color='#2471a3')
        ax.fill_between(h, lo68[resp, shock], hi68[resp, shock],
                        alpha=band_alpha_68, color='#2471a3')
        ax.plot(h, med[resp, shock], color=line_color, linewidth=line_width)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
        ax.grid(alpha=0.3)
        if resp == 0:
            ax.set_title(f'Shock: {labels_s[shock]}', fontsize=10, fontweight='bold')
        if shock == 0:
            ax.set_ylabel(f'Resp: {labels_s[resp]}', fontsize=9)
        if resp == K_s - 1:
            ax.set_xlabel('Months', fontsize=9)
        # Highlight transmission-chain panels
        if is_main:
            for spine in ax.spines.values():
                spine.set_edgecolor('#c0392b')
                spine.set_linewidth(2.2)
        else:
            ax.set_facecolor('#f4f4f4')

prior_label = 'diffuse prior'
plt.suptitle(f'Simple BVAR({p}) — All IRFs (3 variables, {prior_label})\n'
             f'Median + 68%/90% credible intervals',
             fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_simple.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_simple.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Saved bvar_irfs_simple.")

# Baseline: 4 key IRFs (2x2 layout, as before the Figure-7 change)
# Baseline ordering: 0=e_t, 1=π_t, 2=Sentiment (simple) or 7=Sentiment (controls)
shock_resp_simple = [
    (2, 0, 'Sentiment → Expectations'),
    (0, 1, 'Expectations → Inflation'),
    (2, 1, 'Sentiment → Inflation'),
    (1, 0, 'Inflation → Expectations'),
]
shock_resp_controls = [
    (7, 0, 'Sentiment → Expectations'),
    (0, 1, 'Expectations → Inflation'),
    (7, 1, 'Sentiment → Inflation'),
    (1, 0, 'Inflation → Expectations'),
]

irfs_b = results['baseline']['irfs']
labels_b = results['baseline']['labels']
med = np.median(irfs_b, axis=0)
lo68 = np.percentile(irfs_b, 16, axis=0)
hi68 = np.percentile(irfs_b, 84, axis=0)
lo90 = np.percentile(irfs_b, 5, axis=0)
hi90 = np.percentile(irfs_b, 95, axis=0)

sr = shock_resp_controls if len(labels_b) > 3 else shock_resp_simple

# Transmission-chain panels in this 2x2 layout (by panel title):
TRANSMISSION_TITLES = {
    'Sentiment → Expectations',
    'Expectations → Inflation',
    'Sentiment → Inflation',
}

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for idx, (shock, resp, title) in enumerate(sr):
    ax = axes[idx]
    is_main = title in TRANSMISSION_TITLES
    band_alpha_90, band_alpha_68 = (0.15, 0.3) if is_main else (0.08, 0.15)
    line_color = '#0b2545' if is_main else '#7f8c8d'
    line_width = 2.0 if is_main else 1.2
    ax.fill_between(h, lo90[resp, shock], hi90[resp, shock],
                    alpha=band_alpha_90, color='#2471a3')
    ax.fill_between(h, lo68[resp, shock], hi68[resp, shock],
                    alpha=band_alpha_68, color='#2471a3')
    ax.plot(h, med[resp, shock], color=line_color, linewidth=line_width)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Months')
    ax.set_ylabel(f'Response of {labels_b[resp]}')
    ax.grid(alpha=0.3)
    if is_main:
        for spine in ax.spines.values():
            spine.set_edgecolor('#c0392b')
            spine.set_linewidth(2.2)
    else:
        ax.set_facecolor('#f4f4f4')

plt.suptitle(f'Baseline BVAR({p}) — Key IRFs (8 variables, Minnesota prior)\n'
             f'Median + 68%/90% credible intervals', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_baseline.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_baseline.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Saved bvar_irfs_baseline.")

# Robustness: 3x3 grid (ordering: π, e, Sentiment)  --- matches Figure 3 styling
# Transmission-chain panels (ordering: 0=π, 1=e, 2=Sentiment):
#   (resp=1, shock=2)  Sentiment -> e            first link
#   (resp=0, shock=1)  e         -> pi           second link
#   (resp=0, shock=2)  Sentiment -> pi           indirect (chain composition)
TRANSMISSION_PANELS_R = {(1, 2), (0, 1), (0, 2)}

if 'robustness' in results:
    irfs_r = results['robustness']['irfs']
    labels_r = results['robustness']['labels']
    K_r = len(labels_r)

    med_r = np.median(irfs_r, axis=0)
    lo68_r = np.percentile(irfs_r, 16, axis=0)
    hi68_r = np.percentile(irfs_r, 84, axis=0)
    lo90_r = np.percentile(irfs_r, 5, axis=0)
    hi90_r = np.percentile(irfs_r, 95, axis=0)

    fig, axes = plt.subplots(K_r, K_r, figsize=(12, 10))
    for resp in range(K_r):
        for shock in range(K_r):
            ax = axes[resp, shock]
            is_main = (resp, shock) in TRANSMISSION_PANELS_R
            band_alpha_90, band_alpha_68 = (0.15, 0.3) if is_main else (0.08, 0.15)
            line_color = '#0b2545' if is_main else '#7f8c8d'
            line_width = 2.0 if is_main else 1.2
            ax.fill_between(h, lo90_r[resp, shock], hi90_r[resp, shock],
                            alpha=band_alpha_90, color='#2471a3')
            ax.fill_between(h, lo68_r[resp, shock], hi68_r[resp, shock],
                            alpha=band_alpha_68, color='#2471a3')
            ax.plot(h, med_r[resp, shock], color=line_color, linewidth=line_width)
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
            ax.grid(alpha=0.3)
            if resp == 0:
                ax.set_title(f'Shock: {labels_r[shock]}', fontsize=10, fontweight='bold')
            if shock == 0:
                ax.set_ylabel(f'Resp: {labels_r[resp]}', fontsize=9)
            if resp == K_r - 1:
                ax.set_xlabel('Months', fontsize=9)
            if is_main:
                for spine in ax.spines.values():
                    spine.set_edgecolor('#c0392b')
                    spine.set_linewidth(2.2)
            else:
                ax.set_facecolor('#f4f4f4')

    plt.suptitle(f'Robustness: BVAR({p}) — Alternative Cholesky ordering ($\\pi_t$, $e_t$, Sentiment)\n'
                 f'Diffuse prior, median + 68%/90% credible intervals', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_robustness.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'bvar_irfs_robustness.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved bvar_irfs_robustness.")

# ═══════════════════════════════════════════════════════════════════════
# PLOTS: FEVD
# ═══════════════════════════════════════════════════════════════════════
colors_3 = ['#0b2545', '#2471a3', '#85c1e9']
colors_6 = ['#0b2545', '#2471a3', '#85c1e9', '#f39c12', '#e74c3c', '#2ecc71']
colors_8 = ['#0b2545', '#2471a3', '#85c1e9', '#8e44ad', '#2ecc71', '#34495e', '#f39c12', '#95a5a6']
horizons = ['1m', '6m', '12m', '24m']
h_idx = [0, 5, 11, 23]

# FEVD target indices per spec: {spec_name: (inflation_idx, expectations_idx)}
fevd_targets = {
    'simple': (1, 0),       # 0=e, 1=π, 2=Sent
    'baseline': (1, 0),     # 0=e, 1=π, 2-6=controls, 7=Sent
    'robustness': (0, 1),   # 0=π, 1=e, 2=Sent
}

color_map = {'simple': colors_3, 'baseline': colors_8, 'robustness': colors_3}
for spec_name, colors in color_map.items():
    if spec_name not in results:
        continue
    fevd = results[spec_name]['fevd']
    labels = results[spec_name]['labels']
    K = len(labels)
    fevd_med = np.median(fevd, axis=0)
    pi_idx, e_idx = fevd_targets[spec_name]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax_idx, (target, target_name) in enumerate([(pi_idx, 'Inflation'), (e_idx, 'Expectations')]):
        ax = axes[ax_idx]
        bottom = np.zeros(len(horizons))
        for j in range(K):
            vals = [fevd_med[target, j, hi] for hi in h_idx]
            ax.bar(horizons, vals, bottom=bottom, color=colors[j],
                   label=labels[j], edgecolor='white', linewidth=0.5)
            bottom += np.array(vals)
        ax.set_ylabel('Share of forecast error variance')
        ax.set_xlabel('Forecast horizon')
        ax.set_title(f'FEVD: {target_name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)

    prior_label = results[spec_name]['prior']
    plt.suptitle(f'FEVD — {spec_name.title()} ({K} vars, {prior_label} prior)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'bvar_fevd_{spec_name}.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, f'bvar_fevd_{spec_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved bvar_fevd_{spec_name}.")


# ═══════════════════════════════════════════════════════════════════════
# PRINT FEVD TABLES
# ═══════════════════════════════════════════════════════════════════════
for spec_name in ['simple', 'baseline']:
    fevd = results[spec_name]['fevd']
    labels = results[spec_name]['labels']
    K = len(labels)
    fevd_med = np.median(fevd, axis=0)

    pi_idx, e_idx = fevd_targets.get(spec_name, (1, 0))
    for target, target_name in [(pi_idx, 'Inflation'), (e_idx, 'Expectations')]:
        print(f"\n=== FEVD {target_name} — {spec_name.upper()} ===")
        print(f"{'Horizon':>8s}", end='')
        for j in range(K):
            print(f"  {labels[j]:>10s}", end='')
        print()
        for hi in h_idx:
            print(f"  {hi+1:4d}m  ", end='')
            for j in range(K):
                print(f"  {fevd_med[target, j, hi]:10.3f}", end='')
            print()

print("\nDone.")
