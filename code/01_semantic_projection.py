"""
3.1 Measuring Communication Tone — Semantic Projection
Constructs three sentiment measures from BCRA monthly reports and compares them.

Inputs:
  - baseline_model/evaluating_credibility/output/sentiment_all_methods_complete.csv
  - analysis/data/combined_dataset.csv

Outputs:
  - methods/figures/sentiment_by_regime.pdf
  - methods/figures/method_comparison.pdf
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
FIG_DIR = os.path.join(BASE, '..', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Load data
df = pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])
sent = pd.read_csv(os.path.join(ROOT, 'data', 'processed',
                                 'sentiment_all_methods_complete.csv'))
sent = sent.drop_duplicates(subset='year_month')

# Merge
df = df.merge(sent[['year_month', 'embedding_sentiment', 'policy_stance',
                      'confidence_index', 'transformer_sentiment']].rename(
    columns={'embedding_sentiment': 'sem_proj',
             'policy_stance': 'hawk_dove',
             'confidence_index': 'conf_risk',
             'transformer_sentiment': 'bert_sent'}),
    on='year_month', how='left')

# ── Figure 1: Sentiment measures by regime ──
regime_order = ['IT', 'IMF', 'Controls', 'Milei']
regime_colors = {'IT': '#3498db', 'IMF': '#e74c3c', 'Controls': '#f39c12', 'Milei': '#2ecc71'}

measures = ['hawk_dove', 'conf_risk', 'bert_sent', 'sem_proj']
measure_labels = ['Dict: Hawkish-Dovish', 'Dict: Confidence-Risk',
                  'BERT Sentiment', 'Semantic Projection']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for idx, (var, label) in enumerate(zip(measures, measure_labels)):
    ax = axes[idx]
    sub = df.dropna(subset=[var])
    means = sub.groupby('regime')[var].mean().reindex(regime_order)
    sds = sub.groupby('regime')[var].std().reindex(regime_order)
    colors = [regime_colors[r] for r in regime_order]
    bars = ax.bar(regime_order, means, yerr=sds, capsize=5, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean score')
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Sentiment Measures by Monetary Regime', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'sentiment_by_regime.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'sentiment_by_regime.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Saved sentiment_by_regime figure.")

# ── Figure 2: Time series of all measures ──
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

for idx, (var, label) in enumerate(zip(measures, measure_labels)):
    ax = axes[idx]
    sub = df.dropna(subset=[var])
    ax.plot(sub['date'], sub[var], color='#1a5276', linewidth=1)
    ax.set_ylabel(label, fontsize=9)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    # Shade regimes
    for regime, color in regime_colors.items():
        regime_data = sub[sub['regime'] == regime]
        if len(regime_data) > 0:
            ax.axvspan(regime_data['date'].min(), regime_data['date'].max(),
                      alpha=0.1, color=color)
    ax.grid(alpha=0.3)

plt.xlabel('Date')
plt.suptitle('Communication Tone Measures Over Time', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'sentiment_timeseries.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIG_DIR, 'sentiment_timeseries.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Saved sentiment_timeseries figure.")

# ── Table: Regime means ──
print("\n=== Sentiment Measures by Regime (Table 3 in WS2) ===")
for var, label in zip(measures, measure_labels):
    sub = df.dropna(subset=[var])
    print(f"\n{label}:")
    for regime in regime_order:
        r = sub[sub.regime == regime][var]
        print(f"  {regime:10s}  mean={r.mean():+.3f}  sd={r.std():.3f}  N={len(r)}")
