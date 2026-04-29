"""
Build combined dataset for thesis analysis.
Merges: macro data (core + controls + extended) + sentiment scores.

Data structure follows Table 1 of the Data Section:
  Core variables:       CPI, REM expectations
  Macro controls:       FX depreciation, Blue dollar gap
  Extended controls:    Policy rate, Monetary base, EMBI+, Fiscal primary balance

Transformations:
  - Percentage variables (CPI, REM, policy rate): ln(1 + x/100)
  - FX depreciation: log difference of FX level, ×100
  - Monetary base growth: log difference, ×100
  - EMBI spread: ln(spread in bps)
  - Blue dollar gap: ratio (already computed)
  - Fiscal balance: z-score of nominal value
"""

import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MACRO = os.path.join(BASE, 'data', 'raw', 'macro')
OUTPUT = os.path.join(BASE, 'data')
os.makedirs(OUTPUT, exist_ok=True)

# ── 1. Load macro data (3 files matching Table 1) ─────────────────────────────
core = pd.read_csv(os.path.join(MACRO, 'core_variables.csv'), parse_dates=['date'])
controls = pd.read_csv(os.path.join(MACRO, 'macro_controls.csv'), parse_dates=['date'])
extended = pd.read_csv(os.path.join(MACRO, 'macro_extended.csv'), parse_dates=['date'])

# Drop output_gap if present — excluded from the analysis
controls = controls.drop(columns=['output_gap'], errors='ignore')

macro = core.merge(controls, on='date', how='outer').merge(extended, on='date', how='outer')
macro = macro.sort_values('date').reset_index(drop=True)
macro = macro[macro['date'] >= '2016-01-01'].copy()
macro['year_month'] = macro['date'].dt.to_period('M').astype(str)
print(f"Macro: {len(macro)} rows, {macro.date.min().date()} to {macro.date.max().date()}")

# ── 2. Load sentiment scores ──────────────────────────────────────────────────
sent = pd.read_csv(os.path.join(BASE, 'data', 'processed',
                                 'sentiment_all_methods_complete.csv'))
sent = sent.drop_duplicates(subset='year_month')
sent = sent.rename(columns={'embedding_sentiment': 'semantic_projection'})
print(f"Sentiment: {len(sent)} months, {sent.year_month.min()} to {sent.year_month.max()}")

# ── 3. Merge ─────────────────────────────────────────────────────────────────
df = macro.merge(sent[['year_month', 'regime', 'semantic_projection',
                        'policy_stance', 'confidence_index', 'transformer_sentiment']],
                 on='year_month', how='left')

print(f"\n=== Merged dataset: {df.shape[0]} rows × {df.shape[1]} columns ===")

# ── 4. Apply transformations ─────────────────────────────────────────────────

# Keep raw copies
for var in ['cpi_yoy', 'rem_12', 'policy_rate']:
    if var in df.columns:
        df[f'{var}_raw'] = df[var].copy()

# ln(1 + x/100) for percentage variables
for var in ['cpi_yoy', 'rem_12', 'policy_rate']:
    if var in df.columns:
        df[var] = np.log(1 + df[var] / 100)

# FX depreciation: log difference of FX level
if 'fx' in df.columns:
    df['d_fx'] = (np.log(df['fx']) - np.log(df['fx'].shift(1))) * 100

# Monetary base: log difference (%)
if 'monetary_base' in df.columns:
    df['monetary_base_log'] = np.log(df['monetary_base'])
    df['d_monetary_base'] = (df['monetary_base_log'] - df['monetary_base_log'].shift(1)) * 100

# EMBI: log of spread
if 'embi_spread_bps' in df.columns:
    df['embi_spread_raw'] = df['embi_spread_bps'].copy()
    df['ln_embi'] = np.log(df['embi_spread_bps'])

# Fiscal: z-score
if 'resultado_primario' in df.columns:
    df['resultado_primario_raw'] = df['resultado_primario'].copy()
    rp = df['resultado_primario'].dropna()
    if len(rp) > 0:
        df['fiscal_balance_z'] = (df['resultado_primario'] - rp.mean()) / rp.std()

# blue_gap: already a ratio from macro_controls.csv, no transformation needed

# ── 5. Assign regime labels if missing ───────────────────────────────────────
def assign_regime(date):
    if date < pd.Timestamp('2018-05-01'):
        return 'IT'
    elif date < pd.Timestamp('2019-09-01'):
        return 'IMF'
    elif date < pd.Timestamp('2023-12-01'):
        return 'Controls'
    else:
        return 'Milei'

if 'regime' not in df.columns or df['regime'].isna().any():
    df['regime'] = df['date'].apply(assign_regime)

# ── 6. Summary ──────────────────────────────────────────────────────────────
print("\n=== Variable Summary ===")
summary_vars = [
    ('cpi_yoy', 'CPI YoY [ln(1+x/100)]'),
    ('rem_12', 'REM 12m [ln(1+x/100)]'),
    ('d_fx', 'FX depreciation [%]'),
    ('blue_gap', 'Blue dollar gap [ratio]'),
    ('semantic_projection', 'Semantic projection [std]'),
    ('policy_stance', 'Dict: hawkish-dovish'),
    ('confidence_index', 'Dict: confidence-risk'),
    ('transformer_sentiment', 'BERT sentiment'),
    ('policy_rate', 'Policy rate [ln(1+x/100)]'),
    ('d_monetary_base', 'Mon. base growth [%]'),
    ('ln_embi', 'EMBI spread [log]'),
    ('fiscal_balance_z', 'Fiscal balance [z-score]'),
]

for var, desc in summary_vars:
    if var in df.columns:
        s = df[var].dropna()
        print(f"  {desc:35s}  N={len(s):3d}  [{s.min():.3f}, {s.max():.3f}]")
    else:
        print(f"  {desc:35s}  MISSING")

# ── 7. Save ─────────────────────────────────────────────────────────────────
output_path = os.path.join(OUTPUT, 'combined_dataset.csv')
df.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")
print(f"Final shape: {df.shape}")
