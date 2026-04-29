"""
Experiment with different reference text pairs for semantic projection.
Goal: find the axis that best predicts Δe_t (changes in inflation expectations).

Strategy:
  - Try multiple pairs of positive/negative reference texts
  - Each pair defines a different dimension of CB communication
  - Test predictive power via regression: Δe_t = α + β*Sentiment_{t-1} + controls + ε
  - Select the pair with strongest β / lowest p-value
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))

# Load corpus + embeddings
corpus = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'corpus_cleaned_v2.csv'))
corpus = corpus.drop_duplicates(subset='year_month').sort_values('year_month').reset_index(drop=True)

embeddings = np.load(os.path.join(ROOT, 'data', 'processed', 'embeddings_raw.npy'))
if embeddings.shape[0] != len(corpus):
    print(f"Mismatch: {embeddings.shape[0]} embeddings vs {len(corpus)} docs")
    exit(1)

# Load macro data for regression
df = pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)
df['d_rem'] = df['rem_12'].diff()
df['d_rem_lag1'] = df['d_rem'].shift(1)
df['d_fx_lag1'] = df['d_fx'].shift(1)
df['gap_lag1'] = df['gap'].shift(1)

print(f"Corpus: {len(corpus)} docs, Embeddings: {embeddings.shape}")
print(f"Macro: {len(df)} rows\n")

# Load model for encoding reference texts
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# ═══════════════════════════════════════════════════════════════════════
# CANDIDATE REFERENCE TEXT PAIRS
# ═══════════════════════════════════════════════════════════════════════

candidates = {}

# ── A. Original (from WS2 / script 06) ──
candidates['A_original'] = {
    'pos': """La inflación muestra una clara tendencia descendente y las expectativas se encuentran
firmemente ancladas en niveles compatibles con la meta. La política monetaria ha sido
efectiva en controlar las presiones inflacionarias. Se observa una mejora sostenida en
la confianza de los mercados financieros. Las reservas internacionales se fortalecen.""",
    'neg': """La inflación presenta riesgos significativos al alza y persiste alta incertidumbre sobre
la trayectoria futura. Las tensiones en el mercado cambiario se intensifican y afectan
las expectativas. Se observa un marcado deterioro en la confianza de los agentes económicos.
Existen fuertes presiones inflacionarias que complican el panorama monetario."""
}

# ── B. Short & focused on inflation outlook ──
candidates['B_inflation_outlook'] = {
    'pos': """La inflación muestra tendencia descendente y las expectativas se encuentran ancladas.
La política monetaria ha sido efectiva. Se observa confianza en los mercados.
Las reservas se fortalecen.""",
    'neg': """La inflación presenta riesgos al alza y persiste alta incertidumbre.
Las tensiones cambiarias se intensifican. Se observa deterioro en la confianza.
Existen fuertes presiones inflacionarias."""
}

# ── C. Forward-looking / credibility ──
candidates['C_credibility'] = {
    'pos': """El programa monetario avanza según lo previsto. La convergencia hacia la meta de
inflación se mantiene firme. Los indicadores adelantados sugieren una desaceleración
sostenida de los precios. La credibilidad de la política monetaria se ha fortalecido.
El ancla nominal opera de manera efectiva sobre las expectativas del sector privado.""",
    'neg': """El programa monetario enfrenta desafíos crecientes. La convergencia hacia la meta
se ha demorado. Los indicadores adelantados sugieren presiones persistentes sobre
los precios. La credibilidad de la política monetaria se ha debilitado.
Las expectativas del sector privado se han desanclado."""
}

# ── D. Hawkish vs dovish policy stance ──
candidates['D_policy_stance'] = {
    'pos': """El Banco Central mantiene una postura monetaria restrictiva para contener las
presiones inflacionarias. Se ha decidido mantener elevada la tasa de interés de
referencia. El sesgo de la política monetaria permanece contractivo. La prioridad
es reducir la inflación hacia niveles compatibles con la estabilidad de precios.""",
    'neg': """El Banco Central ha adoptado una postura monetaria más flexible para apoyar la
recuperación económica. Se ha reducido la tasa de interés de referencia. El sesgo
de la política monetaria es expansivo. La prioridad es estimular la actividad
económica y el empleo."""
}

# ── E. Uncertainty / stability ──
candidates['E_uncertainty'] = {
    'pos': """Las condiciones financieras permanecen estables y favorables. La volatilidad en
los mercados se ha reducido. El contexto macroeconómico es propicio para la
estabilidad de precios. Los riesgos están balanceados.""",
    'neg': """Las condiciones financieras se han deteriorado significativamente. La volatilidad
en los mercados se ha incrementado. El contexto macroeconómico presenta elevada
incertidumbre. Los riesgos están sesgados al alza."""
}

# ── F. Fiscal / external ──
candidates['F_fiscal_external'] = {
    'pos': """Las cuentas fiscales muestran una mejora sostenida. El resultado primario es
superavitario. Las reservas internacionales se incrementan. El acceso a los
mercados internacionales de crédito se ha normalizado. La deuda pública es
sostenible.""",
    'neg': """Las cuentas fiscales muestran un deterioro preocupante. El déficit fiscal se
financia con emisión monetaria. Las reservas internacionales disminuyen. El
acceso a los mercados internacionales de crédito está restringido. La
sostenibilidad de la deuda pública está en cuestión."""
}

# ── G. Expectations-focused (directly about expectations) ──
candidates['G_expectations'] = {
    'pos': """Las expectativas de inflación del sector privado se han reducido y convergen
hacia la meta establecida. Los analistas del mercado prevén una desaceleración
de la inflación en los próximos meses. Las proyecciones son consistentes con
el programa monetario.""",
    'neg': """Las expectativas de inflación del sector privado se han incrementado y se
alejan de la meta establecida. Los analistas del mercado prevén una aceleración
de la inflación en los próximos meses. Las proyecciones son inconsistentes con
el programa monetario."""
}

# ── H. Combination: credibility + expectations ──
candidates['H_credibility_expectations'] = {
    'pos': """La inflación converge hacia la meta y las expectativas están ancladas. La
política monetaria es creíble y efectiva. Los mercados confían en el programa
económico. Las condiciones están dadas para una desinflación sostenida.""",
    'neg': """La inflación se acelera y las expectativas se desanclan. La política monetaria
pierde credibilidad. Los mercados desconfían del programa económico. Las
condiciones dificultan la estabilización de precios."""
}

# ═══════════════════════════════════════════════════════════════════════
# TEST ALL CANDIDATES
# ═══════════════════════════════════════════════════════════════════════

print("=" * 90)
print(f"{'Name':30s} {'β_simple':>10s} {'p_simple':>10s} {'β_ctrl':>10s} {'p_ctrl':>10s} {'R²_ctrl':>8s}")
print("=" * 90)

best_p = 1.0
best_name = None
all_results = []

for name, refs in candidates.items():
    # Compute sentiment axis
    pos_vec = model.encode(refs['pos'])
    neg_vec = model.encode(refs['neg'])
    axis = pos_vec - neg_vec
    axis_norm = axis / np.linalg.norm(axis)

    # Project documents
    scores_raw = np.dot(embeddings, axis_norm)
    scores_std = (scores_raw - scores_raw.mean()) / scores_raw.std()

    # Map to macro df via year_month
    score_df = pd.DataFrame({
        'year_month': corpus['year_month'].values,
        'sent_score': scores_std
    })

    test_df = df.copy()
    test_df = test_df.drop(columns=['semantic_projection'], errors='ignore')
    test_df = test_df.merge(score_df, on='year_month', how='left')
    test_df['sent_lag1'] = test_df['sent_score'].shift(1)

    # Simple regression
    cols_s = ['d_rem', 'sent_lag1']
    sub_s = test_df[cols_s].dropna()
    X_s = sm.add_constant(sub_s[['sent_lag1']])
    m_s = sm.OLS(sub_s['d_rem'], X_s).fit(cov_type='HC3')
    beta_s = m_s.params['sent_lag1']
    p_s = m_s.pvalues['sent_lag1']

    # With controls
    cols_f = ['d_rem', 'sent_lag1', 'd_rem_lag1', 'd_fx_lag1', 'gap_lag1']
    sub_f = test_df[cols_f].dropna()
    X_f = sm.add_constant(sub_f[['sent_lag1', 'd_rem_lag1', 'd_fx_lag1', 'gap_lag1']])
    m_f = sm.OLS(sub_f['d_rem'], X_f).fit(cov_type='HC3')
    beta_f = m_f.params['sent_lag1']
    p_f = m_f.pvalues['sent_lag1']
    r2_f = m_f.rsquared

    stars_s = '***' if p_s < 0.01 else '** ' if p_s < 0.05 else '*  ' if p_s < 0.1 else '   '
    stars_f = '***' if p_f < 0.01 else '** ' if p_f < 0.05 else '*  ' if p_f < 0.1 else '   '

    print(f"{name:30s} {beta_s:+10.4f} {p_s:9.3f}{stars_s} {beta_f:+10.4f} {p_f:9.3f}{stars_f} {r2_f:8.3f}")

    all_results.append({
        'name': name, 'beta_s': beta_s, 'p_s': p_s,
        'beta_f': beta_f, 'p_f': p_f, 'r2_f': r2_f
    })

    if p_f < best_p:
        best_p = p_f
        best_name = name
        best_scores = scores_std.copy()
        best_refs = refs

print("\n" + "=" * 90)
print(f"BEST: {best_name} (p_ctrl = {best_p:.4f})")
print(f"\nPositive ref: {best_refs['pos'][:100]}...")
print(f"Negative ref: {best_refs['neg'][:100]}...")

# Save best scores
if best_name:
    out_df = pd.DataFrame({
        'year_month': corpus['year_month'].values,
        'semantic_projection': best_scores
    })
    out_df.to_csv(os.path.join(ROOT, 'data', 'best_semantic_projection.csv'), index=False)
    print(f"\nSaved best scores to data/best_semantic_projection.csv")
