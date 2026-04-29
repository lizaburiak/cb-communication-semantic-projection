# Spec-to-Code Map

For each item in `methodology_spec.md`, the exact code location, status, and any issues.

---

## A. Data Preparation

| Spec | File | Lines | Status |
|------|------|-------|--------|
| **A1.1** 120 reports, Jan 2016 – Dec 2025 | `00a_clean_text.py` | reads `data/raw/bcra_reports/*.txt` | ✓ Match |
| **A1.2** Text cleaned: numbers, tables, headers, boilerplate | `00a_clean_text.py` | `clean_bcra_text()` L24-89 | ✓ Match |
| **A1.3** Cleaning specifics (digits>letters, 20-char, 30-char sentence) | `00a_clean_text.py` | L50-58 (digits>letters), L57 (20 chars), L86 (30 chars sentence) | ✓ Match |
| **A2.1** CPI: `ln(1+x/100)` | `build_combined_dataset.py` | L65-66 | ✓ Match |
| **A2.2** REM: `ln(1+x/100)` | `build_combined_dataset.py` | L65-66 | ✓ Match |
| **A2.3** Policy rate: `ln(1+x/100)` | `build_combined_dataset.py` | L65-66 | ✓ Match |
| **A2.4** FX: `Δln(FX)×100` | `build_combined_dataset.py` | L69-70 | ✓ Match: `(np.log(df['fx']) - np.log(df['fx'].shift(1))) * 100` |
| **A2.5** Mon base: `Δln(MB)×100` | `build_combined_dataset.py` | L74-75 | ✓ Match |
| **A2.6** Blue gap: `Blue/Official - 1` | `00c_build_macro_from_raw.py` | L200 | ✓ Match |
| **A2.7** Fiscal: z-score | `build_combined_dataset.py` | L87 | ✓ Match: `(x - mean) / std` |
| **A2.8** Daily→monthly: end-of-month | `00c_build_macro_from_raw.py` | L97 (FX), L197 (blue), L208 (EMBI) — all use `.groupby('ym').last()` | ✓ Match |
| **A2.9** Output gap: EXCLUDED | `build_combined_dataset.py` | L37: `controls.drop(columns=['output_gap'])` | ✓ Removed |
| **A3.1** IT: before 2018-05-01 | `build_combined_dataset.py` L92 | ✓ Match |
| **A3.2** IMF: 2018-05-01 to 2019-09-01 | `build_combined_dataset.py` L94 | ✓ Match |
| **A3.3** Controls: 2019-09-01 to 2023-12-01 | `build_combined_dataset.py` L96 | ✓ Match |
| **A3.4** Milei: 2023-12-01 onward | `build_combined_dataset.py` L97 | ✓ Match |
| **A4.1** Merge macro + sentiment on year_month | `build_combined_dataset.py` L48-52 | ✓ Match |
| **A4.2** 120 rows after merge | `build_combined_dataset.py` output | ⚠ **MISMATCH**: produces 124 rows (goes to Apr 2026 due to daily data extending further). Sentiment is NA for months beyond Dec 2025. Non-critical — the BVAR drops NAs. |

---

## B. Sentiment Measurement

| Spec | File | Lines | Status |
|------|------|-------|--------|
| **B1.1** Hawk-Dove: (hawk−dove)/total×1000 | `00_compute_all_sentiment.py` | L108-109: `corpus['policy_stance'] = corpus['hawkish'] - corpus['dovish']`; L104: `h / total_words * 1000` | ✓ Match |
| **B1.2** Conf-Risk: (conf−risk)/total×1000 | `00_compute_all_sentiment.py` | L109 | ✓ Match |
| **B1.3** Word boundary regex | `00_compute_all_sentiment.py` | L101: `r'\b' + re.escape(kw) + r'\b'` | ✓ Match |
| **B2.1** Model: beto-sentiment-analysis | `00_compute_all_sentiment.py` | L135: `"finiteautomata/beto-sentiment-analysis"` | ✓ Match |
| **B2.2** Chunks ~400 words | `00_compute_all_sentiment.py` | L146: `chunk_text(text, max_words=400)` | ✓ Match |
| **B2.3** POS→+score, NEG→-score, NEU→0 | `00_compute_all_sentiment.py` | L164-171 | ✓ Match |
| **B2.4** Aggregate: weighted by confidence | `00_compute_all_sentiment.py` | L174: `np.mean(scores)` | ⚠ **IMPLICIT**: The score IS the confidence (±softmax prob), so mean of scores = confidence-weighted mean. Functionally correct but the thesis wording could be clearer. |
| **B3.1** Model: paraphrase-multilingual-MiniLM-L12-v2 | `00_compute_all_sentiment.py` | L227 | ✓ Match |
| **B3.2** 384 dimensions | Inherent to the model | ✓ (verified: embeddings shape is (120, 384)) |
| **B3.3** Hawkish reference text | `00_compute_all_sentiment.py` | L213-218 | ✓ **NOW MATCHES** methods section (policy stance axis) |
| **B3.4** Dovish reference text | `00_compute_all_sentiment.py` | L221-224 | ✓ **NOW MATCHES** |
| **B3.5** Axis: unit-normalised difference | `00_compute_all_sentiment.py` | L230-231 | ✓ Match: `axis / np.linalg.norm(axis)` |
| **B3.6** Score: dot product | `00_compute_all_sentiment.py` | L233 | ✓ Match: `np.dot(embeddings, axis_norm)` |
| **B3.7** Standardised mean=0, std=1 | `00_compute_all_sentiment.py` | L234 | ✓ Match: `(x - mean) / std` |
| **B4.1** Dep var: Δe_t = first diff of log expectations | `02_method_comparison.py` | L41: `df['d_rem'] = df['rem_12'].diff()` | ✓ Match |
| **B4.2** Simple spec: sentiment only | `02_method_comparison.py` | L66-68 | ✓ Match |
| **B4.3** Full spec: + lagged Δe + controls | `02_method_comparison.py` | L72-77 | ✓ Match |
| **B4.4** Controls: 5 macro, all lagged | `02_method_comparison.py` | L44-49 | ✓ Match |
| **B4.5** HC3 robust SE | `02_method_comparison.py` | L68, L77: `cov_type='HC3'` | ✓ Match |
| **B4.6** Run for each of 4 measures | `02_method_comparison.py` | L53-58 loop | ✓ Match |

---

## C. Bayesian VAR

| Spec | File | Lines | Status |
|------|------|-------|--------|
| **C1.1** p=2 lags | `05_run_both_bvars.py` | L30: `p = 2` | ✓ Match |
| **C1.2** Baseline K=3: (e, π, Sent) | `05_run_both_bvars.py` | L39-42: `['rem_12', 'cpi_yoy', 'semantic_projection']` | ✓ Match (Sent last) |
| **C1.3** Controls K=8: (e, π, controls, Sent) | `05_run_both_bvars.py` | L44-47: Sent at index 7 (last) | ✓ Match |
| **C1.4** M = 1+2K regressors | `05_run_both_bvars.py` | L63-65 | ✓ Match |
| **C2.1** Prior mean: 1 on own first lag | `05_run_both_bvars.py` | L88 | ✓ Match |
| **C2.2** Prior std ≈ 2.0 × √(σ_i²/σ_j²) | `05_run_both_bvars.py` | L90 | ✓ Match |
| **C2.3** Lag decay: 1/ℓ | `05_run_both_bvars.py` | L90: `2.0 * np.sqrt(...)` (no lag in diffuse) | ⚠ **MISMATCH**: Thesis Eq. (5) says `(2.0/ℓ)²` with lag decay. Code line 90 does NOT divide by lag. The `for lag in range(1, p+1)` loop runs but `B_prior_std` is set the same regardless of lag. Need to verify. |
| **C3.1** Minnesota mean: same as C2.1 | `05_run_both_bvars.py` | L101 | ✓ Match |
| **C3.2** Own-lag variance: (λ₁/ℓ^λ₃)² | `05_run_both_bvars.py` | L103 | ✓ Match: `lambda1 / (lag ** lambda3)` |
| **C3.3** Cross-lag variance: (λ₁λ₂/ℓ^λ₃)² × σ²ratio | `05_run_both_bvars.py` | L105 | ✓ Match |
| **C3.4** λ₁=0.1, λ₂=0.5, λ₃=1 | `05_run_both_bvars.py` | L93 | ✓ Match |
| **C4.1** Σ = diag(s) R diag(s) | `05_run_both_bvars.py` | L110-112: `LKJCholeskyCov` | ✓ Match (PyMC does this decomposition internally) |
| **C4.2** s_i ~ HalfNormal | `05_run_both_bvars.py` | L112: `sd_dist=pm.HalfNormal.dist(sigma=...)` | ✓ Match |
| **C4.3** R ~ LKJ(η=2) | `05_run_both_bvars.py` | L111: `eta=2.0` | ✓ Match |
| **C4.4** Both specs use this prior | Both 'diffuse' and 'minnesota' branches use same LKJCholeskyCov | ✓ Match |
| **C5.1** NUTS via PyMC | `05_run_both_bvars.py` | L117-119 | ✓ Match |
| **C5.2** 3,000 draws | `05_run_both_bvars.py` | L57: `draws=3000` | ✓ Match |
| **C5.3** 1,500 tuning | `05_run_both_bvars.py` | L57: `tune=1500` | ✓ Match |
| **C5.4** 2 chains | `05_run_both_bvars.py` | L118: `chains=2` | ✓ Match |
| **C5.5** target_accept=0.9 | `05_run_both_bvars.py` | L119 | ✓ Match |
| **C5.6** random_seed=42 | `05_run_both_bvars.py` | L119 | ✓ (not in thesis — minor) |
| **C6.1** Baseline ordering: e, π, Sent | `05_run_both_bvars.py` | L39-40 | ✓ Match |
| **C6.2** Controls ordering: e, π, controls, Sent last | `05_run_both_bvars.py` | L44-46 | ✓ Match |
| **C6.3** Robustness: π, e, Sent | `05_run_both_bvars.py` | L49-52 | ✓ Match |
| **C6.4** IRF recursion: Φ₀=P, Φ_h=ΣAΦ | `05_run_both_bvars.py` | L155-161 | ✓ Match |
| **C6.5** Horizon: 24 months | `05_run_both_bvars.py` | L148: `horizon = 24` | ✓ Match |
| **C6.6** Percentiles: 5/16/50/84/95 | Plotting code L219-225 (simple), L264 (baseline) | ✓ Match |
| **C7.1** FEVD formula | `05_run_both_bvars.py` | L170-177 | ✓ Match |
| **C7.2** Posterior median | FEVD plotting code | ✓ Match |

---

## D. Robustness

| Spec | File | Lines | Status |
|------|------|-------|--------|
| **D1.1** First differences Δe, Δπ; communication in levels | `03_granger_and_robustness.py` | L33-34 (diff), L37 (sem in levels) | ✓ Match |
| **D1.2** Lags 1-6 | `03_granger_and_robustness.py` | L68: `for lag in range(1, 7)` | ✓ Match |
| **D1.3** Two specs: bivariate + controls | `03_granger_and_robustness.py` | L59-62 | ✓ Match |
| **D1.4** F-test | `03_granger_and_robustness.py` | L71: `kind='f'` | ✓ Match |
| **D1.5** Both directions in same VAR | `03_granger_and_robustness.py` | L71-72: `fwd` and `rev` from same `m` | ✓ Match |
| **D2.1** Forecast error: π_{t+12} - F_t | `03_granger_and_robustness.py` | L113 | ✓ Match |
| **D2.2** Forecast revision: F_t - F_{t-1} | `03_granger_and_robustness.py` | L114 | ✓ Match |
| **D2.3** F_t = rem_12 (log-transformed) | `03_granger_and_robustness.py` | L111: `df['forecast_t'] = df['rem_12']` | ✓ Match |
| **D2.4** π_{t+12} = cpi_yoy shifted -12 | `03_granger_and_robustness.py` | L110: `df['cpi_yoy'].shift(-12)` | ✓ Match |
| **D2.5** Regression: error on revision | `03_granger_and_robustness.py` | L119-120 | ✓ Match |
| **D2.6** HC3 | `03_granger_and_robustness.py` | L120: `cov_type='HC3'` | ✓ Match |
| **D3.1** Comm→E by regime with controls | `03_granger_and_robustness.py` | L179-221 | ✓ Match |
| **D3.2** E→π by regime: Δπ = α + γΔe_{t-1} | `03_granger_and_robustness.py` | L238-258 | ✓ Match |
| **D3.3** HC3 | `03_granger_and_robustness.py` | L204, L252: `cov_type='HC3'` | ✓ Match |
| **D3.4** Regime dates consistent | `03_granger_and_robustness.py` | uses `df['regime']` from combined_dataset (same assign_regime function) | ✓ Match |

---

## Issues Found

### MISMATCH (suspected)

1. **C2.3 — Diffuse prior lag decay**: Thesis Eq. (5) says `Var = (2.0/ℓ)²` but the code (`05_run_both_bvars.py` L90) computes `B_prior_std[col_idx, i] = 2.0 * np.sqrt(sigma_i[i] / max(sigma_i[j], 1e-10))` **without dividing by lag**. The `for lag` loop runs but the same formula is used at both lags. This means the diffuse prior does NOT decay with lag distance, contrary to the thesis equation.

### ORPHAN code (not in thesis)

1. `00b_optimize_semantic_projection.py` — tests 8 reference text pairs. Not described in methods (and shouldn't be — it's a selection step, not part of the final methodology). Acceptable orphan.

### MISSING

1. No code produces posterior predictive checks (mentioned as desirable in audit but not in thesis methods — so not a spec violation).
2. The data section mentions EMBI and output gap as "excluded" but the code in `00c_build_macro_from_raw.py` still parses the EMAE Excel even though it's not used in `macro_controls.csv`. Harmless but messy.

### A4.2 — 124 rows vs 120

The combined dataset has 124 rows (Jan 2016 – Apr 2026) because the daily data (FX, EMBI, blue dollar) extends to 2026. The thesis says "January 2016 to October 2025." The extra rows have NA for most variables and are dropped by the BVAR (which calls `.dropna()`), so this doesn't affect results. But `build_combined_dataset.py` should filter to ≤ Dec 2025 for cleanliness.
