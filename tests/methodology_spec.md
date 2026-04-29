# Methodology Specification

Extracted from `methods_section.tex` and `data_section.tex`. Each item is a verifiable claim about what the code should do.

---

## A. Data Preparation

### A1. Corpus construction
- **A1.1** 120 BCRA monthly reports ("Informe Monetario Mensual"), January 2016 – December 2025.
- **A1.2** Text extracted from PDF, then cleaned: remove numbers, tables, headers, boilerplate. Retain only narrative content.
- **A1.3** Cleaning specifics (from code inspection): lines with more digits than letters are dropped; lines under 20 chars dropped; standalone numbers removed; sentences under 30 chars dropped.

### A2. Variable transformations
- **A2.1** CPI inflation: `ln(1 + x/100)` where x is YoY percentage.
- **A2.2** REM expectations: `ln(1 + x/100)` where x is YoY percentage.
- **A2.3** Policy rate: `ln(1 + x/100)` where x is annual nominal percentage.
- **A2.4** FX depreciation: `Δln(FX_t) × 100` — log-difference of peso/dollar level, in percent.
- **A2.5** Monetary base growth: `Δln(MB_t) × 100` — log-difference of level, in percent.
- **A2.6** Blue dollar gap: `Blue_venta / Official_venta - 1` — ratio minus one.
- **A2.7** Fiscal primary balance: z-score (demeaned, divided by standard deviation).
- **A2.8** Daily series (FX, EMBI, blue dollar) converted to monthly using **end-of-month** values.
- **A2.9** Output gap (EMAE): HP filter with λ = 129,600. [AMBIGUITY: Output gap appears in data section table but was excluded from the BVAR. The code in `build_combined_dataset.py` may or may not compute it. Need to verify if it's still computed but just not used, or removed entirely.]

### A3. Regime assignment
- **A3.1** IT: before 2018-05-01
- **A3.2** IMF: 2018-05-01 to before 2019-09-01
- **A3.3** Controls: 2019-09-01 to before 2023-12-01
- **A3.4** Milei: 2023-12-01 onward

### A4. Combined dataset
- **A4.1** Merge macro data (core + controls + extended) with sentiment scores on `year_month`.
- **A4.2** Final dataset should have 120 rows (Jan 2016 – Dec 2025) after merge.

---

## B. Sentiment Measurement

### B1. Dictionary-based indices
- **B1.1** Hawkish-Dovish index: (hawkish word count − dovish word count) / total words × 1000.
- **B1.2** Confidence-Risk index: (confidence word count − risk word count) / total words × 1000.
- **B1.3** Word matching uses word boundaries (`\b` regex).

### B2. Transformer classification (BETO)
- **B2.1** Model: `finiteautomata/beto-sentiment-analysis`.
- **B2.2** Documents split into chunks of approximately 400 words.
- **B2.3** Each chunk classified as POS (+score), NEU (0), NEG (-score).
- **B2.4** Document score = mean of chunk scores (weighted by confidence). [AMBIGUITY: Methods says "weighted by confidence" but code may use simple average. Need to verify.]

### B3. Semantic projection
- **B3.1** Model: `paraphrase-multilingual-MiniLM-L12-v2`.
- **B3.2** Output dimension: 384.
- **B3.3** Hawkish reference text (exact Spanish — see methods line 46).
- **B3.4** Dovish reference text (exact Spanish — see methods line 52).
- **B3.5** Axis: `v_axis = (v_hawk - v_dove) / ||v_hawk - v_dove||` — unit-normalised difference.
- **B3.6** Score: `Sentiment_i = v_i · v_axis` — dot product of document embedding with axis.
- **B3.7** Standardised to mean 0, standard deviation 1.

### B4. Method selection regression
- **B4.1** Dependent variable: `Δe_t` = first difference of log-transformed REM expectations.
- **B4.2** Simple spec: `Δe_t = α + β × Sentiment_{t-1} + ε`.
- **B4.3** Full spec: `Δe_t = α + β × Sentiment_{t-1} + γ × Δe_{t-1} + δ'X_{t-1} + ε`.
- **B4.4** Controls X: policy rate, blue dollar gap, monetary base growth, FX depreciation, fiscal balance — all lagged.
- **B4.5** Standard errors: HC3 robust.
- **B4.6** Run separately for each of the four sentiment measures.

---

## C. Bayesian VAR

### C1. Model specification
- **C1.1** VAR with exactly 2 lags (p=2).
- **C1.2** Baseline: K=3, variables = (e_t, π_t, Sentiment). Parameters: 3×(1+3×2) = 21.
- **C1.3** Controls: K=8, variables = (e_t, π_t, Sentiment, Rate, BlueGap, Δmb, Δfx, Fiscal). Parameters: 8×(1+8×2) = 136. [NOTE: Thesis says Sentiment is last in Cholesky ordering. The variable vector in the BVAR data matrix must place Sentiment at position K-1 (last for 3-var) or position 7 (last for 8-var).]
- **C1.4** Regressor vector: `x_t = (1, Y_{t-1}', Y_{t-2}')` with M = 1 + 2K.

### C2. Priors — Baseline (diffuse)
- **C2.1** Prior mean: 1 on own first lag, 0 otherwise (random walk centre).
- **C2.2** Prior std ≈ 2.0 for own-lag, scaled by `√(σ_i²/σ_j²)` for cross-variable.
- **C2.3** No lag decay in diffuse prior: std = 2.0 at all lags (same for lag 1 and lag 2).
- **C2.4** σ_i² = residual variance from univariate AR(1) for variable i.

### C3. Priors — Controls (Minnesota)
- **C3.1** Prior mean: same as C2.1.
- **C3.2** Own-lag variance: `(λ₁/ℓ^λ₃)²`.
- **C3.3** Cross-lag variance: `(λ₁λ₂/ℓ^λ₃)² × σ_i²/σ_j²`.
- **C3.4** λ₁ = 0.1, λ₂ = 0.5, λ₃ = 1.

### C4. Error covariance prior
- **C4.1** Decomposition: Σ = diag(s) R diag(s).
- **C4.2** s_i ~ HalfNormal(τ_i).
- **C4.3** R ~ LKJ(η=2).
- **C4.4** Both baseline and controls use this covariance prior.

### C5. Posterior simulation
- **C5.1** Sampler: NUTS via PyMC.
- **C5.2** Draws: 3,000 per chain.
- **C5.3** Tuning: 1,500 per chain.
- **C5.4** Chains: 2.
- **C5.5** target_accept = 0.9.
- **C5.6** random_seed = 42. [AMBIGUITY: Thesis doesn't state seed, but code uses 42. Should verify.]

### C6. Cholesky identification
- **C6.1** Ordering for baseline: e_t, π_t, Sentiment (Sentiment last).
- **C6.2** Ordering for controls: e_t, π_t, [controls], Sentiment (Sentiment last).
- **C6.3** Robustness ordering: π_t, e_t, Sentiment (3-var only).
- **C6.4** IRFs computed recursively: Φ₀ = P (Cholesky of Σ), Φ_h = Σ_ℓ A_ℓ Φ_{h-ℓ}.
- **C6.5** Horizon: 24 months.
- **C6.6** Report median + 68% (16/84 percentiles) + 90% (5/95 percentiles) credible intervals.

### C7. FEVD
- **C7.1** `FEVD_{i,j}(h) = Σ_{s=0}^h (Φ_s[i,j])² / Σ_{s=0}^h Σ_k (Φ_s[i,k])²`.
- **C7.2** Computed at each posterior draw, report posterior median.

---

## D. Robustness

### D1. Granger causality
- **D1.1** Variables: first differences Δe_t, Δπ_t. Communication in levels (stationary by construction).
- **D1.2** Lag orders tested: 1 through 6.
- **D1.3** Two specs: bivariate, and with all 5 macro controls.
- **D1.4** Test: F-test for joint significance of lagged coefficients.
- **D1.5** Both directions tested in the same VAR at the same lag order.

### D2. Coibion-Gorodnichenko test
- **D2.1** Forecast error: `π_{t+12} - F_t π_{t+12}`.
- **D2.2** Forecast revision: `F_t π_{t+12} - F_{t-1} π_{t+12}`.
- **D2.3** F_t π_{t+12} = `rem_12` (log-transformed, the REM 12-month-ahead median).
- **D2.4** π_{t+12} = `cpi_yoy` shifted -12 periods (actual inflation 12 months ahead).
- **D2.5** Regression: forecast_error = α + β × forecast_revision + ε.
- **D2.6** Standard errors: HC3 robust.
- **D2.7** β > 0 and significant → reject rational expectations.

### D3. Regime-specific regressions
- **D3.1** Communication → expectations: `Δe_t = α + β × Sentiment_{t-1} + controls + ε`, estimated per regime.
- **D3.2** Expectations → inflation: `Δπ_t = α + γ × Δe_{t-1} + ε`, estimated per regime.
- **D3.3** Standard errors: HC3 robust.
- **D3.4** Regime dates: same as A3.1–A3.4.

---

## Ambiguities flagged

1. **A2.9**: Output gap is in the data section table but excluded from the BVAR. Is it still computed? The `build_combined_dataset.py` may reference it.
2. **B2.4**: "Weighted by confidence" vs simple mean — need to check code.
3. **C1.3**: The variable ordering in the data matrix for the 8-var model — is Sentiment truly at index 7? The code was recently changed; verify.
4. **C5.6**: Random seed not stated in thesis but used in code.
5. **B3.3/B3.4**: The reference texts in the code for the *policy stance axis* (script `00_compute_all_sentiment.py`) may differ from the reference texts described in the methods section. The methods section describes policy stance references; the sentiment computation script may still use the older general-tone references. Must verify exact text match.
