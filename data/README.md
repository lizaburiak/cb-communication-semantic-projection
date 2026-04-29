# Data

All raw data are public; the schemas below document what each file contains and where it came from.

## `raw/` — original downloads

### `raw/bcra_reports/`
Plain-text extractions of 120 BCRA *Informes Monetarios Mensuales* (Jan 2016 – Dec 2025), one file per month. Filenames: `bcra_YYYY-MM.txt`.
- Source: https://www.bcra.gob.ar/informe-monetario-mensual/
- Each text file is the cleaned narrative content of one PDF (numbers, tables, headers, and boilerplate stripped).

### `raw/macro_raw/`
- `cpi_yoy.json` — INDEC CPI (year-on-year %), via BCRA monetarias API, `idVariable = 28`.
- `rem_12.json` — REM median 12-month-ahead inflation forecast, via BCRA monetarias API.
- `tasa_politica_monetaria.txt` — BCRA monetary policy rate, daily.
- `market_rate_2004_2025.txt` — BCRA market interest rate series.
- `fx_2004_2025.txt` — Communication A3500 official exchange rate.
- `output_gap.xls` — EMAE-derived output gap (HP-filtered).
- `monetary_base/` — daily monetary base series (raw downloads).

### `raw/macro/`
- `core_variables.csv`, `macro_controls.csv`, `macro_extended.csv` — pre-merged panels at intermediate stages.

### `raw/new_variables/`
- `blue_dollar_daily.csv`, `oficial_dollar_daily.csv` — parallel and official exchange rates, daily, from ArgentinaDatos API (Ámbito Financiero).
- `dolares_raw.json` — raw API response.
- `embi_riesgo_pais_daily.csv`, `riesgo_pais_raw.json` — EMBI+ sovereign spread.
- `fiscal_imig_mensual_2015_2018.csv` — primary fiscal balance, Ministry of Economy.
- `indice_salarios.csv`, `variacion_indice_salarios.csv` — wage index (INDEC).

## `processed/` — cleaned, model-ready

- `corpus_cleaned_v2.csv` — 120-row corpus: `year_month`, `regime`, `text_raw`, `text_clean_v2`.
- `embeddings_raw.npy` — 120 × 384 sentence-BERT embeddings (`paraphrase-multilingual-MiniLM-L12-v2`).
- `sentiment_all_methods_complete.csv` — per-month sentiment scores from all four measures.
- `synthetic_combined_dataset.csv`, `synthetic_var_data.csv` — synthetic data used by `code/06_bvar_validation.py`.

## Top-level `data/` outputs

- `combined_dataset.csv` — final merged macro + text panel (used by the BVAR scripts).
- `best_semantic_projection.csv` — selected semantic-projection series (chosen by `00b_optimize_semantic_projection.py`).
- `sentiment_all_120.csv` — all four sentiment series, full sample.
- `imf_proxy_sentiment.csv` — auxiliary classification of regimes.

## Variable units

- All percentage variables (CPI YoY, REM, policy rate) stored as decimals (e.g., `0.40` = 40%) in `combined_dataset.csv`. Raw `_raw` columns keep the original percentage scale.
- Blue dollar gap: `(Blue / Official) − 1`.
- Monetary base growth: log-difference × 100.
- Fiscal balance: standardised (z-score) for cross-regime comparability.

See Section 2 of the thesis for the full transformation table.
