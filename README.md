# When Trust Is Gone, Do Words Still Matter? Central Bank Communication in Argentina, 2016–2025

Master's thesis by **Elizaveta Buriak** (Vienna University of Economics and Business). Supervisor: Prof. Klaus Prettner.

This repository contains the full thesis (`paper.pdf`), the defence presentation (`presentation.pdf`), and the code and data needed to reproduce every empirical result in the paper.

## What is in this repository

| Path | Contents |
|---|---|
| `paper.pdf` | Final thesis |
| `presentation.pdf` | Defence slides |
| `code/` | Python scripts (numbered in execution order) |
| `data/raw/` | Raw inputs from BCRA, INDEC, Ámbito Financiero, Ministry of Economy |
| `data/processed/` | Cleaned corpus, embeddings, and merged macro–text panel |
| `tests/` | Unit and end-to-end tests (`pytest`) |
| `figures/` | Output directory for figures regenerated from `code/` |

## Headline result

A Bayesian VAR confirms that hawkish BCRA communication lowers professional inflation expectations, and expectations explain 57–59% of inflation variance at the 12-month horizon. Communication contributes 1–5% of inflation variance at the same horizon, with effects building further at longer horizons through the indirect channel via expectations. The parallel exchange-rate premium dominates every central-bank variable as a driver of forecaster behaviour.

## Reproducing the empirical results

### 1. Environment

Python 3.10+ recommended. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the pipeline

Scripts in `code/` are numbered to indicate execution order:

```bash
cd code
python 00a_clean_text.py                       # text extraction & cleaning
python 00b_optimize_semantic_projection.py     # axis selection over candidate references
python 00c_build_macro_from_raw.py             # build macro panel from raw downloads
python 00_compute_all_sentiment.py             # all three sentiment measures
python 01_semantic_projection.py               # final semantic projection series
python 02_method_comparison.py                 # method comparison (Table 1, Table 2)
python 03_granger_and_robustness.py            # Granger + CG (Table 3, Table 4)
python 05_run_both_bvars.py                    # baseline + controls BVARs
python 06_bvar_validation.py                   # synthetic-data validation
python 07_posterior_predictive_check.py        # posterior predictive check
```

Outputs:
- Figures land in `figures/`.
- Datasets are read from / written to `data/`.

### 3. Run tests

```bash
pytest tests/
```

## Data sources

All raw inputs are publicly available:

- **BCRA Monthly Monetary Reports** (*Informe Monetario Mensual*) — https://www.bcra.gob.ar/informe-monetario-mensual/. 120 monthly reports, January 2016 – December 2025, scraped and converted to text.
- **REM survey** (median 12-month-ahead professional inflation forecast) — https://www.bcra.gob.ar/relevamiento-expectativas-mercado-rem/.
- **INDEC** (CPI Nacional) — published via BCRA's statistics API (`idVariable=28`). https://www.indec.gob.ar/indec/web/Nivel4-Tema-3-5-31.
- **BCRA statistics** (Communication A3500 exchange rate, monetary policy rate, monetary base) — https://www.bcra.gob.ar/estadisticas-indicadores/.
- **Blue (parallel) dollar** — ArgentinaDatos API (original source: Ámbito Financiero) https://api.argentinadatos.com/v1/cotizaciones/dolares.
- **Primary fiscal balance** — Argentina open-data portal: https://datos.gob.ar/dataset/sspm-informe-mensual-ingresos-gastos-sector-publico-nacional-no-financiero-imig.

## Method note

Communication tone is measured by **semantic projection**: each report's sentence-BERT embedding (`paraphrase-multilingual-MiniLM-L12-v2`, native Spanish) is projected onto a hawkish–dovish axis defined from two multi-sentence Spanish reference texts. The axis is the unit-normalised difference of the reference embeddings; sentiment is the inner product of the document embedding with the axis. Full mathematical details and a comparison with related approaches are in Appendix A of the paper.

## License

Code: MIT (see `LICENSE`). Paper text and figures: © 2026 Elizaveta Buriak; please cite the thesis if you use the methodology or any quantitative results.

## Citation

```
Buriak, E. (2026). When Trust Is Gone, Do Words Still Matter? Central Bank Communication
in Argentina, 2016–2025. Master's thesis, Vienna University of Economics and Business.
```
