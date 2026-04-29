"""
Step 0c: Build macro CSVs from raw source files.

Pipeline:
  data/raw/macro_raw/cpi_yoy.json             → core_variables.csv (CPI)
  data/raw/macro_raw/rem_12.json              → core_variables.csv (REM)
  data/raw/macro_raw/fx_2004_2025.txt         → macro_controls.csv (FX level)
  data/raw/macro_raw/output_gap.xls           → macro_controls.csv (EMAE index)
  data/raw/macro_raw/tasa_politica_monetaria.txt → macro_extended.csv (policy rate)
  data/raw/macro_raw/monetary_base            → macro_extended.csv (monetary base)
  data/raw/new_variables/blue_dollar_daily.csv → macro_controls.csv (blue gap)
  data/raw/new_variables/oficial_dollar_daily.csv → macro_controls.csv (blue gap)
  data/raw/new_variables/embi_riesgo_pais_daily.csv → macro_extended.csv (EMBI)
  data/raw/new_variables/fiscal_imig_mensual_2015_2018.csv → macro_extended.csv (fiscal)

Saves:
  data/raw/macro/core_variables.csv
  data/raw/macro/macro_controls.csv
  data/raw/macro/macro_extended.csv
"""

import os
import json
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
RAW = os.path.join(ROOT, 'data', 'raw', 'macro_raw')
NEW = os.path.join(ROOT, 'data', 'raw', 'new_variables')
OUT = os.path.join(ROOT, 'data', 'raw', 'macro')
os.makedirs(OUT, exist_ok=True)

print("=" * 60)
print("BUILDING MACRO CSVs FROM RAW SOURCE FILES")
print("=" * 60)

# ── Helper: parse BCRA API JSON ──
def parse_bcra_json(filepath):
    """Parse BCRA API response: [status, {results: [{fecha, valor}, ...]}]"""
    with open(filepath) as f:
        raw = json.load(f)
    results = raw[1]['results']
    df = pd.DataFrame(results)
    df['date'] = pd.to_datetime(df['fecha'])
    df = df.rename(columns={'valor': 'value'})
    return df[['date', 'value']].sort_values('date').reset_index(drop=True)


# ── Helper: parse BCRA TXT (tab-separated, decimal comma) ──
def parse_bcra_txt(filepath, skip_rows=3):
    """Parse BCRA text files: header rows, then Fecha\\tValor with decimal commas."""
    with open(filepath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    rows = []
    for line in lines[skip_rows:]:
        line = line.strip()
        if not line or '\t' not in line:
            continue
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        try:
            date_str = parts[0].strip()
            val_str = parts[1].strip().replace('.', '').replace(',', '.')
            date = pd.to_datetime(date_str, dayfirst=True)
            value = float(val_str)
            rows.append({'date': date, 'value': value})
        except (ValueError, TypeError):
            continue
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
# 1. CPI (BCRA API JSON)
# ═══════════════════════════════════════════════════════════════════════
print("\n1. CPI inflation (cpi_yoy.json)")
cpi = parse_bcra_json(os.path.join(RAW, 'cpi_yoy.json'))
cpi = cpi.rename(columns={'value': 'cpi_yoy'})
# Monthly: take end-of-month
cpi['ym'] = cpi.date.dt.to_period('M')
cpi = cpi.groupby('ym').last().reset_index()
cpi['date'] = cpi['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
cpi = cpi[cpi.date >= '2016-01-01'][['date', 'cpi_yoy']]
print(f"   {len(cpi)} monthly obs, {cpi.date.min().date()} to {cpi.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 2. REM expectations (BCRA API JSON)
# ═══════════════════════════════════════════════════════════════════════
print("\n2. REM expectations (rem_12.json)")
rem = parse_bcra_json(os.path.join(RAW, 'rem_12.json'))
rem = rem.rename(columns={'value': 'rem_12'})
rem['ym'] = rem.date.dt.to_period('M')
rem = rem.groupby('ym').last().reset_index()
rem['date'] = rem['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
rem = rem[rem.date >= '2016-01-01'][['date', 'rem_12']]
print(f"   {len(rem)} monthly obs, {rem.date.min().date()} to {rem.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 3. FX rate (BCRA TXT)
# ═══════════════════════════════════════════════════════════════════════
print("\n3. FX rate (fx_2004_2025.txt)")
fx = parse_bcra_txt(os.path.join(RAW, 'fx_2004_2025.txt'))
fx = fx.rename(columns={'value': 'fx'})
fx['ym'] = fx.date.dt.to_period('M')
fx = fx.groupby('ym').last().reset_index()
fx['date'] = fx['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
fx = fx[fx.date >= '2016-01-01'][['date', 'fx']]
print(f"   {len(fx)} monthly obs, {fx.date.min().date()} to {fx.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 4. Output gap / EMAE index (Excel)
# ═══════════════════════════════════════════════════════════════════════
print("\n4. EMAE index (output_gap.xls)")
emae_raw = pd.read_excel(os.path.join(RAW, 'output_gap.xls'), header=None)
# Format: col 0 = year (only on January), col 1 = month name (Spanish), col 2 = index value
months_es = {'Enero':1, 'Febrero':2, 'Marzo':3, 'Abril':4, 'Mayo':5, 'Junio':6,
             'Julio':7, 'Agosto':8, 'Septiembre':9, 'Octubre':10, 'Noviembre':11, 'Diciembre':12}
data_rows = []
current_year = None
for idx, row in emae_raw.iterrows():
    # Update year when present
    try:
        yr = int(row.iloc[0])
        if 1990 < yr < 2030:
            current_year = yr
    except (ValueError, TypeError):
        pass
    # Parse month
    month_str = str(row.iloc[1]).strip()
    if month_str in months_es and current_year is not None:
        try:
            value = float(row.iloc[2])
            date = pd.Timestamp(current_year, months_es[month_str], 1) + pd.offsets.MonthEnd(0)
            data_rows.append({'date': date, 'output_gap': value})
        except (ValueError, TypeError):
            continue

emae = pd.DataFrame(data_rows)
emae = emae[emae.date >= '2016-01-01'].reset_index(drop=True)
print(f"   {len(emae)} monthly obs, {emae.date.min().date()} to {emae.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 5. Policy rate (BCRA TXT)
# ═══════════════════════════════════════════════════════════════════════
print("\n5. Policy rate (tasa_politica_monetaria.txt)")
rate = parse_bcra_txt(os.path.join(RAW, 'tasa_politica_monetaria.txt'))
rate = rate.rename(columns={'value': 'policy_rate'})
rate['ym'] = rate.date.dt.to_period('M')
rate = rate.groupby('ym').last().reset_index()
rate['date'] = rate['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
rate = rate[rate.date >= '2016-01-01'][['date', 'policy_rate']]
print(f"   {len(rate)} monthly obs, {rate.date.min().date()} to {rate.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 6. Monetary base (BCRA website, custom format)
# ═══════════════════════════════════════════════════════════════════════
print("\n6. Monetary base (monetary_base)")
with open(os.path.join(RAW, 'monetary_base'), encoding='utf-8', errors='replace') as f:
    lines = f.readlines()

mb_rows = []
for line in lines:
    line = line.strip()
    if not line or '\t' not in line:
        continue
    parts = line.split('\t')
    if len(parts) < 2:
        continue
    try:
        date_str = parts[0].strip()
        val_str = parts[1].strip().replace(',', '')
        date = pd.to_datetime(date_str, format='%m/%d/%Y')
        value = float(val_str)
        mb_rows.append({'date': date, 'monetary_base': value})
    except (ValueError, TypeError):
        continue

mb = pd.DataFrame(mb_rows)
mb['ym'] = mb.date.dt.to_period('M')
mb = mb.groupby('ym').last().reset_index()
mb['date'] = mb['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
mb = mb[mb.date >= '2016-01-01'][['date', 'monetary_base']]
print(f"   {len(mb)} monthly obs, {mb.date.min().date()} to {mb.date.max().date()}")

# ═══════════════════════════════════════════════════════════════════════
# 7. Blue dollar gap (from new_variables daily CSVs)
# ═══════════════════════════════════════════════════════════════════════
print("\n7. Blue dollar gap (daily CSVs)")
blue = pd.read_csv(os.path.join(NEW, 'blue_dollar_daily.csv'), parse_dates=['date'])
oficial = pd.read_csv(os.path.join(NEW, 'oficial_dollar_daily.csv'), parse_dates=['date'])
blue = blue[blue.date >= '2016-01-01']
oficial = oficial[oficial.date >= '2016-01-01']
blue['ym'] = blue.date.dt.to_period('M')
oficial['ym'] = oficial.date.dt.to_period('M')
blue_eom = blue.groupby('ym')['blue_venta'].last().reset_index()
ofic_eom = oficial.groupby('ym')['oficial_venta'].last().reset_index()
gap = blue_eom.merge(ofic_eom, on='ym')
gap['blue_gap'] = gap['blue_venta'] / gap['oficial_venta'] - 1
gap['date'] = gap['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
gap = gap[['date', 'blue_gap']]
print(f"   {len(gap)} monthly obs")

# ═══════════════════════════════════════════════════════════════════════
# 8. EMBI spread (from new_variables daily CSV)
# ═══════════════════════════════════════════════════════════════════════
print("\n8. EMBI spread (daily CSV)")
embi = pd.read_csv(os.path.join(NEW, 'embi_riesgo_pais_daily.csv'), parse_dates=['date'])
embi = embi[embi.date >= '2016-01-01']
embi['ym'] = embi.date.dt.to_period('M')
embi_eom = embi.groupby('ym')['embi_spread_bps'].last().reset_index()
embi_eom['date'] = embi_eom['ym'].apply(lambda x: x.to_timestamp(how='end').normalize())
embi_eom = embi_eom.rename(columns={'embi_spread_bps': 'embi_spread_bps'})
embi_eom = embi_eom[['date', 'embi_spread_bps']]
print(f"   {len(embi_eom)} monthly obs")

# ═══════════════════════════════════════════════════════════════════════
# 9. Fiscal balance (from new_variables CSV)
# ═══════════════════════════════════════════════════════════════════════
print("\n9. Fiscal balance (CSV)")
fiscal = pd.read_csv(os.path.join(NEW, 'fiscal_imig_mensual_2015_2018.csv'))
fiscal = fiscal.rename(columns={fiscal.columns[0]: 'date'})
fiscal['date'] = pd.to_datetime(fiscal['date'])
fiscal = fiscal[fiscal.date >= '2016-01-01'][['date', 'resultado_primario']]
# Align to end-of-month
fiscal['date'] = fiscal['date'] + pd.offsets.MonthEnd(0)
print(f"   {len(fiscal)} monthly obs")

# ═══════════════════════════════════════════════════════════════════════
# ASSEMBLE AND SAVE
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ASSEMBLING")
print("=" * 60)

# Core variables: CPI + REM
core = cpi.merge(rem, on='date', how='outer')
core = core.sort_values('date').reset_index(drop=True)
core.to_csv(os.path.join(OUT, 'core_variables.csv'), index=False)
print(f"\ncore_variables.csv: {len(core)} rows, cols={list(core.columns)}")

# Macro controls: FX + blue gap (output gap excluded from analysis)
controls = fx.merge(gap, on='date', how='outer')
controls = controls.sort_values('date').reset_index(drop=True)
controls.to_csv(os.path.join(OUT, 'macro_controls.csv'), index=False)
print(f"macro_controls.csv: {len(controls)} rows, cols={list(controls.columns)}")

# Extended: policy rate + monetary base + EMBI + fiscal
extended = rate.merge(mb, on='date', how='outer') \
               .merge(embi_eom, on='date', how='outer') \
               .merge(fiscal, on='date', how='outer')
extended = extended.sort_values('date').reset_index(drop=True)
extended.to_csv(os.path.join(OUT, 'macro_extended.csv'), index=False)
print(f"macro_extended.csv: {len(extended)} rows, cols={list(extended.columns)}")

# Verify
print(f"\nDate coverage:")
for name, df in [('core', core), ('controls', controls), ('extended', extended)]:
    print(f"  {name}: {df.date.min().date()} to {df.date.max().date()}")

print("\nDone.")
