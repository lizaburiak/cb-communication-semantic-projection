"""
Step 0a: Clean raw BCRA text files into a structured corpus.

Pipeline: data/raw/bcra_reports/*.txt → data/processed/corpus_cleaned_v2.csv

Each raw .txt file is one BCRA monthly report (extracted from PDF).
This script applies text cleaning to remove numbers, tables, headers,
and boilerplate, retaining only narrative content suitable for NLP analysis.
"""

import os
import re
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
RAW_DIR = os.path.join(ROOT, 'data', 'raw', 'bcra_reports')
OUT_DIR = os.path.join(ROOT, 'data', 'processed')
os.makedirs(OUT_DIR, exist_ok=True)


def clean_bcra_text(text):
    """
    Clean BCRA report text: remove numbers, tables, headers, boilerplate.
    Retain only narrative content.
    """
    # Step 1: Remove boilerplate
    boilerplate_patterns = [
        r'Banco Central de la República Argentina.*?(?=\n|$)',
        r'Gerencia de Análisis.*?(?=\n|$)',
        r'INFORMACION MONETARIA.*?(?=\n|$)',
        r'Comunicado N°.*?(?=\n|$)',
        r'Se adjuntan cuadros.*',
        r'Principales Variables Monetarias.*',
        r'CUADRO.*?(?=\n|$)',
        r'TABLA.*?(?=\n|$)',
        r'Fuente:.*?(?=\n|$)',
        r'Nota:.*?(?=\n|$)',
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)

    # Step 2: Remove lines that are mostly numbers (table rows)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        digits = len(re.findall(r'\d', line))
        letters = len(re.findall(r'[a-zA-ZáéíóúñÁÉÍÓÚÑ]', line))
        if letters > digits and len(line.strip()) > 20:
            cleaned_lines.append(line)
    text = '\n'.join(cleaned_lines)

    # Step 3: Remove standalone numbers
    text = re.sub(r'\b\d+[\d,\.]*\s*%?\b', ' ', text)

    # Step 4: Remove special characters
    text = re.sub(r'[\|•●○■□▪▫]', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^\w\s\.,;:()áéíóúñÁÉÍÓÚÑ¿?!-]', ' ', text)

    # Step 5: Remove section numbers
    text = re.sub(r'\b[IVXLCDM]+\.\s', ' ', text)
    text = re.sub(r'\b\d+\.\s', ' ', text)

    # Step 6: Normalise whitespace
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)

    # Step 7: Remove very short sentences (fragments)
    sentences = text.split('.')
    meaningful = [s.strip() for s in sentences if len(s.strip()) > 30]
    text = '. '.join(meaningful)

    return text.strip()


def assign_regime(year_month):
    """Assign monetary policy regime based on date."""
    from datetime import datetime
    d = datetime.strptime(year_month + '-01', '%Y-%m-%d')
    if d < datetime(2018, 5, 1):
        return 'IT'
    elif d < datetime(2019, 9, 1):
        return 'IMF'
    elif d < datetime(2023, 12, 1):
        return 'Controls'
    else:
        return 'Milei'


# ── Process all reports ──
print(f"Reading raw reports from: {RAW_DIR}")
files = sorted([f for f in os.listdir(RAW_DIR) if f.startswith('bcra_') and f.endswith('.txt')])
print(f"Found {len(files)} reports.")

rows = []
for fname in files:
    year_month = fname.replace('bcra_', '').replace('.txt', '')
    with open(os.path.join(RAW_DIR, fname), 'r', encoding='utf-8') as f:
        raw_text = f.read()

    cleaned = clean_bcra_text(raw_text)
    regime = assign_regime(year_month)

    rows.append({
        'year_month': year_month,
        'regime': regime,
        'text_raw': raw_text,
        'text_clean_v2': cleaned,
        'text_raw_length': len(raw_text),
        'text_clean_length': len(cleaned),
    })

df = pd.DataFrame(rows)
df = df.sort_values('year_month').reset_index(drop=True)

# Stats
print(f"\nCleaning statistics:")
print(f"  Documents: {len(df)}")
print(f"  Avg raw length: {df.text_raw_length.mean():.0f} chars")
print(f"  Avg clean length: {df.text_clean_length.mean():.0f} chars")
print(f"  Avg reduction: {(1 - df.text_clean_length / df.text_raw_length).mean() * 100:.1f}%")
print(f"  Min clean length: {df.text_clean_length.min()}")

# Filter out very short documents
short = df[df.text_clean_length < 500]
if len(short) > 0:
    print(f"\n  WARNING: {len(short)} documents under 500 chars after cleaning:")
    for _, r in short.iterrows():
        print(f"    {r.year_month}: {r.text_clean_length} chars")

# Save
out_path = os.path.join(OUT_DIR, 'corpus_cleaned_v2.csv')
df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
print(f"Columns: {list(df.columns)}")
