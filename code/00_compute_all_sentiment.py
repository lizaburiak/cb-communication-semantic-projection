"""
Compute ALL three sentiment measures for ALL 120 BCRA reports.
  1. Dictionary-based (Hawkish-Dovish + Confidence-Risk)
  2. Transformer (BETO Spanish BERT)
  3. Semantic Projection (Sentence-BERT embedding)

Pipeline:
  If data/processed/corpus_cleaned_v2.csv does not exist, runs 00a_clean_text.py first.
  Reads: data/processed/corpus_cleaned_v2.csv
  Saves: data/processed/sentiment_all_methods_complete.csv
         data/processed/embeddings_raw.npy
         data/sentiment_all_120.csv
"""

import os
import re
import subprocess
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, '..'))
DATA = os.path.join(ROOT, 'data')

# Ensure corpus exists — run text cleaning if not
corpus_path = os.path.join(DATA, 'processed', 'corpus_cleaned_v2.csv')
if not os.path.exists(corpus_path):
    print("corpus_cleaned_v2.csv not found — running 00a_clean_text.py first...")
    subprocess.run(['python3', os.path.join(BASE, '00a_clean_text.py')], check=True)

corpus = pd.read_csv(corpus_path)
corpus = corpus.drop_duplicates(subset='year_month').sort_values('year_month').reset_index(drop=True)
print(f"Corpus: {len(corpus)} documents, {corpus.year_month.min()} to {corpus.year_month.max()}")

# ═══════════════════════════════════════════════════════════════════════
# 1. DICTIONARY-BASED SENTIMENT
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("1. DICTIONARY-BASED SENTIMENT")
print("=" * 70)

hawkish_words = [
    'controlar', 'restringir', 'ajustar', 'reducir', 'disminuir', 'contener',
    'moderar', 'anclar', 'estabilizar', 'comprometer', 'cumplir',
    'meta', 'objetivo', 'disciplina', 'responsable', 'prudente', 'restrictiva',
    'riguroso', 'firme', 'comprometido', 'coherente', 'consistente',
    'combatir', 'frenar', 'limitar', 'vigilar', 'monitorear', 'enérgico', 'decidido',
    'agresivo', 'focalizar', 'prioridad', 'convergencia', 'cumplimiento',
    'preservar', 'defender', 'sostener', 'mantener', 'neutralizar', 'mitigar', 'prevenir'
]

dovish_words = [
    'apoyar', 'estimular', 'flexibilizar', 'impulsar', 'favorecer', 'facilitar',
    'incrementar', 'expandir', 'acomodar', 'relajar', 'suavizar',
    'gradual', 'transitorio', 'temporal', 'expansiva', 'acomodaticia',
    'pausar', 'ralentizar',
    'aliviar', 'atenuar', 'calibrar', 'balancear', 'considerar', 'evaluar',
    'circunstancial', 'coyuntural', 'cíclico', 'compensar', 'amortiguar',
    'absorber', 'tolerar', 'aceptar', 'permitir', 'flexible', 'adaptable'
]

risk_words = [
    'riesgo', 'incertidumbre', 'volatilidad', 'tensión', 'tensiones', 'presión',
    'presiones', 'deterioro', 'debilidad', 'crisis', 'shock', 'adverso',
    'amenaza', 'peligro', 'fragilidad', 'vulnerabilidad', 'desequilibrio',
    'desafío', 'dificultad', 'complicación', 'obstáculo', 'limitación',
    'contagio', 'turbulencia', 'inestabilidad', 'erosión', 'retroceso',
    'desaceleración', 'contracción', 'negativo', 'desfavorable', 'preocupación',
    'alerta', 'cautela'
]

confidence_words = [
    'confianza', 'solidez', 'fortaleza', 'mejora', 'recuperación', 'estabilidad',
    'favorable', 'positivo', 'robusto', 'consolidación', 'ancla', 'anclaje',
    'fortalecimiento', 'afianzamiento', 'consolidado', 'sólido', 'resistente',
    'resiliente', 'logro', 'éxito', 'avance', 'progreso', 'cumplimiento',
    'efectivo', 'eficaz', 'satisfactorio', 'adecuado', 'apropiado', 'óptimo',
    'propicio', 'promisorio', 'alentador', 'sostenible', 'sustentable'
]


def count_words(text, keywords):
    text_lower = text.lower()
    count = 0
    for kw in keywords:
        pattern = r'\b' + re.escape(kw) + r'\b'
        count += len(re.findall(pattern, text_lower))
    return count


for idx, row in corpus.iterrows():
    text = str(row.get('text_clean_v2', ''))
    total_words = len(text.split())
    if total_words == 0:
        corpus.loc[idx, 'hawkish'] = 0
        corpus.loc[idx, 'dovish'] = 0
        corpus.loc[idx, 'risk'] = 0
        corpus.loc[idx, 'confidence'] = 0
        continue

    h = count_words(text, hawkish_words)
    d = count_words(text, dovish_words)
    r = count_words(text, risk_words)
    c = count_words(text, confidence_words)

    corpus.loc[idx, 'hawkish'] = h / total_words * 1000
    corpus.loc[idx, 'dovish'] = d / total_words * 1000
    corpus.loc[idx, 'risk'] = r / total_words * 1000
    corpus.loc[idx, 'confidence'] = c / total_words * 1000

corpus['policy_stance'] = corpus['hawkish'] - corpus['dovish']
corpus['confidence_index'] = corpus['confidence'] - corpus['risk']

print(f"  policy_stance: mean={corpus.policy_stance.mean():.3f}, std={corpus.policy_stance.std():.3f}")
print(f"  confidence_index: mean={corpus.confidence_index.mean():.3f}, std={corpus.confidence_index.std():.3f}")

# ═══════════════════════════════════════════════════════════════════════
# 2. TRANSFORMER SENTIMENT (BETO)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("2. TRANSFORMER SENTIMENT (BETO)")
print("=" * 70)

try:
    from transformers import pipeline
    import warnings
    warnings.filterwarnings('ignore')

    print("Loading BETO sentiment model...")
    try:
        sent_pipe = pipeline("sentiment-analysis",
                             model="finiteautomata/beto-sentiment-analysis",
                             device=-1)
        print("  Loaded BETO.")
    except Exception:
        sent_pipe = pipeline("sentiment-analysis",
                             model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                             device=-1)
        print("  Loaded XLM-RoBERTa fallback.")

    def chunk_text(text, max_words=400):
        sentences = [s.strip() + '.' for s in text.split('.') if len(s.strip()) > 10]
        chunks, current = [], ""
        for s in sentences:
            if len(current.split()) + len(s.split()) < max_words:
                current += " " + s
            else:
                if current:
                    chunks.append(current.strip())
                current = s
        if current:
            chunks.append(current.strip())
        return chunks

    def analyze_doc_transformer(text):
        chunks = chunk_text(text, max_words=400)
        if not chunks:
            return 0.0
        scores = []
        for chunk in chunks:
            if len(chunk) < 20:
                continue
            try:
                result = sent_pipe(chunk[:512])[0]
                label, score = result['label'], result['score']
                if 'POS' in label.upper():
                    scores.append(score)
                elif 'NEG' in label.upper():
                    scores.append(-score)
                else:
                    scores.append(0)
            except Exception:
                continue
        return np.mean(scores) if scores else 0.0

    print(f"  Processing {len(corpus)} documents (may take 5-10 min)...")
    transformer_scores = []
    for i, row in corpus.iterrows():
        text = str(row.get('text_clean_v2', ''))
        score = analyze_doc_transformer(text)
        transformer_scores.append(score)
        if (i + 1) % 20 == 0:
            print(f"    {i + 1}/{len(corpus)} done")

    corpus['transformer_sentiment'] = transformer_scores
    print(f"  transformer_sentiment: mean={corpus.transformer_sentiment.mean():.3f}, std={corpus.transformer_sentiment.std():.3f}")

except ImportError:
    print("  transformers not installed — skipping BERT sentiment.")
    corpus['transformer_sentiment'] = np.nan

# ═══════════════════════════════════════════════════════════════════════
# 3. SEMANTIC PROJECTION (already computed, load from embeddings)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("3. SEMANTIC PROJECTION")
print("=" * 70)

from sentence_transformers import SentenceTransformer

embeddings = np.load(os.path.join(DATA, 'processed', 'embeddings_raw.npy'))
print(f"  Loaded embeddings: {embeddings.shape}")

# If embeddings don't match corpus size, re-embed
if embeddings.shape[0] != len(corpus):
    print(f"  Mismatch: {embeddings.shape[0]} embeddings vs {len(corpus)} docs. Re-embedding...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    texts = corpus['text_clean_v2'].fillna('').tolist()
    embeddings = model.encode(texts, show_progress_bar=True)
    np.save(os.path.join(DATA, 'processed', 'embeddings_raw.npy'), embeddings)
    print(f"  Re-embedded: {embeddings.shape}")

# Policy stance axis (D) — selected via 00b_optimize_semantic_projection.py
# as the reference pair that best predicts Δe_t (p=0.005 simple, p=0.036 with controls).
# These texts must match the methods section EXACTLY.
positive_seed = """El Banco Central mantiene una postura monetaria restrictiva para contener las
presiones inflacionarias. Se ha decidido mantener elevada la tasa de interés de
referencia. El sesgo de la política monetaria permanece contractivo. La prioridad
es reducir la inflación hacia niveles compatibles con la estabilidad de precios."""

negative_seed = """El Banco Central ha adoptado una postura monetaria más flexible para apoyar la
recuperación económica. Se ha reducido la tasa de interés de referencia. El sesgo
de la política monetaria es expansivo. La prioridad es estimular la actividad
económica y el empleo."""

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
pos_vec = model.encode(positive_seed)
neg_vec = model.encode(negative_seed)
axis = pos_vec - neg_vec
axis_norm = axis / np.linalg.norm(axis)

scores_raw = np.dot(embeddings, axis_norm)
scores_std = (scores_raw - scores_raw.mean()) / scores_raw.std()

corpus['embedding_sentiment'] = scores_std
print(f"  embedding_sentiment: mean={scores_std.mean():.3f}, std={scores_std.std():.3f}")

# ═══════════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SAVING")
print("=" * 70)

# Assign regimes
def assign_regime(ym):
    from datetime import datetime
    d = datetime.strptime(ym + '-01', '%Y-%m-%d')
    if d < datetime(2018, 5, 1): return 'IT'
    elif d < datetime(2019, 9, 1): return 'IMF'
    elif d < datetime(2023, 12, 1): return 'Controls'
    else: return 'Milei'

corpus['regime'] = corpus['year_month'].apply(assign_regime)

out_cols = ['year_month', 'regime', 'embedding_sentiment', 'policy_stance',
            'confidence_index', 'transformer_sentiment']
out = corpus[out_cols].copy()
out = out.sort_values('year_month').reset_index(drop=True)

# Save to analysis/data/ (authoritative file)
out_path = os.path.join(ROOT, 'data', 'sentiment_all_120.csv')
out.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print(f"  Rows: {len(out)}, Unique months: {out.year_month.nunique()}")

# Also update the old location for backward compatibility
old_path = os.path.join(DATA, 'processed', 'sentiment_all_methods_complete.csv')
out.to_csv(old_path, index=False)
print(f"Updated: {old_path}")

# Summary
print("\n=== FINAL SUMMARY ===")
for col in ['embedding_sentiment', 'policy_stance', 'confidence_index', 'transformer_sentiment']:
    n = out[col].notna().sum()
    print(f"  {col:30s}  N={n}")
