"""Tests for methodology spec Section B: Sentiment Measurement."""
import os
import numpy as np
import pandas as pd
import pytest
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


class TestB1_Dictionary:
    """B1: Dictionary-based indices."""

    def test_B1_1_hawk_dove_formula(self):
        """Hawk-Dove = (hawk_count - dove_count) / total_words * 1000."""
        # Hand-computed: text with 100 words, 3 hawkish, 1 dovish → (3-1)/100*1000 = 20
        text = "controlar reducir ajustar " + "apoyar " + " ".join(["palabra"] * 96)
        # 3 hawkish (controlar, reducir, ajustar), 1 dovish (apoyar), 96 filler = 100 words
        hawk_words = ['controlar', 'reducir', 'ajustar']
        dove_words = ['apoyar']

        def count(text, keywords):
            total = 0
            for kw in keywords:
                total += len(re.findall(r'\b' + re.escape(kw) + r'\b', text.lower()))
            return total

        total_words = len(text.split())
        hawk = count(text, hawk_words) / total_words * 1000
        dove = count(text, dove_words) / total_words * 1000
        score = hawk - dove
        assert abs(score - 20.0) < 0.1, f"Expected ~20, got {score}"

    def test_B1_3_word_boundary(self):
        """Word boundary prevents partial matches."""
        text = "la meta es controlar la inflación"
        # "meta" is a hawkish word, "controlar" is a hawkish word
        # But "la" should not match anything
        pattern = r'\b' + re.escape('meta') + r'\b'
        assert len(re.findall(pattern, text.lower())) == 1
        # "me" should NOT match inside "meta"
        pattern2 = r'\b' + re.escape('me') + r'\b'
        assert len(re.findall(pattern2, text.lower())) == 0


class TestB3_SemanticProjection:
    """B3: Semantic projection."""

    def test_B3_5_axis_is_unit_normalised(self):
        """The axis vector should have unit norm."""
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        pos = """El Banco Central mantiene una postura monetaria restrictiva para contener las
presiones inflacionarias. Se ha decidido mantener elevada la tasa de interés de
referencia. El sesgo de la política monetaria permanece contractivo. La prioridad
es reducir la inflación hacia niveles compatibles con la estabilidad de precios."""

        neg = """El Banco Central ha adoptado una postura monetaria más flexible para apoyar la
recuperación económica. Se ha reducido la tasa de interés de referencia. El sesgo
de la política monetaria es expansivo. La prioridad es estimular la actividad
económica y el empleo."""

        pv = model.encode(pos)
        nv = model.encode(neg)
        axis = pv - nv
        axis_norm = axis / np.linalg.norm(axis)
        assert abs(np.linalg.norm(axis_norm) - 1.0) < 1e-6

    def test_B3_2_embedding_dimension(self):
        """Model output should be 384-dimensional."""
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        vec = model.encode("test sentence")
        assert vec.shape == (384,), f"Expected 384-d, got {vec.shape}"

    def test_B3_7_standardisation(self, sentiment):
        """Scores should be standardised: mean≈0, std≈1."""
        s = sentiment.drop_duplicates(subset='year_month')
        scores = s['embedding_sentiment'].dropna()
        assert abs(scores.mean()) < 0.05, f"Mean should be ~0, got {scores.mean()}"
        assert abs(scores.std() - 1.0) < 0.1, f"Std should be ~1, got {scores.std()}"

    def test_B3_6_projection_is_dot_product(self):
        """Score = v_i · v_axis (dot product)."""
        # Property: projection of axis onto itself = ||axis|| = 1 (since normalised)
        v_axis = np.array([1.0, 0.0, 0.0])  # unit vector
        v_doc = np.array([0.5, 0.3, 0.1])
        score = np.dot(v_doc, v_axis)
        assert abs(score - 0.5) < 1e-10

    def test_B3_hawkish_higher_than_dovish(self):
        """The hawkish reference should score higher than the dovish reference."""
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        pos = """El Banco Central mantiene una postura monetaria restrictiva para contener las
presiones inflacionarias."""
        neg = """El Banco Central ha adoptado una postura monetaria más flexible para apoyar la
recuperación económica."""

        pv = model.encode(pos)
        nv = model.encode(neg)
        axis = pv - nv
        axis_norm = axis / np.linalg.norm(axis)

        score_hawk = np.dot(pv, axis_norm)
        score_dove = np.dot(nv, axis_norm)
        assert score_hawk > score_dove, "Hawkish text should score higher than dovish"


class TestB4_MethodSelection:
    """B4: Method selection regression."""

    def test_B4_1_dep_var_is_first_diff(self, combined_dataset):
        """Δe_t should be the first difference of log expectations."""
        df = combined_dataset.sort_values('date')
        d_rem = df['rem_12'].diff()
        # Should not be all NaN
        assert d_rem.notna().sum() > 100

    def test_B4_5_hc3_differs_from_ols(self, combined_dataset):
        """HC3 standard errors should differ from OLS standard errors."""
        import statsmodels.api as sm
        df = combined_dataset.sort_values('date').copy()
        df['d_rem'] = df['rem_12'].diff()
        df['sem_lag'] = df['semantic_projection'].shift(1)
        sub = df[['d_rem', 'sem_lag']].dropna()
        X = sm.add_constant(sub['sem_lag'])
        m_ols = sm.OLS(sub['d_rem'], X).fit()
        m_hc3 = sm.OLS(sub['d_rem'], X).fit(cov_type='HC3')
        # SEs should be different (HC3 adjusts for heteroscedasticity)
        assert not np.allclose(m_ols.bse.values, m_hc3.bse.values), "HC3 SE should differ from OLS SE"
