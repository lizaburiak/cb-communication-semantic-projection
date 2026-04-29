"""Shared fixtures for thesis tests."""
import os
import sys
import pytest
import pandas as pd
import numpy as np

# Add project root to path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CODE_DIR = os.path.join(ROOT, 'paper', 'methods', 'code')
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, ROOT)


@pytest.fixture
def combined_dataset():
    """Load the combined dataset."""
    return pd.read_csv(os.path.join(ROOT, 'data', 'combined_dataset.csv'), parse_dates=['date'])


@pytest.fixture
def corpus():
    """Load the cleaned corpus."""
    df = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'corpus_cleaned_v2.csv'))
    return df.drop_duplicates(subset='year_month').sort_values('year_month').reset_index(drop=True)


@pytest.fixture
def sentiment():
    """Load sentiment scores."""
    return pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'sentiment_all_methods_complete.csv'))
