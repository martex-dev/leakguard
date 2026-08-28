"""Shared fixtures.

Every dataset here is a pandas DataFrame with a unique, non-trivial index.
That is not incidental: row identity is leakguard's whole mechanism, and the
index is the only carrier of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

N_ROWS = 60


@pytest.fixture
def X() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(size=(N_ROWS, 4)),
        columns=list("abcd"),
        index=[f"row-{i:03d}" for i in range(N_ROWS)],
    )


@pytest.fixture
def y(X: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(1)
    return pd.Series(rng.integers(0, 2, len(X)), index=X.index)


@pytest.fixture
def classifier() -> Pipeline:
    """A pipeline with no preprocessing -- leakage must come from outside it."""
    return Pipeline([("clf", LogisticRegression())])


@pytest.fixture
def correct_pipeline() -> Pipeline:
    """The right way: the scaler is inside, so it is refit on each fold."""
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
