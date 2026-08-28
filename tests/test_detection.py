"""Leaky code that MUST raise.

A false negative here defeats the purpose of the package: the user gets a clean
report on a contaminated experiment. These tests are half the suite; the other
half (``test_no_false_positives``) is exactly as important, because a tool that
cries wolf gets uninstalled.

Note the structure used throughout::

    with pytest.raises(LeakageError):
        with leakguard.guard():
            ...

The guard is *inside* ``pytest.raises`` so the error propagates out of the block
naturally. Catching it within the block would leave the guard's exit-time safety
net holding an already-handled error.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, cross_validate
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

import leakguard
from leakguard import LeakageError

CV = KFold(n_splits=4)


@pytest.mark.parametrize(
    "transformer",
    [
        StandardScaler(),
        MinMaxScaler(),
        SimpleImputer(),
        PCA(n_components=2),
    ],
    ids=["scaler", "minmax", "imputer", "pca"],
)
def test_stateful_transformer_fit_on_everything_is_caught(X, y, classifier, transformer):
    """The canonical leak, across the transformer families named in the scope."""
    with pytest.raises(LeakageError, match=type(transformer).__name__):
        with leakguard.guard():
            leaked = transformer.fit_transform(X)
            cross_val_score(
                leakguard.wrap(classifier), leaked, y, cv=CV, error_score="raise"
            )


def test_encoder_fit_on_everything_is_caught(y, classifier):
    """Categorical encoders learn the category set, which is also leakage."""
    frame = pd.DataFrame(
        {"colour": (["red", "green", "blue"] * 20)[: len(y)]}, index=y.index
    )
    with pytest.raises(LeakageError, match="OneHotEncoder"):
        with leakguard.guard():
            encoded = OneHotEncoder(sparse_output=False).fit_transform(frame)
            cross_val_score(
                leakguard.wrap(classifier), encoded, y, cv=CV, error_score="raise"
            )


def test_supervised_feature_selection_on_everything_is_caught(X, y, classifier):
    """Selecting features using the full y is the most damaging variant."""
    with pytest.raises(LeakageError, match="SelectKBest"):
        with leakguard.guard():
            selected = SelectKBest(f_classif, k=2).fit_transform(X, y)
            cross_val_score(
                leakguard.wrap(classifier), selected, y, cv=CV, error_score="raise"
            )


def test_separate_fit_then_transform_is_caught(X, y, classifier):
    """``fit`` and ``transform`` as two calls leaks exactly as much as one call.

    Tracking the transformer rather than only the ``fit_transform`` return value
    is what makes this reachable -- a design that watched ``fit_transform``
    alone would report this contaminated run as clean.
    """
    with pytest.raises(LeakageError, match="StandardScaler"):
        with leakguard.guard():
            scaler = StandardScaler()
            scaler.fit(X)  # learns from every row
            leaked = scaler.transform(X)
            cross_val_score(
                leakguard.wrap(classifier), leaked, y, cv=CV, error_score="raise"
            )


def test_fit_on_superset_transform_on_subset_is_caught(X, y, classifier):
    """Fitting on everything then transforming only part still carries the leak."""
    subset = X.iloc[:40]
    with pytest.raises(LeakageError, match="StandardScaler"):
        with leakguard.guard():
            scaler = StandardScaler().fit(X)
            leaked = scaler.transform(subset)
            cross_val_score(
                leakguard.wrap(classifier),
                leaked,
                y.loc[subset.index],
                cv=CV,
                error_score="raise",
            )


def test_leak_inside_grid_search_is_caught(X, y, classifier):
    with pytest.raises(LeakageError):
        with leakguard.guard():
            leaked = StandardScaler().fit_transform(X)
            search = GridSearchCV(
                leakguard.wrap(classifier),
                {"pipeline__clf__C": [0.1, 1.0]},
                cv=CV,
                error_score="raise",
            )
            search.fit(leaked, y)


def test_leak_inside_cross_validate_is_caught(X, y, classifier):
    with pytest.raises(LeakageError):
        with leakguard.guard():
            leaked = StandardScaler().fit_transform(X)
            cross_validate(
                leakguard.wrap(classifier), leaked, y, cv=CV, error_score="raise"
            )


def test_swallowed_leak_is_still_reported_at_guard_exit(X, y, classifier):
    """``cross_val_score`` converts fit failures into a warning and ``nan``.

    Without the exit-time safety net the user would see a degraded score and no
    indication that leakage was the reason. Here only two of the four folds are
    contaminated, so sklearn warns rather than raising, and the run completes
    "successfully" -- which is exactly the silent case worth catching.
    """
    with pytest.raises(LeakageError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with leakguard.guard():
                part = StandardScaler().fit_transform(X.iloc[:30])
                combined = pd.concat([part, X.iloc[30:]])
                scores = cross_val_score(leakguard.wrap(classifier), combined, y, cv=CV)
                assert np.isnan(scores).any(), "expected sklearn to degrade silently"


def test_error_names_the_transformer_and_the_out_of_fold_rows(X, y, classifier):
    with pytest.raises(LeakageError) as excinfo:
        with leakguard.guard():
            leaked = StandardScaler().fit_transform(X)
            cross_val_score(
                leakguard.wrap(classifier), leaked, y, cv=CV, error_score="raise"
            )

    message = str(excinfo.value)
    assert "StandardScaler" in message
    assert "not in this training fold" in message
    assert "row-" in message, "specific offending row labels must be shown"
    assert "leakguard.wrap()" in message, "the message must say how to fix it"


def test_direct_fit_on_a_manual_split_is_caught(X, y, correct_pipeline):
    """No cross-validation involved: the check fires on any single ``fit``."""
    train_index = X.index[:40]
    with pytest.raises(LeakageError):
        with leakguard.guard():
            leaked = StandardScaler().fit_transform(X)  # fitted before splitting
            leakguard.wrap(correct_pipeline).fit(
                leaked.loc[train_index], y.loc[train_index]
            )
