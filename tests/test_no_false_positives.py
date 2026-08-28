"""Correct code that must NOT raise.

Equal in weight to ``test_detection``. A leakage detector that fires on clean
pipelines is worse than useless: people stop believing it, then remove it, and
the real leaks it would have caught go with it.

The subtle cases here are the repeated-run ones. Provenance is process-wide
mutable state, so the natural implementation bug is for fold 1's own legitimate
fitting to be recorded and then read as contamination by fold 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import leakguard

CV = KFold(n_splits=4)


def test_scaler_inside_the_pipeline_is_clean(X, y, correct_pipeline):
    """The textbook-correct arrangement must pass silently."""
    with leakguard.guard():
        scores = cross_val_score(
            leakguard.wrap(correct_pipeline), X, y, cv=CV, error_score="raise"
        )
    assert scores.shape == (4,)
    assert np.all(np.isfinite(scores))


def test_multi_step_pipeline_is_clean(X, y):
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer()),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=2)),
            ("clf", LogisticRegression()),
        ]
    )
    with leakguard.guard():
        scores = cross_val_score(
            leakguard.wrap(pipeline), X, y, cv=CV, error_score="raise"
        )
    assert np.all(np.isfinite(scores))


def test_column_transformer_inside_the_pipeline_is_clean(X, y):
    pipeline = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("scaled", StandardScaler(), ["a", "b"]),
                        ("imputed", SimpleImputer(), ["c", "d"]),
                    ]
                ),
            ),
            ("clf", LogisticRegression()),
        ]
    )
    with leakguard.guard():
        scores = cross_val_score(
            leakguard.wrap(pipeline), X, y, cv=CV, error_score="raise"
        )
    assert np.all(np.isfinite(scores))


def test_state_does_not_accumulate_across_folds(X, y, correct_pipeline):
    """Fold 1 fitting its own scaler must not contaminate fold 2.

    This is the false-positive failure mode the suppression counter exists to
    prevent. Without it, fold 1's rows would be recorded as tainted by fold 1's
    row set, and fold 2 -- which excludes some of those rows -- would read that
    as out-of-fold contamination and raise on entirely correct code.
    """
    with leakguard.guard():
        for _ in range(3):
            scores = cross_val_score(
                leakguard.wrap(correct_pipeline), X, y, cv=CV, error_score="raise"
            )
            assert np.all(np.isfinite(scores))


def test_repeated_guards_do_not_leak_state_between_each_other(X, y, correct_pipeline):
    for _ in range(3):
        with leakguard.guard():
            cross_val_score(
                leakguard.wrap(correct_pipeline), X, y, cv=CV, error_score="raise"
            )


def test_nested_cross_validation_is_clean(X, y, correct_pipeline):
    """GridSearchCV inside cross_val_score: many nested legitimate fits."""
    search = GridSearchCV(
        leakguard.wrap(correct_pipeline),
        {"pipeline__clf__C": [0.1, 1.0]},
        cv=KFold(2),
        error_score="raise",
    )
    with leakguard.guard():
        scores = cross_val_score(search, X, y, cv=KFold(2), error_score="raise")
    assert np.all(np.isfinite(scores))


def test_stateless_transformer_outside_the_pipeline_is_clean(X, y, classifier):
    """``FunctionTransformer`` derives nothing from the row set, so it cannot leak.

    Recording provenance for stateless transformers would be a pure
    false-positive generator: applying ``np.abs`` to every row before splitting
    is a legitimate, leak-free operation.
    """
    with leakguard.guard():
        transformed = FunctionTransformer(np.abs).fit_transform(X)
        scores = cross_val_score(
            leakguard.wrap(classifier), transformed, y, cv=CV, error_score="raise"
        )
    assert np.all(np.isfinite(scores))


def test_fit_on_the_training_split_only_is_clean(X, y, classifier):
    """The correct manual pattern: fit on train, transform train and test separately.

    The scaler sees only training rows, so every row it touched is inside the
    fold that is subsequently fitted. Nothing out-of-fold is involved and
    leakguard must stay quiet.
    """
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, shuffle=False)
    with leakguard.guard():
        scaler = StandardScaler().fit(X_train)
        scaled_train = scaler.transform(X_train)
        leakguard.wrap(classifier).fit(scaled_train, y_train)


def test_fitting_on_all_rows_then_training_on_all_rows_is_clean(X, y, classifier):
    """No split, no fold, nothing outside it. Not a leak, and must not be flagged."""
    with leakguard.guard():
        scaled = StandardScaler().fit_transform(X)
        leakguard.wrap(classifier).fit(scaled, y)


def test_non_contiguous_and_datetime_indices_are_clean(y, correct_pipeline):
    """Row labels need not be strings or contiguous integers."""
    n = len(y)
    for index in (
        pd.RangeIndex(1000, 1000 + n * 3, 3),
        pd.date_range("2024-01-01", periods=n, freq="D"),
    ):
        frame = pd.DataFrame(
            np.random.default_rng(2).normal(size=(n, 4)), columns=list("abcd"), index=index
        )
        target = pd.Series(y.to_numpy(), index=index)
        with leakguard.guard():
            scores = cross_val_score(
                leakguard.wrap(correct_pipeline), frame, target, cv=CV, error_score="raise"
            )
        assert np.all(np.isfinite(scores))


def test_cross_validate_on_a_clean_pipeline_reports_no_leaks(X, y, correct_pipeline):
    with leakguard.guard() as active:
        cross_validate(
            leakguard.wrap(correct_pipeline), X, y, cv=CV, error_score="raise"
        )
    assert active.leaks == []
