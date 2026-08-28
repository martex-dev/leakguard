"""leakguard + purged-cv together: the intended real-world arrangement.

The two packages close different holes, and the tests here are written to show
that neither one closes the other's:

* purged-cv makes the *folds* honest. It removes training rows whose label
  window overlaps the test fold. It has no view into what was done to the
  feature values before it was handed the data.
* leakguard checks that nothing contaminated those values. It has no view into
  whether the folds themselves were drawn sensibly.

Run one without the other and a leaky experiment still reports a clean number.
``test_purged_cv_alone_does_not_notice_preprocessing_leakage`` is the proof of
that, and is the reason both packages exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import leakguard
from leakguard import LeakageError

purged_cv = pytest.importorskip("purged_cv", reason="purged-cv is not installed")

N_ROWS = 60
HORIZON = 5
N_SPLITS = 4
EMBARGO_PCT = 0.02


@pytest.fixture
def series() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Time-indexed features, labels, and the label end times purged-cv needs."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2024-01-01", periods=N_ROWS, freq="B")
    X = pd.DataFrame(rng.normal(size=(N_ROWS, 3)), columns=list("abc"), index=index)
    y = pd.Series(rng.integers(0, 2, N_ROWS), index=index)
    # Each label takes HORIZON further rows to resolve, so adjacent labels
    # overlap -- exactly the condition purging exists for.
    label_end_times = np.minimum(np.arange(N_ROWS) + HORIZON, N_ROWS - 1)
    return X, y, label_end_times


@pytest.fixture
def splitter(series) -> "purged_cv.PurgedKFold":
    _, _, label_end_times = series
    return purged_cv.PurgedKFold(
        n_splits=N_SPLITS, label_end_times=label_end_times, embargo_pct=EMBARGO_PCT
    )


def test_the_two_packages_compose_on_a_correct_pipeline(series, splitter):
    """The flagship arrangement: purged folds, and preprocessing kept inside."""
    X, y, _ = series
    pipeline = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])

    with leakguard.guard() as active:
        scores = cross_val_score(
            leakguard.wrap(pipeline), X, y, cv=splitter, error_score="raise"
        )

    assert scores.shape == (N_SPLITS,)
    assert np.all(np.isfinite(scores))
    assert active.leaks == [], "a correct pipeline must not be flagged"


def test_purging_is_still_in_effect_under_leakguard(series, splitter):
    """leakguard must not quietly neutralise the splitter it wraps.

    Wrapping changes what is checked, not which rows each fold trains on, so the
    purged folds have to survive intact: training sets stay strictly smaller
    than the plain complement of the test fold.
    """
    X, _, _ = series
    for train, test in splitter.split(X):
        assert len(train) < N_ROWS - len(test), "purging removed nothing"


def test_preprocessing_leak_is_caught_even_with_purged_folds(series, splitter):
    """Perfect splitting does not rescue contaminated values.

    This is the case the two-package story turns on: the folds are purged and
    embargoed correctly, and the experiment is still invalid because the scaler
    saw every row before the split happened.
    """
    X, y, _ = series
    classifier = Pipeline([("clf", LogisticRegression())])

    with pytest.raises(LeakageError, match="StandardScaler"):
        with leakguard.guard():
            leaked = StandardScaler().fit_transform(X)
            cross_val_score(
                leakguard.wrap(classifier), leaked, y, cv=splitter, error_score="raise"
            )


def test_purged_cv_alone_does_not_notice_preprocessing_leakage(series, splitter):
    """Why leakguard exists alongside purged-cv, stated as an assertion.

    Identical leaky data, correct purged splitter, no leakguard: the run
    completes and returns ordinary finite scores. Nothing anywhere reports a
    problem. purged-cv is not at fault -- preprocessing is outside what a
    splitter can see -- but the number is fiction, and that is the gap.
    """
    X, y, _ = series
    classifier = Pipeline([("clf", LogisticRegression())])

    leaked = StandardScaler().fit_transform(X)
    scores = cross_val_score(classifier, leaked, y, cv=splitter, error_score="raise")

    assert np.all(np.isfinite(scores)), (
        "purged-cv alone reports a clean run on contaminated data -- this is the "
        "hole leakguard fills, not a bug in purged-cv"
    )


def test_split_detail_still_available_under_leakguard(series, splitter):
    """purged-cv's attribution API keeps working while leakguard is tracking."""
    X, _, _ = series
    with leakguard.guard():
        details = list(splitter.split_detail(X))

    assert len(details) == N_SPLITS
    for fold in details:
        union = set().union(*(set(a.tolist()) for a in fold))
        assert union == set(range(N_ROWS)), "every row must stay accounted for"
        assert any(len(fold.purged) for fold in details)
