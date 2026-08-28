"""Proof that the leak leakguard catches is worth catching.

The rest of the suite checks that detection fires where it should and stays
quiet where it should. This file establishes the premise underneath all of it:
that the pattern being detected genuinely corrupts a result, and by how much.

Construction: 2000 pure-noise features, a random binary label, no relationship
between them. The honest accuracy is 0.500. Selecting the ten "best" features
before cross-validating lets the selector see every label, and out of 2000 noise
columns some correlate with the labels by chance -- so it finds precisely those.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

import leakguard
from leakguard import LeakageError

N_SAMPLES = 200
N_FEATURES = 2000
N_SELECTED = 10
N_SEEDS = 6
CHANCE = 0.5


def make_no_signal_dataset(seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(N_SAMPLES, N_FEATURES)),
        index=[f"sample-{i:03d}" for i in range(N_SAMPLES)],
    )
    y = pd.Series(rng.integers(0, 2, N_SAMPLES), index=X.index)
    return X, y


def _model() -> LogisticRegression:
    return LogisticRegression(max_iter=500)


@pytest.fixture(scope="module")
def scores() -> dict[str, np.ndarray]:
    leaky, correct = [], []
    for seed in range(N_SEEDS):
        X, y = make_no_signal_dataset(seed)
        cv = KFold(5, shuffle=True, random_state=seed)

        selected = SelectKBest(f_classif, k=N_SELECTED).fit_transform(X, y)
        leaky.append(cross_val_score(_model(), selected, y, cv=cv).mean())

        pipeline = Pipeline(
            [("select", SelectKBest(f_classif, k=N_SELECTED)), ("clf", _model())]
        )
        correct.append(cross_val_score(pipeline, X, y, cv=cv).mean())
    return {"leaky": np.array(leaky), "correct": np.array(correct)}


def test_the_data_really_has_no_signal(scores: dict[str, np.ndarray]) -> None:
    """If the correct arrangement scored above chance, the premise would be false."""
    assert CHANCE - 0.06 < scores["correct"].mean() < CHANCE + 0.06


def test_selecting_features_before_cross_validation_inflates_the_score(
    scores: dict[str, np.ndarray],
) -> None:
    """The failure mode, measured: roughly +0.2 accuracy out of thin air."""
    assert scores["leaky"].mean() > 0.65
    assert scores["leaky"].mean() - scores["correct"].mean() > 0.15


def test_the_inflation_holds_on_every_seed(scores: dict[str, np.ndarray]) -> None:
    """Not an averaging artefact."""
    gaps = scores["leaky"] - scores["correct"]
    assert np.all(gaps > 0.10), f"weakest seed gap was {gaps.min():.3f}"


def test_leakguard_raises_on_the_inflated_arrangement() -> None:
    """The whole point: the run that produced ~0.73 does not complete quietly."""
    X, y = make_no_signal_dataset(0)
    with pytest.raises(LeakageError, match="SelectKBest"):
        with leakguard.guard():
            selected = SelectKBest(f_classif, k=N_SELECTED).fit_transform(X, y)
            cross_val_score(
                leakguard.wrap(Pipeline([("clf", _model())])),
                selected,
                y,
                cv=KFold(5, shuffle=True, random_state=0),
                error_score="raise",
            )


def test_leakguard_stays_quiet_on_the_correct_arrangement() -> None:
    """The same selector, moved inside the pipeline, must pass without complaint."""
    X, y = make_no_signal_dataset(0)
    pipeline = Pipeline(
        [("select", SelectKBest(f_classif, k=N_SELECTED)), ("clf", _model())]
    )
    with leakguard.guard() as active:
        result = cross_val_score(
            leakguard.wrap(pipeline),
            X,
            y,
            cv=KFold(5, shuffle=True, random_state=0),
            error_score="raise",
        )
    assert active.leaks == []
    assert np.all(np.isfinite(result))
