"""What leakguard catches, and what it costs you not to catch it.

Run with ``python examples/leakage_demo.py``.

The dataset is pure noise: 2000 random features, a random binary label, no
relationship between them. The honest accuracy is 0.500.

Selecting the 10 "best" features *before* cross-validation lets the selector see
every label, including the ones each fold is about to be tested on. Out of 2000
noise columns, some will correlate with the labels by chance -- and the selector
finds exactly those. The model then scores well on a dataset containing nothing.

The code that does this looks completely reasonable, which is the point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

import leakguard

N_SAMPLES = 200
N_FEATURES = 2000
N_SELECTED = 10
N_SEEDS = 8


def make_no_signal_dataset(seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(N_SAMPLES, N_FEATURES)),
        index=[f"sample-{i:03d}" for i in range(N_SAMPLES)],
    )
    y = pd.Series(rng.integers(0, 2, N_SAMPLES), index=X.index)
    return X, y


def model() -> LogisticRegression:
    return LogisticRegression(max_iter=500)


def main() -> None:
    leaky_scores, correct_scores = [], []
    for seed in range(N_SEEDS):
        X, y = make_no_signal_dataset(seed)
        cv = KFold(5, shuffle=True, random_state=seed)

        selected = SelectKBest(f_classif, k=N_SELECTED).fit_transform(X, y)
        leaky_scores.append(cross_val_score(model(), selected, y, cv=cv).mean())

        pipeline = Pipeline(
            [("select", SelectKBest(f_classif, k=N_SELECTED)), ("clf", model())]
        )
        correct_scores.append(cross_val_score(pipeline, X, y, cv=cv).mean())

    print(
        f"{N_SAMPLES} samples, {N_FEATURES} pure-noise features, "
        f"top {N_SELECTED} selected, mean of {N_SEEDS} seeds."
    )
    print("True accuracy is 0.500 -- there is nothing in this data to learn.\n")
    print(f"{'arrangement':<44}{'accuracy':>10}{'inflation':>12}")
    print("-" * 66)
    for label, scores in [
        ("SelectKBest before cross_val_score  (leaky)", leaky_scores),
        ("SelectKBest inside the Pipeline  (correct)", correct_scores),
    ]:
        mean = float(np.mean(scores))
        print(f"{label:<44}{mean:>10.3f}{mean - 0.5:>+12.3f}")

    print("\nWhat leakguard does with the leaky version:\n")
    X, y = make_no_signal_dataset(0)
    try:
        with leakguard.guard():
            selected = SelectKBest(f_classif, k=N_SELECTED).fit_transform(X, y)
            cross_val_score(
                leakguard.wrap(Pipeline([("clf", model())])),
                selected,
                y,
                cv=KFold(5, shuffle=True, random_state=0),
                error_score="raise",
            )
        print("  nothing raised -- this should not happen")
    except leakguard.LeakageError as error:
        print("  " + str(error).replace("\n", "\n  "))


if __name__ == "__main__":
    main()
