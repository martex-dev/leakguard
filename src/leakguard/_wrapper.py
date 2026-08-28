"""The estimator wrapper: where the provenance check fires."""

from __future__ import annotations

from typing import Any, Callable

from sklearn.base import BaseEstimator, clone
from sklearn.utils.metaestimators import available_if

from leakguard import _tracking

__all__ = ["LeakGuard", "wrap"]


def _pipeline_has(method: str) -> Callable[[Any], bool]:
    def check(self: LeakGuard) -> bool:
        return self.pipeline is not None and hasattr(self.pipeline, method)

    return check


class LeakGuard(BaseEstimator):
    """Wrap a pipeline so that every ``fit`` is checked for out-of-fold statistics.

    ``fit`` is the moment the current training fold becomes known: the row labels
    of the ``X`` handed to it *are* the fold. Everything else -- ``predict``,
    ``score``, ``transform`` -- is delegated to the wrapped pipeline unchanged.

    The wrapper does not inspect the pipeline's own steps, and does not need to:
    a ``Pipeline`` can only fit a step on the rows it was given, so it cannot be
    the source of the leak. What the check reads is provenance recorded by
    :class:`leakguard.guard` for transformer fits anywhere in the process.

    A guard must already be active. If it is not, ``fit`` raises rather than
    passing quietly -- a checker that inspects nothing would report success it
    has no evidence for.

    Args:
        pipeline: The estimator to wrap. Usually an
            :class:`sklearn.pipeline.Pipeline`, but any fitted-by-``fit``
            estimator works.

    Raises:
        LeakGuardConfigurationError: If no guard is active, if ``X`` is not a
            pandas object, or if its index has duplicates.
        LeakageError: If the rows being trained on carry statistics derived from
            rows outside this fold.
    """

    def __init__(self, pipeline: Any = None) -> None:
        self.pipeline = pipeline

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> LeakGuard:
        """Check ``X`` for out-of-fold provenance, then fit the wrapped pipeline."""
        _tracking.check(X)
        self.pipeline_ = clone(self.pipeline)
        # The pipeline legitimately fits its own steps on this fold. Recording
        # that would taint these rows with these labels, which the next fold
        # would read as contamination -- the false-positive failure mode.
        with _tracking.suppressed():
            self.pipeline_.fit(X, y, **fit_params)
        return self

    @available_if(_pipeline_has("predict"))
    def predict(self, X: Any, **params: Any) -> Any:
        """Delegate to the fitted pipeline."""
        return self.pipeline_.predict(X, **params)

    @available_if(_pipeline_has("predict_proba"))
    def predict_proba(self, X: Any, **params: Any) -> Any:
        """Delegate to the fitted pipeline."""
        return self.pipeline_.predict_proba(X, **params)

    @available_if(_pipeline_has("decision_function"))
    def decision_function(self, X: Any) -> Any:
        """Delegate to the fitted pipeline."""
        return self.pipeline_.decision_function(X)

    @available_if(_pipeline_has("transform"))
    def transform(self, X: Any, **params: Any) -> Any:
        """Delegate to the fitted pipeline."""
        return self.pipeline_.transform(X, **params)

    @available_if(_pipeline_has("score"))
    def score(self, X: Any, y: Any = None, **params: Any) -> float:
        """Delegate to the fitted pipeline."""
        return self.pipeline_.score(X, y, **params)

    @property
    def classes_(self) -> Any:
        """Class labels, when the wrapped pipeline is a classifier."""
        return self.pipeline_.classes_

    def __sklearn_tags__(self) -> Any:
        """Present the wrapped estimator's tags.

        Without this, scikit-learn cannot tell whether the wrapper is a
        classifier or a regressor, and ``cross_val_score`` picks the wrong
        default scorer.
        """
        if self.pipeline is None:
            return super().__sklearn_tags__()
        return self.pipeline.__sklearn_tags__()


def wrap(pipeline: Any) -> LeakGuard:
    """Return ``pipeline`` wrapped in a :class:`LeakGuard`.

    Args:
        pipeline: The estimator to wrap.

    Returns:
        A :class:`LeakGuard` around ``pipeline``.
    """
    return LeakGuard(pipeline)
