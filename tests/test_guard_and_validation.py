"""Guard mechanics, input validation, and the wrapper's sklearn interface.

The refusals tested here all follow one rule: when leakguard cannot perform its
check, it raises rather than returning quietly. A checker that inspects nothing
and reports nothing produces confidence without evidence, which is the worst
outcome this package has.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.base import clone, is_classifier
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import leakguard
from leakguard import LeakageError, LeakGuardConfigurationError
from leakguard._tracking import PATCHED_METHODS, is_stateful, row_labels

CV = KFold(n_splits=4)


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


def test_numpy_input_is_refused_not_silently_passed(X, y, classifier):
    """A bare array carries no row identity, so the check is impossible."""
    with pytest.raises(LeakGuardConfigurationError, match="pandas DataFrame"):
        with leakguard.guard():
            leakguard.wrap(classifier).fit(X.to_numpy(), y.to_numpy())


def test_duplicate_index_is_refused(y, classifier):
    """Provenance is set arithmetic over labels; duplicates make it wrong."""
    frame = pd.DataFrame(
        np.random.default_rng(0).normal(size=(6, 2)),
        index=["a", "b", "c", "a", "b", "c"],
    )
    target = pd.Series([0, 1, 0, 1, 0, 1], index=frame.index)
    with pytest.raises(LeakGuardConfigurationError, match="unique index"):
        with leakguard.guard():
            leakguard.wrap(classifier).fit(frame, target)


def test_fitting_without_an_active_guard_is_refused(X, y, classifier):
    """Silence here would be a false negative dressed up as a pass."""
    assert not leakguard.is_active()
    with pytest.raises(LeakGuardConfigurationError, match="not tracking"):
        leakguard.wrap(classifier).fit(X, y)


def test_the_no_guard_message_mentions_the_n_jobs_trap(X, y, classifier):
    """joblib workers get a fresh process with no tracking state.

    That surfaces as this same error, so the message has to name the cause --
    otherwise ``n_jobs=2`` looks like an unrelated configuration bug.
    """
    with pytest.raises(LeakGuardConfigurationError, match="n_jobs"):
        leakguard.wrap(classifier).fit(X, y)


def test_nested_guards_are_refused(X):
    with pytest.raises(LeakGuardConfigurationError, match="cannot be nested"):
        with leakguard.guard():
            with leakguard.guard():
                pass


# --------------------------------------------------------------------------
# Guard lifecycle
# --------------------------------------------------------------------------


def test_patches_are_installed_only_inside_the_guard():
    assert "fit" not in StandardScaler.__dict__ or not _is_patched(StandardScaler, "fit")
    with leakguard.guard():
        assert _is_patched(StandardScaler, "fit")
        assert _is_patched(StandardScaler, "transform")
    assert not _is_patched(StandardScaler, "fit")


def _is_patched(cls: type, method: str) -> bool:
    function = cls.__dict__.get(method)
    return function is not None and getattr(function, "__wrapped__", None) is not None


def test_patches_are_removed_even_when_the_block_raises():
    with pytest.raises(RuntimeError):
        with leakguard.guard():
            raise RuntimeError("boom")
    assert not _is_patched(StandardScaler, "fit")
    assert not leakguard.is_active()


def test_inherited_methods_are_not_pinned_onto_subclasses():
    """Removing a patch must restore inheritance, not freeze a copy in place.

    ``StandardScaler`` inherits ``fit_transform`` from ``TransformerMixin``. If
    the patch were removed with ``setattr`` rather than ``delattr``, the
    subclass would keep its own copy forever and stop tracking base-class
    changes.
    """
    had_own = "fit_transform" in StandardScaler.__dict__
    with leakguard.guard():
        pass
    assert ("fit_transform" in StandardScaler.__dict__) == had_own


def test_transform_output_config_is_restored():
    before = sklearn.get_config()["transform_output"]
    with leakguard.guard():
        assert sklearn.get_config()["transform_output"] == "pandas"
    assert sklearn.get_config()["transform_output"] == before


def test_transform_output_is_restored_after_an_exception():
    before = sklearn.get_config()["transform_output"]
    with pytest.raises(RuntimeError):
        with leakguard.guard():
            raise RuntimeError("boom")
    assert sklearn.get_config()["transform_output"] == before


def test_is_active_reflects_the_guard():
    assert not leakguard.is_active()
    with leakguard.guard():
        assert leakguard.is_active()
    assert not leakguard.is_active()


def test_raise_on_exit_false_lets_the_caller_handle_it(X, y, classifier):
    with leakguard.guard(raise_on_exit=False) as active:
        leaked = StandardScaler().fit_transform(X)
        with pytest.raises(LeakageError):
            leakguard.wrap(classifier).fit(leaked.iloc[:40], y.iloc[:40])
    assert len(active.leaks) == 1


def test_leaks_is_empty_on_a_clean_run(X, y, correct_pipeline):
    with leakguard.guard() as active:
        cross_val_score(
            leakguard.wrap(correct_pipeline), X, y, cv=CV, error_score="raise"
        )
    assert active.leaks == []


# --------------------------------------------------------------------------
# Helper behaviour
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transformer, expected",
    [(StandardScaler(), True), (FunctionTransformer(np.abs), False)],
    ids=["stateful", "stateless"],
)
def test_is_stateful_ignores_bookkeeping_attributes(X, transformer, expected):
    """Both set ``n_features_in_``; only one of them learned from the data."""
    transformer.fit(X)
    assert hasattr(transformer, "n_features_in_")
    assert is_stateful(transformer) is expected


def test_row_labels_returns_none_without_an_index():
    assert row_labels(np.zeros((3, 2))) is None
    assert row_labels(pd.DataFrame({"a": [1, 2]}, index=["x", "y"])).tolist() == ["x", "y"]


def test_patched_methods_are_the_three_that_matter():
    assert set(PATCHED_METHODS) == {"fit", "fit_transform", "transform"}


# --------------------------------------------------------------------------
# The wrapper as a scikit-learn estimator
# --------------------------------------------------------------------------


def test_wrap_returns_a_leakguard(classifier):
    wrapped = leakguard.wrap(classifier)
    assert isinstance(wrapped, leakguard.LeakGuard)
    assert wrapped.pipeline is classifier


def test_wrapper_is_clonable_and_exposes_nested_params(correct_pipeline):
    wrapped = leakguard.wrap(correct_pipeline)
    assert "pipeline__clf__C" in wrapped.get_params(deep=True)
    assert isinstance(clone(wrapped), leakguard.LeakGuard)


def test_wrapper_reports_the_wrapped_estimator_type(classifier):
    """Without delegated tags, cross_val_score picks the wrong default scorer."""
    assert is_classifier(leakguard.wrap(classifier))


def test_wrapper_delegates_prediction_and_scoring(X, y, correct_pipeline):
    with leakguard.guard():
        wrapped = leakguard.wrap(correct_pipeline).fit(X, y)
        predictions = wrapped.predict(X)
        probabilities = wrapped.predict_proba(X)
        score = wrapped.score(X, y)

    assert predictions.shape == (len(X),)
    assert probabilities.shape == (len(X), 2)
    assert 0.0 <= score <= 1.0
    assert list(wrapped.classes_) == [0, 1]


def test_wrapper_delegates_decision_function(X, y, correct_pipeline):
    with leakguard.guard():
        wrapped = leakguard.wrap(correct_pipeline).fit(X, y)
        assert wrapped.decision_function(X).shape == (len(X),)


def test_wrapper_exposes_transform_only_when_the_pipeline_does(X, y, classifier):
    from sklearn.pipeline import Pipeline

    assert not hasattr(leakguard.wrap(classifier), "transform")
    transformer_only = Pipeline([("scale", StandardScaler())])
    with leakguard.guard():
        wrapped = leakguard.wrap(transformer_only).fit(X, y)
        assert wrapped.transform(X).shape == X.shape


def test_wrapper_refits_a_clone_leaving_the_original_untouched(X, y, correct_pipeline):
    with leakguard.guard():
        wrapped = leakguard.wrap(correct_pipeline).fit(X, y)
    assert wrapped.pipeline is correct_pipeline
    assert wrapped.pipeline_ is not correct_pipeline
    assert not hasattr(correct_pipeline.named_steps["scale"], "mean_")


# --------------------------------------------------------------------------
# Data leakguard cannot see, and must not crash on
# --------------------------------------------------------------------------


def test_numpy_work_inside_the_guard_is_invisible_but_harmless(X, y, classifier):
    """A transformer fitted on a bare array records nothing and raises nothing.

    There is no row identity to record, so leakguard has no opinion about it.
    That is a documented blind spot rather than a clean bill of health -- the
    important part is that it degrades quietly instead of crashing, and that the
    subsequent DataFrame-based check still works.
    """
    with leakguard.guard() as active:
        StandardScaler().fit_transform(X.to_numpy())  # invisible: no index
        cross_val_score(
            leakguard.wrap(classifier), X, y, cv=CV, error_score="raise"
        )
    assert active.leaks == []


def test_output_without_an_index_records_nothing(X):
    """Output that carries no row labels cannot be attributed, so it is skipped.

    While a guard is active ``transform_output`` is forced to ``"pandas"``, so
    sklearn's own transformers always return something indexed and this branch
    is defensive rather than routine. It is exercised directly because the
    alternative to skipping is iterating over ``None``.
    """
    from leakguard._tracking import _tracker

    with leakguard.guard():
        scaler = StandardScaler().fit(X)  # fit rows recorded from the frame
        assert _tracker.provenance == {}
        _tracker.note_output(scaler, np.zeros((len(X), 2)))  # no index on the output
        assert _tracker.provenance == {}, "an unindexed output must taint nothing"


def test_tags_fall_back_when_no_pipeline_is_set():
    """``LeakGuard()`` with no pipeline must still be introspectable by sklearn."""
    assert leakguard.LeakGuard().__sklearn_tags__() is not None
