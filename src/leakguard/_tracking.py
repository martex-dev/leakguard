"""Row-provenance tracking.

This module is the product. The reasoning behind every choice here is written up
in ``docs/design-row-identity.md``; the short version:

* A ``Pipeline`` is correct by construction -- it can only fit a step on the rows
  it was handed -- so instrumenting pipeline steps catches nothing. The leak
  happens *outside* the pipeline, before the data ever reaches it.
* Therefore the question is not "which rows did this step see" but "which rows
  influenced the numbers in this array". That is provenance tracking.
* Provenance is keyed by **pandas index label**, never by object identity.
  ``cross_val_score`` slices, producing a new array object per fold, so an
  identity-keyed registry finds nothing. Labels survive slicing, copying,
  ``clone`` and pickling.
"""

from __future__ import annotations

import functools
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np
from sklearn import get_config, set_config
from sklearn.utils import all_estimators

from leakguard._errors import LeakageError, LeakGuardConfigurationError

__all__ = ["Taint", "guard", "is_stateful", "row_labels"]

#: Attributes every fitted sklearn estimator sets whether or not it learned
#: anything from the data. Excluded from the stateful test so that a stateless
#: transformer such as ``FunctionTransformer`` is not mistaken for a stateful
#: one -- recording provenance for those would be a pure false-positive source.
BOOKKEEPING_ATTRIBUTES = frozenset({"n_features_in_", "feature_names_in_"})

#: ``fit`` and ``transform`` alone are not enough: 26 of scikit-learn's 84
#: transformer classes override ``fit_transform`` with a fused implementation
#: that never calls ``transform``, so it is patched too.
PATCHED_METHODS = ("fit", "fit_transform", "transform")

_MAX_ROWS_SHOWN = 5


@dataclass(frozen=True)
class Taint:
    """A record that some transformer's learned state reached certain rows.

    ``method`` is deliberately not part of this record. A ``fit_transform`` that
    is implemented as ``fit`` followed by ``transform`` passes through the patch
    twice; without a method field both passes produce an identical, deduplicated
    record instead of two near-duplicates that differ only in wording.

    Attributes:
        transformer: Class name of the transformer that was fitted.
        source_rows: The row labels the transformer was fitted on.
    """

    transformer: str
    source_rows: frozenset[Any]


def row_labels(obj: Any) -> np.ndarray | None:
    """Return ``obj``'s row labels, or ``None`` if it carries no index."""
    index = getattr(obj, "index", None)
    if index is None:
        return None
    try:
        return np.asarray(index)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def is_stateful(estimator: Any) -> bool:
    """Whether ``estimator`` learned anything from data beyond bookkeeping.

    A stateless transformer derives nothing from the row set, so passing data
    through one leaks nothing and must not be recorded.
    """
    try:
        attributes = vars(estimator)
    except TypeError:  # pragma: no cover - objects using __slots__
        return True
    return any(
        name.endswith("_") and not name.startswith("_") and name not in BOOKKEEPING_ATTRIBUTES
        for name in attributes
    )


class _Tracker:
    """Process-wide provenance state. One instance, module-level."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active: bool = False
        self.depth: int = 0
        self.provenance: dict[Any, dict[Taint, None]] = {}
        self.fit_rows: weakref.WeakKeyDictionary[Any, frozenset[Any]] = (
            weakref.WeakKeyDictionary()
        )
        self.detected: list[LeakageError] = []
        self.originals: dict[tuple[type, str], tuple[Callable[..., Any], bool]] = {}
        self.previous_output: Any = None

    @property
    def recording(self) -> bool:
        """True while provenance should be written.

        Suppressed inside :class:`~leakguard.LeakGuard.fit`: a pipeline fitting
        its own steps on its own training fold is the *correct* behaviour, and
        recording it would taint this fold's rows with this fold's labels, which
        the next fold would then read as out-of-fold contamination. That is the
        false-positive failure mode, and this flag is what prevents it.
        """
        return self.active and self.depth == 0

    def note_fit(self, transformer: Any, X: Any) -> None:
        labels = row_labels(X)
        if labels is None:
            return
        try:
            self.fit_rows[transformer] = frozenset(labels.tolist())
        except TypeError:  # pragma: no cover - transformer not weak-referenceable
            pass

    def note_output(self, transformer: Any, output: Any) -> None:
        source = self.fit_rows.get(transformer)
        if source is None or not is_stateful(transformer):
            return
        labels = row_labels(output)
        if labels is None:
            return
        taint = Taint(type(transformer).__name__, source)
        for label in labels.tolist():
            self.provenance.setdefault(label, {})[taint] = None

    def check(self, X: Any) -> None:
        """Raise if the rows in ``X`` carry out-of-fold statistics."""
        if not self.active:
            raise LeakGuardConfigurationError(
                "leakguard is not tracking, so it cannot verify anything about this "
                "fit. Wrap the code that prepares your data AND runs "
                "cross-validation in `with leakguard.guard():` -- the leak this "
                "package looks for happens before the pipeline is ever fitted, so "
                "tracking has to already be on when it happens.\n"
                "If you are seeing this from inside cross_val_score(n_jobs=2) or "
                "similar: joblib runs each fold in a separate process, which does "
                "not inherit the tracking state. Use n_jobs=1 under leakguard."
            )

        labels = row_labels(X)
        if labels is None:
            raise LeakGuardConfigurationError(
                f"leakguard needs a pandas DataFrame, got {type(X).__name__}. Row "
                "identity is the entire mechanism and a bare array carries none: "
                "there is no way to tell which original rows a fold's data came "
                "from. Rather than run and detect nothing, leakguard refuses. "
                "Pass X as a DataFrame with a meaningful index."
            )

        values = labels.tolist()
        fold = set(values)
        if len(fold) != len(values):
            raise LeakGuardConfigurationError(
                f"leakguard needs a unique index, but X has {len(values)} rows and "
                f"only {len(fold)} distinct labels. Provenance is set arithmetic "
                "over row labels, so duplicates would make the check silently "
                "wrong. Duplicate timestamps are common in time-series data; "
                "de-duplicate or use a unique surrogate index."
            )

        seen: dict[Taint, None] = {}
        for label in values:
            seen.update(dict.fromkeys(self.provenance.get(label, ())))

        for taint in seen:
            outside = taint.source_rows - fold
            if outside:
                error = LeakageError(_describe(taint, outside))
                self.detected.append(error)
                raise error


def _describe(taint: Taint, outside: frozenset[Any]) -> str:
    examples = sorted(outside, key=repr)[:_MAX_ROWS_SHOWN]
    shown = ", ".join(repr(row) for row in examples)
    if len(outside) > _MAX_ROWS_SHOWN:
        shown += f", ... ({len(outside) - _MAX_ROWS_SHOWN} more)"
    return (
        f"{taint.transformer} was fitted on {len(outside)} rows that are not in "
        f"this training fold.\n"
        f"  fitted on : {len(taint.source_rows)} rows\n"
        f"  out of fold: {len(outside)} of them, e.g. [{shown}]\n"
        f"Those rows' statistics are already baked into the values this fold is "
        f"training on, so any score from it is optimistic.\n"
        f"Fix: move {taint.transformer} inside the Pipeline you pass to "
        f"leakguard.wrap(), so it is refitted on each training fold instead of "
        f"once on everything."
    )


_tracker = _Tracker()


def _make_wrapper(original: Callable[..., Any], method: str) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Captured before the call: a transformer may mutate its input, and the
        # decision to record must reflect the state on entry.
        recording = _tracker.recording
        X = args[0] if args else kwargs.get("X")
        result = original(self, *args, **kwargs)
        if recording:
            if method in ("fit", "fit_transform") and X is not None:
                _tracker.note_fit(self, X)
            if method in ("transform", "fit_transform"):
                _tracker.note_output(self, result)
        return result

    return wrapper


def _install_patches() -> dict[tuple[type, str], tuple[Callable[..., Any], bool]]:
    """Wrap every sklearn transformer's fit/transform/fit_transform.

    Originals are captured for *all* classes before any patch is installed. That
    ordering matters: a subclass that inherits ``fit`` from a patched base would
    otherwise wrap an already-wrapped function and record twice.
    """
    originals: dict[tuple[type, str], tuple[Callable[..., Any], bool]] = {}
    for _, cls in all_estimators(type_filter="transformer"):
        for method in PATCHED_METHODS:
            function = getattr(cls, method, None)
            if function is None:
                continue
            originals[(cls, method)] = (function, method in cls.__dict__)

    for (cls, method), (function, _) in originals.items():
        setattr(cls, method, _make_wrapper(function, method))
    return originals


def _remove_patches(
    originals: dict[tuple[type, str], tuple[Callable[..., Any], bool]],
) -> None:
    for (cls, method), (function, was_defined_here) in originals.items():
        if was_defined_here:
            setattr(cls, method, function)
        else:
            # The class inherited it; deleting restores inheritance rather than
            # pinning a copy of the base implementation onto the subclass.
            try:
                delattr(cls, method)
            except AttributeError:  # pragma: no cover - defensive
                pass


class guard:
    """Track row provenance for everything that happens inside the block.

    Tracking must be active *before* the leaky call, because the leak this
    package exists to catch -- fitting a scaler on the whole dataset -- happens
    before the pipeline is ever constructed. So the block has to cover data
    preparation as well as cross-validation::

        with leakguard.guard():
            X_scaled = StandardScaler().fit_transform(X)     # recorded here
            cross_val_score(leakguard.wrap(pipe), X_scaled, y,
                            cv=cv, error_score="raise")      # raises here

    While active, ``transform_output`` is set to ``"pandas"`` so that row labels
    survive between pipeline steps, and restored on exit. Both the patches and
    that setting are removed on exit, including when the block raises.

    Args:
        raise_on_exit: If True (default), re-raise a detected
            :class:`~leakguard.LeakageError` when the block finishes normally.
            This is the safety net for ``cross_val_score``, which converts
            exceptions during ``fit`` into a warning and a ``nan`` score unless
            ``error_score="raise"`` is passed -- without it, leakage would be
            reported and then silently discarded. Set False if you intend to
            catch :class:`~leakguard.LeakageError` yourself inside the block.

    Raises:
        LeakGuardConfigurationError: If nested inside another active guard.
        LeakageError: On exit, if leakage was detected and swallowed.
    """

    def __init__(self, raise_on_exit: bool = True) -> None:
        self.raise_on_exit = raise_on_exit
        self.leaks: list[LeakageError] = []

    def __enter__(self) -> guard:
        if _tracker.active:
            raise LeakGuardConfigurationError(
                "leakguard.guard() is already active and cannot be nested -- the "
                "inner block would reset the provenance recorded by the outer one."
            )
        _tracker.reset()
        _tracker.originals = _install_patches()
        _tracker.previous_output = get_config()["transform_output"]
        set_config(transform_output="pandas")
        _tracker.active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        _remove_patches(_tracker.originals)
        set_config(transform_output=_tracker.previous_output)
        self.leaks = list(_tracker.detected)
        _tracker.reset()
        if exc_type is None and self.raise_on_exit and self.leaks:
            raise self.leaks[0]
        return False


@contextmanager
def suppressed() -> Iterator[None]:
    """Stop recording provenance for the duration of the block."""
    _tracker.depth += 1
    try:
        yield
    finally:
        _tracker.depth -= 1


def check(X: Any) -> None:
    """Raise if the rows in ``X`` carry statistics from outside this fold."""
    _tracker.check(X)


def is_active() -> bool:
    """Whether a :class:`guard` is currently tracking in this process."""
    return _tracker.active
