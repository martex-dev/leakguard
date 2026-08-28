"""Catch preprocessing leakage at ``fit()`` time, at runtime.

The leak this package exists to catch looks correct on the page::

    X_scaled = StandardScaler().fit_transform(X)      # <- fitted on everything
    scores = cross_val_score(model, X_scaled, y, cv=5)

Every fold's "test" rows contributed to the mean and variance that every fold's
training rows were scaled by. The score is optimistic and nothing in the code
looks wrong. Static linters cannot see it, because whether it is a leak depends
on runtime data flow rather than on code structure.

leakguard tracks, per row, which other rows influenced its values, and raises
when a training fold turns out to be carrying statistics from outside itself::

    import leakguard

    with leakguard.guard():
        X_scaled = StandardScaler().fit_transform(X)
        cross_val_score(leakguard.wrap(pipeline), X_scaled, y,
                        cv=cv, error_score="raise")

Requires ``X`` as a pandas DataFrame with a unique index; row identity is the
whole mechanism and a bare numpy array carries none, so leakguard raises rather
than running and detecting nothing. See ``docs/design-row-identity.md`` for why,
and the README for what this does and does not catch.

Pairs with `purged-cv <https://github.com/martex-dev/purged-cv>`_, which fixes
the *splitting* for time-series data. purged-cv makes the folds honest;
leakguard checks that nothing contaminated them before they were used.
"""

from leakguard._errors import LeakageError, LeakGuardConfigurationError, LeakGuardError
from leakguard._tracking import guard, is_active
from leakguard._wrapper import LeakGuard, wrap

__all__ = [
    "LeakGuard",
    "LeakGuardConfigurationError",
    "LeakGuardError",
    "LeakageError",
    "guard",
    "is_active",
    "wrap",
    "__version__",
]

__version__ = "0.1.0.dev0"
