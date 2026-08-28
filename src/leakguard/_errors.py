"""Exception types.

Two distinct failure modes, deliberately not merged:

* :class:`LeakageError` means leakage was *found*. It is a result.
* :class:`LeakGuardConfigurationError` means leakguard **could not look**. It is
  not a clean bill of health, and conflating the two would let a silent false
  negative masquerade as a pass -- the worst outcome this package has.
"""

from __future__ import annotations

__all__ = ["LeakGuardConfigurationError", "LeakGuardError", "LeakageError"]


class LeakGuardError(Exception):
    """Base class for every error leakguard raises."""


class LeakageError(LeakGuardError):
    """Data used for training carries statistics derived from out-of-fold rows."""


class LeakGuardConfigurationError(LeakGuardError):
    """leakguard cannot perform its check, so it refuses to run.

    Raised rather than returning quietly, because a checker that silently
    inspects nothing is worse than no checker: it produces confidence without
    evidence.
    """
