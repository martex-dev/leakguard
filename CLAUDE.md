# leakguard

The runtime sibling of purged-cv: wraps an sklearn `Pipeline` and raises at
`fit()` time if it detects data leakage that static analysis can't catch —
specifically, fold-crossing overlap and target-leakage-via-preprocessing
(e.g. scaling/imputing on the full dataset before splitting).

Target: a small, sharp, pip-installable package. Same brand family as
purged-cv — a user who reaches for one should discover the other.
Budget ceiling: $0.

## Why this exists (read before making design calls)

purged-cv prevents leakage *if the user remembers to use it*. Most leakage
in practice isn't "forgot to purge" — it's "fit a scaler/imputer/encoder on
the whole dataset before splitting," which silently leaks test-set
statistics into training. This is extremely common, extremely hard to
notice by reading code (it looks correct), and static linters can't catch
it because it depends on *runtime* data flow, not code structure.

leakguard's job: at `fit()` time, tell whether the data being trained on
carries statistics derived from rows outside the current training fold.
This is a runtime check, which is what makes it a genuine complement to
purged-cv rather than a duplicate — purged-cv fixes the *splitting*,
leakguard catches *preprocessing leakage* regardless of how good the
splitting was.

Note the mechanism this implies, because it is not the obvious one: a
`Pipeline` is already correct by construction — it can only fit a step on
the rows it was handed — so instrumenting Pipeline *steps* would catch
essentially nothing. The check has to be on **row provenance**: which rows
influenced the values in this array. The `LeakGuard` wrapper is where the
check *fires* (its `fit()` is how we learn what the current fold is), but
what it *observes* is sklearn transformer fits anywhere in the process.
See `docs/design-row-identity.md`.

## v1 scope — what ships

- `LeakGuard` wrapper (or `wrap(pipeline)` function) around an sklearn
  `Pipeline`. While it is fitting, it observes `fit_transform` calls on
  sklearn transformers **process-wide**, not only on the wrapped
  pipeline's own steps — see the mechanism note above for why step-only
  interception would be a no-op
- Detects the core case: a stateful transformer (scaler, imputer, encoder,
  feature selector) fit on a row-set that is not a subset of the current
  training fold, whose output then reaches training. This requires
  tracking row identity — and row *provenance* — via the pandas index,
  not array shape
- Raises a clear, specific exception naming the offending transformer and
  the out-of-fold rows — not just "leakage detected," but "StandardScaler
  was fit on N rows outside this training fold: [specific info]"
- Works with sklearn's `cross_val_score` / `cross_validate` /
  `GridSearchCV`, including when combined with purged-cv's splitter —
  test that combination explicitly, it's the intended real-world use case
- Test suite with intentionally leaky pipelines (fit-before-split) that
  must raise, and correct pipelines (fit-inside-CV-loop only) that must
  not raise — both directions matter, false positives make the tool
  unusable

### Input contract: pandas required, raw numpy is a hard error

leakguard requires `X` as a **pandas DataFrame with a unique index**, and
raises a configuration error on a raw numpy array rather than running.

This is a real user-facing constraint, decided deliberately, not an
oversight. Row identity is the whole mechanism, and a bare ndarray carries
none: the pandas index is the only carrier verified to survive sklearn's
`_safe_indexing` (CV fold slicing), `clone`, and pickling. ndarray
subclasses are stripped by `check_array`, and `id()`-keyed registries die
at the CV slice boundary — both were prototyped and both failed. See
`docs/design-row-identity.md` §1.3.

Given no way to track identity, the only two options are "raise" and
"run and silently detect nothing." Per the correctness discipline below,
a silent false negative is the worst possible outcome for this package,
so leakguard refuses to run instead. A non-unique index is refused for the
same reason — the provenance check is set arithmetic over row labels, and
duplicate labels make it wrong (relevant for time-series data with
repeated timestamps, i.e. exactly purged-cv's use case).

## Explicitly NOT in v1 (don't build unless asked)

- Target leakage from **non-sklearn** feature engineering — raw pandas or
  numpy math the user writes by hand (e.g. `df['x'] /= df['x'].mean()`,
  or a feature script that computes a column-wide statistic before the
  data ever reaches sklearn). leakguard observes `fit`/`fit_transform`
  calls on sklearn transformers; hand-rolled arithmetic is invisible to
  it and always will be. Say this plainly in the README.

  **This exclusion is about the *kind of code*, not about *where it runs*.**
  An sklearn transformer called outside a `Pipeline` object — e.g.
  `X_scaled = StandardScaler().fit_transform(X)` before `cross_val_score`
  — is squarely **in scope**. It is in fact the headline case this package
  exists to catch, and it is caught by tracking row provenance, not by
  instrumenting Pipeline steps. (An earlier draft of this file said the
  exclusion covered anything "outside the Pipeline object," which would
  have ruled out the flagship example. See
  `docs/design-row-identity.md` §1.1.)
- Deep learning / PyTorch pipeline support
- Auto-fixing detected leakage — the job is to raise loudly, not to
  silently "fix" the pipeline
- A GUI or dashboard — this is a library, use in CI/tests

## Correctness discipline

- False negatives (missed real leakage) defeat the purpose of the tool.
  False positives (flagging correct pipelines) make people uninstall it.
  Both failure modes get equal test coverage — don't optimize one at the
  expense of the other.
- The row-identity tracking mechanism is the hard part and the actual
  product — spend the design time there, not on the exception message
  formatting.
- Be explicit in docs about what leakguard does NOT catch (see scope
  above) — a false sense of total safety is worse than a narrower tool
  that's honest about its limits. Same principle as ScamLens's "AI
  analysis, not a guarantee" disclosure.

## Conventions

- PEP 8 / Black formatting, type hints throughout (same as purged-cv —
  these two packages should feel like they came from the same author)
- `pytest`, near-100% coverage on the interception/detection logic
- Package structure: `src/leakguard/`, tests in `tests/`
- Cross-reference purged-cv in the README ("use together with purged-cv
  for splitting + runtime leakage detection") — this is a deliberate
  two-package portfolio story, make that visible

## Working style for this project

- Build after purged-cv is stable — leakguard's test suite should exercise
  the combination with purged-cv's splitter, so purged-cv needs to exist
  and work first
- Explain the row-identity tracking design before implementing it — this
  is the one genuinely hard design decision in the package and worth
  getting right the first time rather than iterating in code
- Flag if sklearn's Pipeline internals (step introspection, `fit_transform`
  call order) have changed in a way that affects how instrumentation
  should work — check current sklearn source/docs rather than assuming
