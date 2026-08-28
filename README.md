# leakguard

Runtime detection of preprocessing data leakage in scikit-learn pipelines.
Raises at `fit()` time when the data being trained on carries statistics
derived from rows outside the current fold.

The leak it exists to catch looks completely correct on the page:

```python
X_selected = SelectKBest(f_classif, k=10).fit_transform(X, y)   # <- fitted on everything
scores = cross_val_score(model, X_selected, y, cv=5)
```

Every fold's test rows helped choose those features. Nothing in the code looks
wrong, and no linter can tell you otherwise — whether this is a leak depends on
runtime data flow, not on code structure.

## The problem, measured

`examples/leakage_demo.py` builds a dataset with **no signal in it at all**:
2000 random features, a random binary label, no relationship between them. The
honest accuracy is 0.500.

```
200 samples, 2000 pure-noise features, top 10 selected, mean of 8 seeds.
True accuracy is 0.500 -- there is nothing in this data to learn.

arrangement                                   accuracy   inflation
------------------------------------------------------------------
SelectKBest before cross_val_score  (leaky)      0.731      +0.231
SelectKBest inside the Pipeline  (correct)       0.495      -0.005
```

Out of 2000 noise columns some correlate with the labels by chance, and a
selector shown every label finds exactly those. The result is a model that
scores 0.73 on nothing.

Under leakguard, that run does not complete quietly:

```
SelectKBest was fitted on 40 rows that are not in this training fold.
  fitted on : 200 rows
  out of fold: 40 of them, e.g. ['sample-004', 'sample-005', ... (35 more)]
Those rows' statistics are already baked into the values this fold is training
on, so any score from it is optimistic.
Fix: move SelectKBest inside the Pipeline you pass to leakguard.wrap(), so it is
refitted on each training fold instead of once on everything.
```

## Install

Not on PyPI yet. From source:

```bash
git clone https://github.com/martex-dev/leakguard
cd leakguard
pip install -e .
```

Requires Python 3.10+, numpy, pandas and scikit-learn.

## Use

```python
import leakguard

with leakguard.guard():
    X_prepared = some_preprocessing(X)
    cross_val_score(leakguard.wrap(pipeline), X_prepared, y,
                    cv=cv, error_score="raise")
```

Two things are load-bearing:

**The `guard()` block must cover data preparation, not just the
cross-validation.** The leak happens before the pipeline is ever constructed, so
tracking has to already be on when it happens. A guard wrapped around only the
`cross_val_score` call will find nothing and say so.

**Pass `error_score="raise"`.** `cross_val_score` converts exceptions raised
during `fit` into a warning and a `nan` score. Without it, leakguard reports the
leak and sklearn discards the report. As a safety net, `guard()` re-raises any
leak that was detected but swallowed when the block exits — but the direct
version gives a better traceback.

Use `leakguard.guard(raise_on_exit=False)` if you intend to catch
`LeakageError` yourself inside the block.

## What it catches

- A stateful transformer — scaler, imputer, encoder, feature selector,
  decomposition — fitted on rows that are not all inside the current training
  fold, whose output then reaches training.
- Both `fit_transform(X)` and the split `fit(X)` / `transform(X)` form. Tracking
  follows the transformer, not just one method's return value.
- Fitting on a superset and transforming a subset.
- Leaks inside `cross_val_score`, `cross_validate` and `GridSearchCV`, including
  nested cross-validation.

## What it does **not** catch

This list is the point, not a disclaimer. A tool that implies more safety than
it delivers is worse than a narrower one that is honest.

- **Hand-rolled pandas or numpy arithmetic.** `df['x'] /= df['x'].mean()` is not
  an sklearn transformer, so nothing observes it. This is a real and common leak
  and leakguard is blind to it.
- **Custom transformer classes.** Only scikit-learn's own registered
  transformers are instrumented. Your own `BaseEstimator` subclass is not.
- **Anything done to bare numpy arrays.** No row identity means nothing to
  track. It is skipped silently rather than reported.
- **Leakage in how the folds were drawn.** That is a splitter's job — see
  purged-cv below.
- **Whether your labels are correct**, target leakage baked into feature
  definitions, or duplicated rows across a train/test split.

**Absence of an error is not a guarantee.** It means leakguard did not observe a
transformer being fitted outside a fold, within the scope it can see.

## Constraints it enforces rather than working around

leakguard raises `LeakGuardConfigurationError` rather than proceeding when it
cannot actually check anything. Reporting nothing because it looked at nothing
would be the worst failure this package could have.

- **`X` must be a pandas DataFrame with a unique index.** Row identity is the
  entire mechanism; a bare array carries none. Duplicate labels would make the
  set arithmetic silently wrong — relevant for time-series data with repeated
  timestamps.
- **`n_jobs` must be 1.** joblib runs folds in separate processes that do not
  inherit tracking state. That surfaces as a configuration error naming the
  cause, rather than as a clean pass.
- **`guard()` cannot be nested.**
- While a guard is active, `transform_output` is set to `"pandas"` so row labels
  survive between pipeline steps. It is restored on exit, including on error.

## How it works

A `Pipeline` is correct by construction — it can only fit a step on the rows it
was handed — so instrumenting pipeline steps catches nothing. The question is
not "which rows did this step see" but **"which rows influenced the numbers in
this array"**.

Inside `guard()`, every scikit-learn transformer's `fit`, `transform` and
`fit_transform` is wrapped. Each records, per output row label, which input rows
the transformer learned from. `LeakGuard.fit` then compares: the row labels of
the `X` it receives *are* the current training fold, so any row carrying
provenance from outside that set is leakage.

Provenance is keyed by **pandas index label**, never by object identity —
`cross_val_score` slices, producing a new array object per fold, so an
identity-keyed registry finds nothing. The full reasoning, including the
alternatives that were prototyped and failed, is in
[`docs/design-row-identity.md`](docs/design-row-identity.md).

## With purged-cv

[purged-cv](https://github.com/martex-dev/purged-cv) is the splitting half of
the same problem. The two close different holes:

- purged-cv makes the **folds** honest, removing training rows whose label
  window overlaps the test fold. It cannot see what was done to the feature
  values before it received them.
- leakguard checks that nothing contaminated those **values**. It has no opinion
  on whether the folds were drawn sensibly.

```python
cv = PurgedKFold(n_splits=5, label_end_times=label_end_times, embargo_pct=0.01)

with leakguard.guard():
    cross_val_score(leakguard.wrap(pipeline), X, y, cv=cv, error_score="raise")
```

`tests/test_purged_cv_integration.py` exercises the combination, and includes
the case that motivates having both: perfectly purged folds over data that a
scaler already contaminated still produce ordinary, finite, entirely fictional
scores when leakguard is not watching.

## Tests

```bash
pip install -e ".[test]"
pytest
```

61 tests, 100% statement coverage. Detection tests and false-positive tests get
equal weight by design: a detector that fires on correct pipelines gets removed,
and the real leaks it would have caught go with it.

## License

MIT — see [LICENSE](LICENSE).
