# leakguard — Step 0 sanity check + Step 1 row-identity design

Status: **design under review, nothing implemented.**

Verified against the versions actually installed on this machine:
Python 3.12.10, scikit-learn **1.9.0**, numpy 2.5.2, pandas **3.0.5**.
Every claim marked "verified" below was run as a probe script, not recalled.

---

## Part 0 — Sanity check

### 0.1 How `fit()` propagates through `Pipeline` in sklearn 1.9

`Pipeline.fit(X, y)` calls `Pipeline._fit(...)` (`sklearn/pipeline.py:520`), which
loops over `self._iter(with_final=False, filter_passthrough=False)` and for each step
calls the module-level `_fit_transform_one_with_callbacks` → `_fit_transform_one`
(`pipeline.py:1553`), which does:

```python
if hasattr(transformer, "fit_transform"):
    res = transformer.fit_transform(X, y, **params)
else:
    res = transformer.fit(X, y, **params).transform(X, **params)
```

The output `res` is rebound to `X` and fed to the next step. The final estimator is
fit separately in `fit()` / `fit_transform()` (`pipeline.py:586` / `671`).

Consequences that matter:

- **Every intermediate step is refit on whatever rows the Pipeline was handed.**
  A Pipeline is *correct by construction* — it cannot fit a step on rows outside the
  data it received. A pre-fitted transformer dropped into a Pipeline is silently
  refit, so that is not a leak either.
- Steps are cloned **only when `memory` caching is enabled**; with the default
  `memory=None` the transformer instances are mutated in place.
- `_fit_transform_one` is a module-level function, not a method, and `_fit` has
  already closed over it via `memory.cache(...)`. Patching it is fragile. Not our
  hook.

### 0.2 Is there a supported hook point?

| Candidate | Verdict |
|---|---|
| `sklearn.callback` (new in 1.9; `Pipeline(CallbackSupportMixin, ...)`, `pipeline.py:93`) | **Not usable for v1.** Genuinely exported (`FitCallback`, `CallbackContext`, `AutoPropagatedCallback`) and `_fit` already threads a `callback_ctx` per step. But it is brand new in 1.9, the source still carries `# TODO merge with _fit_transform_one when all callers support callbacks`, and `call_on_fit_task_begin(estimator=caller, ...)` passes the **Pipeline**, not the transformer being fit. It also does not exist in 1.4–1.8. Revisit for v2. |
| Patch `Pipeline._fit` / `_fit_transform_one` | Rejected. Private, moved in 1.9, and blind to anything happening *outside* a Pipeline — which is where the leak we care about actually happens (§1.1). |
| Wrap `TransformerMixin.fit_transform` inside a scoped context manager | **Chosen.** Single choke point. `StandardScaler` and friends do **not** override it (verified: MRO owner of `StandardScaler.fit_transform` is `TransformerMixin`), so one patch covers scalers, imputers, encoders and selectors, both inside and outside a Pipeline. Restored in a `finally`. |

**Flag:** CLAUDE.md asks whether Pipeline internals changed. They did — 1.9 added the
callback machinery and reworked the per-step call path. That is precisely why the
design below hooks no Pipeline internals at all.

### 0.3 Row-identity carrier — what the probes showed

| Probe | Result |
|---|---|
| DataFrame in, default config | Step 1 receives a **DataFrame with the fold's original index**. Verified. |
| Steps 2+, default config | Receives a **bare ndarray — index gone**. Verified. |
| Steps 2+, `set_output(transform="pandas")` | Index preserved all the way down. Verified. |
| ndarray subclass through `check_array` | Subclass and attached attributes **stripped** (`np.asarray`). Verified. |
| Object identity `id(X)`, direct call | Preserved… |
| …through `cross_val_score`'s `_safe_indexing` | **New object every fold.** An id-keyed registry finds nothing. Verified — this killed spike 1. |
| `n_jobs=2` | Fits run in **joblib subprocesses**; a parent-process registry is empty there. Verified. |
| `cross_val_score` clones the outer estimator | Yes — fresh object per fold, no instance state survives between folds. Verified. |

### 0.4 purged-cv — blocker

`C:\Users\PC Games\Desktop\projects\purged-cv` contains **only `CLAUDE.md`**. No
`src/`, no tests, no package. Step 4 cannot be written yet.

---

## Part 1 — Row-identity tracking design

### 1.1 The thing that has to be said first

CLAUDE.md names the target leak as *"fit a scaler/imputer/encoder on the whole
dataset before splitting."* Written out, that is:

```python
X_scaled = StandardScaler().fit_transform(X)          # <- the leak
scores = cross_val_score(pipe, X_scaled, y, cv=5)
```

**The Pipeline never sees the scaler.** Instrumenting pipeline steps — literally
"wrap a Pipeline and intercept `fit()` on each step" — catches *nothing* here,
because per §0.1 a Pipeline is already incapable of fitting a step on out-of-fold
rows. A pure step-interception design raises on approximately zero real programs.

So the detector cannot be "which rows did this step see." It has to be **"which rows
influenced the numbers in this array."** That is provenance (taint) tracking, and it
is the actual product.

The wrapper still wraps a Pipeline — that is where the check *fires*, because
`fit()` on the wrapper is the moment we learn what the current training fold is. But
what it *observes* is transformer fits anywhere in the process.

### 1.2 The mechanism

Two facts, one comparison.

**Fact A — the fold.** When `LeakGuard.fit(X, y)` is called, the row labels of `X`
*are* the current training fold. `cross_val_score` hands us `X.iloc[train_idx]`, so
the labels are the authoritative answer to "what is in this fold" — no need to
inspect the splitter, and it works with any splitter, including purged-cv's.

**Fact B — provenance.** While guarding, `TransformerMixin.fit_transform` is wrapped.
Each call records: *these output rows now carry statistics derived from this input
row-set.*

```
PROVENANCE : row_label -> frozenset[row_label]     # module-global, additive
```

**The check.** At `LeakGuard.fit`, with `fold = set(X.index)`:

```
for label in fold:
    outside = PROVENANCE.get(label, empty) - fold
    if outside:  raise LeakageError(...)
```

A row whose values were computed using rows absent from this training fold is, by
definition, carrying out-of-fold information into training.

**Why keyed by label and not by object.** Spike 1 keyed taint on `id(array)` and
failed: `cross_val_score` slices, producing a brand-new object per fold, and the
taint evaporated. Row labels survive slicing, copying, `clone`, and pickling. This is
the single load-bearing decision in the design.

**Re-entrancy.** Fits happening *inside* a guarded `LeakGuard.fit` are the legitimate
case (a pipeline correctly fitting on its own fold) and must not write provenance. A
depth counter suppresses recording while inside the guard. Verified: three
consecutive `cross_val_score` runs on a clean pipeline leave `PROVENANCE` empty — no
accumulation, no drift into false positives.

### 1.3 Carrier trade-offs (the decision to review)

| Option | Verdict |
|---|---|
| **pandas index** | **Chosen.** The only carrier that survives `_safe_indexing`, `clone`, and pickling. Costs: user must pass a DataFrame/Series, and the index must be unique. |
| ndarray subclass carrying ids | **Rejected — verified dead.** `check_array` calls `np.asarray`; subclass and attributes are gone before the first transformer sees them. |
| Row content hashing | **Rejected.** Transformers change the values, so hashes stop matching after step 1 — exactly where they are needed. |
| `id()`-keyed weak registry | **Rejected — verified dead** at the CV slice boundary (spike 1). |
| Positional integers | **Rejected as primary.** Position 5 of a fold is not position 5 of the original array; meaningless after slicing. |

**Consequence to accept explicitly:** with a bare numpy array there is no row identity
to track, and leakguard **cannot** do its job. The honest response is to raise a
configuration error naming the reason, not to run and detect nothing. Silent false
negatives are the worst outcome per CLAUDE.md.

### 1.4 Keeping labels alive between steps

Default sklearn drops the index after step 1 (§0.3). `sklearn.set_config(
transform_output="pandas")` keeps it alive. leakguard should set this **within its
guarded scope only** and restore it afterwards, so it never mutates the user's global
config as a side effect.

### 1.5 Known limits — these belong in the README, not in a user's bug report

1. **`n_jobs > 1`**: fits run in subprocesses with an empty provenance table, giving
   silent false negatives. Verified. Must detect worker context and raise rather than
   pass quietly.
2. **Non-unique index** — very live for time-series with repeated timestamps, i.e.
   exactly purged-cv's data. Set arithmetic over labels is wrong if labels repeat.
   Validate uniqueness up front and refuse.
3. **Hand-rolled pandas feature engineering** (dividing a column by its own mean) is
   not an sklearn transformer, so nothing observes it. Out of scope per CLAUDE.md,
   and the README must say so plainly.
4. **`cross_val_score` swallows exceptions by default** — a raised `LeakageError`
   surfaces as a warning plus a `nan` score unless the user passes
   `error_score="raise"`. Verified. Needs a documented recipe.
5. Transformers that override `fit_transform` themselves are unobserved.

### 1.6 Stateless transformers

`FunctionTransformer` and similar derive nothing from the row-set, so recording
provenance for them is a pure false-positive generator. Gate recording on the
transformer having actually learned state (attributes ending in `_` appearing after
the fit). Both directions get tests.
