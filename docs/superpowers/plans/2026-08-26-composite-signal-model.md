# Composite Signal Model Implementation Plan

> **Status: superseded as a revision implementation plan.** The composite
> signal model was explored on an isolated worktree but was not adopted as the
> MELDz manuscript default. Retain this document only as design history and do
> not execute it for the current revision.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make MELDz's default JWST analysis compare the null model with a four-component composite signal model while retaining explicit component evidences, signal-conditional redshift inference, and auditable restricted-model behavior.

**Architecture:** `build_jwst_setup()` will construct a `CompositeJWSTSetup` containing Halpha-only, OIII-only, OII-only, and broad PASSAGE-core components. A focused `meldz/signal_model.py` module will evaluate the component grids, combine them by exact finite-mixture evidence, summarize the model-averaged redshift posterior conditional on signal presence, and support mixture-aware posterior prediction. The existing `model.py` grid integrator remains the low-level single-component engine.

**Tech Stack:** Python 3.11, NumPy, pandas, SciPy, `unittest`, existing MELDz analytic grid integration and truncated-normal machinery.

**Spec:** `docs/superpowers/specs/2026-08-26-composite-signal-model-design.md`

## Global Constraints

- The top-level detection comparison is exactly `M0` versus the composite `M1`.
- The redshift posterior, redshift MAP, and HPD set are always conditional on `M1`; never average redshift over `M0`.
- Default signal-component weights are `Halpha=0.25`, `OIII=0.225`, `OII=0.025`, and `broad=0.50`.
- Every physical feature uses the common positive truncated-normal encompassing location `0.12` and scale `0.06`.
- OIII retains the exact 3:1 ratio; OII retains the PASSAGE ratio interval `[0.38, 1.50]`; total-feature hyperparameters continue to be allocated across doublet components.
- `meldz.fit(y, setup)` is the only high-level default fit; `fit_linedet_grid()` remains the explicitly named single-alternative engine.
- A one-component setup requires `allow_single_component=True`.
- Keep Python `>=3.11` and add no dependencies.
- Preserve `build_legacy_jwst_setup()` as the submitted-analysis setup.
- Do not stage or overwrite unrelated user changes.

---

### Task 1: Finish and isolate the uniform-redshift default

**Files:**
- Modify: `meldz/presets.py`
- Modify: `tests/test_jwst_setup.py`

**Interfaces:**
- Consumes: existing `_build_configurable_jwst_setup()` and `Hyperparams.a4`, `Hyperparams.b4`.
- Produces: revision setups with `a4 == b4 == 1.0`; legacy setups retain `a4 == b4 == 3.0`.

- [ ] **Step 1: Confirm the existing test expresses both revision and legacy behavior**

```python
def test_revision_jwst_setup_uses_uniform_redshift_prior(self):
    revision = meldz.build_jwst_setup(
        self.data,
        observed_intervals=[(1.0, 1.2)],
    )
    legacy = meldz.build_legacy_jwst_setup(self.data)
    self.assertEqual((revision.hyperparams.a4, revision.hyperparams.b4), (1.0, 1.0))
    self.assertEqual((legacy.hyperparams.a4, legacy.hyperparams.b4), (3.0, 3.0))
```

- [ ] **Step 2: Run the focused test before further refactoring**

Run: `python -m unittest tests.test_jwst_setup.JWSTSetupTests.test_revision_jwst_setup_uses_uniform_redshift_prior -v`

Expected: PASS with the current pending `a4=1.0, b4=1.0` correction.

- [ ] **Step 3: Run all current setup tests**

Run: `python -m unittest tests.test_jwst_setup tests.test_passage_informed_setup -v`

Expected: all tests PASS before the composite setup changes begin.

- [ ] **Step 4: Commit only the existing redshift-prior files**

```bash
git add meldz/presets.py tests/test_jwst_setup.py
git commit -m "Use uniform redshift prior in revision setup"
```

---

### Task 2: Construct explicit composite JWST setups

**Files:**
- Create: `meldz/signal_model.py`
- Modify: `meldz/presets.py`
- Modify: `meldz/__init__.py`
- Create: `tests/test_composite_setup.py`
- Modify: `tests/test_passage_informed_setup.py`

**Interfaces:**
- Consumes: `Hyperparams`, `_fixed_ratio_feature_hyperparameters()`, `_free_ratio_feature_hyperparameters()`, `get_active()`.
- Produces: `SignalComponentSpec`, `CompositeJWSTSetup`, `DEFAULT_COMPONENT_WEIGHTS`, `COMMON_INTENSITY_LOCATION`, `COMMON_INTENSITY_SCALE`, `restrict_feature_groups()`, `build_signal_components()`, and explicit `build_jwst_component_setup()` access to the existing configurable single-alternative setup.

- [ ] **Step 1: Write failing tests for the public setup structure and defaults**

```python
class CompositeSetupTests(unittest.TestCase):
    def setUp(self):
        wavelength = np.linspace(1.0, 2.2, 25)
        self.data = pd.DataFrame(
            {"wavelength": wavelength, "flux": np.zeros(25), "err": np.full(25, 0.2)}
        )

    def test_default_setup_declares_four_signal_components(self):
        setup = meldz.build_jwst_setup(
            self.data,
            observed_intervals=[(1.0, 2.2)],
            zeta_grid=np.array([0.8, 1.5, 3.0]),
            delta_grid=np.array([2.0]),
        )
        self.assertIsInstance(setup, meldz.CompositeJWSTSetup)
        self.assertEqual(setup.component_names, ("Halpha", "OIII", "OII", "broad"))
        self.assertEqual(
            setup.requested_component_weights,
            {"Halpha": 0.25, "OIII": 0.225, "OII": 0.025, "broad": 0.50},
        )
        self.assertEqual(setup.intensity_location, 0.12)
        self.assertEqual(setup.intensity_scale, 0.06)

    def test_all_features_share_total_feature_prior(self):
        setup = meldz.build_jwst_setup(
            self.data,
            observed_intervals=[(1.0, 2.2)],
            zeta_grid=np.array([0.8, 1.5, 3.0]),
            delta_grid=np.array([2.0]),
        )
        halpha = setup.component("Halpha").hyperparams
        oiii = setup.component("OIII").hyperparams
        oii = setup.component("OII").hyperparams
        self.assertAlmostEqual(halpha.a2_vec.sum(), 0.12)
        self.assertAlmostEqual(halpha.b2_vec.sum(), 0.06)
        self.assertAlmostEqual(oiii.a2_vec.sum(), 0.12)
        self.assertAlmostEqual(oiii.b2_vec.sum(), 0.06)
        self.assertAlmostEqual(oii.a2_vec.sum(), 0.12)
        self.assertAlmostEqual(np.linalg.norm(oii.b2_vec), 0.06)
```

- [ ] **Step 2: Run the new tests and verify the missing types fail**

Run: `python -m unittest tests.test_composite_setup -v`

Expected: FAIL because `CompositeJWSTSetup` and component construction do not exist.

- [ ] **Step 3: Add the focused setup dataclasses and constants**

Add to `meldz/signal_model.py`:

```python
from dataclasses import dataclass, replace
from collections.abc import Mapping

DEFAULT_COMPONENT_WEIGHTS = {
    "Halpha": 0.25,
    "OIII": 0.225,
    "OII": 0.025,
    "broad": 0.50,
}
COMMON_INTENSITY_LOCATION = 0.12
COMMON_INTENSITY_SCALE = 0.06

@dataclass(frozen=True)
class SignalComponentSpec:
    name: str
    hyperparams: Hyperparams
    observable_zeta: np.ndarray
    requested_prior_weight: float
    effective_prior_weight: float

@dataclass(frozen=True)
class CompositeJWSTSetup:
    null_hyperparams: Hyperparams
    components: tuple[SignalComponentSpec, ...]
    zeta_grid: np.ndarray
    delta_grid: np.ndarray
    zeta_resolution: float
    observed_intervals: tuple[tuple[float, float], ...]
    requested_component_weights: dict[str, float]
    effective_component_weights: dict[str, float]
    intensity_location: float
    intensity_scale: float

    @property
    def component_names(self):
        return tuple(component.name for component in self.components)

    @property
    def hyperparams(self):
        return self.null_hyperparams

    def component(self, name):
        matches = [component for component in self.components if component.name == name]
        if len(matches) != 1:
            raise KeyError(name)
        return matches[0]
```

The `hyperparams` compatibility property returns the broad/null hyperparameters
for low-level diagnostics, but `meldz.fit()` will never interpret that property
as the composite signal model.

- [ ] **Step 4: Implement line-group restriction without dangling constraints**

```python
def restrict_feature_groups(hyperparams, groups):
    groups = tuple(groups)
    keep = np.array([str(name) in groups for name in hyperparams.lines], dtype=bool)
    if not np.any(keep):
        raise ValueError(f"no requested feature groups are present: {groups}")
    kept_keys = {
        (str(name), round(float(wave), 7))
        for name, wave, retain in zip(hyperparams.lines, hyperparams.lab, keep)
        if retain
    }
    ratio_constraints = tuple(
        constraint
        for constraint in hyperparams.ratio_constraints
        if (str(constraint[0][0]), round(float(constraint[0][1]), 7)) in kept_keys
        and (str(constraint[1][0]), round(float(constraint[1][1]), 7)) in kept_keys
    )
    eta_fac = np.asarray(hyperparams.eta_fac, dtype=float)[keep]
    return replace(
        hyperparams,
        lab=np.asarray(hyperparams.lab, dtype=float)[keep],
        lines=[name for name, retain in zip(hyperparams.lines, keep) if retain],
        eta_fac=eta_fac,
        lab_free_ind=np.where(eta_fac == 0.0)[0] + 1,
        lab_fix_ind=np.where(eta_fac != 0.0)[0] + 1,
        a2_vec=np.asarray(hyperparams.a2_vec, dtype=float)[keep],
        b2_vec=np.asarray(hyperparams.b2_vec, dtype=float)[keep],
        ratio_constraints=ratio_constraints,
    )
```

- [ ] **Step 5: Build component hyperparameters and observable supports**

Rename the current public configurable builder path to
`build_jwst_component_setup()`. It returns the existing `JWSTSetup` and retains
the `weak_location`, `weak_scale`, `strong_location`, and `strong_scale`
arguments for explicit sensitivity and low-level analyses. Update existing
custom-prior and named-inventory tests to call this explicit function.

Give the new composite builder this signature:

```python
def build_jwst_setup(
    data,
    *,
    observed_intervals,
    line_inventory="passage_core",
    intensity_location=COMMON_INTENSITY_LOCATION,
    intensity_scale=COMMON_INTENSITY_SCALE,
    component_weights=None,
    allow_single_component=False,
    zeta_grid=None,
    delta_grid=None,
    zeta_resolution=JWST_ZETA_RESOLUTION,
):
```

In `presets.py`, first construct one broad `Hyperparams` object with the selected
line inventory, using `intensity_location=0.12` and `intensity_scale=0.06` for
both the existing weak and strong builder arguments so every feature has the
same total-feature prior.
Call `build_signal_components()` with restrictions `("Halpha",)`, `("OIII",)`,
`("OII",)`, and the unrestricted broad inventory. For every component, compute
`observable_zeta` from `get_active(...)["active_star"]` and retain grid cells
where at least one defining physical line is observable.

Validate weights with:

```python
weights = {str(name): float(value) for name, value in component_weights.items()}
if set(weights) != set(DEFAULT_COMPONENT_WEIGHTS):
    raise ValueError("component_weights must contain Halpha, OIII, OII, and broad")
if not all(np.isfinite(value) and value >= 0.0 for value in weights.values()):
    raise ValueError("component weights must be finite and nonnegative")
if not np.isclose(sum(weights.values()), 1.0):
    raise ValueError("component weights must sum to one")
```

Remove completely unobservable positive-weight components, emit
`RuntimeWarning`, and normalize their remaining requested weights. Reject an
empty effective set. Reject a one-component effective set unless
`allow_single_component=True`.

- [ ] **Step 6: Add unobservable-component and singleton-guard tests**

```python
def test_unobservable_components_are_disclosed_and_renormalized(self):
    data = pd.DataFrame(
        {"wavelength": [1.0, 1.05, 1.1], "flux": [0.0, 0.0, 0.0], "err": [0.2] * 3}
    )
    with self.assertWarns(RuntimeWarning):
        setup = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.0, 1.1)],
            zeta_grid=np.array([1.0]),
            delta_grid=np.array([2.0]),
        )
    self.assertNotEqual(setup.requested_component_weights, setup.effective_component_weights)
    self.assertAlmostEqual(sum(setup.effective_component_weights.values()), 1.0)

def test_single_component_requires_acknowledgement(self):
    with self.assertRaisesRegex(ValueError, "allow_single_component=True"):
        meldz.build_jwst_setup(
            self.data,
            observed_intervals=[(1.0, 2.2)],
            component_weights={"Halpha": 0.0, "OIII": 0.0, "OII": 0.0, "broad": 1.0},
        )
```

- [ ] **Step 7: Export the types and run setup tests**

Export `CompositeJWSTSetup`, `SignalComponentSpec`,
`build_jwst_component_setup`, and the default constants in `meldz/__init__.py`.

Run: `python -m unittest tests.test_composite_setup tests.test_jwst_setup tests.test_passage_informed_setup -v`

Expected: all tests PASS after updating existing revision tests to inspect
`setup.component("broad").hyperparams` where component-specific behavior is
intended. Legacy tests continue to use `JWSTSetup.hyperparams`.

- [ ] **Step 8: Commit the composite setup**

```bash
git add meldz/signal_model.py meldz/presets.py meldz/__init__.py tests/test_composite_setup.py tests/test_passage_informed_setup.py
git commit -m "Add composite JWST signal setup"
```

---

### Task 3: Fit and combine component evidences

**Files:**
- Modify: `meldz/signal_model.py`
- Create: `tests/test_composite_fit.py`

**Interfaces:**
- Consumes: `CompositeJWSTSetup`, `compute_null_model()`, `estimate_sigma2()`, `evaluate_param_grid_rows()`, `summarize_param_grid()`.
- Produces: `fit_composite_signal(y, setup, ...)`, `_fit_signal_component(...)`, and `combine_component_results(...)`.

- [ ] **Step 1: Write an exact aggregation test using synthetic component results**

```python
def test_component_evidence_and_redshift_posterior_are_exactly_averaged(self):
    components = {
        "Halpha": {
            "log_evidence_alt": np.log(2.0),
            "zeta_posterior": pd.DataFrame({"zeta": [1.0, 2.0], "post_weight": [0.75, 0.25]}),
        },
        "broad": {
            "log_evidence_alt": np.log(4.0),
            "zeta_posterior": pd.DataFrame({"zeta": [1.0, 2.0], "post_weight": [0.25, 0.75]}),
        },
    }
    result = combine_component_results(components, {"Halpha": 0.25, "broad": 0.75})
    self.assertAlmostEqual(result["log_evidence_alt"], np.log(3.5))
    expected_halpha_weight = 0.25 * 2.0 / 3.5
    self.assertAlmostEqual(
        result["component_summary"].set_index("component").loc["Halpha", "posterior_weight"],
        expected_halpha_weight,
    )
    self.assertAlmostEqual(result["zeta_posterior"]["post_weight"].sum(), 1.0)
```

- [ ] **Step 2: Run the test and verify the missing combiner fails**

Run: `python -m unittest tests.test_composite_fit.CompositeFitTests.test_component_evidence_and_redshift_posterior_are_exactly_averaged -v`

Expected: FAIL because `combine_component_results()` does not exist.

- [ ] **Step 3: Implement exact log-sum-exp aggregation**

```python
def combine_component_results(components, effective_weights):
    names = tuple(components)
    prior = np.array([effective_weights[name] for name in names], dtype=float)
    loge = np.array([components[name]["log_evidence_alt"] for name in names], dtype=float)
    log_terms = np.log(prior) + loge
    aggregate_loge = float(logsumexp(log_terms))
    posterior = np.exp(log_terms - aggregate_loge)
    component_summary = pd.DataFrame(
        {
            "component": names,
            "prior_weight": prior,
            "log_evidence_alt": loge,
            "posterior_weight": posterior,
        }
    )
    rows = []
    for name, model_weight in zip(names, posterior):
        frame = components[name]["zeta_posterior"]
        rows.append(frame.assign(component=name, joint_weight=model_weight * frame["post_weight"]))
    long = pd.concat(rows, ignore_index=True)
    zeta = long.groupby("zeta", as_index=False)["joint_weight"].sum()
    zeta = zeta.rename(columns={"joint_weight": "post_weight"})
    zeta["post_weight"] /= zeta["post_weight"].sum()
    return {
        "log_evidence_alt": aggregate_loge,
        "component_summary": component_summary,
        "component_zeta_posterior": long,
        "zeta_posterior": zeta,
    }
```

- [ ] **Step 4: Implement component grid evaluation with a uniform observable-support prior**

For each component, evaluate only `(zeta, delta)` pairs with `zeta` in
`component.observable_zeta`. Set

```python
log_prior_zeta = -np.log(len(component.observable_zeta) * setup.zeta_resolution)
log_joint = loge + log_prior_zeta - np.log(len(setup.delta_grid)) + np.log(setup.zeta_resolution)
```

and pass the resulting frame to `summarize_param_grid()`. Store
`observable_support_width`, `n_observable_zeta`, `param_grid`, and
`zeta_posterior` in each component result.

- [ ] **Step 5: Implement the composite fit orchestration**

```python
def fit_composite_signal(
    y,
    setup,
    *,
    sigma2=None,
    cred_mass=THREE_SIGMA_CRED_MASS,
    eta_moment_backend="auto",
    n_jobs=1,
    chunk_size=None,
    mvn_cdf_options=None,
    blas_threads=None,
):
    if not isinstance(setup, CompositeJWSTSetup):
        raise TypeError("meldz.fit expects CompositeJWSTSetup; use fit_linedet_grid for one alternative")
    # Estimate sigma2 once, compute M0 once, evaluate each component, and combine.
```

Use `setup.null_hyperparams` for the shared `sigma2` estimate and null model.
After aggregation, compute `log_BF = log_evidence_alt - log_evidence_null`, the
signal-conditional `zeta_hat`, `zeta_post_mean`, and `hpd_set`. Attach the shared
`null_model`, `sigma2`, and `sigma2_source` to the aggregate result and each
component result so existing low-level posterior samplers can operate on a
component.

- [ ] **Step 6: Add a small-grid integration test on the public 00004 spectrum**

```python
def test_composite_fit_returns_normalized_signal_conditional_posterior(self):
    data = meldz.read_jwst_dat(ROOT / "examples/raw_jwst_dat/Par028_00004.specG115pG150pG200_1D.dat")
    setup = meldz.build_jwst_setup(
        data,
        observed_intervals=[(1.03, 1.28), (1.33, 1.67), (1.78, 2.25)],
        zeta_grid=np.array([1.748, 2.603, 3.837]),
        delta_grid=np.array([2.0]),
    )
    result = fit_composite_signal(data["flux"].to_numpy(float), setup, n_jobs=1)
    self.assertEqual(result["analysis_type"], "composite_signal")
    self.assertAlmostEqual(result["zeta_posterior"]["post_weight"].sum(), 1.0)
    self.assertAlmostEqual(result["component_summary"]["posterior_weight"].sum(), 1.0)
    self.assertAlmostEqual(result["log_BF"], result["log_evidence_alt"] - result["log_evidence_null"])
    self.assertNotIn("posterior_prob_signal", result)
```

- [ ] **Step 7: Run the focused and setup suites**

Run: `python -m unittest tests.test_composite_fit tests.test_composite_setup -v`

Expected: all tests PASS.

- [ ] **Step 8: Commit fitting and evidence aggregation**

```bash
git add meldz/signal_model.py tests/test_composite_fit.py
git commit -m "Fit composite signal evidences"
```

---

### Task 4: Add joint-MAP and HPD explanation summaries

**Files:**
- Modify: `meldz/signal_model.py`
- Modify: `tests/test_composite_fit.py`

**Interfaces:**
- Consumes: component `param_grid`, component posterior weights, aggregate HPD set.
- Produces: `component_weights_at_zeta()`, `summarize_hpd_explanations()`, `summarize_joint_map()`, `dominant_component`, `component_weights_at_zeta_hat`, `hpd_explanations`, and `joint_map`.

- [ ] **Step 1: Write failing tests that distinguish the three MAP summaries**

```python
def test_marginal_redshift_map_and_dominant_component_remain_distinct(self):
    result = self.synthetic_combined_result()
    weights = component_weights_at_zeta(result, zeta=2.0)
    self.assertAlmostEqual(weights["posterior_weight"].sum(), 1.0)
    self.assertIn(result["dominant_component"], {"Halpha", "broad"})
    self.assertEqual(result["zeta_hat"], 2.0)

def test_hpd_explanations_normalize_within_each_hpd_component(self):
    result = self.synthetic_combined_result()
    explanations = summarize_hpd_explanations(
        result["component_zeta_posterior"], result["hpd_set"]
    )
    totals = explanations.groupby("hpd_component")["conditional_component_weight"].sum()
    np.testing.assert_allclose(totals.to_numpy(float), 1.0)
```

- [ ] **Step 2: Run the tests and verify the missing summaries fail**

Run: `python -m unittest tests.test_composite_fit -v`

Expected: FAIL on the new explanation-summary functions.

- [ ] **Step 3: Implement redshift-conditional and HPD-integrated component weights**

`component_weights_at_zeta()` must select rows at the requested grid redshift,
normalize `joint_weight`, and return columns `component`, `joint_weight`, and
`posterior_weight`. `summarize_hpd_explanations()` must integrate
`joint_weight` within each HPD row's `grid_lower` and `grid_upper`, then report
`hpd_component`, `component`, `joint_mass`, and
`conditional_component_weight`.

- [ ] **Step 4: Implement the joint MAP without relabeling the marginal MAP**

Across every component grid row, maximize

```python
log_joint_signal = np.log(component_prior_weight) + component_row["log_joint"]
```

Then evaluate `compute_alt_loge_point()` at the selected component, redshift,
and width; compute the truncated posterior intensity mean; and store:

```python
joint_map = {
    "component": component_name,
    "zeta": float(row["zeta"]),
    "delta": float(row["delta"]),
    "line_names": tuple(component.hyperparams.lines),
    "line_intensities": eta_fit,
    "W": fit_point["W"],
    "eta_moment_backend": eta_backend,
}
```

Compute the shared background posterior once and store its alpha/beta mean and
variance at the aggregate result level. Do not add an unlabeled top-level
`eta_hat` or `eta_fit`.

- [ ] **Step 5: Add all explanation fields to `fit_composite_signal()`**

Set `dominant_component` from the largest overall component posterior weight;
set `component_weights_at_zeta_hat` at the marginal redshift MAP; set
`hpd_explanations` from the final HPD set; and set `joint_map` independently.

- [ ] **Step 6: Run composite tests**

Run: `python -m unittest tests.test_composite_fit -v`

Expected: all tests PASS and no test assumes that `dominant_component`,
`zeta_hat`, and `joint_map["component"]` identify the same summary.

- [ ] **Step 7: Commit explanation summaries**

```bash
git add meldz/signal_model.py tests/test_composite_fit.py
git commit -m "Summarize composite redshift explanations"
```

---

### Task 5: Make posterior sampling and prediction mixture-aware

**Files:**
- Modify: `meldz/signal_model.py`
- Create: `tests/test_composite_sampling.py`

**Interfaces:**
- Consumes: existing low-level `model.sample_posterior_parameters()` and `model.sample_posterior_predictive()` for one component.
- Produces: high-level `sample_composite_posterior_parameters()` and `sample_composite_posterior_predictive()` conditional on `M1`.

- [ ] **Step 1: Write a failing posterior-component frequency test**

```python
def test_parameter_draws_follow_component_posterior_weights(self):
    result = self.small_composite_fit()
    draws = sample_composite_posterior_parameters(
        self.y, self.setup, result, n=4000, seed=17
    )
    observed = draws["component"].value_counts(normalize=True)
    expected = result["component_summary"].set_index("component")["posterior_weight"]
    for component, probability in expected.items():
        self.assertLess(abs(observed.get(component, 0.0) - probability), 0.04)
```

- [ ] **Step 2: Run the sampling test and verify it fails**

Run: `python -m unittest tests.test_composite_sampling.CompositeSamplingTests.test_parameter_draws_follow_component_posterior_weights -v`

Expected: FAIL because the composite sampler does not exist.

- [ ] **Step 3: Implement signal-conditional component allocation**

Use one RNG to draw `n` component labels from the posterior weights. For each
component count, call the existing component-level sampler with a derived seed,
add a `component` column, and map all line-intensity columns onto the broad
inventory with absent component lines equal to zero. Concatenate and restore a
random draw order.

- [ ] **Step 4: Implement mixture posterior-predictive sampling**

For each sampled component count, call the existing component predictive
sampler and concatenate `y_tilde`, `m`, `alpha`, `beta`, `zeta`, and `delta`.
Return the sampled component label for every row. The function signature is:

```python
def sample_composite_posterior_predictive(y, setup, fit_result, n=5000, seed=1):
    """Draw p(y_tilde | y, M1), averaging over signal explanations."""
```

- [ ] **Step 5: Test that prediction is conditional on signal, not detection odds**

```python
def test_predictive_does_not_require_prior_signal_probability(self):
    result = self.small_composite_fit()
    predictive = sample_composite_posterior_predictive(
        self.y, self.setup, result, n=100, seed=9
    )
    self.assertEqual(predictive["y_tilde"].shape, (100, self.y.size))
    self.assertEqual(len(predictive["component"]), 100)
    self.assertNotIn("M0", set(predictive["component"]))
```

- [ ] **Step 6: Run sampling and existing posterior tests**

Run: `python -m unittest tests.test_composite_sampling tests.test_active_line_intensities -v`

Expected: all tests PASS.

- [ ] **Step 7: Commit composite sampling**

```bash
git add meldz/signal_model.py tests/test_composite_sampling.py
git commit -m "Sample composite signal posterior"
```

---

### Task 6: Enforce the high-level API and update fitted-spectrum plotting

**Files:**
- Modify: `meldz/__init__.py`
- Modify: `meldz/plotting.py`
- Modify: `tests/test_composite_fit.py`
- Modify: `tests/test_passage_informed_setup.py`
- Create: `tests/test_composite_plotting.py`

**Interfaces:**
- Consumes: `fit_composite_signal()`, `CompositeJWSTSetup`, `joint_map`.
- Produces: public `meldz.fit`, public composite posterior samplers, and mixture-safe `plot_fitted_spectrum(data, result, setup)`.

- [ ] **Step 1: Write a failing public-API guard test**

```python
def test_public_fit_rejects_raw_hyperparams(self):
    with self.assertRaisesRegex(TypeError, "fit_linedet_grid"):
        meldz.fit(
            self.y,
            self.setup.hyperparams,
            zeta_grid=self.setup.zeta_grid,
            delta_grid=self.setup.delta_grid,
        )
```

- [ ] **Step 2: Replace the `fit = fit_linedet_grid` alias**

Export `fit_composite_signal` as `fit` from `meldz/__init__.py`. Continue to
export `fit_linedet_grid` under its full name. Export the composite sampling
functions as the high-level `sample_posterior_parameters` and
`sample_posterior_predictive`; keep the component-level functions reachable
from `meldz.model` for advanced use.

Change the one-point integration check in `test_passage_informed_setup.py` to
call `meldz.fit_linedet_grid()` explicitly. This test intentionally exercises a
single broad alternative and must not call the new high-level composite API.

- [ ] **Step 3: Update fitted-spectrum plotting to use the labeled joint MAP**

Change the public signature to:

```python
def plot_fitted_spectrum(data, fit_result, setup, **plot_options):
    if fit_result.get("analysis_type") != "composite_signal":
        raise ValueError("plot_fitted_spectrum expects a composite signal result")
    component_name = fit_result["joint_map"]["component"]
    hyperparams = setup.component(component_name).hyperparams
    zeta = fit_result["joint_map"]["zeta"]
    delta = fit_result["joint_map"]["delta"]
    eta = fit_result["joint_map"]["line_intensities"]
```

Use the aggregate background posterior and the joint-map `W` to draw the
fitted curve. Include the selected component in the default legend or title.
Move the current low-level plotting body to
`plot_component_fitted_spectrum(data, fit_result, hyperparams, ...)` for legacy
and diagnostic use.

- [ ] **Step 4: Test plotting labels the selected component**

```python
def test_composite_fitted_spectrum_labels_joint_map_component(self):
    fig, ax = meldz.plot_fitted_spectrum(self.data, self.result, self.setup)
    text = " ".join(item.get_text() for item in ax.texts)
    self.assertIn(self.result["joint_map"]["component"], text)
    plt.close(fig)
```

- [ ] **Step 5: Run API and plotting tests**

Run: `python -m unittest tests.test_composite_fit tests.test_composite_plotting -v`

Expected: all tests PASS; a raw-`Hyperparams` call to `meldz.fit()` fails with
the explicit low-level alternative in its message.

- [ ] **Step 6: Commit the public API change**

```bash
git add meldz/__init__.py meldz/plotting.py tests/test_composite_fit.py tests/test_composite_plotting.py tests/test_passage_informed_setup.py
git commit -m "Make composite signal fit the public default"
```

---

### Task 7: Update the executable workflow and documentation

**Files:**
- Modify: `examples/fit_jwst_spectrum.py`
- Modify: `examples/jwst_single_spectrum_walkthrough.ipynb`
- Modify: `README.md`
- Modify: `docs/jwst_workflow.md`
- Modify: `docs/validation.md`
- Modify: `tests/test_walkthrough_notebook.py`
- Create: `tests/test_example_outputs.py`

**Interfaces:**
- Consumes: public composite setup, fit, sampling, plotting, and component summaries.
- Produces: auditable CSV/JSON outputs and updated public examples.

- [ ] **Step 1: Write a failing serialization test**

```python
def test_write_summary_records_composite_scope(self):
    with tempfile.TemporaryDirectory() as directory:
        write_summary(self.result, Path(directory), prior_prob_alt=0.1)
        summary = pd.read_csv(Path(directory) / "fit_summary.csv")
        components = pd.read_csv(Path(directory) / "component_summary.csv")
        self.assertEqual(summary.loc[0, "analysis_type"], "composite_signal")
        self.assertEqual(summary.loc[0, "n_signal_components"], 4)
        self.assertEqual(set(components["component"]), {"Halpha", "OIII", "OII", "broad"})
        self.assertTrue((Path(directory) / "hpd_explanations.csv").exists())
```

- [ ] **Step 2: Run the test and verify old output is incomplete**

Run: `python -m unittest tests.test_example_outputs -v`

Expected: FAIL because current summaries omit model scope and component files.

- [ ] **Step 3: Update the command-line example and outputs**

Use:

```python
result = meldz.fit(
    y,
    setup,
    eta_moment_backend="truncnorm-package",
    n_jobs=n_jobs,
    blas_threads=blas_threads,
)
```

Write `fit_summary.csv`, `component_summary.csv`, `hpd_set.csv`,
`hpd_explanations.csv`, `zeta_posterior.csv`, and
`component_weights_at_zeta_hat.csv`. Include `analysis_type`, component names,
requested weights, effective weights, `dominant_component`, and joint-map fields
in the compact summary. Continue computing posterior odds only from aggregate
`log_BF` and the separately supplied `prior_prob_alt`.

- [ ] **Step 4: Update predictive and plotting calls**

Pass `setup`, not `setup.hyperparams`, to public fitting, sampling, and fitted
spectrum plotting. Label all redshift output as `p(z | y, M1)` or
"conditional on signal presence." Do not describe it as unconditional model
averaging.

- [ ] **Step 5: Update README and workflow documentation**

Document:

```python
setup = meldz.build_jwst_setup(data, observed_intervals=intervals)
result = meldz.fit(data["flux"].to_numpy(float), setup)
print(result["component_summary"])
```

Add the explicit restricted diagnostic example using
`component_weights={"broad": 1.0}` and `allow_single_component=True` in
`build_jwst_setup()`. State that `fit_linedet_grid()` is the low-level API and
that the legacy submitted model does not include explanation uncertainty.

- [ ] **Step 6: Update the notebook and its structural test**

Replace every `meldz.fit(..., setup.hyperparams, ...)` cell with
`meldz.fit(..., setup, ...)`. Add a displayed component-summary cell before the
redshift posterior and state that the redshift posterior is conditional on
`M1`. Update `test_walkthrough_notebook.py` to assert that the notebook contains
`component_summary`, `conditional on signal`, and no call matching
`meldz.fit(\n    y,\n    setup.hyperparams`.

- [ ] **Step 7: Run documentation and example tests**

Run: `python -m unittest tests.test_example_outputs tests.test_walkthrough_notebook -v`

Expected: all tests PASS.

- [ ] **Step 8: Commit workflow and documentation changes**

```bash
git add README.md docs/jwst_workflow.md docs/validation.md examples/fit_jwst_spectrum.py examples/jwst_single_spectrum_walkthrough.ipynb tests/test_example_outputs.py tests/test_walkthrough_notebook.py
git commit -m "Document composite signal workflow"
```

---

### Task 8: Verify broad-only parity, experimental parity, and the complete suite

**Files:**
- Modify: `tests/test_composite_fit.py`
- Create: `validation/composite_signal/README.md`
- Create: `validation/composite_signal/compare_experimental.py`

**Interfaces:**
- Consumes: core composite implementation and the validated sibling revision experiment `experiments.line_inclusion_mixture.common_half_normal_null_spike.fit_common_prior_mixture`.
- Produces: broad-only numerical parity test and a reproducible cross-repository parity report for the three public spectra.

- [ ] **Step 1: Write the broad-only parity test**

```python
def test_acknowledged_broad_only_fit_matches_low_level_engine(self):
    setup = meldz.build_jwst_setup(
        self.data,
        observed_intervals=self.intervals,
        component_weights={"Halpha": 0.0, "OIII": 0.0, "OII": 0.0, "broad": 1.0},
        allow_single_component=True,
        zeta_grid=self.zeta_grid,
        delta_grid=self.delta_grid,
    )
    composite = meldz.fit(self.y, setup, sigma2=0.5, n_jobs=1)
    low_level = meldz.fit_linedet_grid(
        self.y,
        setup.component("broad").hyperparams,
        zeta_grid=setup.zeta_grid,
        delta_grid=setup.delta_grid,
        zeta_resolution=setup.zeta_resolution,
        sigma2=0.5,
        n_jobs=1,
    )
    self.assertAlmostEqual(composite["log_evidence_alt"], low_level["log_evidence_alt"], places=10)
    self.assertAlmostEqual(composite["log_BF"], low_level["log_BF"], places=10)
    np.testing.assert_allclose(
        composite["zeta_posterior"]["post_weight"],
        low_level["zeta_posterior"]["post_weight"],
        rtol=1e-10,
        atol=1e-12,
    )
```

- [ ] **Step 2: Run broad-only parity**

Run: `python -m unittest tests.test_composite_fit.CompositeFitTests.test_acknowledged_broad_only_fit_matches_low_level_engine -v`

Expected: PASS at the stated tolerances.

- [ ] **Step 3: Add the cross-repository parity script**

`compare_experimental.py` must:

1. accept `--analysis-root` pointing to the sibling `Line_Detection` checkout;
2. load public spectra `00004`, `00033`, and `02263` from
   `examples/raw_jwst_dat`;
3. build identical setups with the three PASSAGE intervals;
4. run core `meldz.fit()` and experimental `fit_common_prior_mixture()` using
   location `0.12`, scale `0.06`, the same `sigma2`, and one worker;
5. compare aggregate log evidence, log BF, component posterior weights, redshift
   posterior weights, redshift MAP, and HPD cells; and
6. write `composite_parity.csv` with one row per spectrum and maximum absolute
   differences.

The script exits nonzero unless log-evidence and component-weight differences
are at most `1e-9`, redshift posterior differences are at most `1e-10`, and HPD
cell bounds match exactly.

- [ ] **Step 4: Run small-grid parity first**

Run:

```bash
python validation/composite_signal/compare_experimental.py \
  --analysis-root ../Line_Detection \
  --grid smoke \
  --output validation/composite_signal/composite_parity_smoke.csv
```

Expected: exit 0 for all three spectra.

- [ ] **Step 5: Run full-grid parity on the three public spectra**

Run:

```bash
python validation/composite_signal/compare_experimental.py \
  --analysis-root ../Line_Detection \
  --grid full \
  --output validation/composite_signal/composite_parity_full.csv
```

Expected: exit 0 for all three spectra. Do not commit generated parity CSVs;
document their command and tolerances in the validation README.

- [ ] **Step 6: Run the complete test suite**

Run: `python -m unittest discover -s tests -v`

Expected: all tests PASS with zero failures and zero errors.

- [ ] **Step 7: Run repository checks**

Run: `git diff --check`

Expected: no whitespace errors.

Run: `git status --short`

Expected: only the three validation-task files are uncommitted before the final
task commit.

- [ ] **Step 8: Commit parity validation**

```bash
git add tests/test_composite_fit.py validation/composite_signal/README.md validation/composite_signal/compare_experimental.py
git commit -m "Validate composite signal implementation"
```

- [ ] **Step 9: Record the implementation revision for MSI reruns**

Run: `git rev-parse HEAD`

Expected: one commit hash to record in the revision-analysis run metadata before
rerunning Par028. Do not begin the Par028 rerun as part of this implementation
plan.
