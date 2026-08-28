# Composite Signal Model Design

> **Status: deferred exploratory design.** This proposal is not the MELDz
> default used for the manuscript revision. The frozen revision model retains
> the single broad PASSAGE-informed alternative with its prespecified
> strong/weak line-intensity priors. Prototype composite and line-inclusion
> implementations remain isolated on experimental branches for possible future
> work.

## Purpose

MELDz will treat emission-line detection as a comparison between two top-level
models:

\[
M_0:\text{ no emission signal}, \qquad
M_1:\text{ an emission signal is present}.
\]

Conditional on \(M_1\), a finite latent variable identifies the type of signal
explanation. This preserves a simple detection decision while representing
uncertainty among competing single-line and multi-line redshift explanations.
Redshift inference is always conditional on \(M_1\); MELDz will not average a
redshift posterior or HPD set over \(M_0\), under which redshift is unidentified.

## Signal-explanation components

The default latent explanation is

\[
C\in\{\mathrm{H\alpha},\mathrm{[O\,III]},\mathrm{[O\,II]},\mathrm{broad}\},
\]

with conditional prior weights

\[
(\pi_{\mathrm{H\alpha}},\pi_{\mathrm{[O\,III]}},
\pi_{\mathrm{[O\,II]}},\pi_{\mathrm{broad}})
=(0.25,0.225,0.025,0.50).
\]

The components are:

- `Halpha`: the Halpha feature only;
- `OIII`: the [O III] doublet, retaining its fixed physical ratio;
- `OII`: the [O II] doublet, retaining its physical ratio bounds;
- `broad`: the complete PASSAGE-core line inventory.

All active physical features use a common positive truncated-normal prior with
encompassing-normal location 0.12 and scale 0.06. Multi-line features allocate
these total-feature hyperparameters across their physical components using the
existing fixed-ratio or reference-ratio construction. Astronomical preference
among explanations is therefore expressed through \(P(C)\), not through
component-specific intensity distributions.

The composite signal evidence is

\[
p(y\mid M_1)=\sum_c \pi_c p(y\mid C=c,M_1).
\]

The component posterior weights and conditional signal redshift posterior are

\[
P(C=c\mid y,M_1)\propto \pi_c p(y\mid C=c,M_1),
\]

and

\[
p(z\mid y,M_1)=\sum_c P(C=c\mid y,M_1)p(z\mid y,C=c,M_1).
\]

This is mathematically equivalent to Bayesian model averaging over four signal
models. User-facing documentation will call them latent signal-explanation
components so that \(M_0\) versus \(M_1\) remains the primary detection problem.

## Redshift support

Within each component, the redshift prior is uniform over grid cells where the
component's defining feature is observable. The broad component uses the union
of redshift cells supported by its full line inventory. At a fixed redshift,
only eligible components contribute to
\(P(C\mid z,y,M_1)\).

If the supplied wavelength intervals make an entire component unobservable,
the setup conditions on that observing design, removes the component, and
renormalizes the remaining conditional weights. This operation must emit a
visible warning and preserve both requested and effective weights in the setup
and result metadata. No component may disappear silently.

## Public API

`build_jwst_setup()` will return a distinct composite JWST setup containing:

- named component specifications and hyperparameters;
- requested and effective component weights;
- the shared redshift and line-width grids;
- the observed wavelength intervals; and
- the common intensity-prior specification.

The primary call will be:

```python
setup = meldz.build_jwst_setup(data, observed_intervals=intervals)
result = meldz.fit(y, setup)
```

`meldz.fit()` will require the composite setup and will not silently interpret
raw `Hyperparams` as the complete signal model. The existing
`fit_linedet_grid()` function remains the explicit low-level entry point for a
single alternative. The submitted analysis remains reproducible through
`build_legacy_jwst_setup()` and `fit_linedet_grid()`.

A one-component signal analysis must be requested explicitly when constructing
the setup, for example:

```python
setup = meldz.build_jwst_setup(
    data,
    observed_intervals=intervals,
    component_weights={"broad": 1.0},
    allow_single_component=True,
)
```

This keeps the complete model specification in the auditable setup object.
Without that acknowledgement, a one-component request raises an informative
error explaining that it excludes uncertainty from competing line
identifications.

## Result semantics

The composite result retains the familiar aggregate quantities:

- `log_evidence_alt` for the complete \(M_1\);
- `log_evidence_null` for \(M_0\);
- `log_BF` for \(M_1\) against \(M_0\);
- `zeta_posterior`, `zeta_hat`, and `hpd_set`, all conditional on \(M_1\).

It also records:

- `analysis_type="composite_signal"`;
- requested and effective component names and prior weights;
- a component-summary table containing supports, log evidences, and posterior
  weights;
- complete component-specific fit results;
- `dominant_component`, which maximizes \(P(C\mid y,M_1)\);
- `component_weights_at_zeta_hat`, which describes the explanations supporting
  the marginal redshift MAP; and
- explanation weights integrated over each HPD component.

The marginal redshift MAP, dominant component, and joint MAP need not coincide.
The fitted single explanation is therefore stored explicitly under
`result["joint_map"]`, including its component, redshift, width, and line
intensities. MELDz will not expose an unlabeled top-level line-intensity estimate
that could be mistaken for a model-averaged quantity.

Every serialized summary must include the analysis type, number and names of
signal components, requested weights, and effective weights.

## Posterior prediction

The usual signal-model posterior predictive distribution is conditional on
\(M_1\). Sampling first draws \(C\) from its posterior component weight and then
draws redshift, line width, intensities, background quantities, and replicated
flux from that component.

A separate full posterior-model-average predictive distribution may combine
\(M_0\) and \(M_1\), but only when the user explicitly supplies a prior signal
probability. It is not used to define or report the redshift posterior.

## Error handling and transparency

The implementation will reject:

- unknown component names;
- negative, nonfinite, or non-normalized component weights;
- accidental one-component fits;
- components with internally inconsistent line constraints; and
- fits whose effective component set is empty.

Warnings and result metadata will disclose observing-design removal of
unobservable components. The setup representation and standard fit summary will
show that a composite analysis is being performed.

## Verification

Automated tests will cover:

1. common-prior construction, including doublet allocation and constraints;
2. exact log-sum-exp evidence aggregation;
3. normalization of component and redshift posterior weights;
4. component-specific observable redshift support;
5. warnings and renormalization for unobservable components;
6. rejection of accidental singleton fitting;
7. numerical parity between a broad-only acknowledged fit and
   `fit_linedet_grid()`;
8. posterior-predictive component sampling frequencies;
9. explicit separation of signal-conditional redshift inference from the
   \(M_0/M_1\) detection probability; and
10. parity with the completed experimental fits for the three reference spectra
    and the paired signal and null simulations.

## Scope

This change promotes the validated finite mixture from the revision experiments
into MELDz's JWST default. It does not add arbitrary line-subset enumeration,
new intensity-prior families, integration over `sigma2`, or a joint model for
multiple detector orientations. Those remain separate possible extensions.
