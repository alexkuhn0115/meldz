# JWST workflow

1. Read combined one-dimensional Grizli products with `read_grizli_spec1d`.
   Wavelengths are in micrometers; flux and standard errors are scaled by 1e20.
   Retain the `filter` column so eligibility and backgrounds respect gaps.
2. Call `build_jwst_setup(data)` for the finalized PASSAGE/JWST specification.
   Override its named arguments only for intentional alternatives.
3. Call `fit_four_models` (or `fit`) once. Its shared variance, four evidences,
   model probabilities, and conditional redshift posterior are the primary outputs.
4. Construct HPD sets with `hpd_grid_multimodal`, supplying the actual redshift
   cell width. Disconnected sets retain distinct supported interpretations.
5. Call `sample_four_model_predictive` for a named component or `modal`; the modal
   model is selected by probability, independently of the reporting cutoff.
   Predictive sampling currently supports the additive covariance (cov_case=1).
   Check effective sample sizes and use more draws if required.

Changing a prior or numerical grid is an explicit experimental setting, not a
change to saved results. The paper workflow supplies source-balanced simulations,
comparators, sensitivity summaries and publication figures in a separate repository.

## Background alternatives

The preset accepts `background_bases_by_filter` for counts before added boundary
knots, `boundary_knot_cells` (default 5; `None` disables them), and
`extra_interior_knots_by_filter`. Extra knots bisect the longest current interior
interval; ties choose the leftmost interval. The resulting exact knot locations
are carried by the hyperparameters and remain valid in spawned worker processes.

For general non-JWST models, `Hyperparams` also accepts explicit regional knot
locations. All spline construction stays inside the package.
