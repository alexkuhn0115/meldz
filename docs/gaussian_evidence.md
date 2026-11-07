# Gaussian evidence calculation

For the weighted orthogonal line design, the Gaussian background and intensity
updates separate. MELDz reuses the Cholesky factor of the intensity posterior
precision to evaluate the untruncated Gaussian marginal density through

    p*(y) = p_background(y) p_prior(eta=0) / p_posterior(eta=0).

The existing posterior/prior constraint-probability ratio is then applied.
This avoids factoring an observation-sized covariance separately at every
redshift/width or free-feature grid point. Posterior moments use the same
regularized linear system, Cholesky orientation, and solves as before. The
statistical target, projection, priors, constraints, grids, and variance
estimation are unchanged.

The density-ratio calculation can lose absolute precision when large terms
cancel. A conservative floating-point scale check requests the preceding dense
covariance formula in those cases or when the result is nonfinite. This is a
fallback policy, not a rigorous universal floating-point error guarantee.
Previously constructed contexts without the cached background density also
use the dense formula. The returned point dictionary records `gaussian_backend`
as `intensity_space` or `dense_fallback`.

Validation compares against independent dense Gaussian calculations, including
collinear and zero designs, all four covariance conventions, and extreme-scale
fallback. Research-workspace checks additionally compare the real edge-knot
spectra and complete posterior integrations. Production timings should be
measured with the actual cohort, hardware, parallel configuration, and full
fitting scope; fixed-variance local validation times are not end-to-end survey
timings.
