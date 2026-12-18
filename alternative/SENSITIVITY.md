# C39 · Sensitivity checks chosen after reading C38

The first simulation produced 2/6 first-schedule hits, 7/26 across schedules, and no subject stable across all available assignments. Its synthetic EEG includes frequencies outside the measured slow-wave filter. Keep it. Now apply a 0.5–2 Hz fourth-order zero-phase filter to the simulated voltage after removing the training template. Keep the raw pulse driver of the MRI unchanged. Use the same folds, harmonics, lag grid, thresholds and donors. Check the uncorrected voltage as well. No parameter search. Retain failures. This emulates one bandwidth only.

Recover the initial combined sensor forecast and add just the mean training residual per slice inside each fold. This isolates the intercept from C36's change in transport formula. Compare to volume motion alone and peripheral sensors alone.

Construct a noiseless four-cycle counterexample with perfect phase matching and ±25% velocity variation, sampled at repeated joint phases, as a separate algebraic existence test. Use the fixed physical constants from C36. Test both a shift by one repeat and a shift by two, to expose donor dependence. This example does not test human physiology.
