# Final 5a run log

- Frozen model/protocol commit: bdb0584, before any 5a final evaluation.
- Frozen trained model SHA256: 3b84abf5545a122c2685424680d306f8bf8730efa9be3cd6a829ee11d10933f1.
- Download retry: TWSE returned temporary HTTP 307. Cached successful responses, reduced workers 3 -> 2 and delay 0.4 -> 3 seconds. No model or selection change.
- Pre-evaluation diagnostic correction: IC labels are truncated at each reporting period boundary, preventing validation targets crossing into final period. No trading or parameter change.
- Evidence-scope discovery: main's midterm used overlapping dates. See evidence_scope.md. No sealed-data claim for the whole repository.
- Final evaluation uses an exclusive EVALUATION_STARTED.json marker. Model predictions and all fixed-parameter diagnostics run within one evaluation invocation. Any operational failure after marker must be documented and recovered from saved predictions without changing parameters.

- Pre-evaluation numerical robustness: break-even fee root bracket extends to 99% per fill (below a negative-cash fee), allowing the one-trade passive benchmark to have a finite break-even fee. No model or selected parameter change.

- Pre-evaluation edge case: no-trade return series have Sharpe 0, matching the development convention, including bootstrap resamples with zero variance.

- Researcher clarification before final evaluation: the researcher has not viewed main results since opening this branch. Treat 2022–2026 as this 0050 line's retained holdout, rather than inferring exposure from another branch's existence. Assistant read main only after model freeze for drafting; no selected-model change. Report excludes main's results from this researcher's attributed results.
