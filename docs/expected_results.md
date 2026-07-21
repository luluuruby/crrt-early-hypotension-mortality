# Expected frozen aggregate results

All comparisons use the displayed manuscript precision. Extra digits in source files are retained.

| Gate | Expected value |
| --- | --- |
| Final cohort | N = 2,034; 28-day deaths = 1,126 |
| Exposure groups | 924 no MAP below 65; 401 transient; 709 recurrent |
| Group deaths | 405; 226; 495 |
| Adjusted marginal risks | 48.9%; 56.2%; 64.1% |
| Risk differences vs no MAP below 65 | transient +7.3 pp; recurrent +15.2 pp |
| Modified Poisson RR | transient 1.18 (95% CI 1.06-1.32); recurrent 1.32 (1.19-1.45) |
| Fully adjusted Cox HR | transient 1.27 (1.08-1.50); recurrent 1.81 (1.56-2.10) |
| Piecewise Cox, recurrent, landmark to day 7 | HR 2.09 (1.74-2.52) |
| Piecewise Cox, recurrent, day 7 to day 28 | HR 1.26 (0.97-1.65) |
| Expanded cohort | N = 2,565; deaths = 1,349; diagnosis-code-positive N = 534 |
| Expanded recurrent modified Poisson RR | 1.29 (1.17-1.41) |
| Exposure pattern by diagnosis-code status interaction | global P = 0.248 |
| Apparent AUC | base 0.718; base plus pattern 0.728 |
| Cross-validated AUC | base 0.701; base plus pattern 0.711 |
| Strict pre-T0 SOFA | last `SOFA_24hours` with `endtime <= T0`; missing 9/2,034 |

Any mismatch in cohort size, event count, main effect estimate, strict-SOFA definition, or corrected lactate analysis is a release-blocking failure.
