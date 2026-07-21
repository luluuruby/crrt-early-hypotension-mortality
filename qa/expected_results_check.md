# Expected results check

Overall status: **PASS**

| Check | Expected | Observed | Status |
| --- | --- | --- | --- |
| primary N | 2034 | 2034 | PASS |
| primary deaths | 1126 | 1126 | PASS |
| exposure counts | 924/401/709 | 924/401/709 | PASS |
| group deaths | 405/226/495 | 405/226/495 | PASS |
| adjusted risk: No MAP <65 mmHg | 48.9 | 48.893094416558256 | PASS |
| adjusted risk: Transient MAP <65 mmHg | 56.2 | 56.15852255072005 | PASS |
| adjusted risk: Recurrent MAP <65 mmHg | 64.1 | 64.11030210660287 | PASS |
| risk difference: Transient MAP <65 mmHg | 7.3 | 7.265428134161789 | PASS |
| risk difference: Recurrent MAP <65 mmHg | 15.2 | 15.21720769004462 | PASS |
| modified Poisson transient RR | 1.18 | 1.1800543249102557 | PASS |
| modified Poisson transient CI | 1.06-1.32 | 1.056902564579155-1.3175559000501489 | PASS |
| modified Poisson recurrent RR | 1.32 | 1.315877112478154 | PASS |
| modified Poisson recurrent CI | 1.19-1.45 | 1.192942063262768-1.4514808627067766 | PASS |
| fully adjusted Cox transient HR | 1.27 | 1.2715634925220904 | PASS |
| fully adjusted Cox recurrent HR | 1.81 | 1.8072511838226974 | PASS |
| piecewise recurrent landmark to day 7 HR | 2.09 | 2.09392671358657 | PASS |
| piecewise recurrent day 7 to day 28 HR | 1.26 | 1.2634818980331721 | PASS |
| expanded cohort N | 2565 | 2565 | PASS |
| expanded cohort deaths | 1349 | 1349 | PASS |
| expanded recurrent modified Poisson RR | 1.29 | 1.2853045566883394 | PASS |
| diagnosis-code-positive patients | 534 | 534 | PASS |
| global exposure-pattern by code-status interaction P | 0.248 | 0.24785929919244573 | PASS |
| base apparent AUC | 0.718 | 0.7184186743452712 | PASS |
| pattern apparent AUC | 0.728 | 0.7283139412054679 | PASS |
| base cross-validated AUC | 0.701 | 0.7011946307149396 | PASS |
| pattern cross-validated AUC | 0.711 | 0.7113891910078951 | PASS |
| strict pre-T0 SOFA missing | 9 | 9 | PASS |
| frozen result manifest rows | 634 | 634 | PASS |
| frozen result manifest statuses | {'FINAL_FROZEN': 511, 'FINAL_CORRECTED': 104, 'FINAL_RETAINED_NUMERICALLY_IDENTICAL': 18, 'LOCKED_UNAFFECTED_BY_STRICT_SOFA': 1} | {'FINAL_FROZEN': 511, 'FINAL_CORRECTED': 104, 'LOCKED_UNAFFECTED_BY_STRICT_SOFA': 1, 'FINAL_RETAINED_NUMERICALLY_IDENTICAL': 18} | PASS |
