# Internal validation sweep - min_presentations

Date: 2026-08-04

The parameter `min_presentations` was tested only inside the calibration/internal
validation protocol. The final test sets were not used to choose this parameter.

## UNSW-NB15

Configuration held fixed:

- Antigen: `proto|state|ct_state_ttl`
- Weights: `w_pamp=1.0`, `w_danger=3.0`, `w_safe=0.8`
- Cells: `n_cells=25`, `cells_per_antigen=5`
- Migration threshold: `limiar_mean=3.0`, `limiar_std=1.0`
- Seeds: `42,7,202`

Results with the final MCAV threshold fixed at `0.60`:

| min_presentations | threshold | Precision | Recall | F1 | Accuracy | Inconclusive |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.60 | 0.9092 | 0.9847 | 0.9454 | 0.9227 | 89.3 |
| 2 | 0.60 | 0.9092 | 0.9828 | 0.9445 | 0.9214 | 156.7 |
| 3 | 0.60 | 0.9092 | 0.9818 | 0.9441 | 0.9209 | 188.3 |
| 5 | 0.60 | 0.9093 | 0.9814 | 0.9440 | 0.9207 | 209.3 |
| 10 | 0.60 | 0.9093 | 0.9769 | 0.9419 | 0.9179 | 365.0 |
| 15 | 0.60 | 0.9094 | 0.9726 | 0.9399 | 0.9154 | 510.7 |
| 20 | 0.60 | 0.9094 | 0.9681 | 0.9378 | 0.9126 | 667.3 |
| 30 | 0.60 | 0.9090 | 0.9589 | 0.9333 | 0.9067 | 965.0 |

Decision: keep `min_presentations=1` for UNSW-NB15.

## CIC-IDS2017

Configuration held fixed:

- Antigen: `Destination Port`
- Weights: `w_pamp=1.0`, `w_danger=1.0`, `w_safe=2.0`
- Cells: `n_cells=50`, `cells_per_antigen=5`
- Migration threshold: `limiar_mean=5.0`, `limiar_std=1.0`
- Seeds: `42,7,202`

Results with the final MCAV threshold fixed at `0.60`:

| min_presentations | threshold | Precision | Recall | F1 | Accuracy | Inconclusive |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.60 | 0.6349 | 0.9939 | 0.7748 | 0.8409 | 6732.7 |
| 2 | 0.60 | 0.6726 | 0.9880 | 0.8004 | 0.8643 | 14175.3 |
| 3 | 0.60 | 0.6838 | 0.9818 | 0.8062 | 0.8700 | 18117.0 |
| 5 | 0.60 | 0.6887 | 0.9774 | 0.8080 | 0.8721 | 19691.3 |
| 10 | 0.60 | 0.7285 | 0.9580 | 0.8276 | 0.8901 | 27708.3 |
| 15 | 0.60 | 0.7420 | 0.9385 | 0.8288 | 0.8932 | 31268.3 |
| 20 | 0.60 | 0.7441 | 0.9190 | 0.8223 | 0.8907 | 33116.7 |
| 30 | 0.60 | 0.7383 | 0.8800 | 0.8029 | 0.8810 | 35424.3 |

Decision: use `min_presentations=10` for CIC-IDS2017. The maximum mean F1
occurs at 15, but 10 is within 0.002 F1 and leaves about 3,560 additional
flows with a conclusive decision, while preserving higher recall.
