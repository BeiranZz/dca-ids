# CIC-IDS2017 final evaluation - DCA configuration

Last updated: 2026-08-04

## Methodological note

The CIC-IDS2017 configuration was selected using only the calibration split and
an internal validation split. The final evaluation split was used only for the
results reported below.

The signal analysis and internal validation results were saved in:

- `outputs/signal_analysis_cic/`
- `outputs/dca_calibration_cic_internal_validation_seed42.csv`
- `outputs/min_presentations_sweep_cic_extended.csv`
- `outputs/threshold_sweep_cic_internal_validation.csv`

## Selected configuration

- Calibration: `datasets/CIC2017_train.csv`
- Final evaluation: `datasets/CIC2017_test.csv`
- Antigen: `Destination Port`
- Weights: `w_pamp=1.0`, `w_danger=1.0`, `w_safe=2.0`
- Cells: `n_cells=50`
- Migration threshold: `limiar_mean=5.0`, `limiar_std=1.0`
- Sampling: `random_k`, `cells_per_antigen=5`
- MCAV mode: `incremental`
- MCAV threshold: `0.60`
- Minimum presentations: `10`
- Seeds: `42,7,202`

## Internal validation note

The minimum number of completed presentations was tested on the internal
validation split with values `1,2,3,5,10,15,20,30`, while keeping the MCAV
threshold at `0.60`. The highest mean F1-score was obtained with
`min_presentations=15` (`0.829`). The selected value was `10` (`0.828`) because
it was within `0.002` of that maximum while producing about 3,560 additional
conclusive decisions and higher recall. This was an explicit performance versus
coverage trade-off, not the absolute F1 maximum.

## Final evaluation results

### Final configuration, threshold 0.60 and min_presentations 10

| Metric | Mean +/- std |
|---|---:|
| Precision | 0.714 +/- 0.001 |
| Recall | 0.973 +/- 0.001 |
| F1-score | 0.823 +/- 0.001 |
| Accuracy | 0.885 +/- 0.001 |
| Average precision | 0.644 +/- 0.002 |

Aggregated confusion matrix across seeds:

| | Predicted benign | Predicted attack |
|---|---:|---:|
| True benign | 578883 | 100773 |
| True attack | 7025 | 251236 |

Total inconclusive decisions across seeds: 119486.
