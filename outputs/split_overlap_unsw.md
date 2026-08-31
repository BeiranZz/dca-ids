# Split overlap diagnostic: UNSW-NB15

- Calibration: `datasets/UNSW_NB15_training-set.csv`
- Evaluation: `datasets/UNSW_NB15_testing-set.csv`
- Excluded columns: `attack_cat, id, label`
- Compared feature columns: 42

| Metric | Value |
|---|---:|
| Calibration rows | 175341 |
| Evaluation rows | 82332 |
| Unique calibration vectors | 101040 |
| Unique evaluation vectors | 53946 |
| Shared unique vectors | 1302 |
| Evaluation rows with a shared vector | 8541 |
| Evaluation overlap | 10.3739% |
| Evaluation rows whose calibration vector has multiple labels | 228 |
| Evaluation rows whose label is absent from the matching calibration vector | 292 |

Equality means that all retained CSV values are textually equal. It does not prove that two rows represent the same underlying flow.
