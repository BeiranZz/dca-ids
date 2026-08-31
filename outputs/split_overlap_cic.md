# Split overlap diagnostic: CIC-IDS2017

- Calibration: `datasets/CIC2017_train.csv`
- Evaluation: `datasets/CIC2017_test.csv`
- Excluded columns: `Label`
- Compared feature columns: 78

| Metric | Value |
|---|---:|
| Calibration rows | 729491 |
| Evaluation rows | 312639 |
| Unique calibration vectors | 668305 |
| Unique evaluation vectors | 296307 |
| Shared unique vectors | 26056 |
| Evaluation rows with a shared vector | 39349 |
| Evaluation overlap | 12.5861% |
| Evaluation rows whose calibration vector has multiple labels | 0 |
| Evaluation rows whose label is absent from the matching calibration vector | 0 |

Equality means that all retained CSV values are textually equal. It does not prove that two rows represent the same underlying flow.
