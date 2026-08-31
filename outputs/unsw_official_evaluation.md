# UNSW-NB15 official test evaluation - DCA

Configuration selected using internal validation only.

Command:

```powershell
python -m experiments.evaluate_dca `
  --train datasets/UNSW_NB15_training-set.csv `
  --test datasets/UNSW_NB15_testing-set.csv `
  --label-col auto `
  --benign-label auto `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25 `
  --limiar-mean 3.0 `
  --limiar-std 1.0 `
  --w-pamp 1.0 `
  --w-danger 3.0 `
  --w-safe 0.8 `
  --mcav-threshold 0.60 `
  --min-presentations 1 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental `
  --seeds 42,7,202
```

Per-seed results:

| Seed | Precision | Recall | F1 | Accuracy | AP | Inconclusive | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.703 | 0.997 | 0.824 | 0.766 | 0.891 | 125 | 17866 | 19134 | 143 | 45189 |
| 7 | 0.700 | 0.997 | 0.823 | 0.763 | 0.884 | 99 | 17649 | 19351 | 134 | 45198 |
| 202 | 0.704 | 0.997 | 0.825 | 0.768 | 0.868 | 103 | 18000 | 19000 | 142 | 45190 |

Summary:

| Metric | Mean | Std |
|---|---:|---:|
| Precision | 0.702 | 0.002 |
| Recall | 0.997 | 0.000 |
| F1 | 0.824 | 0.001 |
| Accuracy | 0.766 | 0.002 |
| AP | 0.881 | 0.012 |

Aggregated confusion matrix across the three seeds:

| TN | FP | FN | TP |
|---:|---:|---:|---:|
| 53515 | 57485 | 419 | 135577 |

Interpretation note:

This configuration is highly sensitive: it detects almost all attacks in the official test set, but still produces many false positives. The result should be described as a high-recall DCA operating point, not as a production-ready IDS configuration.
