# Analises complementares - CIC2017_test.csv

- Antigenio: `Destination Port` | pesos 1.0/1.0/2.0 | limiar 0.6 | min_presentations 10
- Seed de analise: 42

## 1-2. FP-rate: teste vs validacao interna

| Conjunto | Base rate | TN | FP | FN | TP | FP-rate (FP/(FP+TN)) |
|---|---:|---:|---:|---:|---:|---:|
| Teste oficial | 0.275 | 192981 | 33571 | 2402 | 83685 | 0.148 |

## 3. Falsos positivos por antigenio (top)

| Antigenio | FP | n (teste) | attack_rate | MCAV medio |
|---|---:|---:|---:|---:|
| `80` | 22854 | 61477 | 0.627 | 0.618 |
| `22` | 899 | 983 | 0.083 | 0.706 |
| `21` | 479 | 543 | 0.116 | 0.812 |
| `8080` | 356 | 405 | 0.116 | 0.921 |
| `465` | 275 | 356 | 0.140 | 0.628 |
| `139` | 226 | 293 | 0.225 | 0.806 |
| `0` | 131 | 138 | 0.036 | 0.731 |
| `135` | 76 | 121 | 0.347 | 0.761 |
| `445` | 75 | 161 | 0.335 | 0.612 |
| `443` | 62 | 54487 | 0.001 | 0.582 |
| `1900` | 35 | 79 | 0.544 | 0.672 |
| `389` | 18 | 583 | 0.081 | 0.574 |

Total de FP no teste (seed 42): 33571. Os 12 grupos acima concentram 25486 FP (75.9% dos FP).

## 4. Decisoes inconclusive por classe (teste)

- Total inconclusive: 39831 (12.74% dos fluxos)
- Inconclusive que eram ataque (viram FN): 1956
- Inconclusive que eram normais (viram TN): 37875

## 5. Baseline de sinais aleatorios vs sinais reais (teste)

| Sinais | Precision | Recall | F1 | Accuracy | AP |
|---|---:|---:|---:|---:|---:|
| Reais (DCA final) | 0.714 | 0.972 | 0.823 | 0.885 | 0.647 |
| Piso de prevalencia | 0.275 | 1.000 | 0.432 | 0.275 | 0.275 |
