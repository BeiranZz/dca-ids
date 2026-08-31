# Analises complementares - UNSW_NB15_testing-set.csv

- Antigenio: `proto,state,ct_state_ttl` | pesos 1.0/3.0/0.8 | limiar 0.6 | min_presentations 1
- Seed de analise: 42

## 1-2. FP-rate: teste vs validacao interna

| Conjunto | Base rate | TN | FP | FN | TP | FP-rate (FP/(FP+TN)) |
|---|---:|---:|---:|---:|---:|---:|
| Validacao interna | 0.681 | 11057 | 2943 | 370 | 29466 | 0.210 |
| Teste oficial | 0.551 | 17866 | 19134 | 143 | 45189 | 0.517 |

## 3. Falsos positivos por antigenio (top)

| Antigenio | FP | n (teste) | attack_rate | MCAV medio |
|---|---:|---:|---:|---:|
| `tcp|FIN|1` | 12065 | 27234 | 0.557 | 0.859 |
| `udp|INT|2` | 3475 | 24614 | 0.858 | 0.993 |
| `tcp|REQ|6` | 1654 | 1654 | 0.000 | 0.997 |
| `tcp|CON|3` | 952 | 1960 | 0.017 | 0.603 |
| `arp|INT|2` | 862 | 926 | 0.000 | 0.661 |
| `tcp|FIN|0` | 34 | 12105 | 0.000 | 0.055 |
| `udp|CON|0` | 32 | 4595 | 0.009 | 0.074 |
| `igmp|INT|2` | 30 | 30 | 0.000 | 0.824 |
| `udp|REQ|6` | 15 | 35 | 0.571 | 0.962 |
| `udp|INT|0` | 8 | 62 | 0.290 | 0.385 |
| `tcp|CON|0` | 7 | 108 | 0.157 | 0.350 |

Total de FP no teste (seed 42): 19134. Os 12 grupos acima concentram 19134 FP (100.0% dos FP).

## 4. Decisoes inconclusive por classe (teste)

- Total inconclusive: 125 (0.15% dos fluxos)
- Inconclusive que eram ataque (viram FN): 104
- Inconclusive que eram normais (viram TN): 21

## 5. Baseline de sinais aleatorios vs sinais reais (teste)

| Sinais | Precision | Recall | F1 | Accuracy | AP |
|---|---:|---:|---:|---:|---:|
| Reais (DCA final) | 0.703 | 0.997 | 0.824 | 0.766 | 0.891 |
| Aleatorios (ruido) | 0.551 | 1.000 | 0.710 | 0.550 | 0.808 |
| Piso de prevalencia | 0.551 | 1.000 | 0.710 | 0.551 | 0.551 |
