# Comandos de Execucao

Este ficheiro documenta os comandos principais para reproduzir a calibracao,
a avaliacao final e as figuras usadas no relatorio. A formulacao de sinais
PAMP, Danger e Safe e unica no codigo atual.

Para instalar intervalos de versoes compativeis, usar `requirements.txt`. Para
reproduzir o ambiente exato em que estes resultados e figuras foram gerados,
usar `requirements-lock.txt`:

```powershell
python -m pip install -r requirements-lock.txt
```

## 1. Ajuda rapida

```powershell
python -m experiments.run_experiment --help
python -m experiments.evaluate_dca --help
python -m experiments.plot_pr_curve --help
python -m experiments.plot_mcav --help
python -m experiments.plot_threshold_sweep --help
python -m experiments.grid_search_dca --help
python -m experiments.calibrate_dca --help
python -m experiments.analyze_signal_candidates --help
python -m experiments.analyze_split_overlap --help
python -m experiments.analyze_representation_diagnostics --help
python -m experiments.prepare_cic_bins --help
python -m experiments.prepare_cic_split --help
python -m experiments.plot_pipeline_dca --help
```

Notas:

- `--min-presentations` define quantas apresentacoes concluidas por celulas migradas sao necessarias antes de um antigenio passar de `inconclusive` para `normal` ou `attack`. Nao conta fluxos distintos: com `k=5`, um fluxo pode originar ate cinco apresentacoes. Na configuracao final, o UNSW-NB15 usa 1 e o CIC-IDS2017 usa 10, de acordo com a validacao interna.
- A configuracao principal usa `--sampling-strategy random_k --cells-per-antigen 5`, ou seja, cada fluxo e entregue a 5 celulas aleatorias distintas, com reprodutibilidade controlada pela seed.
- `--diagnostics-out` e opcional e guarda telemetria agregada por seed (atribuicoes, migracoes, tamanho dos ciclos e ocorrencias pendentes). Estes contadores nao alteram o DCA nem as previsoes.

Testes automatizados dos contratos do nucleo:

```powershell
python -m unittest discover -s tests -v
```

## 2. Execucao rapida do DCA num unico CSV

Exemplo exploratorio para testar o pipeline num unico ficheiro. A configuracao
final do UNSW-NB15 esta na seccao seguinte.

```powershell
python -m experiments.run_experiment `
  --dataset datasets/UNSW_NB15_training-set.csv `
  --label-col auto `
  --benign-label auto `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25 `
  --limiar-mean 3.0 `
  --limiar-std 1.0 `
  --w-pamp 1.0 `
  --w-danger 3.0 `
  --w-safe 0.8 `
  --seed 123 `
  --mcav-threshold 0.60 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --test-size 0.3
```

## 3. Avaliacao principal no UNSW-NB15

Com os ficheiros da divisao oficial, interpretados neste trabalho como
calibracao/avaliacao final, e as seeds usadas no relatorio:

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
  --seeds 42,7,202 `
  --diagnostics-out outputs/cell_diagnostics_unsw.csv
```

## 4. Curva PR e matriz de confusao no UNSW-NB15

```powershell
python -m experiments.plot_pr_curve `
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
  --cm-seeds 42,7,202 `
  --out-pr relatorio/pic/pr_curve_unsw.png `
  --out-cm relatorio/pic/cm_unsw.png
```

## 5. Distribuicao do MCAV no UNSW-NB15

```powershell
python -m experiments.plot_mcav `
  --train datasets/UNSW_NB15_training-set.csv `
  --test datasets/UNSW_NB15_testing-set.csv `
  --output relatorio/pic/mcav_unsw.png `
  --label-col auto `
  --benign-label auto `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25 `
  --limiar-mean 3.0 `
  --limiar-std 1.0 `
  --seed 42 `
  --threshold 0.60 `
  --bins 30 `
  --w-pamp 1.0 `
  --w-danger 3.0 `
  --w-safe 0.8 `
  --min-presentations 1 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental
```

## 6. Sensibilidade ao limiar MCAV no UNSW-NB15

Esta analise usa validacao interna sobre o ficheiro oficial de calibracao
(`training-set`). O ficheiro de avaliacao final (`testing-set`) nao e usado para
escolher o limiar.

```powershell
python -m experiments.plot_threshold_sweep `
  --train datasets/UNSW_NB15_training-set.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25 `
  --limiar-mean 3.0 `
  --limiar-std 1.0 `
  --seeds 42,7,202 `
  --thresholds 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90 `
  --w-pamp 1.0 `
  --w-danger 3.0 `
  --w-safe 0.8 `
  --min-presentations 1 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental `
  --out-plot relatorio/pic/threshold_sweep_unsw.png `
  --out-csv outputs/threshold_sweep_unsw_internal_validation.csv
```

## 7. Grid search simples para o DCA

Comando exploratorio para testar sensibilidade a parametros dentro do conjunto
de calibracao.

```powershell
python -m experiments.grid_search_dca `
  --dataset datasets/UNSW_NB15_training-set.csv `
  --label-col auto `
  --benign-label auto `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25,50 `
  --limiar-mean 3.0,5.0,7.0 `
  --limiar-std 0.5,1.0 `
  --mcav-threshold 0.60 `
  --w-pamp 1.0 `
  --w-danger 3.0 `
  --w-safe 0.8 `
  --test-size 0.3 `
  --seed 42
```

## 8. Comparacao final de antigenios no UNSW-NB15

Esta execucao compara os candidatos finais de antigenio usando apenas o
conjunto oficial de calibracao do UNSW-NB15. Os pesos, a populacao, a migracao
e `k` ja estao fixados nesta etapa; por isso, este ficheiro nao deve ser
descrito como uma pesquisa conjunta de todos esses parametros. A sensibilidade
preliminar a pesos e parametros celulares foi estudada antes desta comparacao.
Para cada chave, o script seleciona o melhor limiar dentro do varrimento
indicado. O teste oficial nao e usado nesta etapa.

```powershell
python -m experiments.calibrate_dca `
  --calibration datasets/UNSW_NB15_training-set.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-candidates "proto,state;service,state;proto,service;proto,service,state;state,ct_state_ttl;service,state,ct_state_ttl;proto,state,ct_state_ttl;proto,service,state,ct_state_ttl;proto,service,state,ct_src_dport_ltm;proto,service,state,ct_dst_sport_ltm;proto,service,state,ct_dst_src_ltm" `
  --weight-candidates "1.0,3.0,0.8" `
  --n-cells 25 `
  --limiar-mean 3.0 `
  --limiar-std 1.0 `
  --thresholds 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --min-presentations 1 `
  --seeds 42,7,202 `
  --min-precision 0.85 `
  --objective f1 `
  --out outputs/antigen_search_unsw_min2attrs.csv
```

## 9. Analise dos candidatos a sinais PAMP/Danger/Safe

Analise auxiliar para justificar a engenharia de sinais. Usa apenas o conjunto
de treino/calibracao.

UNSW-NB15:

```powershell
python -m experiments.analyze_signal_candidates `
  --train datasets/UNSW_NB15_training-set.csv `
  --validation-size 0.25 `
  --seed 123 `
  --ml-train-sample-size 30000 `
  --rf-n-estimators 40 `
  --permutation-repeats 1 `
  --permutation-sample-size 5000 `
  --out-dir outputs/signal_analysis_unsw
```

CIC-IDS2017:

```powershell
python -m experiments.analyze_signal_candidates `
  --train datasets/CIC2017_train.csv `
  --label-col auto `
  --benign-label auto `
  --validation-size 0.25 `
  --seed 123 `
  --min-category-count 100 `
  --ml-train-sample-size 50000 `
  --rf-n-estimators 80 `
  --permutation-repeats 3 `
  --permutation-sample-size 30000 `
  --out-dir outputs/signal_analysis_cic
```

## 10. Agregacao e divisao do CIC-IDS2017

Criar o agregado historicamente designado `CIC2017_3days.csv` e a divisao
calibracao/avaliacao a partir de tres capturas de dois dias: Monday, Friday
PortScan e Friday DDoS. O nome do ficheiro e mantido para nao quebrar os
comandos e resultados existentes:

```powershell
python -m experiments.prepare_cic_split `
  --monday datasets/Monday-WorkingHours.pcap_ISCX.csv `
  --portscan datasets/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv `
  --ddos datasets/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv `
  --out-all datasets/CIC2017_3days.csv `
  --out-train datasets/CIC2017_train.csv `
  --out-test datasets/CIC2017_test.csv `
  --label-col Label `
  --test-size 0.3 `
  --seed 42
```

## 11. Preparacao exploratoria do CIC-IDS2017 com bins de Flow Duration

Esta etapa cria `flowdur_bin` para testar antigenios com duracao discretizada.
A configuracao final do CIC-IDS2017 usa apenas `Destination Port` como
antigenio, mas estes ficheiros podem ser usados para reproduzir a pesquisa
exploratoria que incluiu `Destination Port|flowdur_bin`. Para reproduzir o
protocolo interno, os limites dos quantis sao ajustados apenas nos 75% de
calibracao interna definidos pela seed 123. Os mesmos limites sao depois
aplicados aos 25% de validacao interna e ao ficheiro de avaliacao. A criacao
da coluna neste ultimo ficheiro nao o faz participar na escolha: os candidatos
de antigenio sao comparados apenas na validacao interna.

```powershell
python -m experiments.prepare_cic_bins `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --col "Flow Duration" `
  --bins 5 `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --out-col flowdur_bin `
  --out-train datasets/CIC2017_train_durbin.csv `
  --out-test datasets/CIC2017_test_durbin.csv `
  --edges-out outputs/cic_flowdur_bin_edges_internal_calibration.csv
```

## 12. Calibracao interna no CIC-IDS2017

Pesquisa interna de antigenios, pesos e limiares. A populacao, os parametros
de migracao e `k` ficam fixos nesta etapa. Usa apenas o conjunto de
calibracao do CIC (`CIC2017_train.csv`), com divisao interna
calibracao/validacao. O conjunto de avaliacao final `CIC2017_test.csv` nao e
usado para escolher configuracoes.

```powershell
python -m experiments.calibrate_dca `
  --calibration datasets/CIC2017_train_durbin.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-candidates "Destination Port;Destination Port,PSH Flag Count;Destination Port,ACK Flag Count;Destination Port,SYN Flag Count;Destination Port,FIN Flag Count;Destination Port,RST Flag Count;Destination Port,URG Flag Count;Destination Port,Down/Up Ratio;Destination Port,flowdur_bin;Destination Port,PSH Flag Count,flowdur_bin;Destination Port,Init_Win_bytes_forward;Destination Port,Init_Win_bytes_backward" `
  --weight-candidates "1.0,1.0,2.0;1.0,1.0,1.5;0.8,1.2,2.0" `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --thresholds 0.40,0.50,0.60,0.65,0.70,0.80,0.85,0.90 `
  --min-presentations 1 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --seeds 42 `
  --min-precision 0.55 `
  --objective f1 `
  --mcav-mode incremental `
  --skip-calibration-metrics `
  --out outputs/dca_calibration_cic_internal_validation_seed42.csv
```

Pesquisa complementar que alargou os pesos candidatos, mantendo os mesmos
parametros celulares fixos:

```powershell
python -m experiments.calibrate_dca `
  --calibration datasets/CIC2017_train_durbin.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-candidates "Destination Port;Destination Port,PSH Flag Count;Destination Port,ACK Flag Count;Destination Port,SYN Flag Count;Destination Port,FIN Flag Count;Destination Port,RST Flag Count;Destination Port,URG Flag Count;Destination Port,Down/Up Ratio;Destination Port,flowdur_bin;Destination Port,Init_Win_bytes_forward;Destination Port,Init_Win_bytes_backward" `
  --weight-candidates "1.0,1.0,2.0;0.8,1.2,2.0;0.6,1.2,2.2;0.6,1.5,2.5" `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --thresholds 0.60,0.65,0.70,0.75,0.80,0.85,0.90 `
  --min-presentations 1 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --seeds 42 `
  --min-precision 0.55 `
  --objective f1 `
  --mcav-mode incremental `
  --skip-calibration-metrics `
  --out outputs/dca_calibration_cic_antigen_weight_internal_validation_seed42.csv
```

Pesquisa controlada de `min_presentations` no CIC, mantendo a configuracao
final de sinais, antigenio, pesos e celulas:

```powershell
python -m experiments.calibrate_dca `
  --calibration datasets/CIC2017_train.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-candidates "Destination Port" `
  --weight-candidates "1.0,1.0,2.0" `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --thresholds 0.60 `
  --min-presentations 1,2,3,5,10,15,20,30 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --seeds 42,7,202 `
  --objective f1 `
  --mcav-mode incremental `
  --skip-calibration-metrics `
  --out outputs/min_presentations_sweep_cic_extended.csv
```

Curva de sensibilidade ao limiar no CIC, ainda em validacao interna:

```powershell
python -m experiments.plot_threshold_sweep `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --validation-size 0.25 `
  --split-seed 123 `
  --label-col auto `
  --benign-label auto `
  --antigen-cols "Destination Port" `
  --seeds 42,7,202 `
  --thresholds 0.60,0.625,0.65,0.675,0.70,0.725,0.75,0.775,0.80,0.825,0.85,0.875,0.90 `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --min-presentations 10 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental `
  --w-pamp 1.0 `
  --w-danger 1.0 `
  --w-safe 2.0 `
  --out-plot relatorio/pic/threshold_sweep_cic.png `
  --out-csv outputs/threshold_sweep_cic_internal_validation.csv
```

## 13. Avaliacao principal no CIC-IDS2017

Configuracao final do CIC-IDS2017 com antigenio `Destination Port`,
`min-presentations=10` e limiar 0.60, escolhidos por validacao interna.

```powershell
python -m experiments.evaluate_dca `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --label-col auto `
  --benign-label auto `
  --antigen-cols "Destination Port" `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --w-pamp 1.0 `
  --w-danger 1.0 `
  --w-safe 2.0 `
  --mcav-threshold 0.60 `
  --min-presentations 10 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental `
  --seeds 42,7,202 `
  --diagnostics-out outputs/cell_diagnostics_cic.csv
```

## 14. Curva PR e matriz de confusao no CIC-IDS2017

```powershell
python -m experiments.plot_pr_curve `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --label-col auto `
  --benign-label auto `
  --antigen-cols "Destination Port" `
  --w-pamp 1.0 `
  --w-danger 1.0 `
  --w-safe 2.0 `
  --mcav-threshold 0.60 `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --min-presentations 10 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental `
  --cm-seeds 42,7,202 `
  --out-pr relatorio/pic/pr_curve_cic.png `
  --out-cm relatorio/pic/cm_cic_ids2017.png
```

## 15. Distribuicao do MCAV no CIC-IDS2017

```powershell
python -m experiments.plot_mcav `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --output relatorio/pic/mcav_cic_by_class.png `
  --label-col auto `
  --benign-label auto `
  --antigen-cols "Destination Port" `
  --seed 42 `
  --threshold 0.60 `
  --bins 30 `
  --w-pamp 1.0 `
  --w-danger 1.0 `
  --w-safe 2.0 `
  --n-cells 50 `
  --limiar-mean 5.0 `
  --limiar-std 1.0 `
  --min-presentations 10 `
  --sampling-strategy random_k `
  --cells-per-antigen 5 `
  --mcav-mode incremental
```

## 16. Gerar a figura do pipeline do DCA

```powershell
python -m experiments.plot_pipeline_dca `
  --output relatorio/pic/pipeline_dca.png `
  --layout vertical_pretty
```

## 17. Analises de diagnostico complementares

Analises diagnosticas sobre a configuracao final congelada (nao alteram a
selecao de parametros). Reportam-se sobre o conjunto indicado.

Contributo dos sinais/antigenio/ordem no UNSW-NB15. O baseline por antigenio
aprende taxas apenas na calibracao; os modos incremental e batch sao ambos
testados na ordem oficial e em cinco permutacoes:

```powershell
python -m experiments.control_contribution `
  --train datasets/UNSW_NB15_training-set.csv `
  --test datasets/UNSW_NB15_testing-set.csv `
  --antigen-cols proto,state,ct_state_ttl `
  --w-pamp 1.0 --w-danger 3.0 --w-safe 0.8 `
  --n-cells 25 --limiar-mean 3.0 --mcav-threshold 0.60 `
  --min-presentations 1 --cells-per-antigen 5 `
  --seeds 42,7,202 --order-seeds 42,7,202,13,99 --tag unsw
```

No CIC-IDS2017 usam-se `--train datasets/CIC2017_train.csv`,
`--test datasets/CIC2017_test.csv`, `--antigen-cols "Destination Port"`,
`--w-danger 1.0 --w-safe 2.0 --n-cells 50 --limiar-mean 5.0 --min-presentations 10 --tag cic`.

Recall por familia (UNSW: `--family-col attack_cat --benign-name Normal`;
CIC: `--family-col Label --benign-name BENIGN`):

```powershell
python -m experiments.per_family_recall --train ... --test ... --antigen-cols ... --tag unsw
```

Remocao controlada do canal PAMP (UNSW, validacao interna). O script volta a
calibrar o limiar em cada variante e guarda resultados completos e resumo:

```powershell
python -m experiments.pamp_ablation `
  --split-seed 123 `
  --thresholds 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90 `
  --seeds 42,7,202
```

Analise das decisoes inconclusive (cobertura, so-conclusivos e numero de
ocorrencias inconclusivas anteriores a primeira decisao):

```powershell
python -m experiments.inconclusive_analysis --train ... --test ... --antigen-cols ... --tag unsw
```

Sensibilidade da avaliacao do CIC ao procedimento de divisao estratificada
pelas classes originais `BENIGN`, `PortScan` e `DDoS`. Cada seed altera a
pertenenca e a ordem dos registos e recalcula a normalizacao na calibracao:

```powershell
python -m experiments.split_sensitivity_cic --split-seeds 42,7,202 --dca-seed 42
```

Varrimento alargado de `min_presentations` (1..30, validacao interna): usar
`experiments.calibrate_dca` com `--min-presentations 1,2,3,5,10,15,20,30` e
`--thresholds 0.60`, mantendo a restante configuracao final. Guardar em
`outputs/min_presentations_sweep_unsw_extended.csv` ou
`outputs/min_presentations_sweep_cic_extended.csv`.

Cardinalidade dos antigenios finais e redundancia dos campos FTP no UNSW:

```powershell
python -m experiments.analyze_representation_diagnostics
```

O script usa apenas os ficheiros de calibracao para caracterizar os grupos de
antigenio. A leitura do teste oficial do UNSW serve apenas para auditar a
redundancia dos dois campos depois de a configuracao estar congelada; nao
participa na selecao.

Sobreposicao exata dos vetores observaveis entre calibracao e avaliacao. Estes
comandos excluem identificadores e rotulos; igualdade nao prova que duas linhas
sejam o mesmo fluxo de rede:

```powershell
python -m experiments.analyze_split_overlap `
  --calibration datasets/UNSW_NB15_training-set.csv `
  --evaluation datasets/UNSW_NB15_testing-set.csv `
  --dataset-name UNSW-NB15 `
  --drop-cols id,label,attack_cat `
  --label-col label `
  --out-csv outputs/split_overlap_unsw.csv `
  --out-md outputs/split_overlap_unsw.md

python -m experiments.analyze_split_overlap `
  --calibration datasets/CIC2017_train.csv `
  --evaluation datasets/CIC2017_test.csv `
  --dataset-name CIC-IDS2017 `
  --drop-cols Label `
  --label-col Label `
  --out-csv outputs/split_overlap_cic.csv `
  --out-md outputs/split_overlap_cic.md
```

## 18. Nota final

Os modulos em `dca/` (`core.py`, `pipeline.py`, `signals.py`) sao bibliotecas
internas do projeto e nao sao para correr diretamente; sao usados pelos scripts
em `experiments/`.

O ficheiro `requirements.txt` indica intervalos de versoes compativeis. O
ficheiro `requirements-lock.txt` fixa as versoes do ambiente Python 3.13 usado
para reproduzir as experiencias e figuras desta entrega. O ambiente ativo pode
ser auditado com:

```powershell
python --version
python -m pip freeze
```
