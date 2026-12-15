# Outputs finais e ficheiros historicos

Este diretorio contem ficheiros finais usados como referencia no relatorio e
ficheiros intermedios mantidos para rastreabilidade. Os ficheiros historicos
nao devem ser usados para copiar metricas finais, mas ajudam a reconstruir a
evolucao experimental.

## Ficheiros finais usados como referencia

- `unsw_official_evaluation.md`: avaliacao final do UNSW-NB15 com a configuracao congelada e teste oficial.
- `cic_final_evaluation.md`: avaliacao final do CIC-IDS2017 com a configuracao congelada e avaliacao separada.
- `min_presentations_sweep_summary.md`: resumo da calibracao de `min_presentations` para UNSW-NB15 e CIC-IDS2017.
- `min_presentations_sweep_unsw_extended.csv`: varrimento interno de `min_presentations` entre 1 e 30 no UNSW-NB15.
- `min_presentations_sweep_cic_extended.csv`: varrimento interno de `min_presentations` entre 1 e 30 no CIC-IDS2017.
- `threshold_sweep_unsw_internal_validation.csv`: sensibilidade do limiar MCAV no UNSW-NB15, feita em validacao interna.
- `threshold_sweep_cic_internal_validation.csv`: sensibilidade do limiar MCAV no CIC-IDS2017, feita em validacao interna.
- `antigen_search_unsw_min2attrs.csv`: comparacao final de antigenios do UNSW-NB15 com sinais, pesos e parametros celulares fixos; o melhor limiar e selecionado internamente para cada chave.
- `dca_calibration_cic_internal_validation_seed42.csv`: pesquisa interna principal de antigenios, pesos e limiares no CIC-IDS2017, com populacao, migracao e `k` fixos.
- `dca_calibration_cic_antigen_weight_internal_validation_seed42.csv`: pesquisa complementar de antigenios e pesos no CIC-IDS2017, mantendo os parametros celulares fixos.
- `pamp_ablation_unsw_internal_validation.csv` e `pamp_ablation_unsw_internal_validation_summary.csv`: ablação PAMP com recalibracao do limiar por variante.
- `control_contribution_unsw.csv` e `control_contribution_cic.csv`: controlos de sinais, antigenio e ordem; os baselines por antigenio usam apenas a calibracao.
- `cell_diagnostics_unsw.csv` e `cell_diagnostics_cic.csv`: metricas e telemetria celular por seed nas avaliacoes finais, recolhidas sem alterar as previsoes.
- `inconclusive_analysis_unsw.csv` e `inconclusive_analysis_cic.csv`: cobertura, metricas dos fluxos conclusivos e ocorrencias inconclusivas anteriores a primeira decisao.
- `per_family_unsw.csv` e `per_family_cic.csv`: recall por familia de ataque, usado apenas como diagnostico.
- `split_sensitivity_cic.csv`: sensibilidade ao procedimento de divisao 70/30 do CIC-IDS2017 (pertenenca, ordem induzida e normalizacao da calibracao).
- `split_overlap_unsw.csv` e `split_overlap_cic.csv`: diagnostico de vetores de atributos exatamente repetidos entre calibracao e avaliacao, excluindo identificadores e rotulos; os ficheiros `.md` homonimos resumem a leitura.

## Diretorios de analise dos sinais

- `signal_analysis_unsw/`: estatisticas e testes auxiliares usados para justificar os sinais PAMP, Danger e Safe no UNSW-NB15.
- `signal_analysis_cic/`: estatisticas e testes auxiliares usados para justificar os sinais PAMP, Danger e Safe no CIC-IDS2017.

## Figuras finais no relatorio

As figuras finais usadas no texto estao em `relatorio/pic/`, nao neste diretorio:

- UNSW-NB15: `cm_unsw.png`, `pr_curve_unsw.png`, `mcav_unsw.png`, `threshold_sweep_unsw.png`.
- CIC-IDS2017: `cm_cic_ids2017.png`, `pr_curve_cic.png`, `mcav_cic_by_class.png`, `threshold_sweep_cic.png`.

Nota: a pasta `relatorio/` nao faz parte do repositorio publico. As figuras
podem ser geradas de novo com os comandos de `experiments/COMANDOS_EXECUCAO.md`.

## Ficheiros historicos ou diagnosticos

Experiencias anteriores, testes de diagnostico e resultados de formulacoes
anteriores foram movidos para `outputs/archive_old/` para manter a pasta
principal limpa sem perder rastreabilidade. Essa pasta tambem nao faz parte do
repositorio publico. Os valores finais do relatorio devem vir dos ficheiros
listados nas seccoes anteriores.

Os ficheiros `baselines_vs_dca_unsw.md`,
`baselines_vs_dca_unsw_summary.csv` e
`baselines_vs_dca_unsw_per_seed.csv` registam uma comparacao exploratoria
antiga com modelos classicos. Foram preservados por rastreabilidade, mas nao
sao usados nem citados na versao atual da dissertação. O apoio supervisionado
que ainda sustenta a analise de atributos encontra-se antes em
`signal_analysis_unsw/ml_feature_support.csv`.

Os ficheiros arquivados de pesquisa ampla podem documentar etapas
exploratorias de sensibilidade, mas nao devem ser apresentados como se fossem
uma comparacao final executada depois de consolidada a formulacao atual dos
sinais.
