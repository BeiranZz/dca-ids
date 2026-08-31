# dca-ids

Protótipo de deteção de intrusões em rede baseado em fluxos, com o Algoritmo da
Célula Dendrítica (DCA) inspirado no sistema imunitário e na Teoria do Perigo.
Desenvolvido no âmbito de uma dissertação de Mestrado em Engenharia Informática
na Faculdade de Ciências da Universidade de Lisboa.

O sistema converte atributos de fluxos de rede em três sinais (PAMP, Danger e
Safe), acumula-os numa população de células dendríticas artificiais e agrega a
evidência por antigénio através do MCAV (*Mature Context Antigen Value*),
produzindo uma decisão binária (benigno/ataque) por fluxo. A avaliação é feita
offline sobre os conjuntos UNSW-NB15 e CIC-IDS2017.

## Requisitos

- Python 3.13
- Dependências principais: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.

Instalar os intervalos de versões compatíveis:

```powershell
python -m pip install -r requirements.txt
```

Ou reproduzir o ambiente exato usado nas experiências:

```powershell
python -m pip install -r requirements-lock.txt
```

## Conjuntos de dados

Os conjuntos de dados **não** são incluídos no repositório (são públicos, de
terceiros e demasiado grandes). Descarregue-os das fontes oficiais e coloque os
ficheiros em `datasets/` com os nomes indicados:

- **UNSW-NB15** — divisão oficial disponibilizada pelo Australian Centre for
  Cyber Security (UNSW Canberra); ver Moustafa & Slay (2015).
  - `datasets/UNSW_NB15_training-set.csv`
  - `datasets/UNSW_NB15_testing-set.csv`
- **CIC-IDS2017** — capturas disponibilizadas pelo Canadian Institute for
  Cybersecurity (University of New Brunswick); ver Sharafaldin et al. (2018).
  - `datasets/Monday-WorkingHours.pcap_ISCX.csv`
  - `datasets/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
  - `datasets/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

## Reprodução

### UNSW-NB15 (avaliação final)

Usa a divisão oficial (treino como calibração, teste como avaliação final):

```powershell
python -m experiments.evaluate_dca `
  --train datasets/UNSW_NB15_training-set.csv `
  --test datasets/UNSW_NB15_testing-set.csv `
  --antigen-cols proto,state,ct_state_ttl `
  --n-cells 25 --limiar-mean 3.0 --limiar-std 1.0 `
  --w-pamp 1.0 --w-danger 3.0 --w-safe 0.8 `
  --mcav-threshold 0.60 --min-presentations 1 `
  --sampling-strategy random_k --cells-per-antigen 5 `
  --mcav-mode incremental --seeds 42,7,202
```

### CIC-IDS2017 (avaliação final)

Primeiro cria-se a divisão 70/30 estratificada a partir das três capturas:

```powershell
python -m experiments.prepare_cic_split `
  --monday datasets/Monday-WorkingHours.pcap_ISCX.csv `
  --portscan datasets/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv `
  --ddos datasets/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv `
  --out-all datasets/CIC2017_3days.csv `
  --out-train datasets/CIC2017_train.csv `
  --out-test datasets/CIC2017_test.csv `
  --label-col Label --test-size 0.3 --seed 42
```

Depois executa-se a avaliação final:

```powershell
python -m experiments.evaluate_dca `
  --train datasets/CIC2017_train.csv `
  --test datasets/CIC2017_test.csv `
  --antigen-cols "Destination Port" `
  --n-cells 50 --limiar-mean 5.0 --limiar-std 1.0 `
  --w-pamp 1.0 --w-danger 1.0 --w-safe 2.0 `
  --mcav-threshold 0.60 --min-presentations 10 `
  --sampling-strategy random_k --cells-per-antigen 5 `
  --mcav-mode incremental --seeds 42,7,202
```

A lista completa de comandos (calibração, sensibilidade ao limiar, geração de
figuras e análises de diagnóstico) está em
[`experiments/COMANDOS_EXECUCAO.md`](experiments/COMANDOS_EXECUCAO.md).

## Configuração final

| Parâmetro | UNSW-NB15 | CIC-IDS2017 |
|---|---|---|
| Antigénio | `proto\|state\|ct_state_ttl` | `Destination Port` |
| Pesos (PAMP/Danger/Safe) | 1.0 / 3.0 / 0.8 | 1.0 / 1.0 / 2.0 |
| População de células | 25 | 50 |
| Limiar de migração (média/desvio) | 3.0 / 1.0 | 5.0 / 1.0 |
| Células por fluxo (k) | 5 | 5 |
| Limiar MCAV | 0.60 | 0.60 |
| Mínimo de apresentações | 1 | 10 |
| Seeds | 42, 7, 202 | 42, 7, 202 |

## Testes

```powershell
python -m unittest discover -s tests -v
```

## Estrutura do repositório

- `dca/` — núcleo do algoritmo: células dendríticas, extração de sinais,
  cálculo do MCAV e fluxo de processamento (`core.py`, `signals.py`,
  `pipeline.py`).
- `experiments/` — scripts de calibração, avaliação final e geração de figuras.
- `tests/` — testes automatizados dos contratos do núcleo.
- `outputs/` — resultados das experiências (CSV) referenciados na dissertação.
- `requirements.txt`, `requirements-lock.txt` — dependências.

## Licença

Distribuído sob a licença MIT. Ver [`LICENSE`](LICENSE).
