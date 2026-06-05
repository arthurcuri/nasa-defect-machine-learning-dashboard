# NASA Software Defect Prediction Dashboard

Dashboard interativo para analise exploratoria e predicao de defeitos em modulos de software utilizando os datasets NASA MDP (JM1, CM1, KC1, PC1).

Desenvolvido para a disciplina de Laboratorio de Medicao de Software — PUC Minas.

## Datasets

| Dataset | Modulos | Descricao |
|---------|---------|-----------|
| JM1     | 10.878  | Metricas estaticas de codigo |
| CM1     | 505     | Metricas estaticas de codigo |
| KC1     | 2.107   | Metricas estaticas de codigo |
| PC1     | 1.107   | Metricas estaticas de codigo |

**Metricas:** LOC, Complexidade Ciclomatica, Halstead (Volume, Esforco, Dificuldade), Operadores/Operandos

**Fonte:** [NASA Metrics Data Program — GitHub](https://github.com/klainfo/NASADefectDataset)

## Instalacao

```sh
uv sync
```

## Executar

```sh
uv run streamlit run app.py
```

## Estrutura

```
├── app.py                 # Ponto de entrada (navegacao)
├── pages/
│   ├── showcase.py        # Dashboard principal (caracterizacao + RQ1)
│   └── rq_models.py      # RQ2 e RQ3 (modelos de ML + desbalanceamento)
├── data/
│   ├── CM1.csv
│   ├── JM1.csv
│   ├── KC1.csv
│   └── PC1.csv
├── .streamlit/
│   └── config.toml        # Tema
├── pyproject.toml
└── uv.lock
```

## Requisitos

- Python >= 3.12
- uv (gerenciador de pacotes)
