# Relatorio — Dashboard de Predicao de Defeitos NASA MDP

## 1. Introducao

Este dashboard foi desenvolvido para a disciplina de Laboratorio de Medicao de Software (PUC Minas) e utiliza os datasets do NASA Metrics Data Program (MDP) para analisar e predizer defeitos em modulos de software.

Os datasets contem metricas estaticas de codigo (tamanho, complexidade, Halstead) extraidas de projetos reais da NASA, onde cada modulo e classificado como **defeituoso** ou **nao-defeituoso**.

**Tecnologias:** Streamlit + ECharts (via streamlit-echarts) + Polars + scikit-learn

---

## 2. Datasets Utilizados

| Dataset | Modulos | Defeituosos | Taxa de Defeitos | Origem |
|---------|---------|-------------|------------------|--------|
| CM1     | 505     | ~50         | ~10%             | NASA spacecraft instrument |
| JM1     | 10.878  | ~2.100      | ~19%             | NASA real-time predictive ground system |
| KC1     | 2.107   | ~325        | ~15%             | NASA storage management system |
| PC1     | 1.107   | ~77         | ~7%              | NASA flight software |

Cada dataset possui **21 metricas comuns** organizadas em 4 grupos:
- **Tamanho (LOC):** linhas em branco, codigo, comentarios, executaveis, total
- **Complexidade:** ciclomatica, design, essencial, branches
- **Halstead:** content, difficulty, effort, error est., length, level, prog time, volume
- **Operadores:** num operandos, num operadores, operandos unicos, operadores unicos

---

## 3. Pagina 1 — Dashboard Principal (showcase.py)

### 3.1 KPIs (Linha 1)

Quatro cartoes com indicadores gerais:
- **Total de Modulos** — quantidade de modulos no filtro ativo
- **Modulos Defeituosos** — quantos sao classificados como defeituosos
- **Taxa de Defeitos** — percentual de defeituosos sobre o total
- **Complexidade Ciclomatica Media** — media da metrica McCabe para o filtro ativo

### 3.2 Distribuicao por Dataset (Linha 2)

Dois graficos lado a lado:

1. **Barras empilhadas** — Mostra o volume total de modulos por dataset, dividido entre defeituosos (vermelho) e nao-defeituosos (azul). Permite visualizar rapidamente o tamanho relativo dos datasets.

2. **Taxa de defeitos (barras horizontais)** — Percentual de defeitos por dataset com cores condicionais:
   - Verde: < 10%
   - Amarelo: 10-15%
   - Vermelho: > 15%

### 3.3 Analise de Metricas (Linha 3)

Tres graficos em colunas:

1. **Radar — Perfil de Metricas por Classe**
   - Compara as medianas normalizadas (0-100%) das metricas entre modulos defeituosos e nao-defeituosos
   - Mostra visualmente quais metricas tem valores mais altos em modulos defeituosos
   - Se a area vermelha (defeituoso) e consistentemente maior, significa que aquelas metricas estao associadas a defeitos

2. **Treemap — Metricas por Grupo**
   - Organiza todas as metricas em seus grupos (Tamanho, Complexidade, Halstead, Operadores)
   - O **tamanho** de cada celula representa a mediana da metrica
   - A **cor** representa o tamanho do efeito estatistico (quanto a metrica diferencia defeituosos de nao-defeituosos)
   - Verde = pouco efeito, Amarelo = efeito moderado, Vermelho = alto efeito

3. **Top 10 — Tamanho do Efeito |r|**
   - Ranking das 10 metricas com maior diferenca estatistica entre classes
   - Usa o teste de Mann-Whitney U (nao-parametrico) e calcula o rank-biserial |r|
   - Cores: vermelho (|r| > 0.25 = efeito grande), amarelo (0.12-0.25 = medio), verde (< 0.12 = pequeno)

### 3.4 Exploracao Detalhada (Linha 4)

Container com borda contendo:

1. **Scatter plot — Complexidade vs Esforco Halstead**
   - Cada ponto e um modulo de software
   - Eixo X: complexidade ciclomatica
   - Eixo Y: esforco Halstead
   - Azul: nao-defeituoso, Vermelho: defeituoso
   - Permite visualizar se modulos defeituosos se concentram em regioes de alta complexidade/esforco

2. **Barras agrupadas — Mediana por Classe (dataset selecionado)**
   - Selecione um dataset especifico
   - Compara a mediana de 5 metricas-chave entre defeituosos e nao-defeituosos
   - Mostra concretamente o quanto as metricas diferem entre as classes naquele dataset

### 3.5 Insights Estatisticos (Linha 5)

Quatro graficos em colunas menores:

1. **Heatmap — Correlacao Grupo vs Defeitos**
   - Mostra a correlacao absoluta de Pearson entre a media de cada grupo de metricas e a variavel-alvo (defeituoso)
   - Permite identificar quais grupos de metricas sao mais informativos para cada dataset
   - Azul mais intenso = correlacao mais forte

2. **Boxplot — Primeira metrica do grupo selecionado**
   - Mostra a distribuicao (quartis, mediana, whiskers) da metrica por dataset
   - Permite comparar a variabilidade entre os projetos da NASA

3. **Donut — Distribuicao de Classes**
   - Proporcao visual entre defeituosos e nao-defeituosos no filtro ativo
   - Evidencia o desbalanceamento dos dados

4. **Gauge — Taxa Global de Defeitos**
   - Indicador visual tipo velocimetro mostrando a taxa de defeitos
   - Cor muda conforme a gravidade (verde/amarelo/vermelho)

### 3.6 Filtros (Barra Lateral)

- **Datasets** — Selecione quais datasets incluir na analise (multi-select)
- **Grupo de Metricas** — Filtre por Tamanho, Complexidade, Halstead ou Operadores
- **Classe** — Visualize apenas defeituosos, apenas limpos, ou todos

---

## 4. Pagina 2 — Modelos de ML (rq_models.py)

### 4.1 Configuracao do Experimento

Na barra lateral:
- **Dataset** — Qual dataset usar para treinamento
- **Folds (CV)** — Numero de folds na validacao cruzada estratificada (3-10)
- **Class weight balanceado** — Toggle para ativar/desativar pesos de classe

Botao "Executar Treinamento" inicia o processo.

### 4.2 Modelos Avaliados

Cinco classificadores sao treinados e comparados:

| Modelo | Descricao | Normalizacao |
|--------|-----------|--------------|
| Random Forest | Ensemble de arvores de decisao (100 arvores) | Nao |
| Gradient Boosting | Boosting sequencial (100 iteracoes) | Nao |
| Logistic Regression | Regressao logistica regularizada | StandardScaler |
| KNN (k=5) | K vizinhos mais proximos | StandardScaler |
| SVM (RBF) | Maquina de vetores de suporte com kernel RBF | StandardScaler |

### 4.3 Metricas de Avaliacao

Cada modelo e avaliado com validacao cruzada estratificada (preserva proporcao de classes):

- **Accuracy** — % de acertos totais
- **Precision** — dos que o modelo disse "defeituoso", quantos realmente eram
- **Recall** — dos que eram defeituosos, quantos o modelo encontrou
- **F1-Score** — media harmonica entre precision e recall (metrica principal)
- **AUC-ROC** — area sob a curva ROC (capacidade discriminativa geral)

### 4.4 KPIs dos Resultados

Apos execucao, exibe cartoes com:
- Melhor modelo (por F1)
- Melhor F1-Score
- Melhor AUC-ROC
- Melhor Recall

### 4.5 Tabela de Resultados

Tabela completa com todas as metricas para os 5 modelos, ordenada por F1-Score.

### 4.6 Comparacao Visual

Dois graficos:

1. **Barras agrupadas** — Todas as metricas lado a lado para cada modelo. Permite comparar visualmente qual modelo e superior em cada aspecto.

2. **Radar** — Cada modelo e um poligono. Modelos com area maior tem melhor desempenho geral. Permite ver trade-offs (ex: um modelo pode ter alto recall mas baixa precision).

### 4.7 Importancia das Features

Grafico de barras horizontais mostrando as 15 metricas mais importantes segundo o Random Forest (Gini impurity). Indica quais metricas o modelo mais usa para separar defeituosos de nao-defeituosos.

### 4.8 Comparacao Cross-Dataset (RQ3 — Desbalanceamento)

Botao "Executar Comparacao Cross-Dataset" treina Random Forest em TODOS os datasets, com e sem balanceamento de classes.

Graficos:
1. **F1-Score: Sem Peso vs Balanceado** — Barras comparando F1 em cada dataset
2. **Recall: Sem Peso vs Balanceado** — Barras comparando Recall em cada dataset
3. **Razao de Desbalanceamento** — Mostra o ratio majoritaria:minoritaria por dataset

**Conclusao apresentada:** O balanceamento de classes melhora o Recall (deteccao de defeitos) em todos os datasets, especialmente nos mais desbalanceados.

---

## 5. Questoes de Pesquisa Respondidas

### RQ1: Quais metricas de codigo estao mais associadas a presenca de defeitos?

**Resposta visual:** Treemap + Ranking Top 10 + Radar de perfil por classe

O dashboard calcula o teste Mann-Whitney U para cada metrica e apresenta o tamanho do efeito |r| (rank-biserial). Metricas com |r| > 0.25 indicam forte associacao com defeitos.

### RQ2: Qual modelo de ML tem melhor desempenho na predicao de defeitos?

**Resposta visual:** Tabela + Barras agrupadas + Radar + Feature Importance

Compara 5 classificadores com validacao cruzada, permitindo avaliar qual e mais adequado para o problema.

### RQ3: Como o desbalanceamento de classes afeta a predicao?

**Resposta visual:** Razao de desbalanceamento + Comparacao F1/Recall com e sem balanceamento

Demonstra empiricamente que class_weight='balanced' melhora a deteccao de defeitos (Recall) sem sacrificar F1.

---

## 6. Como Executar

```sh
cd /Users/ak/Downloads/lab/streamlit-echarts-demo
uv run streamlit run app.py
```

Acesse http://localhost:8501 no navegador.
