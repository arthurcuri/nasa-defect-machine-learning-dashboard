# Roteiro de Apresentacao — Dashboard NASA Defect Prediction

## Contexto do Trabalho

Este dashboard foi desenvolvido como **trabalho alternativo** do LAB04 da disciplina de Laboratorio de Experimentacao de Software (Prof. Joao Paulo Aramuni), para alunos nao matriculados em TIS 6.

Utilizamos uma base de dados publica (NASA Metrics Data Program) e construimos um dashboard interativo com Streamlit + ECharts que contempla:
- Caracterizacao do dataset
- Visualizacoes para responder questoes de pesquisa (RQs)
- Relatorio com introducao, metodologia, resultados e discussao

---

## Sobre o Dataset

### O que e?

Os datasets NASA MDP (Metrics Data Program) contem **metricas estaticas de codigo** extraidas de modulos de software de projetos reais da NASA. Cada linha representa um modulo (funcao/procedimento) e a ultima coluna indica se aquele modulo apresentou **defeito** (bug) ou nao.

### Para que serve?

Esses dados sao amplamente usados na literatura academica para pesquisas de **predicao de defeitos de software** — ou seja, usar caracteristicas do codigo-fonte para prever quais modulos tem maior probabilidade de conter bugs, ANTES de testar.

### Quais datasets usamos?

| Dataset | Projeto NASA | Modulos | Defeituosos | Taxa |
|---------|-------------|---------|-------------|------|
| CM1 | Instrumento de spacecraft | 505 | ~50 | ~10% |
| JM1 | Sistema preditivo ground em tempo real | 10.878 | ~2.100 | ~19% |
| KC1 | Sistema de gerenciamento de armazenamento | 2.107 | ~325 | ~15% |
| PC1 | Software de voo | 1.107 | ~77 | ~7% |

### Quais metricas estao no dataset? (21 metricas comuns)

Organizadas em 4 grupos:

1. **Tamanho (LOC)** — Linhas em branco, codigo+comentario, comentarios, executaveis, total
2. **Complexidade (McCabe)** — Ciclomatica, design, essencial, branches
3. **Halstead** — Content, difficulty, effort, error estimate, length, level, programming time, volume
4. **Operadores/Operandos** — Num. operandos, operadores, unicos de cada

**Variavel alvo:** `defective` (Y = defeituoso, N = nao-defeituoso)

---

## Questoes de Pesquisa (GQM)

**Objetivo:** Analisar metricas estaticas de codigo para entender e predizer defeitos em software.

| RQ | Pergunta |
|----|----------|
| RQ1 | Quais metricas de codigo estao mais associadas a presenca de defeitos? |
| RQ2 | Qual modelo de Machine Learning tem melhor desempenho na predicao de defeitos? |
| RQ3 | Como o desbalanceamento de classes afeta a capacidade de predicao? |

---

## Roteiro da Apresentacao (passo a passo)

### Passo 1 — Abrir o Dashboard

```sh
cd /Users/ak/Downloads/lab/streamlit-echarts-demo
uv run streamlit run app.py
```

Acessar http://localhost:8501

---

### Passo 2 — Pagina "Dashboard" (Caracterizacao + RQ1)

#### 2.1 KPIs (topo)

Falar: "Nosso dataset combinado tem mais de 14 mil modulos de software, dos quais aproximadamente 17% sao defeituosos. A complexidade ciclomatica media e de X."

#### 2.2 Distribuicao por Dataset

Falar: "Aqui vemos que o JM1 e o maior dataset com quase 11 mil modulos. A taxa de defeitos varia entre 7% (PC1) e 19% (JM1), o que mostra que diferentes projetos da NASA tem niveis de qualidade distintos."

- Mostrar o grafico de barras empilhadas (volume)
- Mostrar o grafico de taxa de defeitos (cores condicionais)

#### 2.3 Analise de Metricas (RQ1)

Falar: "Para responder a RQ1 — quais metricas estao mais associadas a defeitos — usamos o teste estatistico de Mann-Whitney U."

- **Radar** — "O perfil mostra que modulos defeituosos (vermelho) tem medianas consistentemente maiores em todas as metricas, especialmente complexidade e tamanho."
- **Treemap** — "O mapa de arvore organiza as metricas por grupo. A cor indica o tamanho do efeito: vermelho = alta diferenca entre defeituosos e limpos."
- **Top 10 Efeito** — "As metricas com maior poder discriminativo sao LOC_TOTAL, HALSTEAD_EFFORT e CYCLOMATIC_COMPLEXITY, com |r| acima de 0.25."

#### 2.4 Exploracao Detalhada

- Mostrar o scatter plot (complexidade vs esforco)
- Falar: "Vemos que modulos defeituosos se concentram nas regioes de maior complexidade e esforco."
- Selecionar um dataset e mostrar as medianas comparativas

#### 2.5 Insights Estatisticos

- **Heatmap** — "A correlacao entre grupos de metricas e defeitos mostra que Halstead e Complexidade sao os grupos mais informativos."
- **Boxplot** — "Mostra a variabilidade da metrica entre datasets."
- **Pie** — "Visualiza o desbalanceamento: ~83% limpos vs ~17% defeituosos."
- **Gauge** — "Indicador visual da taxa global."

---

### Passo 3 — Pagina "Modelos de ML" (RQ2 + RQ3)

#### 3.1 Configurar e Executar

- Na sidebar: selecionar dataset (ex: JM1), 5 folds
- Clicar "Executar Treinamento"
- Aguardar resultado

#### 3.2 Resultados (RQ2)

Falar: "Para responder a RQ2, treinamos 5 modelos de Machine Learning com validacao cruzada estratificada."

**Explicar os modelos:**
- **Random Forest** — Conjunto de 100 arvores de decisao que votam juntas. Robusto e bom para dados tabulares.
- **Gradient Boosting** — Arvores sequenciais onde cada uma corrige os erros da anterior. Geralmente o mais preciso.
- **Logistic Regression** — Modelo linear simples. Serve como baseline.
- **KNN** — Classifica baseado nos 5 vizinhos mais proximos. Sensivel a escala.
- **SVM** — Encontra um hiperplano de separacao com kernel RBF. Bom para fronteiras nao-lineares.

**Explicar metricas:**
- **Accuracy** — % de acertos totais (pode enganar com dados desbalanceados)
- **Precision** — Dos que o modelo disse "defeituoso", quantos realmente eram
- **Recall** — Dos que eram defeituosos, quantos o modelo encontrou (MUITO importante aqui)
- **F1-Score** — Equilibrio entre Precision e Recall (metrica principal)
- **AUC-ROC** — Capacidade geral de discriminar entre classes

Mostrar:
- Tabela de resultados
- Grafico de barras agrupadas
- Radar dos modelos

Falar: "O Random Forest/Gradient Boosting geralmente apresenta o melhor F1-Score. O radar mostra o perfil completo de cada modelo."

#### 3.3 Feature Importance

Falar: "O Random Forest nos diz quais metricas mais contribuem para a decisao. LOC e Halstead Effort dominam, confirmando o resultado da RQ1."

#### 3.4 Comparacao Cross-Dataset (RQ3)

- Clicar "Executar Comparacao Cross-Dataset"

Falar: "Para responder a RQ3, comparamos o Random Forest com e sem balanceamento de classes em todos os datasets."

Mostrar:
- Grafico F1: Sem peso vs Balanceado
- Grafico Recall: Sem peso vs Balanceado
- Razao de desbalanceamento

Falar: "O desbalanceamento de classes tem impacto significativo. Sem tratamento, o modelo tem Recall baixo — ou seja, nao consegue encontrar os modulos defeituosos. Com class_weight='balanced', o Recall sobe significativamente (especialmente em PC1 e CM1 que sao os mais desbalanceados), enquanto o F1 se mantem ou melhora."

---

### Passo 4 — Conclusao

Resumir:
1. **RQ1:** Metricas de tamanho (LOC) e complexidade (Halstead Effort, Ciclomatica) sao as mais associadas a defeitos, com efeito estatisticamente significativo (p < 0.05).
2. **RQ2:** Random Forest e Gradient Boosting apresentam o melhor desempenho geral (F1 > 0.4, AUC > 0.7), superando modelos lineares.
3. **RQ3:** O desbalanceamento prejudica a deteccao de defeitos. O uso de pesos balanceados melhora o Recall em todos os datasets sem sacrificar o F1.

**Implicacao pratica:** Equipes de software podem priorizar testes nos modulos com alta complexidade e volume de codigo, usando modelos como Random Forest para automatizar essa triagem.

---

## Perguntas que podem surgir

| Pergunta | Resposta |
|----------|----------|
| Por que nao usou Power BI/Tableau? | Streamlit permite interatividade + ML integrado no mesmo dashboard, impossivel em ferramentas tradicionais de BI. |
| Por que Mann-Whitney e nao t-test? | Os dados nao seguem distribuicao normal (assimetricos com outliers), entao usamos teste nao-parametrico. |
| O que e rank-biserial? | E o tamanho do efeito do Mann-Whitney — indica o QUANTO as distribuicoes diferem, nao apenas SE diferem. |
| Por que F1 e nao Accuracy? | Com 83% de nao-defeituosos, um modelo que sempre diz "limpo" ja tem 83% de accuracy. F1 penaliza isso. |
| O que e validacao cruzada estratificada? | Divide os dados em K partes mantendo a proporcao de classes. Treina em K-1 e testa em 1, rotacionando. |
| O que e class_weight balanced? | Atribui peso inversamente proporcional a frequencia da classe. Defeituosos (minoria) recebem peso maior no treinamento. |

---

## Checklist antes da apresentacao

- [ ] Testar `uv run streamlit run app.py` — confirmar que abre
- [ ] Verificar que os 4 datasets carregam (14.597 modulos total)
- [ ] Executar os modelos pelo menos 1x antes (para cachear)
- [ ] Executar a comparacao cross-dataset pelo menos 1x
- [ ] Ter o RELATORIO.md aberto como referencia
