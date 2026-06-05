# Duvidas Frequentes — Explicacao Completa

---

## 1. O que sao CM1, JM1, KC1 e PC1?

Sao 4 projetos de software reais da NASA dos anos 90/2000. Pesquisadores extrairam metricas do codigo-fonte de cada modulo (funcao ou procedimento) e depois marcaram quais modulos tiveram bugs reportados.

| Sigla | Projeto | O que faz | Tamanho | Bugs |
|-------|---------|-----------|---------|------|
| **CM1** | Instrumento de nave espacial | Controla sensores cientificos a bordo de um spacecraft | 505 modulos | ~10% defeituosos |
| **JM1** | Sistema preditivo de solo | Sistema em tempo real que processa dados recebidos das naves no controle de solo (ground system) | 10.878 modulos | ~19% defeituosos |
| **KC1** | Gerenciamento de armazenamento | Sistema que gerencia como dados sao armazenados e recuperados | 2.107 modulos | ~15% defeituosos |
| **PC1** | Software de voo | Software critico que controla a nave durante o voo — por isso muito bem testado | 1.107 modulos | ~7% defeituosos |

**Por que as taxas de defeito sao diferentes?**
- PC1 tem poucos bugs porque software de voo e critico (se falhar, a nave cai) — recebe mais testes
- JM1 tem mais bugs porque e um sistema grande e complexo com muitas funcionalidades
- Projetos diferentes tem equipes, prazos e niveis de criticidade diferentes

**O que e um "modulo"?**
Uma funcao ou procedimento no codigo-fonte. Exemplo: uma funcao `calcularTrajetoria()` seria 1 modulo.

---

## 2. O que sao as metricas do dataset?

Cada modulo tem 21 numeros que descrevem caracteristicas do codigo:

### Grupo 1: Tamanho (LOC = Lines of Code)
- **LOC_BLANK** — Quantas linhas em branco tem no modulo
- **LOC_COMMENTS** — Quantas linhas de comentario
- **LOC_EXECUTABLE** — Quantas linhas de codigo executavel
- **LOC_TOTAL** — Total de linhas (branco + comentario + codigo)

Modulos maiores tendem a ter mais bugs (mais codigo = mais chance de erro).

### Grupo 2: Complexidade (McCabe)
- **CYCLOMATIC_COMPLEXITY** — Quantos caminhos diferentes o codigo pode seguir (if/else/while/for). Se = 1, o codigo e linear. Se = 50, tem muitas decisoes e e dificil de testar.
- **DESIGN_COMPLEXITY** — Complexidade considerando chamadas a outros modulos
- **ESSENTIAL_COMPLEXITY** — Quanto do codigo NAO pode ser simplificado

Modulos mais complexos sao mais dificeis de entender e testar — mais propensos a bugs.

### Grupo 3: Halstead (baseado em operadores e operandos)
- **HALSTEAD_EFFORT** — Estimativa do esforco mental para escrever/entender o codigo
- **HALSTEAD_VOLUME** — "Tamanho logico" do programa
- **HALSTEAD_DIFFICULTY** — Quao dificil e entender o codigo
- **HALSTEAD_ERROR_EST** — Estimativa do numero de erros esperados (baseada no tamanho)

Quanto maiores esses valores, mais complexo e o modulo.

### Grupo 4: Operadores e Operandos
- **NUM_OPERATORS** — Total de operadores usados (+, -, *, if, while, return, etc.)
- **NUM_OPERANDS** — Total de operandos (variaveis, constantes, numeros)
- **NUM_UNIQUE_OPERATORS** — Quantos operadores diferentes
- **NUM_UNIQUE_OPERANDS** — Quantas variaveis/constantes diferentes

---

## 3. Como funciona o Machine Learning neste trabalho?

### O problema que queremos resolver

Voce tem 10.000 modulos de codigo. Testar todos custa tempo e dinheiro. Pergunta: **quais modulos devo testar primeiro?** Os que tem mais chance de ter bug.

### A logica

1. Pegamos milhares de modulos JA CONHECIDOS (sabemos quais tem bug e quais nao)
2. Cada modulo tem 21 metricas (complexidade, tamanho, etc.)
3. O modelo de ML aprende: "modulos com essas caracteristicas tendem a ter bug"
4. Depois, dado um modulo NOVO, o modelo prevê: "esse provavelmente tem bug" ou "esse provavelmente esta limpo"

### Analogia simples

E como um medico que olha para exames de sangue (metricas) e diz "esse paciente provavelmente tem a doenca" (defeito). Ele aprendeu o padrao olhando milhares de pacientes anteriores.

### Como avaliamos se o modelo e bom?

Usamos **validacao cruzada** (5-fold):
1. Divide os dados em 5 partes iguais
2. Treina com 4 partes, testa na 5a
3. Repete 5 vezes (cada parte e teste uma vez)
4. Resultado = media das 5 tentativas

Isso evita que o modelo "decore" os dados.

### Os 5 modelos que usamos

| Modelo | Como funciona (simples) | Ponto forte |
|--------|------------------------|-------------|
| **Random Forest** | 100 arvores de decisao votam juntas — a maioria vence | Robusto, dificil de errar |
| **Gradient Boosting** | Arvores em sequencia — cada uma corrige erros da anterior | Geralmente o mais preciso |
| **Logistic Regression** | Traca uma linha reta separando bug de nao-bug | Simples e rapido (baseline) |
| **KNN (k=5)** | Olha os 5 modulos mais parecidos — se maioria tem bug, prevê bug | Intuitivo |
| **SVM** | Encontra a melhor fronteira de separacao entre as duas classes | Bom com dados complexos |

### O que significam as metricas de avaliacao?

Imagine: o modelo analisou 100 modulos. 20 realmente tem bug.

| Metrica | Significado | Exemplo |
|---------|------------|---------|
| **Accuracy** | % de acertos totais | Acertou 85 de 100 = 85% |
| **Precision** | Dos que ele DISSE ter bug, quantos realmente tem? | Disse "bug" 25 vezes, 15 estavam certos = 60% |
| **Recall** | Dos 20 que TEM bug, quantos ele encontrou? | Encontrou 15 de 20 = 75% |
| **F1-Score** | Equilibrio entre Precision e Recall | Media harmonica = 67% |
| **AUC-ROC** | Capacidade geral de distinguir bug de nao-bug | 0.5 = aleatorio, 1.0 = perfeito |

**Por que F1 e a metrica principal?**
Porque Accuracy engana. Se 80% dos modulos NAO tem bug, um modelo que sempre diz "nao tem bug" ja tem 80% de accuracy sem fazer nada util. F1 penaliza isso.

### O que e Feature Importance?

O Random Forest nos diz quais metricas ele mais usou para decidir. Se LOC_TOTAL aparece no topo, significa que o tamanho do codigo e o fator mais importante na hora de prever bugs.

### O que e o desbalanceamento de classes?

Nos datasets, a maioria dos modulos NAO tem bug (~83% limpos vs ~17% defeituosos). Isso e um problema porque o modelo tende a sempre dizer "sem bug" (e acertar na maioria dos casos por pura estatistica).

**Solucao:** `class_weight='balanced'` — faz o modelo dar mais importancia aos modulos defeituosos durante o treinamento. Resultado: o Recall sobe (encontra mais bugs).

---

## 4. O que cada grafico do dashboard mostra?

### Pagina "Dashboard"

| Grafico | O que mostra | Por que importa |
|---------|-------------|-----------------|
| **KPIs (4 cartoes no topo)** | Total de modulos, defeituosos, taxa, complexidade media | Visao geral rapida dos dados |
| **Barras empilhadas** | Volume de cada dataset dividido em bug/sem bug | Ver o tamanho relativo e proporcao |
| **Taxa de defeitos (barras horizontais)** | % de bugs por dataset com cores (verde/amarelo/vermelho) | Identificar quais projetos sao mais problematicos |
| **Radar — Perfil por Classe** | Medianas das metricas para defeituosos vs limpos normalizadas | Ver QUAIS metricas sao maiores em modulos com bug |
| **Treemap — Metricas por Grupo** | Cada celula e uma metrica. Tamanho = magnitude, cor = efeito estatistico | Ver de relance quais metricas mais diferenciam as classes |
| **Top 10 Efeito** | Ranking das metricas com maior diferenca estatistica entre bug/sem bug | Resposta direta da RQ1 |
| **Scatter — Complexidade vs Esforco** | Cada ponto = 1 modulo. Azul = limpo, Vermelho = bug | Ver se bugs se concentram em regioes de alta complexidade |
| **Barras — Mediana por Classe** | Compara mediana de 5 metricas entre bug e sem-bug para 1 dataset | Detalhar a diferenca numerica |
| **Heatmap — Correlacao** | Intensidade da relacao entre cada grupo de metricas e a variavel "defeito" | Quais GRUPOS de metricas sao mais informativos |
| **Boxplot** | Distribuicao (min, Q1, mediana, Q3, max) de uma metrica por dataset | Ver variabilidade e outliers |
| **Pie/Donut** | Proporcao defeituoso vs limpo | Visualizar o desbalanceamento |
| **Gauge** | Velocimetro da taxa de defeitos | Indicador visual rapido |

### Pagina "Modelos de ML"

| Grafico | O que mostra | Por que importa |
|---------|-------------|-----------------|
| **KPIs (4 cartoes)** | Melhor modelo, F1, AUC, Recall | Resultado principal do experimento |
| **Tabela de resultados** | Todos os modelos com todas as metricas | Comparacao detalhada |
| **Barras agrupadas** | Cada barra = 1 metrica para cada modelo | Comparar visualmente desempenho |
| **Radar dos modelos** | Poligono de cada modelo nos 5 eixos de avaliacao | Ver perfil completo e trade-offs |
| **Feature Importance** | Top 15 metricas mais usadas pelo Random Forest | Saber o que o modelo considera importante |
| **F1 Sem Peso vs Balanceado** | Efeito do balanceamento no F1 por dataset | Resposta da RQ3 |
| **Recall Sem Peso vs Balanceado** | Efeito do balanceamento no Recall por dataset | Mostra melhoria na deteccao de bugs |
| **Razao de Desbalanceamento** | Quantos limpos para cada defeituoso em cada dataset | Contexto do problema de desbalanceamento |

---

## 5. Resumo em 1 paragrafo (caso perguntem "do que se trata o trabalho?")

"Utilizamos datasets publicos da NASA contendo metricas estaticas de codigo de 4 projetos de software reais. Analisamos quais metricas estao mais associadas a presenca de defeitos (usando teste Mann-Whitney U), comparamos 5 modelos de Machine Learning para prever quais modulos tem bug (usando validacao cruzada), e avaliamos como o desbalanceamento de classes afeta a predicao. Concluimos que metricas de tamanho e complexidade sao as mais preditivas, Random Forest apresenta o melhor desempenho, e o uso de pesos balanceados melhora significativamente a deteccao de defeitos."
