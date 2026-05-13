# Resumo · Classificador de Inadimplência de Empréstimos (Risco de Crédito)

## Objetivo

Construir um pipeline de aprendizado de máquina ponta a ponta que decida, para cada solicitante de empréstimo em um conjunto de 143.727 linhas, se o empréstimo tem probabilidade de entrar em inadimplência. A decisão precisa operar sob um regime fortemente desbalanceado (9,7 : 1 não-inadimplentes para inadimplentes) e uma estrutura de custos assimétrica, na qual deixar passar um inadimplente custa muitas vezes mais do que rejeitar erroneamente um solicitante creditworthy. Entregáveis: um modelo treinado, diagnósticos de falha voltados ao regulador, explicabilidade via SHAP e caminhos de recurso contrafactual por solicitante.

## Pipeline

```mermaid
flowchart LR
    A["<b>NB1</b><br/>Carga & Inspeção<br/>dos Dados<br/><i>143.727 × 26</i>"]
    B["<b>NB2</b><br/>Limpeza, Encoding<br/>& EDA<br/><i>41 features<br/>split antes,<br/>ROS só no treino</i>"]
    C["<b>NB3</b><br/>Treinamento & Avaliação<br/>do Modelo<br/><i>XGBoost + RF<br/>via Hyperopt + Grid</i>"]
    D["<b>NB4</b><br/>Diagnóstico &<br/>Análise de Falhas<br/><i>Segmentos fracos<br/>FP / FN</i>"]
    E["<b>NB5</b><br/>Atribuição de<br/>Features via SHAP<br/><i>global + local +<br/>por fatia</i>"]
    F["<b>NB6</b><br/>Recurso<br/>Contrafactual<br/><i>Anchors + DiCE</i>"]
    G["<b>NB7</b><br/>Conclusão<br/><i>Modelo escolhido:<br/>XGBoost</i>"]

    A --> B --> C --> D --> E --> F --> G

    classDef setup fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef model fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#7c2d12
    classDef diag  fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef out   fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class A,B setup
    class C model
    class D,E,F diag
    class G out
```

## Etapas

1. **NB1 · Carga & Inspeção dos Dados** — leitura da planilha Excel de quatro abas, merge pela chave do solicitante (corrigindo a divergência de grafia `User_id` vs `User id`), confirmação do desbalanceamento 9,7 : 1, persistência de um frame 143.727 × 26.
2. **NB2 · Limpeza, Encoding & EDA** — estratégia de preenchimento de nulos em três passes, descarte de identificadores / campos criptografados / de alta cardinalidade, construção de uma matriz de 41 features via one-hot + encoding ordinal. **Split estratificado primeiro**, depois `RandomOverSampler` apenas na fatia de treino (o bug de vazamento do notebook de referência foi corrigido aqui). Gera dois pickles.
3. **NB3 · Treinamento & Avaliação do Modelo** — XGBoost ajustado via Hyperopt TPE (15 trials, melhor MAE 0,0257 no trial 4) e Random Forest via GridSearchCV (54 fits). Grade unificada de avaliação (Matriz de Confusão, ROC, PR) somada a uma tabela comparativa lado a lado. Um apêndice reconstrói o pipeline com vazamento para quantificar quanto dos números originais era artefato de duplicação entre treino e teste.
4. **NB4 · Diagnóstico & Análise de Falhas** — fatiamento em subconjuntos FP e FN, ranqueamento de buckets univariados por taxa de erro local, persistência de um relatório JSON voltado ao regulador. Os modos de falha se concentram em Tier of Employment nas faixas 4–6, Loan Category Business / Other / Medical e nos quartis mais baixos de principal / pagamento.
5. **NB5 · Atribuição de Features via SHAP** — beeswarm + bar global, atribuição por fatia (FP vs FN), gráficos de dependência para as features de topo e explicações em waterfall por solicitante, adequadas para notificações de ação adversa.
6. **NB6 · Recurso Contrafactual** — Anchors fixam as condições sob as quais uma decisão é localmente estável; o DiCE produz caminhos de perturbação mínima que invertem uma negativa em aprovação. Todo contrafactual passa por auditoria de validade e plausibilidade.

## Resultados encontrados

| Métrica | XGBoost | Random Forest |
|---|---:|---:|
| Acurácia | **0,9745** | 0,9594 |
| Precisão | 0,8665 | 0,9138 |
| Recall (Inadimplência) | **0,8601** | 0,6255 |
| F1 | **0,8633** | 0,7426 |
| ROC AUC | **0,9799** | 0,9575 |
| PR AUC | **0,9276** | 0,8379 |
| Tamanho do pickle | **4,0 MB** | 321,6 MB |

**Modelo escolhido: XGBoost.** O recall sobre a classe de inadimplência é a métrica decisiva em um contexto de crédito, e o XGBoost captura 86 % dos verdadeiros inadimplentes contra 62,6 % da floresta — uma diferença de 23 pontos que se propaga diretamente para o F1. O XGBoost também lidera em todas as métricas de ranqueamento probabilístico, ajusta-se mais rápido e serializa cerca de 80 vezes menor. O apêndice de demonstração do vazamento confirmou que os números originais (~99 % de acurácia) eram artefatos de contaminação do conjunto de teste; o pipeline honesto reporta os números acima.

**Principais drivers (SHAP, log-odds):** Received Principal (~2,71) domina por ~3×, seguido de Interest Received, Total Payement, Interest Rate e o flag `amount_missing`.

**Bloqueios abertos antes de produção:** adicionar uma fatia de validação retida (tirar o Hyperopt do conjunto de teste), derivar o limiar de decisão a partir da matriz de custo assimétrico em vez de usar 0,5, calibrar probabilidades via Platt ou isotônica antes de qualquer encaixe em ECL no estilo Basel, acoplar um detector de drift e executar uma auditoria de fairness por subgrupos.
