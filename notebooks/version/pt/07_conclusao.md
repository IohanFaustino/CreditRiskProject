# Conclusão Final · Classificador de Inadimplência de Empréstimos (Risco de Crédito)

## O que foi construído

Um pipeline de seis notebooks que parte de uma planilha Excel bruta de quatro abas com 143.727 solicitações de empréstimo, faz limpeza e codificação até uma matriz de 41 features, treina dois classificadores em ensemble de árvores sob um desbalanceamento conhecido de 9,7 : 1, avalia-os em um conjunto de teste representativo da implantação e produz um relatório de falhas voltado ao regulador, atribuições via SHAP e caminhos de recurso contrafactual por solicitante. O pipeline é totalmente reproduzível dentro de Docker (CUDA + Python 3.12), com todo trial do Hyperopt registrado em um servidor MLflow auto-hospedado.

## Recomendação principal · escolher XGBoost

| Métrica | XGBoost | Random Forest | Vencedor |
|---|---:|---:|:---:|
| Acurácia | 0,9745 | 0,9594 | XGB |
| Precisão | 0,8665 | 0,9138 | RF |
| **Recall (Inadimplência)** | **0,8601** | 0,6255 | **XGB** |
| F1 | 0,8633 | 0,7426 | XGB |
| ROC AUC | 0,9799 | 0,9575 | XGB |
| PR AUC | 0,9276 | 0,8379 | XGB |
| Tamanho do pickle | 4,0 MB | 321,6 MB | XGB (~80× menor) |
| Tempo de ajuste (GPU) | 3,0 s | 6,5 s | XGB |

Em risco de crédito, um falso negativo (financiar um futuro inadimplente) carrega o custo dominante, portanto **o recall sobre a classe de inadimplência é a métrica decisiva**. O XGBoost recupera 86 % dos verdadeiros inadimplentes contra 62,6 % do Random Forest — uma diferença de 23 pontos que se reflete diretamente no F1. O XGBoost também lidera em todas as métricas de ranqueamento probabilístico (ROC AUC, PR AUC), serializa 80× menor e ajusta-se mais rápido em GPU. A maior precisão do Random Forest (0,9138 vs 0,8665) é a única métrica em que ele vence — e o faz por deixar passar muitos positivos, não por ser um discriminador mais afiado.

## Pipeline em um relance

| NB | Etapa | O que produz |
|---|---|---|
| 1 | Carga & Inspeção dos Dados | Frame mesclado 143.727 × 26; desbalanceamento 9,7 : 1 quantificado |
| 2 | Limpeza, Encoding & EDA | Estratégia de nulos, encoding ordinal + one-hot, matriz de 41 features; split estratificado primeiro e `RandomOverSampler` apenas no fold de treino (o bug de vazamento do notebook de referência é corrigido aqui) |
| 3 | Treinamento & Avaliação do Modelo | XGBoost via Hyperopt TPE (melhor MAE 0,0257 no trial 4), Random Forest via GridSearchCV, métricas lado a lado, mais um apêndice controlado que quantifica quanto o pipeline com vazamento inflava os números originais |
| 4 | Diagnóstico & Análise de Falhas | Top 12 segmentos fracos por classe de erro. Modos de falha concentrados em Tier of Employment faixas 4–6, Loan Category Business / Other / Medical e nos quartis mais baixos de principal / pagamento |
| 5 | Atribuição de Features via SHAP | `Received Principal` é a feature global dominante (mean |SHAP| ≈ 2,71); Interest Received, Total Payement, Interest Rate e `amount_missing` completam o top cinco. Waterfalls locais explicam decisões individuais para revisão regulatória |
| 6 | Recurso Contrafactual | Anchors fixam as condições sob as quais uma decisão é localmente estável; DiCE produz caminhos de perturbação mínima que invertem uma negativa em aprovação. Todo contrafactual passa por auditorias de validade e plausibilidade |

## Limitações conhecidas e o caminho para produção

- **Sem fold de validação retido.** O Hyperopt atualmente pontua contra o conjunto de teste. Adicionar um terceiro split antes de qualquer sign-off de produção.
- **Limiar de decisão fixo em 0,5.** A matriz de custo é assimétrica, então o ponto de operação deve ser derivado de `t* = c_FP / (c_FP + c_FN)` e calibrado sobre a curva precisão-recall. Esperado `t* ≪ 0,5`.
- **Probabilidades não calibradas.** Aplicar Platt scaling ou regressão isotônica (`sklearn.calibration.CalibratedClassifierCV`) antes de encaixar as PDs previstas em um cálculo ECL no estilo Basel = PD × LGD × EAD.
- **Sem monitoramento de drift.** O conjunto de dados é um snapshot estático. Em produção, acoplar um Population Stability Index (PSI) ou um detector de drift às distribuições de features de entrada.
- **Auditoria de fairness pendente.** Os outputs de SHAP e contrafactuais são produzidos por solicitante, mas ainda não agregados por subgrupos protegidos. Uma auditoria em nível de política por gênero, tier de emprego e tipo de moradia deve preceder a implantação.
