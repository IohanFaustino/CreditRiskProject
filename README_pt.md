# Classificador de Inadimplência de Empréstimos — Risco de Crédito

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost 3.2](https://img.shields.io/badge/XGBoost-3.2-9C29D5.svg)](https://xgboost.readthedocs.io/)
[![MLflow 2.18](https://img.shields.io/badge/MLflow-2.18-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-CUDA%2012.4-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Licença: MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-yellow.svg)](LICENSE)
[![Notebooks: EN + pt-BR](https://img.shields.io/badge/notebooks-EN%20%2B%20pt--BR-brightgreen.svg)](notebooks/version/)

> [🇬🇧 English version](README.md)

> Pipeline ponta a ponta que decide, para cada um dos 143.727 solicitantes de empréstimo,
> se o empréstimo tem probabilidade de inadimplir — sob um desbalanceamento de 9,7 : 1 e
> um regime de custo assimétrico em que deixar passar um inadimplente custa muitas vezes
> mais do que rejeitar erroneamente um solicitante creditworthy. Treina XGBoost (Hyperopt TPE)
> e Random Forest (GridSearchCV), rastreia cada trial no MLflow, diagnostica falhas via
> busca por segmentos fracos no estilo DeepChecks, explica por solicitante via SHAP e
> prescreve caminhos de recurso acionáveis via Anchors + DiCE.

```mermaid
flowchart LR
    accTitle: Pipeline de Risco de Crédito em Seis Notebooks
    accDescr: Pipeline sequencial da ingestão Excel bruta até treino de modelo, diagnóstico de falhas, atribuição SHAP e recurso contrafactual, terminando na seleção do XGBoost.

    nb1["📥 NB1<br/>Carga & Inspeção<br/>dos Dados"]
    nb2["🧹 NB2<br/>Limpeza, Encoding<br/>& EDA"]
    nb3["🤖 NB3<br/>Treinamento &<br/>Avaliação"]
    nb4["🔍 NB4<br/>Diagnóstico &<br/>Análise de Falhas"]
    nb5["💡 NB5<br/>Atribuição de<br/>Features via SHAP"]
    nb6["🔄 NB6<br/>Recurso<br/>Contrafactual"]
    out["✅ Final<br/>Modelo: XGBoost"]

    nb1 --> nb2 --> nb3 --> nb4 --> nb5 --> nb6 --> out

    classDef setup fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef model fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#7c2d12
    classDef diag  fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef done  fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class nb1,nb2 setup
    class nb3 model
    class nb4,nb5,nb6 diag
    class out done
```

---

## 🎯 Resultados

Fold de teste honesto (28.745 linhas, prevalência natural de 9,4 % — sem vazamento por oversample):

| Métrica                       |  XGBoost   | Random Forest | Vencedor             |
| ----------------------------- | ---------: | ------------: | :------------------- |
| Acurácia                      | **0,9745** |        0,9594 | XGB                  |
| Precisão                      |     0,8665 |    **0,9138** | RF                   |
| **Recall (Inadimplência)**    | **0,8601** |        0,6255 | **XGB · +23 pp**     |
| F1                            | **0,8633** |        0,7426 | XGB                  |
| ROC AUC                       | **0,9799** |        0,9575 | XGB                  |
| PR AUC                        | **0,9276** |        0,8379 | XGB                  |
| Tamanho do pickle             |   **4 MB** |     321,6 MB  | XGB · ~80× menor     |
| Tempo de ajuste (GPU, RTX 3060)| **3 s**   |         6,5 s | XGB                  |

**Modelo escolhido: XGBoost.** O recall sobre a classe de inadimplência é a métrica decisiva
em risco de crédito — um falso negativo (financiar um futuro inadimplente) carrega o custo
dominante. O gap de 23 pontos no recall reflete diretamente no F1; o XGBoost também lidera
em todas as métricas de ranqueamento probabilístico e serializa cerca de 80× menor. Comparação
completa vazamento-vs-honesto vive em
[NB3 §A — Demonstração de Vazamento](notebooks/version/pt/03_modelagem_e_avaliacao.ipynb).

---

## 🚀 Início Rápido

```bash
git clone https://github.com/IohanFaustino/CreditRiskProject.git
cd CreditRiskProject
cp .env.example .env

# Sobe o servidor de tracking MLflow
docker compose up -d mlflow

# Roda o pipeline completo (Hyperopt 15 trials + RF GridSearchCV, ~5 min em GPU)
docker compose run --rm trainer

# Inspeciona resultados
xdg-open http://localhost:5001               # UI do MLflow
docker compose up -d jupyter                 # Servidor de notebooks
xdg-open http://localhost:8888/?token=risk   # Abre notebooks
```

**Modo apenas CPU** — sem GPU:
```bash
docker compose run --rm -e USE_GPU=0 trainer
```

**Smoke rápido** — 2 trials de Hyperopt em vez de 15:
```bash
docker compose run --rm -e HYPEROPT_MAX_EVALS=2 trainer
```

---

## 📚 Notebooks

| #  | Etapa                              | Inglês                                                                               | Português (BR)                                                                       |
| -- | ---------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| 1  | Carga & inspeção dos dados         | [EN](notebooks/version/EN/01_data_loading_and_inspection.ipynb)                      | [pt](notebooks/version/pt/01_carga_e_inspecao_dos_dados.ipynb)                       |
| 2  | Limpeza, encoding & EDA            | [EN](notebooks/version/EN/02_eda_and_preparation.ipynb)                              | [pt](notebooks/version/pt/02_eda_e_preparacao.ipynb)                                 |
| 3  | Treinamento & avaliação            | [EN](notebooks/version/EN/03_modeling_and_evaluation.ipynb)                          | [pt](notebooks/version/pt/03_modelagem_e_avaliacao.ipynb)                            |
| 4  | Diagnóstico & análise de falhas    | [EN](notebooks/version/EN/04_diagnostics_and_failure_analysis.ipynb)                 | [pt](notebooks/version/pt/04_diagnostico_e_analise_de_falhas.ipynb)                  |
| 5  | Atribuição de features via SHAP    | [EN](notebooks/version/EN/05_shap_feature_attribution.ipynb)                         | [pt](notebooks/version/pt/05_atribuicao_de_features_shap.ipynb)                      |
| 6  | Recurso contrafactual              | [EN](notebooks/version/EN/06_counterfactual_recourse.ipynb)                          | [pt](notebooks/version/pt/06_recurso_contrafactual.ipynb)                            |
| ✦  | Resumo + conclusão final           | [EN summary](notebooks/version/EN/summary.md) · [conclusion](notebooks/version/EN/07_conclusion.md) | [pt resumo](notebooks/version/pt/00_resumo.md) · [conclusão](notebooks/version/pt/07_conclusao.md) |

---

## 🐳 Serviços

| Serviço       | Imagem                               | Função                                       | Porta (host)    |
| ------------- | ------------------------------------ | -------------------------------------------- | ---------------:|
| `mlflow`      | `risk-mlflow` (py3.12-slim + mlflow) | Servidor de tracking · sqlite + FS artifacts | **5001** → 5000 |
| `trainer`     | `risk-trainer` (CUDA 12.4 + py3.12)  | Execução em batch de `src/pipeline.py`       | —               |
| `jupyter`     | `risk-trainer` (mesma imagem)        | Servidor interativo de notebooks             | **8888**        |

`trainer` e `jupyter` compartilham acesso à GPU via `deploy.resources.reservations.devices`.
Ambos montam `./mlruns`, `./output` e `./notebooks/input` para artefatos persistirem no host.

---

## 🧰 Stack

| Componente            | Versão   | Papel                                                      |
| --------------------- | -------- | ---------------------------------------------------------- |
| Python                | 3.12     | Fixado por compatibilidade com Hyperopt 0.2.7              |
| XGBoost               | 3.2.0    | Boosting em GPU (`device='cuda', tree_method='hist'`)      |
| scikit-learn          | 1.8.0    | Random Forest + `GridSearchCV` (paralelo `n_jobs=-1`)      |
| Hyperopt              | 0.2.7    | Busca TPE sobre o espaço de hiperparâmetros do XGBoost     |
| imbalanced-learn      | 0.14.1   | `RandomOverSampler` apenas no fold de treino               |
| MLflow                | 2.18.0   | Tracking, autolog, busca de runs, coordenadas paralelas    |
| SHAP                  | 0.49.1   | Atribuição via TreeExplainer (global + local + por fatia)  |
| Alibi                 | latest   | `AnchorTabular` — regras de condição suficiente            |
| DiCE-ML               | latest   | Caminhos de recurso contrafactual                          |
| pandas + openpyxl     | 2.3 · 3.1| Ingestão Excel + operações tabulares                       |

---

## 🗂️ Estrutura do Projeto

```
CreditRiskProject/
├── src/                         # Pacote Python refatorado
│   ├── setup.py                 # read_excel_data
│   ├── eda.py                   # limpeza, encoding, oversampling
│   ├── machine_learning.py      # train_model_xgboost, random_forest_classifier_grid_search
│   └── pipeline.py              # entrypoint — sweep completo dirigido por env
│
├── trainer/                     # Imagem do trainer em batch
│   ├── Dockerfile               # CUDA 12.4 + Python 3.12
│   └── entrypoint.sh            # pré-flight de GPU, espera do MLflow, exec CMD
│
├── mlflow/Dockerfile            # Servidor de tracking (sqlite + FS artifacts)
│
├── notebooks/
│   ├── input/                   # Credit_Risk_Dataset.xlsx (143.727 × 26)
│   └── version/
│       ├── EN/                  # 6 ipynb + summary.md + 07_conclusion.md
│       └── pt/                  # 6 ipynb + 00_resumo.md + 07_conclusao.md
│
├── scripts/                     # smoke_cpu.py, smoke_gpu.py, test_e2e.sh
├── docker-compose.yml           # mlflow · trainer · jupyter
└── .env.example                 # Variáveis ajustáveis
```

---

## ⚙️ Variáveis de Ambiente

| Var                       | Padrão                                           | Notas                            |
| ------------------------- | ------------------------------------------------ | -------------------------------- |
| `DATA_PATH`               | `/app/notebooks/input/Credit_Risk_Dataset.xlsx`  | Bind-mount do host               |
| `OUTPUT_DIR`              | `/app/output`                                    | Persistido no host               |
| `MLFLOW_TRACKING_URI`     | `http://mlflow:5000`                             | Hostname interno do container    |
| `MLFLOW_EXPERIMENT_NAME`  | `credit_risk_default`                            |                                  |
| `USE_GPU`                 | `1`                                              | `"0"` força CPU                  |
| `HYPEROPT_MAX_EVALS`      | `15`                                             | Tamanho do sweep do XGBoost      |
| `RANDOM_SEED`             | `42`                                             |                                  |
| `JUPYTER_TOKEN`           | `risk`                                           | Apenas consumido pelo jupyter    |

---

## 🧪 Smoke Tests

```bash
docker compose run --rm trainer python /app/scripts/smoke_cpu.py   # ~5 s
docker compose run --rm trainer python /app/scripts/smoke_gpu.py   # exige CUDA
bash scripts/test_e2e.sh                                            # pipeline completo
```

---

## 🚧 Bloqueios de Produção

O modelo treinado aqui é a **baseline operacional**, não um scorecard de produção. Quatro
bloqueios precisam ser resolvidos antes da implantação:

1. **Fold de validação retido.** O Hyperopt atualmente pontua contra o conjunto de teste.
   Adicione um split de validação de 10 % antes de qualquer sign-off de produção.
2. **Limiar consciente de custo.** O cutoff de 0,5 é arbitrário. Derive `t* = c_FP / (c_FP + c_FN)`
   da matriz de custo assimétrica e calibre sobre a curva PR. Esperado `t* ≪ 0,5`.
3. **Calibração de probabilidade.** Aplique Platt scaling ou regressão isotônica
   (`sklearn.calibration.CalibratedClassifierCV`) antes de encaixar as PDs num cálculo
   ECL no estilo Basel = PD × LGD × EAD.
4. **Monitoramento de drift + auditoria de fairness.** Acople um detector de drift / PSI
   às distribuições de feature de entrada e agregue saídas SHAP / contrafactuais por
   subgrupo protegido (gênero, tier de emprego, tipo de moradia) antes da implantação.

---

## 🛠️ Solução de Problemas

| Problema                       | Correção                                                                                           |
| ------------------------------ | -------------------------------------------------------------------------------------------------- |
| GPU não detectada              | Verifique se `nvidia-smi` funciona no host. Instale NVIDIA Container Toolkit, reinicie o daemon do Docker. Use `USE_GPU=0` para CPU. |
| Porta 5000 ocupada             | O MLflow já roda na porta **5001** do host. Se 5001 também estiver ocupada, mude o mapping no `docker-compose.yml`. |
| `PermissionError` em `mlruns/` | O trainer roda como UID 1001. Rode `sudo chown -R 1001:1001 mlruns output` uma vez no host. |
| Aviso de deprecation `pkg_resources` (Hyperopt) | Inofensivo. `setuptools` está fixado em `>=70,<81` justamente para manter o Hyperopt 0.2.7 importável. |

---

## 📖 Referências

- **Dataset**: `notebooks/input/Credit_Risk_Dataset.xlsx` — 143.727 solicitações de empréstimo
  em quatro abas (termos do empréstimo · emprego · pessoal · comportamental).
- **Reprodutibilidade**: Todo trial do Hyperopt registra params + métricas no MLflow sob o
  experimento `credit_risk_default`. IDs das runs persistem em `./mlruns/`.
- **Pipeline honesto**: O split estratificado 80/20 é aplicado **antes** de qualquer
  oversample, então o fold de teste nunca vê linhas duplicadas da minoritária. O caminho
  com vazamento (oversample antes do split) fica preservado como comparação controlada
  em NB3 §A — o delta de recall quantifica a inflação.

---

## 📄 Licença

[Licença MIT](LICENSE) — veja o arquivo para o texto completo.

## 🙏 Agradecimentos

- Notebook original + script linear (`Iohan/data_prep.py`) preservados como referência
  histórica, depois refatorados no pacote `src/` com os quatro bugs conhecidos corrigidos
  (veja `Bugs fixed during refactor` em `CLAUDE.md`).
- O MLflow substitui a integração com Neptune do notebook de referência.
- Hardware: NVIDIA RTX 3060 12 GB · driver 595.58.03 · CUDA 13.2 runtime · Debian 13.
