<h1 align="center">🚨 Modelo de Detecção de Fraude em Transações (Credicard — Brasil)</h1>

<p align="center"><i>XGBoost + pipeline DVC reprodutível + explainability SHAP + serving (CLI e API FastAPI) empacotado em Docker.</i></p>

<p align="center">
<a href="LICENSE.md"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
<a href="https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5"><img src="https://img.shields.io/badge/ClearML-Experiments-126BFD" alt="ClearML Experiments"></a>
<a href="https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/actions/workflows/ci-tests.yml"><img src="https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/actions/workflows/ci-tests.yml/badge.svg" alt="CI Tests"></a>
<a href="https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5/models"><img src="https://img.shields.io/badge/ClearML-Model%20Registry-126BFD" alt="ClearML Models"></a>
<a href="https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5/datasets"><img src="https://img.shields.io/badge/DVC-Managed-blue" alt="DVC Managed"></a>
</p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12">
<img src="https://img.shields.io/badge/uv-0.12.5-de5fe9" alt="uv">
<img src="https://img.shields.io/badge/Depend%C3%AAncias-Fixadas%20(==)-success" alt="Dependências fixadas">
<img src="https://img.shields.io/badge/Testes-100%20passando-brightgreen" alt="Testes">
<img src="https://img.shields.io/badge/SEED-42-informational" alt="SEED 42">
<img src="https://img.shields.io/badge/XGBoost-3.3.0-success" alt="XGBoost">
<img src="https://img.shields.io/badge/SHAP-0.52.0-purple" alt="SHAP">
</p>

---

## Sumário

- [Status Atual](#-status-atual)
- [Descrição do Modelo](#-descrição-do-modelo)
- [Contexto dos Dados](#-contexto-dos-dados)
- [Arquitetura e Pipeline DVC](#-arquitetura-e-pipeline-dvc)
- [Algoritmos e Técnicas Utilizadas](#-algoritmos-e-técnicas-utilizadas)
- [MLOps e Infraestrutura](#-mlops-e-infraestrutura)
- [SHAP Explainability](#-shap-explainability)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Como Reproduzir](#-como-reproduzir)
- [Contrato de Inferência](#-contrato-de-inferência)
- [API HTTP (Serving de Referência)](#-api-http-serving-de-referência)
- [Métricas do Modelo](#-métricas-do-modelo)
- [Evidências Técnicas](#-evidências-técnicas)
- [Guia do Avaliador](#-guia-do-avaliador)
- [Diferenciais do Projeto](#-diferenciais-do-projeto)
- [Interpretação das Métricas](#-interpretação-das-métricas)
- [Releases](#-releases)
- [Roadmap](#-roadmap)
- [Licença](#-licença)
- [Contato](#-contato)

---

## 🧭 Status Atual

- **Reprodutibilidade verificada:** `dvc repro` executa os 4 estágios e, na segunda execução, retorna `Data and pipelines are up to date.` (pipeline idempotente).
- **Ambiente reprodutível com uv:** as dependências têm versão exata (`==`) no [pyproject.toml](pyproject.toml) e o [uv.lock](uv.lock) congela o grafo transitivo com hashes; `uv sync` recria o ambiente idêntico ao que produziu o [dvc.lock](dvc.lock). O [requirements.txt](requirements.txt) é mantido apenas como espelho para `pip`.
- **Python 3.12:** exigido por `xgboost==3.3.0` e `shap==0.52.0` (`requires-python >= 3.12`). A CI roda no mesmo interpretador usado para gerar o lock.
- **Determinismo:** `SEED = 42` aplicado na validação cruzada, no XGBoost e no SHAP. O preparo de dados é determinístico por construção.
- **Gate de aceite automatizado:** o treino só é aprovado se atingir os critérios de negócio de precisão/recall (ver [Métricas do Modelo](#-métricas-do-modelo)).
- **Higiene de versionamento:** `mlruns/` não é mais rastreado pelo Git; dados, modelo e artefatos SHAP são versionados exclusivamente pelo DVC.
- **Suíte de testes:** 100 testes passando, cobrindo dados, modelo, métricas, contrato de inferência, API HTTP de serving, relatórios públicos e links do README.
- **Qualidade estática:** o `ruff` roda **sem avisos** em `src`, `tests`, `conftest.py` e scripts, e é um **gate obrigatório da CI** (além dos testes e do gate de idempotência do DVC).
- **Serving empacotado (camada de referência):** CLI e API FastAPI compartilham o **mesmo contrato *fail-closed***; a imagem Docker constrói de forma reprodutível a partir do `uv.lock` e a CI valida o build — **sem deploy nem publicação em registry** (não é produção: sem SLA, autenticação ou monitoramento).

---

## 📊 Descrição do Modelo

Modelo de Machine Learning para identificar transações financeiras fraudulentas, otimizando o equilíbrio entre **alta precisão** (evitar bloqueios indevidos de clientes legítimos) e **recall competitivo** (capturar a maior parte das fraudes). O modelo operacional é um **XGBoost** treinado sobre features anonimizadas por PCA, com **explicabilidade completa via SHAP** e **threshold de decisão calibrado por objetivo de negócio**.

---

## 📁 Contexto dos Dados

Base pública de transações de cartão de crédito anonimizadas por PCA (referência *Credit Card Fraud Detection*):

<div align="center">

| Característica | Valor (auditado em `reports/data_quality_report.json`) |
|:---:|:---:|
| Transações (linhas) | 284.807 |
| Colunas | 31 |
| Valores nulos | 0 |
| Taxa de fraude | 0,173% (desbalanceamento extremo) |

</div>

Colunas principais:

- **Time** — segundos decorridos desde a primeira transação.
- **Amount** — valor da transação.
- **Class** — variável-alvo (1 = fraude, 0 = legítima).
- **V1 … V28** — componentes principais do PCA.

> O dataset é tratado como **altamente desbalanceado**, com `scale_pos_weight` calculado automaticamente pelo pipeline.

---

## 🏗️ Arquitetura e Pipeline DVC

### Visão de ponta a ponta

```mermaid
flowchart LR
    A["Dados brutos<br/>credicard.csv.gz"] --> B["prepare_data"]
    B --> C["credicard_tratado.parquet"]
    C --> D["train_model<br/>XGBoost + CV 10-fold"]
    D --> E["model.pkl<br/>model_metadata.json"]
    D --> F["metrics.json<br/>gate de aceite"]
    E --> G["generate_shap_insights"]
    C --> G
    G --> H["shap_explanations/"]
    H --> I["generate_shap_report"]
    I --> J["shap_report.pdf"]
    E --> K["src/serving/cli.py<br/>inferência"]
    F --> K
```

### Grafo do pipeline DVC ([dvc.yaml](dvc.yaml))

```mermaid
flowchart TD
    RAW["dados/credicard.csv.gz"] --> P1
    PARAMS["params.yaml (SEED = 42)"] --> P1
    P1["prepare_data<br/>MinMaxScaler + Yeo-Johnson"]
    P1 --> PQ["dados/credicard_tratado.parquet"]
    P1 --> DQ["reports/data_quality_report.json"]
    PQ --> P2["train_model<br/>XGBoost + validação cruzada"]
    PARAMS --> P2
    P2 --> MDL["models/model.pkl<br/>models/model_metadata.json"]
    P2 --> MET["metrics.json"]
    MDL --> P3["generate_shap_insights<br/>SHAP sobre 2.000 amostras"]
    PQ --> P3
    PARAMS --> P3
    P3 --> SHAP["reports/shap_explanations/"]
    SHAP --> P4["generate_shap_report"]
    P4 --> PDF["reports/shap_report.pdf"]
```

### Estágios declarados

<div align="center">

| Estágio | Comando | Entradas (deps) | Saídas (outs / metrics) |
|:---:|:---:|:---:|:---:|
| `prepare_data` | `prepare_data.py` | `dados/credicard.csv.gz`, `params.yaml` | `dados/credicard_tratado.parquet` (out), `reports/data_quality_report.json` (métrica) |
| `train_model` | `train_model.py` | parquet tratado, `params.yaml` | `models/model.pkl`, `models/model_metadata.json` (outs), `metrics.json` (métrica) |
| `generate_shap_insights` | `generate_shap_insights.py` | modelo, metadados, parquet tratado, `params.yaml` | `reports/shap_explanations/` (out, `persist: true`) |
| `generate_shap_report` | `generate_shap_report.py` | `reports/shap_explanations/` | `reports/shap_report.pdf` (out) |

</div>

**Convenção de versionamento:** artefatos pesados (dados, modelo, SHAP) são gravados no DVC e **nunca** no Git. Métricas leves (`cache: false`) permanecem no Git para auditoria direta em qualquer clone.

---

## 🤖 Algoritmos e Técnicas Utilizadas

**Modelo operacional**
- **XGBoost** (`max_depth=7`, `n_estimators=300`, `learning_rate=0.1`, `scale_pos_weight` automático)

**Algoritmos avaliados na fase experimental**
- Logistic Regression, Random Forest, Support Vector Classifier (SVC)

**Técnicas de balanceamento exploradas**
- Under-sampling: RandomUnderSampler, ClusterCentroids, NearMiss
- Over-sampling: RandomOverSampler, SMOTE

**Outras técnicas**
- Normalização: `MinMaxScaler` (Time) + `PowerTransformer Yeo-Johnson` (Amount)
- Validação cruzada estratificada de 10 folds
- `GridSearchCV` para otimização de hiperparâmetros
- Busca automática de threshold por *business gap* ponderado
- Rastreamento de experimentos com ClearML
- **SHAP** para explainability

---

## 🚀 MLOps e Infraestrutura

- **Versionamento com DVC:** dados, modelo e explicações SHAP são reconstruíveis via `dvc pull` / `dvc repro`; o [dvc.lock](dvc.lock) é a fonte de verdade dos hashes.
- **Reprodutibilidade com versões fixas:** o ambiente é gerenciado pelo [uv](https://docs.astral.sh/uv/) — versões `==` no [pyproject.toml](pyproject.toml) e hashes no [uv.lock](uv.lock); a CI sincroniza com `uv sync --frozen` em Python 3.12.
- **ClearML:** experimentos, métricas e modelo final registrados no workspace público para auditoria técnica (o tracking legado em MLflow/DagsHub foi migrado).
- **GitHub Actions ([ci-tests.yml](.github/workflows/ci-tests.yml)):** instala o ambiente com `uv sync --frozen`, valida as dependências (`uv pip check`), roda o lint (`ruff check .`), baixa artefatos (`dvc pull`), roda a suíte de testes, valida o **build da imagem Docker** (sem publicar em registry) e executa um **gate de idempotência** (`dvc repro` → `dvc status` deve reportar *up to date*).
- **Releases versionadas ([publish-release.yml](.github/workflows/publish-release.yml)):** separam explicitamente a entrega original das atualizações posteriores.
- **Serving:** interface CLI em [src/serving/cli.py](src/serving/cli.py) e API HTTP FastAPI em [src/serving/api.py](src/serving/api.py), ambas com validação de contrato *fail-closed*; imagem empacotada pelo [Dockerfile](Dockerfile).

---

## 🔍 SHAP Explainability

Artefatos gerados por `generate_shap_insights` e consolidados por `generate_shap_report`:

- **Summary Plots** — importância global das features
- **Feature Importance / Ranking** — ordenação por contribuição
- **Dependence Plots** — relação entre valor da feature e impacto
- **Force Plots** — explicação individual por transação
- **Relatório PDF executivo** — síntese para stakeholders

**Insights (última execução auditada):** feature mais relevante = **V14**; top features incluem **V12, V10, V16, V17** (configurado para ranquear as 6 principais).

---

## 📂 Estrutura do Repositório

```text
Modelo_de_Deteccao_de_Fraude-Financeiro/
├── .dvc/                                  # Configuração do DVC (config.local fora do Git)
├── .github/workflows/
│   ├── ci-tests.yml                       # Lint + testes + gate de idempotência do DVC
│   └── publish-release.yml                # Publicação automática de releases
├── .dvcignore                             # Padrões ignorados pelo DVC
├── .dockerignore                          # Contexto mínimo para o build da imagem
├── .gitignore                             # Padrões ignorados pelo Git
├── dados/                                 # Dados versionados pelo DVC
│   ├── credicard.csv.gz.dvc               # Ponteiro do dado bruto
│   └── .gitignore
├── docs/
│   ├── environment-setup.md               # Setup limpo de ambiente
│   ├── evaluator-guide.md                 # Passo a passo para o avaliador
│   └── release-update-draft.md            # Draft da release de atualização
├── models/
│   ├── best_model_xgboost.reference.json  # Referência histórica (versionada no Git)
│   └── .gitignore
├── notebooks/                             # Histórico de experimentação (10 notebooks)
├── reports/
│   ├── data_quality_report.json           # Métrica do DVC (cache: false)
│   ├── mlflow_public_registry_summary.json
│   ├── production_readiness_scorecard.json
│   ├── shap_explanations/                 # Out do DVC (persist: true)
│   ├── shap_report.pdf                    # Out do DVC
│   └── .gitignore
├── src/
│   ├── config/
│   │   ├── __init__.py
│   │   ├── paths.py                       # Fonte única de caminhos do projeto
│   │   ├── prepare_data.py                # Estágio 1: saneamento e transformação
│   │   ├── train_model.py                 # Estágio 2: CV, calibração e gate de aceite
│   │   ├── generate_shap_insights.py      # Estágio 3: SHAP
│   │   ├── generate_shap_report.py        # Estágio 4: relatório PDF
│   │   ├── generate_mlflow_public_summary.py
│   │   ├── generate_production_readiness_scorecard.py
│   │   ├── modelos.py
│   │   ├── auxiliares.py
│   │   ├── auxiliares_ml.py
│   │   └── graficos.py
│   └── serving/
│       ├── __init__.py
│       ├── inference.py                   # Carga do bundle, validação e previsão
│       ├── cli.py                          # Interface oficial de inferência (CLI)
│       └── api.py                          # API HTTP de referência (FastAPI)
├── tests/                                 # 100 testes automatizados
├── Dockerfile                             # Imagem de serving (referência, sem deploy)
├── LICENSE.md
├── README.md
├── conftest.py                            # Garante o projeto no sys.path nos testes
├── dvc.lock                               # Hashes dos 4 estágios
├── dvc.yaml                               # Definição do pipeline
├── metrics.json                           # Métrica do DVC (cache: false)
├── params.yaml                            # Parâmetros oficiais (inclui SEED = 42)
├── pyproject.toml                         # Metadados e dependências (PEP 621)
├── uv.lock                                # Lock reprodutível (transitivas + hashes)
├── .python-version                        # Python fixado (3.12)
├── pytest.ini
└── requirements.txt                       # Dependências (espelho para pip)
```

> **Convenção de artefatos:** o pipeline operacional usa `models/model.pkl`. A referência histórica do melhor modelo experimental é preservada em `models/best_model_xgboost.reference.json`, sem ponteiro DVC órfão.

---

## 💻 Como Reproduzir

### Pré-requisitos

- **Python 3.12** (exigido por `xgboost==3.3.0` / `shap==0.52.0`; fixado em [.python-version](.python-version))
- [**uv**](https://docs.astral.sh/uv/) — gerenciador de ambiente e dependências
- `git`
- Conta no [ClearML](https://app.clear.ml/) (gratuita) com credenciais em `~/clearml.conf` — usada para baixar dados, modelo e relatórios

### Passo a passo

```bash
# 1. Clone o repositório
git clone https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro.git
cd Modelo_de_Deteccao_de_Fraude-Financeiro

# 2. Sincronize o ambiente a partir do lock (cria .venv e instala tudo)
uv sync

# 3. Baixe dados, modelo e relatorios do ClearML (substitui o antigo `dvc pull`)
uv run python -m src.config.sync_clearml_artifacts download

# 4. Reproduza o pipeline completo (idempotente)
uv run dvc repro
```

> **Alternativa com pip:** o `requirements.txt` é mantido como espelho das dependências
> fixadas. Nesse caso use `python -m venv .venv && pip install -r requirements.txt`.

Os artefatos (dados, modelo e relatórios) são armazenados num **Dataset do ClearML**
(`Modelo_de_Deteccao_de_Fraude-Financeiro/artifacts`). Para configurar as credenciais
localmente, instale o SDK e rode `uv run clearml-init` (as chaves ficam em `~/clearml.conf`,
fora do repositório).

### Executando estágios individuais

```bash
uv run dvc repro prepare_data            # saneamento e transformação
uv run dvc repro train_model             # treino, calibração e gate de aceite
uv run dvc repro generate_shap_insights  # explicações SHAP
uv run dvc repro generate_shap_report    # relatório PDF
```

### Testes e verificação de reprodutibilidade

```bash
uv run pytest -q                        # suíte completa (100 testes)
uv run ruff check .                     # lint sem avisos (zero warnings)
uv run dvc repro && uv run dvc status   # deve reportar "Data and pipelines are up to date."
```

> **Interpretando o gate de idempotência:** se a segunda execução de `dvc repro` não alterar nenhum estágio e `dvc status` reportar *up to date*, o ambiente fixado reproduz exatamente os hashes do `dvc.lock` — ou seja, a reprodutibilidade está comprovada.

### Serving em container (imagem de referência)

A imagem empacota o modelo e a API; o build é reprodutível (dependências vindas do `uv.lock`).

```bash
# 0. Garanta os artefatos do modelo em disco
uv run dvc pull

# 1. Build da imagem (carimba versao do artefato e commit atual nos labels OCI)
IMAGE_VERSION="$(uv run python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"
GIT_REVISION="$(git rev-parse --short HEAD)"
docker build \
  --build-arg IMAGE_VERSION="$IMAGE_VERSION" \
  --build-arg GIT_REVISION="$GIT_REVISION" \
  -t fraude-serving:local .

# 2. Suba o serviço em http://127.0.0.1:8000
docker run --rm -p 8000:8000 fraude-serving:local

# 3. Smoke test
curl http://127.0.0.1:8000/health
```

> **Serving local (sem Docker), para desenvolvimento:**

```bash
uv run uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

---

## 🔌 Contrato de Inferência

Interface oficial: **`python -m src.serving.cli`**

```bash
uv run python -m src.serving.cli \
  --input dados/credicard_tratado.parquet \
  --output reports/predictions.csv \
  --format csv \
  --limit 100
```

**Argumentos**

<div align="center">

| Argumento | Obrigatório | Descrição |
|:---:|:---:|:---:|
| `--input` | Sim | Arquivo `.csv` ou `.parquet` com as features de entrada |
| `--output` | Sim | Arquivo de saída `.csv` ou `.json` |
| `--format` | Não | `csv` (padrão) ou `json` |
| `--limit` | Não | Limita as linhas processadas (útil para smoke tests) |

</div>

**Entrada**

- Deve conter **exatamente as 30 features exigidas pelo modelo**: `Time`, `V1` … `V28`, `Amount` (nomes expostos por `model.feature_names_in_`).
- A coluna `Class` é **ignorada automaticamente** se presente.
- **Comportamento *fail-closed*:** se qualquer feature obrigatória estiver ausente, a execução **falha com `ValueError`**, em vez de gerar previsões silenciosamente incorretas. Colunas extras são descartadas e a ordem é reordenada conforme o modelo.

**Saída**

<div align="center">

| Coluna | Descrição |
|:---:|:---:|
| `fraud_probability` | Probabilidade de fraude (0–1) |
| `fraud_prediction` | Decisão binária aplicando o threshold oficial (1 = fraude) |
| `decision_threshold` | Threshold efetivamente usado na decisão |

</div>

**Threshold oficial:** lido de `models/model_metadata.json` (chave `decision_threshold`), garantindo que treino e serving usem o **mesmo ponto de corte** — evitando divergência silenciosa entre avaliação e produção.

---

## 🛰️ API HTTP (Serving de Referência)

Além da CLI, o **mesmo contrato de inferência** é exposto por uma **API HTTP FastAPI** em [src/serving/api.py](src/serving/api.py).

<div align="center">

| Endpoint | Método | Descrição |
|:---:|:---:|:---:|
| `/health` | GET | Estado do serviço, threshold e número de features |
| `/model/metadata` | GET | Contrato completo (features) + métricas de aceite |
| `/predict` | POST | Lote de transações → `fraud_probability` + `fraud_prediction` |

</div>

- **Mesmo contrato *fail-closed*:** payload inválido (sem registros, feature obrigatória ausente) responde **HTTP 422**, nunca uma previsão silenciosamente incorreta.
- **Limite por requisição:** lote de até 10.000 registros por chamada.

> **Rótulo honesto — isto **não** é produção.** A API é uma **camada de referência**: existe para provar que o modelo **empacota e sobe como serviço** de forma reprodutível. Ela **não** inclui autenticação, SLA, escalabilidade horizontal, tolerância a falhas nem monitoramento de drift/observabilidade — requisitos obrigatórios para um deploy real.

---

## 📈 Métricas do Modelo

### Pipeline operacional (reproduzível e auditável)

Valores de `metrics.json` gerados pela última execução do pipeline:

<div align="center">

| Métrica | Valor |
|:---:|:---:|
| Threshold oficial | **0,566** |
| Precisão (out-of-fold calibrada) | **96,11%** |
| Recall (out-of-fold calibrado) | **80,28%** |
| Acurácia | 99,96% |
| Precisão média (CV 10-fold) | 96,25% |
| Recall médio (CV 10-fold) | 80,28% |
| *Business weighted gap* | 0,0050 |

</div>

### Gate de aceite (bloqueia regressão)

O treino só é considerado aprovado se **todos** os critérios forem satisfeitos:

<div align="center">

| Critério | Limite | Resultado |
|:---:|:---:|:---:|
| `min_cv_precision` | ≥ 0,94 | ✅ |
| `min_cv_recall` | ≥ 0,78 | ✅ |
| `min_calibrated_precision` | ≥ 0,96 | ✅ |
| `min_calibrated_recall` | ≥ 0,80 | ✅ |
| `max_business_weighted_gap` | ≤ 0,02 | ✅ (0,0050) |

</div>

**Status do gate: PASS** — `acceptance.passed = true`.

### Meta aspiracional 96/82 (não bloqueante)

A meta de negócio **bloqueante** é **96/80** (precisão ≈ 96% mantendo recall > 80%). A meta **96/82 simultânea** é tratada como **aspiracional**: medida sobre a fronteira honesta out-of-fold, ela é **inalcançável** sem deteriorar a precisão (com `recall ≥ 0,82`, a precisão máxima observada é **0,9140**). Por isso ela **não** entra no gate — é apenas reportada em `metrics.json` (`aspirational_target`) e no scorecard, com o gap explícito.

<div align="center">

| Meta aspiracional | Valor |
|:---:|:---:|
| Alvo (`aspirational_precision` / `aspirational_recall`) | 0,96 / 0,82 |
| Melhor ponto factível (`recall ≥ 0,82`) | P **0,9140** · R **0,8211** |
| Gap de precisão (`0,96 − 0,9140`) | **0,0460** |
| Simultaneamente alcançável? | ❌ (bloqueio aplicado apenas a 96/80) |

</div>

> **Por que não endurecer o gate para 96/82?** Seria um gate que **reprova sempre** (CI vermelha permanente). A escolha sênior é preservar o eixo de negócio crítico (precisão) e o recall mínimo, documentando o trade-off — **nunca** inflar métricas com vazamento de dados para forçar 96/82.

### Baseline legado (referência histórica)

<div align="center">

| Métrica | Valor | Fonte |
|:---:|:---:|:---:|
| Precisão | 92,27% | baseline legado — `models/best_model_xgboost.reference.json` |
| Recall | 81,02% | baseline legado — `models/best_model_xgboost.reference.json` |

</div>

> **Como ler as duas tabelas:** o *baseline legado* é o melhor XGBoost do projeto histórico, preservado em `models/best_model_xgboost.reference.json` (`business_baseline`: `precision = 0.9227`, `recall = 0.8102`). Ele é **distinto** do alvo de negócio da Fase 4 em `params.yaml` (`target_precision = 0.96`, `target_recall = 0.80`) e do run auditável descrito em *ClearML — Experimentos e Modelos*. O *pipeline operacional* é a versão automatizada que reproduz o patamar de forma auditável, com desvio ponderado de apenas **0,0050** (0,50 p.p.) em relação ao alvo de 0,96/0,80.

---

## 🧪 Evidências Técnicas

- **Pipeline versionado:** [dvc.yaml](dvc.yaml) · **[dvc.lock](dvc.lock)**
- **Integração contínua:** [ci-tests.yml](.github/workflows/ci-tests.yml)
- **Publicação de releases:** [publish-release.yml](.github/workflows/publish-release.yml)
- **Serving HTTP de referência:** [src/serving/api.py](src/serving/api.py)
- **Imagem de serving:** [Dockerfile](Dockerfile) · [.dockerignore](.dockerignore)
- **Métricas operacionais:** [metrics.json](metrics.json)
- **Qualidade dos dados:** [reports/data_quality_report.json](reports/data_quality_report.json)
- **Resumo do tracking legado (MLflow/DagsHub):** [mlflow_public_registry_summary.json](reports/mlflow_public_registry_summary.json)
- **Scorecard de prontidão:** [production_readiness_scorecard.json](reports/production_readiness_scorecard.json)
- **Experimentação histórica:** [09_777_MLFlow_Deployment.ipynb](notebooks/09_777_MLFlow_Deployment.ipynb)
- **Experimentos no ClearML:** [Experiments](https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5)
- **Modelo registrado no ClearML:** [Models](https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5/models)

## 🌐 ClearML — Experimentos e Modelos

- **Projeto:** `Modelo_de_Deteccao_de_Fraude-Financeiro`
- **`TASKS → Scalars` (histórico detalhado):** cada execução registra o detalhamento completo no logger da Task — precisão/recall **calibrados** out-of-fold, média entre dobras, ROC-AUC/PR-AUC, gap de negócio e aceite. É a trilha de comparações e histórico de execuções.
- **`MODELS → Scalars` (resumo do campeão):** o objeto do modelo carrega apenas o resumo enxuto da avaliação válida **out-of-fold**, sob o título `holdout_out_of_fold`: `operating_threshold`, `precision`, `recall`, `f1`, `pr_auc`, `roc_auc` e `business_alignment_score`. Nunca são apresentadas métricas de treino como se fossem de holdout.
- **Metadados do modelo:** versão do artefato, caminho, commit, seed, conjunto de avaliação (`out-of-fold`) e a definição do holdout (`StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` + calibração sigmoid).
- **Política de versionamento:** o campeão tem **nome determinístico por versão do artefato** (`fraude-xgboost-v{versão}`) e é marcado com a tag `champion`. Reexecuções da **mesma** versão reutilizam o mesmo modelo (sem duplicar); uma nova versão gera um novo modelo. O histórico das Tasks é preservado e modelos publicados são tratados como **imutáveis** (nunca sobrescritos).
- **Model Registry:** o artefato `models/model.pkl` é registrado como modelo no ClearML com framework `XGBoost`.
- **Registro via GitHub Actions (opt-in):** o workflow manual [clearml-register-champion.yml](.github/workflows/clearml-register-champion.yml) roda `train_model.py --clearml` com as secrets do repositório (sem credencial local). Em ambiente local: `uv run python -m src.config.train_model --clearml` (fora do gate DVC/CI; requer `~/clearml.conf`).
- **Tracking legado:** o histórico anterior permanece em `mlruns/` (local) e no [resumo público](reports/mlflow_public_registry_summary.json) como referência

---

## 🧭 Guia do Avaliador

### Avaliação em 3 minutos

1. Leia a [Arquitetura e Pipeline DVC](#-arquitetura-e-pipeline-dvc) deste README.
2. Abra [dvc.yaml](dvc.yaml) e [params.yaml](params.yaml) para ver o contrato do pipeline e os parâmetros.
3. Consulte [metrics.json](metrics.json) e confirme `acceptance.passed = true`.
4. Verifique a suíte automatizada em [.github/workflows/ci-tests.yml](.github/workflows/ci-tests.yml).
5. Abra os [Experiments](https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5) e os [Models](https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5/models) no ClearML.

### Documentos de apoio

- **Passo a passo detalhado:** [docs/evaluator-guide.md](docs/evaluator-guide.md)
- **Setup limpo de ambiente:** [docs/environment-setup.md](docs/environment-setup.md)
- **Draft da release de atualização:** [docs/release-update-draft.md](docs/release-update-draft.md)

---

## ✨ Diferenciais do Projeto

- **Pipeline DVC idempotente** com 4 estágios, hashes íntegros e gate de reprodutibilidade na CI.
- **Ambiente 100% reproduzível com uv** — lock com hashes, versões fixadas e Python 3.12 alinhado entre desenvolvimento e CI.
- **Determinismo explícito** — `SEED = 42` único em todas as etapas estocásticas.
- **Gate de aceite por métrica de negócio** — o treino falha se a precisão/recall caírem abaixo do alvo.
- **Serving com contrato *fail-closed*** — não há "falha silenciosa": entradas ambíguas derrubam o processo.
- **Serving empacotado e testado** — CLI e API FastAPI sobre o mesmo contrato, com testes HTTP de contrato e imagem Docker construída na CI (sem deploy).
- **Explainability completa (SHAP)** com relatório executivo em PDF.
- **Histórico preservado** — a entrega original permanece nas tags `snapshot` e `v1.0.0`.

---

## 🎯 Interpretação das Métricas

- **Alta Precisão (~96,2%)** → poucas transações legítimas são bloqueadas; reduz atrito com o cliente e custo de atendimento.
- **Recall (~80,3%)** → captura a maior parte das fraudes, aceitando uma perda controlada em favor da experiência do cliente.
- **Acurácia (~99,96%)** → alta, porém pouco informativa isoladamente em datasets com 0,17% de positivos.
- **Threshold calibrado por *business gap*** → o ponto de corte é escolhido minimizando um erro ponderado (precisão com peso 2×), não o padrão 0,5 por inércia.

---

## 🏷️ Releases

- [snapshot — Entrega original (referência)](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/snapshot)
- [v1.0.0 — Entrega original do modelo](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.0.0)
- [v1.1.0 — Rename + DagsHub/DVC/CI](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.1.0)
- [v1.2.0 — Production Hardening Update](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.2.0)
- [v1.3.0 — Reprodutibilidade e hardening](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.3.0)
- [v1.4.0 — Ambiente uv e README](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.4.0)
- [v1.5.0 — Governança, CI e release](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.5.0)
- [v1.6.0 — Serving empacotado (FastAPI + Docker)](https://github.com/flaviohenriquehb777/Modelo_de_Deteccao_de_Fraude-Financeiro/releases/tag/v1.6.0)

> A entrega histórica segue explicitamente preservada pelas tags `snapshot` e `v1.0.0`; nenhum commit do histórico original foi reescrito.

---

## 🛣️ Roadmap

- **Fases 1–9** — Diagnóstico, narrativa, higienização, reprodutibilidade, hardening, testes, serving, tracking de experimentos e polimento: concluídas
- **Fase 10 — Entrega Oficial do Update:** concluída (release v1.2.0)
- **Fase 11 — Reprodutibilidade de Nível Sênior:** concluída (release v1.3.0) — versões fixadas, Python 3.12 na CI, gate de idempotência do DVC, `mlruns` fora do Git e README reconstruído
- **Fase 12 — Ambiente de nível sênior com uv:** concluída (release v1.4.0) — [pyproject.toml](pyproject.toml) (PEP 621) + [uv.lock](uv.lock) com hashes, Python 3.12 fixado em [.python-version](.python-version) e CI migrada para `uv sync --frozen`
- **Fase 13 — Governança, CI e release:** concluída (release v1.5.0) — `ruff` sem avisos e como gate obrigatório na CI, notebooks higienizados (sem saídas/execução) e documentação revisada
- **Fase 14 — Serving empacotado (referência):** concluída (release v1.6.0) — API HTTP FastAPI sobre o contrato de inferência, testes de contrato HTTP, imagem Docker reprodutível (`uv sync --frozen`) com **build validado na CI (sem publicar)**; **não** é deploy de produção
- **Fase 15 — Migração DagsHub → ClearML:** concluída — experimentos, model registry e armazenamento de artefatos migrados para o ClearML; `--clearml` no treino, `sync_clearml_artifacts.py` para download/upload, CI sem secrets do DagsHub

---

## 📜 Licença

Este repositório está licenciado sob a **Licença MIT**. Consulte [LICENSE.md](LICENSE.md).

---

<h2 align="center">📬 Contato</h2>

<div align="center">

| Nome | LinkedIn | E-mail | ClearML |
|:---:|:---:|:---:|:---:|
| Flávio Henrique Barbosa | [flávio-henrique-barbosa](https://www.linkedin.com/in/fl%C3%A1vio-henrique-barbosa-38465938) | [flaviohenriquehb777@outlook.com](mailto:flaviohenriquehb777@outlook.com) | [Modelo_de_Deteccao_de_Fraude-Financeiro](https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5) |

</div>
