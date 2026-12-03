"""Testes mockados do registro do campeao no ClearML (flag --clearml).

Cobrem tres garantias pedidas:
1. os escalares do campeao sao registrados NO OBJETO DO MODELO (MODELS -> SCALARS);
2. falhas de logging NAO derrubam o treino;
3. o fluxo NAO cria OutputModel duplicado (reuso por versao do artefato).

Nenhum teste toca a rede: as classes do SDK sao substituidas por dublês.
"""

import pytest

from src.config import train_model

# Metricas no formato do dict em processo (mesmas chaves consumidas pela funcao).
METRICS = {
    "cv_strategy": "StratifiedKFold",
    "operating_threshold": 0.5660155840419437,
    "cross_validation_mean_metrics": {
        "precision": 0.9624646671158299,
        "recall": 0.8027755102040816,
        "f1": 0.8747518701215284,
    },
    "out_of_fold_probability_metrics": {
        "pr_auc": 0.8573293659082218,
        "roc_auc": 0.9804103294053358,
    },
    "threshold_calibration": {
        "selection_rule": "maximize_precision_subject_to_recall",
        "selected": {
            "threshold": 0.5660155840419437,
            "metrics": {
                "precision": 0.9610705596107056,
                "recall": 0.8028455284552846,
                "f1": 0.8748615725359912,
            },
            "business_alignment": {
                "weighted_gap": 0.004986647676695877,
                "alignment_score": 0.9950133523233041,
            },
        },
    },
}

EVALUATION_CONFIG = {
    "cv_folds": 10,
    "shuffle": True,
    "random_state": 42,
    "target_precision": 0.96,
    "target_recall": 0.80,
}

MODEL_CONFIG = {
    "max_depth": 7,
    "n_estimators": 300,
    "learning_rate": 0.1,
    "random_state": 42,
    "scale_pos_weight": 577.8760162601626,
}

CALIBRATION_CONFIG = {"enabled": True, "method": "sigmoid", "cv": 3, "ensemble": False}

ACCEPTANCE = {"passed": True}


class _FakeLogger:
    def __init__(self):
        self.scalars = []

    def report_scalar(self, title, series, value, iteration):
        self.scalars.append((title, series, value, iteration))


class _FakeTask:
    last = None

    def __init__(self):
        self.connected = None
        self.logger = _FakeLogger()
        self.artifacts = []
        _FakeTask.last = self

    @classmethod
    def init(cls, **kwargs):
        cls.init_kwargs = kwargs
        return cls()

    def connect(self, config):
        self.connected = config

    def get_logger(self):
        return self.logger

    def upload_artifact(self, name, artifact_object):
        self.artifacts.append((name, artifact_object))

    def get_output_log_web_page(self):
        return "https://app.clear.ml/projects/p/tasks/t"


class _FakeOutputModel:
    instances = []

    def __init__(
        self, task=None, name=None, framework=None, tags=None, base_model_id=None, **kwargs
    ):
        self.task = task
        self.id = "model-test-id"
        self.name = name
        self.framework = framework
        self.tags = tags
        self.base_model_id = base_model_id
        self.published = False
        self.updated_weights = None
        self.scalars = []
        self.metadata = {}
        _FakeOutputModel.instances.append(self)

    def update_weights(self, weights_filename=None, **kwargs):
        self.updated_weights = weights_filename

    def report_scalar(self, title, series, value, iteration):
        self.scalars.append((title, series, value, iteration))

    def set_metadata(self, key, value, v_type=None):
        self.metadata[key] = value


class _FakeModel:
    existing = []
    query_kwargs = {}

    def __init__(self, model_id, published=False):
        self.id = model_id
        self.published = published

    @classmethod
    def query_models(cls, **kwargs):
        cls.query_kwargs = kwargs
        return cls.existing


@pytest.fixture(autouse=True)
def _reset_fakes(monkeypatch):
    """Isola os dublês entre testes e fixa versao/commit (sem tocar disco/rede)."""
    _FakeOutputModel.instances = []
    _FakeTask.last = None
    _FakeModel.existing = []
    _FakeModel.query_kwargs = {}
    monkeypatch.setattr(train_model, "read_artifact_version", lambda: "1.6.0")
    monkeypatch.setattr(train_model, "read_git_commit", lambda: "abc1234")
    yield


def _register():
    train_model.register_champion_in_clearml(
        _FakeModel,
        _FakeOutputModel,
        _FakeTask,
        METRICS,
        EVALUATION_CONFIG,
        MODEL_CONFIG,
        CALIBRATION_CONFIG,
        ACCEPTANCE,
    )


def test_champion_scalars_reported_on_model_object():
    _register()

    model = _FakeOutputModel.instances[-1]
    titles = {title for title, *_ in model.scalars}
    assert titles == {"holdout_out_of_fold"}

    series = {name: value for _, name, value, _ in model.scalars}
    assert series["operating_threshold"] == pytest.approx(0.5660155840419437)
    assert series["precision"] == pytest.approx(0.9610705596107056)
    assert series["recall"] == pytest.approx(0.8028455284552846)
    assert series["f1"] == pytest.approx(0.8748615725359912)
    assert series["pr_auc"] == pytest.approx(0.8573293659082218)
    assert series["roc_auc"] == pytest.approx(0.9804103294053358)
    assert series["business_alignment_score"] == pytest.approx(0.9950133523233041)


def test_task_scalars_keep_detailed_history():
    _register()

    task = _FakeTask.last
    series = {name for _, name, _, _ in task.logger.scalars}
    # Detalhes/comparacoes continuam em TASKS -> SCALARS (title "metricas").
    assert {"calibrated_precision", "cv_precision", "cv_recall", "business_weighted_gap"} <= series
    assert all(title == "metricas" for title, *_ in task.logger.scalars)


def test_model_metadata_registered():
    _register()

    metadata = _FakeOutputModel.instances[-1].metadata
    assert metadata["artifact_version"] == "1.6.0"
    assert metadata["git_commit"] == "abc1234"
    assert metadata["random_seed"] == "42"
    assert metadata["evaluation_set"] == "out_of_fold"
    assert metadata["is_champion"] == "true"
    assert "StratifiedKFold" in metadata["holdout_definition"]
    assert "random_state=42" in metadata["holdout_definition"]


def test_creates_new_model_when_absent():
    _FakeModel.existing = []
    _register()

    model = _FakeOutputModel.instances[-1]
    assert model.name == "fraude-xgboost-v1.6.0"
    assert model.base_model_id is None
    assert model.updated_weights is not None
    assert model.tags == [train_model.CLEARML_CHAMPION_TAG]


def test_reuses_existing_model_of_same_version():
    """Reexecucao da MESMA versao reusa o objeto -> sem duplicata."""
    _FakeModel.existing = [_FakeModel("model-1", published=False)]
    _register()

    assert len(_FakeOutputModel.instances) == 1
    model = _FakeOutputModel.instances[-1]
    assert model.base_model_id == "model-1"
    assert _FakeModel.query_kwargs == {
        "project_name": train_model.CLEARML_PROJECT_NAME,
        "model_name": "fraude-xgboost-v1.6.0",
    }


def test_published_model_is_not_overwritten():
    """Modelo publicado e imutavel: o registro e ignorado, nada e criado."""
    _FakeModel.existing = [_FakeModel("model-1", published=True)]
    _register()

    assert _FakeOutputModel.instances == []
    assert _FakeTask.last is None


def test_logging_failure_does_not_break_training(monkeypatch):
    class _BoomModel:
        @classmethod
        def query_models(cls, **kwargs):
            raise RuntimeError("rede indisponivel")

    monkeypatch.setattr("clearml.Model", _BoomModel)
    monkeypatch.setattr("clearml.OutputModel", _FakeOutputModel)
    monkeypatch.setattr("clearml.Task", _FakeTask)

    # Nao deve propagar excecao: o treino precisa sobreviver a falha de log.
    train_model.log_final_model_to_clearml(
        METRICS, EVALUATION_CONFIG, MODEL_CONFIG, CALIBRATION_CONFIG, ACCEPTANCE
    )
