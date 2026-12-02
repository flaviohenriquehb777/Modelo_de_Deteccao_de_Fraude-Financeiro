"""Sincroniza os artefatos rastreados pelo DVC com um Dataset do ClearML.

Substitui o remoto DVC (antes DagsHub) pelo armazenamento do ClearML,
consolidando dados, modelo e relatorios em uma unica plataforma.

Uso:
    # Sobe os artefatos locais para o Dataset do ClearML (substitui `dvc push`)
    uv run python -m src.config.sync_clearml_artifacts upload

    # Baixa os artefatos do ClearML para os caminhos do projeto (substitui `dvc pull`)
    uv run python -m src.config.sync_clearml_artifacts download

Requer credenciais do ClearML configuradas (``~/clearml.conf`` ou variaveis
``CLEARML_API_*``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

# Caminhos de artefatos rastreados pelo DVC (dvc.yaml) que precisam de
# armazenamento remoto. Mantidos sincronizados com os `outs` do pipeline.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.paths import (  # noqa: E402
    EVALUATION_PLOTS_DIR,
    MODEL_METADATA_PATH,
    PIPELINE_MODEL_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SHAP_EXPLANATIONS_DIR,
    SHAP_REPORT_PATH,
)

DATASET_PROJECT = "Modelo_de_Deteccao_de_Fraude-Financeiro"
DATASET_NAME = "artifacts"

# Caminhos relativos ao projeto que compoem o Dataset. Ordem espelhada no
# ClearML para que o download recoloque cada arquivo no lugar correto.
ARTIFACTS: list[Path] = [
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    PIPELINE_MODEL_PATH,
    MODEL_METADATA_PATH,
    EVALUATION_PLOTS_DIR,
    SHAP_EXPLANATIONS_DIR,
    SHAP_REPORT_PATH,
]


def _relative(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def cmd_upload() -> int:
    try:
        from clearml import Dataset
    except ImportError:
        print("[clearml] clearml indisponivel; upload abortado.")
        return 1

    existing = [p for p in ARTIFACTS if p.exists()]
    if not existing:
        print("[clearml] nenhum artefato local para subir.")
        return 1

    try:
        # Cria uma nova versao do dataset. Para um projeto de portifolio,
        # cada upload substitui o estado anterior (sem herdar versoes antigas
        # com estrutura incorreta).
        dataset = Dataset.create(
            dataset_name=DATASET_NAME,
            dataset_project=DATASET_PROJECT,
        )
    except Exception as exc:  # noqa: BLE001 - servidor/credenciais
        print(f"[clearml] falha ao criar/acessar o dataset: {exc}")
        return 1

    for path in existing:
        rel = _relative(path)
        if path.is_dir():
            # Adiciona o conteudo do diretorio sob o mesmo caminho relativo.
            dataset.add_files(path=str(path), dataset_path=rel)
        else:
            # Para arquivos, dataset_path deve ser APENAS o diretorio pai;
            # passar o nome do arquivo faria o ClearML criar um diretorio
            # com esse nome e colocar o arquivo dentro.
            parent = str(Path(rel).parent)
            dataset.add_files(
                path=str(path),
                dataset_path=parent if parent != "." else None,
            )
        print(f"[clearml] adicionado: {rel}")

    dataset.upload()
    dataset.finalize()
    print(f"[clearml] dataset finalizado: {dataset.id}")
    return 0


def cmd_download() -> int:
    try:
        from clearml import Dataset
    except ImportError:
        print("[clearml] clearml indisponivel; download abortado.")
        return 1

    try:
        dataset = Dataset.get(
            dataset_name=DATASET_NAME,
            dataset_project=DATASET_PROJECT,
            only_completed=True,
            only_published=False,
        )
    except Exception as exc:  # noqa: BLE001 - servidor/credenciais
        print(f"[clearml] falha ao obter o dataset: {exc}")
        return 1

    # Baixa para um diretorio temporario e copia apenas os artefatos
    # rastreados para os caminhos do projeto (preservando a estrutura).
    # Nao usamos `get_mutable_local_copy(PROJECT_ROOT)` porque ele apagaria
    # o projeto inteiro (incluindo .dvc/cache e .git).
    with tempfile.TemporaryDirectory() as tmp:
        local_copy = Path(
            dataset.get_mutable_local_copy(target_folder=tmp, overwrite=True)
        )
        for path in ARTIFACTS:
            rel = _relative(path)
            source = local_copy / rel
            if not source.exists():
                print(f"[clearml] aviso: {rel} ausente no dataset; pulando.")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                if path.exists():
                    shutil.rmtree(path)
                shutil.copytree(source, path)
            else:
                shutil.copy2(source, path)
            print(f"[clearml] baixado: {rel}")

    print("[clearml] download concluido.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sincroniza artefatos DVC com o Dataset do ClearML."
    )
    parser.add_argument(
        "action",
        choices=("upload", "download"),
        help="upload: sobe artefatos locais | download: baixa do ClearML",
    )
    args = parser.parse_args()

    code = cmd_upload() if args.action == "upload" else cmd_download()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
