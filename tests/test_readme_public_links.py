from src.config.paths import PROJECT_ROOT

CLEARML_PROJECT_URL = "https://app.clear.ml/projects/281fffcbf0a647919daab67ba8ac78c5"


def test_readme_does_not_use_local_file_links():
    content = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "file:///" not in content


def test_readme_exposes_public_clearml_links():
    content = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert CLEARML_PROJECT_URL in content
    assert f"{CLEARML_PROJECT_URL}/models" in content
