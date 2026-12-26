import tomllib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def _project():
    return tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))


def test_pyproject_exposes_mcp_script_and_packages():
    config = _project()
    assert config["project"]["scripts"]["stratum-mcp"] == "stratum.mcp_server:main"
    assert config["project"]["scripts"]["stratum"] == "stratum.cli:main"
    packages = set(config["tool"]["setuptools"]["packages"])
    assert {"stratum", "stratum.data", "stratum.ml", "stratum.ml.statistical", "stratum.tools"} <= packages
    assert config["tool"]["setuptools"]["py-modules"] == ["MLProj"]
    assert config["tool"]["setuptools"]["data-files"] == {
        "share/stratum/skills/stratum-ml-workflow": [
            "skills/stratum-ml-workflow/SKILL.md"
        ]
    }


def test_built_wheel_contains_agent_skill(tmp_path):
    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    # Build what git holds: setuptools would reuse stale code from a local build/ folder.
    repository = Path(__file__).resolve().parents[1]
    project_root = tmp_path / "source"
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], cwd=repository, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    for name in listed:
        if (repository / name).is_file():
            (project_root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repository / name, project_root / name)
    build_python = next(
        (
            candidate
            for candidate in dict.fromkeys(
                [sys.executable, shutil.which("python3"), shutil.which("python")]
            )
            if candidate
            and subprocess.run(
                [candidate, "-c", "import pip, setuptools"],
                capture_output=True,
                text=True,
            ).returncode == 0
        ),
        None,
    )
    assert build_python is not None, "Wheel verification requires pip and setuptools."
    completed = subprocess.run(
        [
            build_python, "-m", "pip", "wheel", "--no-deps",
            "--no-build-isolation", "--wheel-dir", str(wheel_dir), ".",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    wheel_path = next(wheel_dir.glob("*.whl"))
    skill_member = (
        "share/stratum/skills/stratum-ml-workflow/SKILL.md"
    )
    with zipfile.ZipFile(wheel_path) as wheel:
        assert any(name.endswith(skill_member) for name in wheel.namelist())


def test_skill_cli_reports_existing_source_skill():
    from stratum.cli import _execute, _parser

    result = _execute(_parser().parse_args(["skill"]))
    assert Path(result["skill_path"]).is_file()


def test_skill_cli_finds_installed_share_resource(tmp_path, monkeypatch):
    import stratum.cli as cli

    source_skill = (
        Path(__file__).resolve().parents[1]
        / "skills/stratum-ml-workflow/SKILL.md"
    )
    data_prefix = tmp_path / "prefix"
    installed_skill = (
        data_prefix / "share/stratum/skills/stratum-ml-workflow/SKILL.md"
    )
    installed_skill.parent.mkdir(parents=True)
    shutil.copyfile(source_skill, installed_skill)
    monkeypatch.setattr(
        cli, "__file__", str(tmp_path / "site-packages/stratum/cli.py")
    )
    monkeypatch.setattr(cli.sysconfig, "get_path", lambda name: str(data_prefix))

    result = cli._execute(cli._parser().parse_args(["skill"]))

    assert Path(result["skill_path"]) == installed_skill


def test_pyproject_has_test_and_llm_extras():
    config = _project()
    extras = config["project"]["optional-dependencies"]
    assert "pytest>=8.0" in extras["test"]
    assert any(dep.startswith("openai") for dep in extras["llm-openai"])
    assert any(dep.startswith("anthropic") for dep in extras["llm-anthropic"])
    assert "mcp>=1.27,<2" in extras["stratum"]
    assert "imbalanced-learn>=0.14.1" in extras["smote"]
    assert "catboost>=1.2.10" not in config["project"]["dependencies"]
    assert extras["otlp-http"] == ["opentelemetry-exporter-otlp-proto-http>=1.27,<2"]
    assert extras["otlp-grpc"] == ["opentelemetry-exporter-otlp-proto-grpc>=1.27,<2"]
    assert not any("opentelemetry-exporter" in dep for dep in config["project"]["dependencies"])


def test_core_registry_import_does_not_require_optional_model_or_viz_packages():
    code = r'''import importlib.abc
import sys
blocked = {"catboost", "lightgbm", "xgboost", "matplotlib", "shap", "seaborn", "dtreeviz"}
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, BlockOptional())
import stratum.ml
from stratum.ml.registry import create_model
create_model("random_forest", "classification")
'''
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_old_import_name_still_loads_saved_models_and_scripts():
    code = r'''import pickle
model = pickle.loads(b"cMLProj.base_model\nDummyEncoder\n.")
from MLProj import train
from MLProj.statistical.logreg import LogRegModel
import stratum.ml
assert model is stratum.ml.DummyEncoder and train is stratum.ml.train
'''
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_pytest_can_import_root_package_from_repo():
    config = _project()
    assert config["tool"]["pytest"]["ini_options"]["pythonpath"] == ["."]
