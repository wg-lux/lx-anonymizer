import ast
import re
import tomllib
from pathlib import Path
from typing import TypedDict, cast

from packaging.requirements import Requirement

ProjectTable = TypedDict(
    "ProjectTable",
    {
        "dependencies": list[str],
        "optional-dependencies": dict[str, list[str]],
    },
)


class MaturinTable(TypedDict):
    exclude: list[str]
    include: list[str]
    features: list[str]


class ToolTable(TypedDict):
    maturin: MaturinTable


class PyprojectTable(TypedDict):
    project: ProjectTable
    tool: ToolTable


def _dependency_name(dependency: str) -> str:
    match = re.match(r"^\s*([A-Za-z0-9_.-]+)", dependency)
    assert match is not None
    return match.group(1).lower().replace("_", "-")


def _pyproject() -> PyprojectTable:
    return cast(PyprojectTable, tomllib.loads(Path("pyproject.toml").read_text()))


def test_maturin_excludes_local_artifacts() -> None:
    maturin = _pyproject()["tool"]["maturin"]
    exclude = set(maturin["exclude"])

    expected_patterns = {
        ".gitignore",
        "**/__pycache__/**/*",
        "**/*.py[cod]",
        "lx_anonymizer/.gitignore",
        "lx_anonymizer/**/*.bak",
        "lx_anonymizer/generated_reports/**/*",
        "lx_anonymizer/test_images/**/*",
        "lx_anonymizer/unused_scripts/**/*",
        "study_data/**/*",
        "study-data/**/*",
    }

    assert expected_patterns <= exclude


def test_frame_cleaner_keeps_video_mixin_wired() -> None:
    source = Path("lx_anonymizer/frame_cleaner/cleaner.py").read_text()
    tree = ast.parse(source)

    imports_video_mixin = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "lx_anonymizer.frame_cleaner.video"
        and any(alias.name == "FrameCleanerVideoMixin" for alias in node.names)
        for node in tree.body
    )
    assert imports_video_mixin

    frame_cleaner_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "FrameCleaner"
    )
    assert any(
        isinstance(base, ast.Name) and base.id == "FrameCleanerVideoMixin"
        for base in frame_cleaner_class.bases
    )


def test_report_v2_requires_candidate_shared_contract() -> None:
    dependency = next(
        Requirement(value)
        for value in _pyproject()["project"]["dependencies"]
        if _dependency_name(value) == "lx-dtypes"
    )
    assert "0.5.3" not in dependency.specifier


def test_maturin_ships_native_stub_and_builds_extension_module() -> None:
    maturin = _pyproject()["tool"]["maturin"]
    assert "lx_anonymizer/_lx_anonymizer_native.pyi" in maturin["include"]
    # Only maturin enables extension-module, so cargo test and stub_gen can
    # link libpython.
    assert not list(Path("rust").rglob("pyproject.toml"))
    assert maturin["features"] == ["extension-module"]
    assert Path("lx_anonymizer/_lx_anonymizer_native.pyi").is_file()


def test_model_hardware_and_training_extras_are_separate() -> None:
    project = _pyproject()["project"]
    extras = {
        group: {_dependency_name(requirement) for requirement in requirements}
        for group, requirements in project["optional-dependencies"].items()
    }
    assert {
        "torch",
        "torchvision",
        "transformers",
        "rapidocr",
        "onnxruntime",
    } <= extras["cpu"]
    assert {
        "torch",
        "torchvision",
        "transformers",
        "rapidocr",
        "onnxruntime-gpu",
    } <= extras["gpu"]
    assert "onnxruntime" not in extras["gpu"]
    assert "onnxruntime-gpu" not in extras["cpu"]
    assert {"ultralytics", "onnx"} <= extras["training"]


class CargoDependency(TypedDict):
    optional: bool


CargoBinary = TypedDict("CargoBinary", {"name": str, "required-features": list[str]})


class CargoManifest(TypedDict):
    dependencies: dict[str, CargoDependency]
    features: dict[str, list[str]]
    bin: list[CargoBinary]


def test_native_stub_generator_is_a_separate_cargo_feature() -> None:
    cargo = cast(CargoManifest, tomllib.loads(Path("Cargo.toml").read_text()))
    assert cargo["dependencies"]["pyo3-stub-gen"]["optional"] is True
    assert cargo["features"]["stub-gen"] == ["dep:pyo3-stub-gen"]
    assert any(
        binary["name"] == "stub_gen" and binary["required-features"] == ["stub-gen"]
        for binary in cargo["bin"]
    )


def test_native_extension_has_one_python_import_site() -> None:
    imports = [
        path
        for path in Path("lx_anonymizer").rglob("*.py")
        if "_lx_anonymizer_native" in (source := path.read_text())
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and "_lx_anonymizer_native" in ast.unparse(node)
    ]
    assert imports == [Path("lx_anonymizer/_native.py")]
