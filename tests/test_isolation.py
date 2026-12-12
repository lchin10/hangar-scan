"""Rule 07/08 guard: autonomy code must never see the object STL or simulator truth."""
import ast
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"
FORBIDDEN_MODULES = {"sim", "eval", "run", "replay", "app"}
ALLOWED_MESH = "Hangar_model.stl"


def pipeline_files():
    return sorted(PIPELINE.rglob("*.py"))


def test_pipeline_never_imports_truth_side():
    for path in pipeline_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN_MODULES, f"{path.name} imports {name}"


def test_pipeline_names_no_mesh_but_hangar():
    for path in pipeline_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and ".stl" in node.value.lower():
                assert node.value.endswith(ALLOWED_MESH), f"{path.name} names mesh {node.value!r}"
