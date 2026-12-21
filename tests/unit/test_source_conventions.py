"""Guard the shared documentation conventions of the scientific modules."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_scientific_module_documentation():
    """Each scientific module explains its purpose, approach and processing stages."""
    paths = sorted((ROOT / "src" / "esc").rglob("*.py"))
    modules = [path for path in paths if path.name != "__init__.py"]
    assert modules
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        description = ast.get_docstring(tree) or ""
        for section in ("Problem\n-------", "Approach\n--------", "Workflow\n--------"):
            assert section in description, (path, section)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                assert ast.get_docstring(node), (path, node.name)
                assert node.returns is not None, (path, node.name)


def test_presentation_module_documentation():
    """Presentation modules use short descriptions instead of scientific duplication."""
    for path in sorted((ROOT / "app").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert ast.get_docstring(tree), path
