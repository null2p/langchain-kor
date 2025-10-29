"""마이그레이션 생성 유틸리티."""

import ast
import inspect
import os
import pathlib
from pathlib import Path
from types import ModuleType

from typing_extensions import override

HERE = Path(__file__).parent
# Should bring us to [root]/src
PKGS_ROOT = HERE.parent.parent.parent.parent.parent

LANGCHAIN_PKG = PKGS_ROOT / "langchain"
COMMUNITY_PKG = PKGS_ROOT / "community"
PARTNER_PKGS = PKGS_ROOT / "partners"


class ImportExtractor(ast.NodeVisitor):
    """Import 추출기."""

    def __init__(self, *, from_package: str | None = None) -> None:
        """주어진 코드에서 모든 import를 추출하며, 선택적으로 패키지별로 필터링합니다."""
        self.imports: list[tuple[str, str]] = []
        self.package = from_package

    @override
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and (
            self.package is None or str(node.module).startswith(self.package)
        ):
            for alias in node.names:
                self.imports.append((node.module, alias.name))
        self.generic_visit(node)


def _get_class_names(code: str) -> list[str]:
    """Extract class names from a code string."""
    # Parse the content of the file into an AST
    tree = ast.parse(code)

    # Initialize a list to hold all class names
    class_names = []

    # Define a node visitor class to collect class names
    class ClassVisitor(ast.NodeVisitor):
        @override
        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            class_names.append(node.name)
            self.generic_visit(node)

    # Create an instance of the visitor and visit the AST
    visitor = ClassVisitor()
    visitor.visit(tree)
    return class_names


def is_subclass(class_obj: type, classes_: list[type]) -> bool:
    """주어진 클래스 객체가 리스트의 클래스 중 하나의 하위 클래스인지 확인합니다.

    Args:
        class_obj: 확인할 클래스.
        classes_: 확인할 클래스의 리스트.

    Returns:
        `class_obj`가 `classes_`의 클래스 중 하나의 하위 클래스이면 `True`, 아니면 `False`.
    """
    return any(
        issubclass(class_obj, kls)
        for kls in classes_
        if inspect.isclass(class_obj) and inspect.isclass(kls)
    )


def find_subclasses_in_module(module: ModuleType, classes_: list[type]) -> list[str]:
    """클래스 중 하나를 상속받는 모듈의 모든 클래스를 찾습니다.

    Args:
        module: 검사할 모듈.
        classes_: 확인할 클래스의 리스트.

    Returns:
        `classes_`의 클래스 중 하나의 하위 클래스인 클래스 이름의 리스트.
    """
    subclasses = []
    # Iterate over all attributes of the module that are classes
    for _name, obj in inspect.getmembers(module, inspect.isclass):
        if is_subclass(obj, classes_):
            subclasses.append(obj.__name__)
    return subclasses


def _get_all_classnames_from_file(file: Path, pkg: str) -> list[tuple[str, str]]:
    """Extract all class names from a file."""
    code = Path(file).read_text(encoding="utf-8")
    module_name = _get_current_module(file, pkg)
    class_names = _get_class_names(code)

    return [(module_name, class_name) for class_name in class_names]


def identify_all_imports_in_file(
    file: str,
    *,
    from_package: str | None = None,
) -> list[tuple[str, str]]:
    """주어진 파일의 모든 import를 식별합니다.

    Args:
        file: 분석할 파일.
        from_package: 제공된 경우, 이 패키지의 import만 반환합니다.

    Returns:
        파일에서 찾은 import를 나타내는 `(module, name)` 튜플의 리스트.
    """
    code = Path(file).read_text(encoding="utf-8")
    return find_imports_from_package(code, from_package=from_package)


def identify_pkg_source(pkg_root: str) -> pathlib.Path:
    """패키지의 소스를 식별합니다.

    Args:
        pkg_root: 패키지의 루트. 소스 + 테스트, 그리고 pyproject.toml, 락 파일 등을
            포함합니다.

    Returns:
        패키지의 소스 코드 경로를 반환합니다.

    Raises:
        ValueError: 패키지 루트에 `'langchain_'`로 시작하는 디렉토리가 정확히
            하나가 아닌 경우.
    """
    dirs = [d for d in Path(pkg_root).iterdir() if d.is_dir()]
    matching_dirs = [d for d in dirs if d.name.startswith("langchain_")]
    if len(matching_dirs) != 1:
        msg = "There should be only one langchain package."
        raise ValueError(msg)
    return matching_dirs[0]


def list_classes_by_package(pkg_root: str) -> list[tuple[str, str]]:
    """패키지의 모든 클래스를 나열합니다.

    Args:
        pkg_root: 패키지의 루트.

    Returns:
        테스트 파일을 제외하고 패키지에서 찾은 모든 클래스를 나타내는
        `(module, class_name)` 튜플의 리스트.
    """
    module_classes = []
    pkg_source = identify_pkg_source(pkg_root)
    files = list(pkg_source.rglob("*.py"))

    for file in files:
        rel_path = os.path.relpath(file, pkg_root)
        if rel_path.startswith("tests"):
            continue
        module_classes.extend(_get_all_classnames_from_file(file, pkg_root))
    return module_classes


def list_init_imports_by_package(pkg_root: str) -> list[tuple[str, str]]:
    """모듈별로 패키지에서 import되고 있는 모든 것을 나열합니다.

    Args:
        pkg_root: 패키지의 루트.

    Returns:
        `__init__.py` 파일에서 찾은 import를 나타내는 `(module, name)` 튜플의 리스트.
    """
    imports = []
    pkg_source = identify_pkg_source(pkg_root)
    # Scan all the files in the package
    files = list(Path(pkg_source).rglob("*.py"))

    for file in files:
        if file.name != "__init__.py":
            continue
        import_in_file = identify_all_imports_in_file(str(file))
        module_name = _get_current_module(file, pkg_root)
        imports.extend([(module_name, item) for _, item in import_in_file])
    return imports


def find_imports_from_package(
    code: str,
    *,
    from_package: str | None = None,
) -> list[tuple[str, str]]:
    """코드에서 import를 찾습니다.

    Args:
        code: 분석할 코드.
        from_package: 제공된 경우, 이 패키지의 import만 반환합니다.

    Returns:
        찾은 import를 나타내는 `(module, name)` 튜플의 리스트.
    """
    # Parse the code into an AST
    tree = ast.parse(code)
    # Create an instance of the visitor
    extractor = ImportExtractor(from_package=from_package)
    # Use the visitor to update the imports list
    extractor.visit(tree)
    return extractor.imports


def _get_current_module(path: Path, pkg_root: str) -> str:
    """Convert a path to a module name."""
    relative_path = path.relative_to(pkg_root).with_suffix("")
    posix_path = relative_path.as_posix()
    norm_path = os.path.normpath(str(posix_path))
    fully_qualified_module = norm_path.replace("/", ".")
    # Strip __init__ if present
    if fully_qualified_module.endswith(".__init__"):
        return fully_qualified_module[:-9]
    return fully_qualified_module
