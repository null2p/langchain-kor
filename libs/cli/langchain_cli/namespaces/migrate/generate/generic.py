"""langchain에서 langchain-community 또는 core 패키지로의 마이그레이션을 생성합니다."""

import importlib
import inspect
import pkgutil
from types import ModuleType


def generate_raw_migrations(
    from_package: str,
    to_package: str,
    filter_by_all: bool = False,  # noqa: FBT001, FBT002
) -> list[tuple[str, str]]:
    """`langchain` 패키지를 스캔하고 모든 모듈에 대한 마이그레이션을 생성합니다.

    Args:
        from_package: 마이그레이션할 원본 패키지.
        to_package: 마이그레이션할 대상 패키지.
        filter_by_all: `__all__`에 있는 항목만 고려할지 여부.

    Returns:
        원본 import 경로와 새로운 import 경로를 포함하는 튜플의 리스트.
    """
    package = importlib.import_module(from_package)

    items = []
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        package.__path__,
        package.__name__ + ".",
    ):
        try:
            module = importlib.import_module(modname)
        except ModuleNotFoundError:
            continue

        # Check if the module is an __init__ file and evaluate __all__
        try:
            has_all = hasattr(module, "__all__")
        except ImportError:
            has_all = False

        if has_all:
            all_objects = module.__all__
            for name in all_objects:
                # Attempt to fetch each object declared in __all__
                try:
                    obj = getattr(module, name, None)
                except ImportError:
                    continue
                if (
                    obj
                    and (inspect.isclass(obj) or inspect.isfunction(obj))
                    and obj.__module__.startswith(to_package)
                ):
                    items.append(
                        (f"{modname}.{name}", f"{obj.__module__}.{obj.__name__}"),
                    )

        if not filter_by_all:
            # Iterate over all members of the module
            for name, obj in inspect.getmembers(module):
                # Check if it's a class or function
                # Check if the module name of the obj starts with
                # 'langchain_community'
                if inspect.isclass(obj) or (
                    inspect.isfunction(obj) and obj.__module__.startswith(to_package)
                ):
                    items.append(
                        (f"{modname}.{name}", f"{obj.__module__}.{obj.__name__}"),
                    )

    return items


def generate_top_level_imports(pkg: str) -> list[tuple[str, str]]:
    """langchain_community의 모든 최상위 모듈을 살펴봅니다.

    각 `__init__` 파일에서 모든 것을 import하려고 시도합니다. 예를 들어,

    langchain_community/
        chat_models/
            __init__.py # <-- 여기서 모든 것을 import
        llm/
            __init__.py # <-- 여기서 모든 것을 import

    모든 import를 수집하고, 찾을 수 있는 클래스/함수를 import합니다.
    2-튜플의 리스트를 반환합니다.

    각 튜플은 클래스/함수의 정규화된 경로를 포함하며, 이는 해당 로직이
    정의된 위치를 나타냅니다.
    (예: `langchain_community.chat_models.xyz_implementation.ver2.XYZ`)
    그리고 두 번째 튜플은 최상위 네임스페이스에서 import하는 경로를 포함합니다.
    (예: `langchain_community.chat_models.XYZ`)

    Args:
        pkg: 스캔할 패키지.

    Returns:
        정규화된 경로와 최상위 import 경로를 포함하는 튜플의 리스트.
    """
    package = importlib.import_module(pkg)

    items = []

    # Function to handle importing from modules
    def handle_module(module: ModuleType, module_name: str) -> None:
        if hasattr(module, "__all__"):
            all_objects = module.__all__
            for name in all_objects:
                # Attempt to fetch each object declared in __all__
                obj = getattr(module, name, None)
                if obj and (inspect.isclass(obj) or inspect.isfunction(obj)):
                    # Capture the fully qualified name of the object
                    original_module = obj.__module__
                    original_name = obj.__name__
                    # Form the new import path from the top-level namespace
                    top_level_import = f"{module_name}.{name}"
                    # Append the tuple with original and top-level paths
                    items.append(
                        (f"{original_module}.{original_name}", top_level_import),
                    )

    # Handle the package itself (root level)
    handle_module(package, pkg)

    # Only iterate through top-level modules/packages
    for _finder, modname, ispkg in pkgutil.iter_modules(
        package.__path__,
        package.__name__ + ".",
    ):
        if ispkg:
            try:
                module = importlib.import_module(modname)
                handle_module(module, modname)
            except ModuleNotFoundError:
                continue

    return items


def generate_simplified_migrations(
    from_package: str,
    to_package: str,
    filter_by_all: bool = True,  # noqa: FBT001, FBT002
) -> list[tuple[str, str]]:
    """모든 원시 마이그레이션을 가져와서 가능한 경우 단순화합니다.

    Args:
        from_package: 마이그레이션할 원본 패키지.
        to_package: 마이그레이션할 대상 패키지.
        filter_by_all: `__all__`에 있는 항목만 고려할지 여부.

    Returns:
        원본 import 경로와 단순화된 import 경로를 포함하는 튜플의 리스트.
    """
    raw_migrations = generate_raw_migrations(
        from_package,
        to_package,
        filter_by_all=filter_by_all,
    )
    top_level_simplifications = generate_top_level_imports(to_package)
    top_level_dict = dict(top_level_simplifications)
    simple_migrations = []
    for migration in raw_migrations:
        original, new = migration
        replacement = top_level_dict.get(new, new)
        simple_migrations.append((original, replacement))

    # Now let's deduplicate the list based on the original path (which is
    # the 1st element of the tuple)
    deduped_migrations = []
    seen = set()
    for migration in simple_migrations:
        original = migration[0]
        if original not in seen:
            deduped_migrations.append(migration)
            seen.add(original)

    return deduped_migrations
