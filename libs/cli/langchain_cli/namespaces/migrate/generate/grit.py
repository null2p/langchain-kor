"""Grit 파일로 마이그레이션."""


def split_package(package: str) -> tuple[str, str]:
    """패키지 이름을 포함하는 패키지와 최종 이름으로 분할합니다.

    Args:
        package: 전체 패키지 이름.

    Returns:
        `(containing_package, final_name)`의 튜플.
    """
    parts = package.split(".")
    return ".".join(parts[:-1]), parts[-1]


def dump_migrations_as_grit(name: str, migration_pairs: list[tuple[str, str]]) -> str:
    """마이그레이션 쌍을 Grit 파일로 덤프합니다.

    Args:
        name: 마이그레이션의 이름.
        migration_pairs: `(from_module, to_module)` 튜플의 리스트.

    Returns:
        문자열로 된 Grit 파일.
    """
    remapped = ",\n".join(
        [
            f"""
            [
                `{split_package(from_module)[0]}`,
                `{split_package(from_module)[1]}`,
                `{split_package(to_module)[0]}`,
                `{split_package(to_module)[1]}`
            ]
            """
            for from_module, to_module in migration_pairs
        ],
    )
    pattern_name = f"langchain_migrate_{name}"
    return f"""
language python

// This migration is generated automatically - do not manually edit this file
pattern {pattern_name}() {{
  find_replace_imports(list=[
{remapped}
  ])
}}

// Add this for invoking directly
{pattern_name}()
"""
