"""마이그레이션 스크립트를 생성하는 스크립트."""

from __future__ import annotations

import json
import pkgutil
from pathlib import Path

import click

from langchain_cli.namespaces.migrate.generate.generic import (
    generate_simplified_migrations,
)
from langchain_cli.namespaces.migrate.generate.grit import (
    dump_migrations_as_grit,
)
from langchain_cli.namespaces.migrate.generate.partner import (
    get_migrations_for_partner_package,
)


@click.group()
def cli() -> None:
    """마이그레이션 스크립트 관리."""


@cli.command()
@click.option(
    "--pkg1",
    default="langchain",
)
@click.option(
    "--pkg2",
    default="langchain_community",
)
@click.option(
    "--output",
    default=None,
    help="마이그레이션 스크립트의 출력 파일.",
)
@click.option(
    "--filter-by-all/--no-filter-by-all",
    default=True,
    help="마이그레이션 스크립트의 출력 파일.",
)
@click.option(
    "--format",
    "format_",
    type=click.Choice(["json", "grit"], case_sensitive=False),
    default="json",
    help="마이그레이션 스크립트의 출력 형식 (json 또는 grit).",
)
def generic(
    pkg1: str,
    pkg2: str,
    output: str | None,
    filter_by_all: bool,  # noqa: FBT001
    format_: str,
) -> None:
    """마이그레이션 스크립트 생성."""
    click.echo("마이그레이션 스크립트가 생성되었습니다.")
    migrations = generate_simplified_migrations(pkg1, pkg2, filter_by_all=filter_by_all)

    if output is not None:
        name = output.removesuffix(".json").removesuffix(".grit")
    else:
        name = f"{pkg1}_to_{pkg2}"

    if output is None:
        output = f"{name}.json" if format_ == "json" else f"{name}.grit"

    if format_ == "json":
        dumped = json.dumps(migrations, indent=2, sort_keys=True)
    else:
        dumped = dump_migrations_as_grit(name, migrations)

    Path(output).write_text(dumped, encoding="utf-8")


def handle_partner(pkg: str, output: str | None = None) -> None:
    """파트너 패키지 마이그레이션 처리."""
    migrations = get_migrations_for_partner_package(pkg)
    # Python 3.9+ 에서 실행
    name = pkg.removeprefix("langchain_")
    data = dump_migrations_as_grit(name, migrations)
    output_name = f"{name}.grit" if output is None else output
    if migrations:
        Path(output_name).write_text(data, encoding="utf-8")
        click.secho(f"LangChain 마이그레이션 스크립트가 {output_name}에 저장되었습니다.")
    else:
        click.secho(f"{pkg}에 대한 마이그레이션을 찾을 수 없습니다.", fg="yellow")


@cli.command()
@click.argument("pkg")
@click.option("--output", default=None, help="마이그레이션 스크립트의 출력 파일.")
def partner(pkg: str, output: str) -> None:
    """LangChain 모듈용 마이그레이션 스크립트 생성."""
    click.echo("LangChain용 마이그레이션 스크립트가 생성되었습니다.")
    handle_partner(pkg, output)


@cli.command()
@click.argument("json_file")
def json_to_grit(json_file: str) -> None:
    """이전 JSON 마이그레이션 파일에서 Grit 마이그레이션 생성."""
    file = Path(json_file)
    with file.open() as f:
        migrations = json.load(f)
    name = file.stem
    data = dump_migrations_as_grit(name, migrations)
    output_name = f"{name}.grit"
    Path(output_name).write_text(data, encoding="utf-8")
    click.secho(f"GritQL 마이그레이션 스크립트가 {output_name}에 저장되었습니다.")


@cli.command()
def all_installed_partner_pkgs() -> None:
    """모든 LangChain 모듈용 마이그레이션 스크립트 생성."""
    # 모든 파트너 패키지용 마이그레이션을 생성합니다.
    # "langchain_<partner_name>"으로 정의됩니다.
    # 먼저 환경에 설치된 패키지를 확인한 다음
    # 해당 패키지용 마이그레이션을 생성합니다.
    langchain_pkgs = [
        name
        for _, name, _ in pkgutil.iter_modules()
        if name.startswith("langchain_")
        and name not in {"langchain_core", "langchain_cli", "langchain_community"}
    ]
    for pkg in langchain_pkgs:
        handle_partner(pkg)


if __name__ == "__main__":
    cli()
