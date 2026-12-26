import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyplanner import __version__, cli
from pyplanner.cli import EXIT_INVALID_INPUT, EXIT_NO_PLAN, EXIT_UNSOLVABLE, main
from pyplanner.schema import SCHEMA_VERSION
from tests.samples import DOMAIN, PROBLEM


@pytest.fixture
def task(tmp_path: Path) -> tuple[Path, Path]:
    domain = tmp_path / "domain.pddl"
    problem = tmp_path / "problem.pddl"
    domain.write_text(DOMAIN)
    problem.write_text(PROBLEM)
    return domain, problem


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_requires_a_command() -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_parse_prints_json(task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["parse", "--no-loc", str(task[0])]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["kind"] == "domain"
    assert "loc" not in document["actions"][0]


def test_parse_to_file_and_check_json(
    task: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    domain_json = tmp_path / "domain.json"
    problem_json = tmp_path / "problem.json"
    assert main(["parse", str(task[0]), "-o", str(domain_json)]) == 0
    assert main(["parse", str(task[1]), "-o", str(problem_json), "--compact"]) == 0
    assert main(["check", str(domain_json), str(problem_json)]) == 0
    out = capsys.readouterr().out
    assert "Dominio 'test': 3 predicados, 2 acciones, 2 constantes" in out
    assert "Problema 'test-1': 1 objetos, 2 hechos iniciales" in out


def test_invalid_input_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.pddl"
    bad.write_text("(define (domain d) (:requirements :open-world))")
    assert main(["parse", str(bad)]) == EXIT_INVALID_INPUT
    assert "no soportado ':open-world'" in capsys.readouterr().err


def test_malformed_json_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert main(["check", str(bad), str(bad)]) == EXIT_INVALID_INPUT
    assert "JSON mal formado" in capsys.readouterr().err


def test_missing_file_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["parse", str(tmp_path / "nada.pddl")]) == EXIT_INVALID_INPUT
    assert "error:" in capsys.readouterr().err


def test_solve_prints_ipc_plan(task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve", "-j", "1", str(task[0]), str(task[1])]) == 0
    captured = capsys.readouterr()
    assert captured.out.endswith("; cost = 2 (unit cost)\n")
    assert "(move home kitchen)" in captured.out
    assert "Núcleos: 1 → 1 búsqueda(s): bfws-tff-pref" in captured.err
    assert "Resultado: solved (bfws-tff-pref)" in captured.err


@pytest.mark.parametrize(
    ("cores", "expected"), [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (9, 7)]
)
def test_solve_selects_portfolio_by_cores(
    task: tuple[Path, Path], capsys: pytest.CaptureFixture[str], cores: int, expected: int
) -> None:
    assert main(["solve", "-j", str(cores), *map(str, task)]) == 0
    assert f"Núcleos: {cores} → {expected} búsqueda(s)" in capsys.readouterr().err


def test_default_cores_are_limited_by_the_machine(
    task: tuple[Path, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "available_cores", lambda: 2)
    assert main(["solve", *map(str, task)]) == 0
    assert "Núcleos: 2 → 2 búsqueda(s)" in capsys.readouterr().err


def test_asking_for_more_cores_than_available_warns(
    task: tuple[Path, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "available_cores", lambda: 1)
    assert main(["solve", "-j", "2", *map(str, task)]) == 0
    assert "aviso: se han pedido 2 núcleos, pero la máquina tiene 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-j", "0"], "≥ 1"),
        (["-j", "0", "-c", "gbfs-add"], "≥ 1"),
        (["-j", "1", "-c", "gbfs-add", "-c", "astar-hmax"], "2 configuraciones pero solo 1"),
    ],
)
def test_invalid_core_requests(
    task: tuple[Path, Path], capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    assert main(["solve", *args, *map(str, task)]) == EXIT_INVALID_INPUT
    assert message in capsys.readouterr().err


def test_solve_json_to_file_with_manual_portfolio(
    task: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "plan.json"
    args = ["-c", "astar-hmax", "-c", "gbfs-add", "-f", "json", "-o", str(out), "-q"]
    assert main(["solve", *args, *map(str, task)]) == 0
    assert capsys.readouterr().err == ""
    document = json.loads(out.read_text())
    assert document["kind"] == "plan" and document["cost"] == 2


def test_solve_overrides(task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve", "-c", "astar-hmax", "--batch-size", "4", *map(str, task)]) == 0
    assert "lotes" in capsys.readouterr().err


def test_solve_unsolvable(tmp_path: Path) -> None:
    from tests.tasks import TOKEN_DOMAIN, TOKEN_PROBLEM

    domain, problem = tmp_path / "d.pddl", tmp_path / "p.pddl"
    domain.write_text(TOKEN_DOMAIN)
    problem.write_text(TOKEN_PROBLEM)
    assert main(["solve", "-q", str(domain), str(problem)]) == EXIT_UNSOLVABLE


def test_solve_limit(task: tuple[Path, Path]) -> None:
    code = main(["solve", "-q", "-c", "astar-blind", "-t", "0.000000001", *map(str, task)])
    assert code == EXIT_NO_PLAN


def test_the_time_limit_counts_the_grounding(
    task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    # La instanciación no se interrumpe, pero cuenta: si agota el límite, no se busca.
    code = main(["solve", "-c", "astar-blind", "-t", "0.000000001", *map(str, task)])
    assert code == EXIT_NO_PLAN
    err = capsys.readouterr().err
    assert "Resultado: limit_reached\n" in err
    assert "el límite de tiempo se ha agotado al instanciar" in err


def test_the_same_seed_expands_the_same_nodes(tmp_path: Path) -> None:
    # En procesos distintos, con otro orden de los conjuntos de textos (PYTHONHASHSEED): la
    # búsqueda solo depende de la semilla.
    from tests.catalog import catalog_task

    found = catalog_task("hpdl+/drones", "p05")

    def statistics(hash_seed: str, seed: str) -> list[str]:
        environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
        command = [sys.executable, "-m", "pyplanner", "solve", "-c", "gbfs-goalcount-rnd"]
        command += ["--seed", seed, "-o", str(tmp_path / "plan"), str(found.domain)]
        output = subprocess.run(
            [*command, str(found.problem)], capture_output=True, text=True, env=environment
        )
        assert output.returncode == 0, output.stderr
        lines = output.stderr.splitlines()
        return [line for line in lines if line.startswith(("Semilla", "Expandidos"))]

    first = statistics("1", "5")
    assert first[0] == "Semilla: 5"
    assert statistics("2", "5")[1].split(", tiempo")[0] == first[1].split(", tiempo")[0]


def test_a_negative_separation_is_an_error(task: tuple[Path, Path]) -> None:
    assert main(["solve", "-q", "--separation", "-1", *map(str, task)]) == EXIT_INVALID_INPUT


def test_configs_lists_presets(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["configs"]) == 0
    out = capsys.readouterr().out
    assert "bfws-tff-pref" in out and "[núcleos 1,2,3,4,5,6,7]" in out
    assert "exploración type-based" in out
    assert "astar-hmax" in out and "óptima" in out
    assert "1: bfws-tff-pref" in out
    assert "Portfolios de las tareas jerárquicas (HPDL):" in out
    assert "5: gbfs-tff-pref-tb, gbfs-goalcount-rnd, gbfs-add, bfws-tff-pref, wastar-add-3" in out


@pytest.fixture
def hpdl_task(tmp_path: Path) -> tuple[Path, Path]:
    from tests.test_hpdl_loader import DOMAIN as HPDL_DOMAIN
    from tests.test_hpdl_loader import PROBLEM as HPDL_PROBLEM

    domain = tmp_path / "taller.hpdl"
    problem = tmp_path / "lunes.hpdl"
    domain.write_text(HPDL_DOMAIN, encoding="utf-8")
    problem.write_text(HPDL_PROBLEM, encoding="utf-8")
    return domain, problem


def test_parse_hpdl(hpdl_task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["parse", "--no-loc", str(hpdl_task[0])]) == 0
    document = json.loads(capsys.readouterr().out)
    assert (document["language"], document["version"]) == ("hpdl", SCHEMA_VERSION)
    assert [t["name"] for t in document["tasks"]] == ["fabricar", "fabricartodo"]


def test_check_hpdl(hpdl_task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", *map(str, hpdl_task)]) == 0
    out = capsys.readouterr().out
    assert "2 tareas compuestas con 5 métodos" in out
    assert "red objetivo con 1 tareas y 1 variables" in out


def test_solve_hpdl_with_maintain(
    hpdl_task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    # El Taller protege con :maintain lo que carga.
    assert main(["solve", "-q", "-j", "1", *map(str, hpdl_task)]) == 0
    assert "cargar P1 T1" in capsys.readouterr().out


def test_solve_hpdl_says_what_is_not_supported_yet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.test_htn_grounding import DOMAIN as OBRA
    from tests.test_htn_grounding import PROBLEM as LUNES

    # Una variable con tipo dentro de un not.
    domain = OBRA.replace(
        "(:method ya :precondition (en ?p ?b)",
        "(:method ya :precondition (and (en ?p ?b) (not (en ?q - pieza ?b)))",
    )
    assert domain != OBRA
    (tmp_path / "obra.hpdl").write_text(domain, encoding="utf-8")
    (tmp_path / "lunes.hpdl").write_text(LUNES, encoding="utf-8")
    code = main(["solve", "-q", str(tmp_path / "obra.hpdl"), str(tmp_path / "lunes.hpdl")])
    assert code == EXIT_INVALID_INPUT
    assert "todavía no se admite" in capsys.readouterr().err


@pytest.fixture
def obra_task(tmp_path: Path) -> tuple[Path, Path]:
    from tests.test_htn_grounding import DOMAIN as HPDL_DOMAIN
    from tests.test_htn_grounding import PROBLEM as HPDL_PROBLEM

    domain = tmp_path / "obra.hpdl"
    problem = tmp_path / "lunes.hpdl"
    domain.write_text(HPDL_DOMAIN, encoding="utf-8")
    problem.write_text(HPDL_PROBLEM, encoding="utf-8")
    return domain, problem


def test_solve_hpdl(obra_task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve", "-j", "1", *map(str, obra_task)]) == 0
    captured = capsys.readouterr()
    assert "1 búsqueda(s): gbfs-tff-pref-tb" in captured.err and "métodos" in captured.err
    lines = captured.out.splitlines()
    assert lines[0] == "==>" and "<==" in lines
    actions = [line for line in lines[1 : lines.index("<==")] if " -> " not in line]
    assert [line.split()[1:] for line in actions if not line.startswith("root")] == [
        ["montar", "V1", "A"],
        ["montar", "V1", "A"],
    ]
    assert any(line.startswith("root ") for line in lines)
    assert any(" -> colocar" not in line and " -> " in line for line in lines)
    assert lines[-1] == "; cost = 2 (unit cost)"


def test_solve_hpdl_json(obra_task: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    from pyplanner.schema import validate_document

    assert main(["solve", "-q", "-j", "1", "-f", "json", *map(str, obra_task)]) == 0
    document = json.loads(capsys.readouterr().out)
    validate_document(document)
    assert [step["name"] for step in document["steps"]] == ["montar", "montar"]
    decomposition = document["decomposition"]
    tasks = {task["id"]: task for task in decomposition["tasks"]}
    (root,) = decomposition["root"]
    assert tasks[root]["name"] == "todo" and tasks[root]["args"] == ["V1", "V1"]
    ids = {step["id"] for step in document["steps"]}
    children = {child for task in tasks.values() for child in task["subtasks"]}
    assert ids <= children
