"""Interfaz de línea de comandos de PyPlanner.

Subcomandos:

* ``parse FICHERO``: fase 1. Convierte un dominio o problema PDDL o HPDL (``.hpdl``) en JSON.
* ``check DOMINIO PROBLEMA``: fases 1 y 2. Comprueba que la tarea es válida y la resume.
  Acepta ficheros ``.pddl``, ``.hpdl`` y ``.json``.
* ``solve DOMINIO PROBLEMA``: busca un plan. Por defecto lanza el portfolio que corresponde
  a los núcleos indicados con ``-j`` (5, o menos si la máquina no los tiene); con ``-c`` se
  eligen las configuraciones a mano. El plan sale por la salida estándar (o a un fichero)
  y las estadísticas por la de error. Con una tarea HPDL, la búsqueda es jerárquica, con su
  propio portfolio, y el plan sale con su descomposición.
* ``configs``: lista las configuraciones predefinidas y los portfolios por núcleos.

Códigos de salida: 0 plan encontrado (o comando correcto), 2 entrada no válida, 3 se ha
demostrado que no hay plan, 4 no se ha encontrado plan (dentro de los límites, o con una
búsqueda que no puede demostrar que no lo haya).

**Memoria:** ``solve`` se pone a sí mismo un límite duro (``RLIMIT_DATA``, ver
:mod:`pyplanner.search.memory`) con la memoria total de ``-m`` antes del grounding, que es
donde una tarea demasiado grande puede agotar la de la máquina. Si se agota al instanciar,
termina con el código 4.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pyplanner import __version__
from pyplanner.errors import PDDLError
from pyplanner.frontend import read_domain, read_problem
from pyplanner.grounding.discrete import ABLATIONS, DiscreteTask
from pyplanner.grounding.htn_task import HTNTask
from pyplanner.grounding.temporal import TemporalTask
from pyplanner.heuristics import DEVICES
from pyplanner.hpdl.parser import parse_hpdl_file
from pyplanner.loader.ast import Inline, Network, TaskCall
from pyplanner.pddl import parse_file
from pyplanner.planner import PlanningResult, available_cores, default_memory_limit, solve
from pyplanner.search import (
    DEFAULT_CORES,
    HTN_PORTFOLIOS,
    PORTFOLIOS,
    PRESETS,
    ConfigError,
    SearchStatus,
    portfolio_for_cores,
)
from pyplanner.search.memory import hard_limit_mb, limit_process

#: Código de salida cuando la entrada no es válida.
EXIT_INVALID_INPUT = 2
#: Código de salida cuando se ha demostrado que la tarea no tiene solución.
EXIT_UNSOLVABLE = 3
#: Código de salida cuando no se ha encontrado plan (dentro de los límites, o sin poder
#: demostrar que no lo haya).
EXIT_NO_PLAN = 4


def build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de la CLI."""
    parser = argparse.ArgumentParser(prog="pyplanner", description="Planificador PDDL en Python")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    parse = commands.add_parser(
        "parse", help="convierte un fichero PDDL o HPDL (.hpdl) en JSON (fase 1)"
    )
    parse.add_argument("file", type=Path, help="dominio o problema PDDL o HPDL")
    parse.add_argument("-o", "--output", type=Path, help="fichero de salida (por defecto, stdout)")
    parse.add_argument(
        "--no-loc", action="store_true", help="no incluir las posiciones del PDDL en el JSON"
    )
    parse.add_argument("--compact", action="store_true", help="JSON en una sola línea")

    check = commands.add_parser("check", help="comprueba un dominio y un problema (fases 1 y 2)")
    check.add_argument("domain", type=Path, help="dominio (.pddl, .hpdl o .json)")
    check.add_argument("problem", type=Path, help="problema (.pddl, .hpdl o .json)")

    solve_cmd = commands.add_parser("solve", help="busca un plan")
    solve_cmd.add_argument("domain", type=Path, help="dominio (.pddl, .hpdl o .json)")
    solve_cmd.add_argument("problem", type=Path, help="problema (.pddl, .hpdl o .json)")
    solve_cmd.add_argument(
        "-c",
        "--config",
        action="append",
        choices=sorted(PRESETS),
        metavar="NOMBRE",
        help="configuración de búsqueda (repetible: varias forman un portfolio); por "
        "defecto se usa el portfolio de los núcleos disponibles, el clásico o el jerárquico "
        "(ver 'pyplanner configs')",
    )
    solve_cmd.add_argument(
        "-j",
        "--cores",
        type=int,
        help=f"núcleos a usar (por defecto {DEFAULT_CORES}, o los que tenga la máquina si son "
        "menos); determina qué búsquedas se lanzan",
    )
    solve_cmd.add_argument(
        "-t",
        "--time-limit",
        type=float,
        help="límite de tiempo en segundos, contando la instanciación: la búsqueda tiene lo "
        "que queda (la instanciación no se interrumpe: si lo agota, no se busca). Con "
        "preferencias, la búsqueda devuelve el mejor plan que encuentre en ese tiempo; por "
        "defecto, 60",
    )
    solve_cmd.add_argument(
        "-m",
        "--memory-limit",
        type=float,
        help="memoria total en MB para las búsquedas, repartida entre ellas (por defecto, el "
        "80%% de la disponible); también es el límite duro del grounding y de cada búsqueda",
    )
    solve_cmd.add_argument(
        "--delta",
        type=float,
        help="paso de tiempo de las tareas con procesos y eventos (PDDL+; por defecto, 1)",
    )
    solve_cmd.add_argument(
        "--separation",
        type=float,
        default=0.0,
        metavar="SEPARACION",
        help="en HPDL con tiempo sin efectos continuos, la separación entre los pasos que "
        "dependen uno de otro (por defecto, 0, como SIADEX; con 0.01, la de PDDL 2.1, y VAL "
        "acepta los planes). Con efectos continuos (HPDL+), siempre 0.01",
    )
    solve_cmd.add_argument(
        "--ablation",
        action="append",
        choices=ABLATIONS,
        default=[],
        help="solo para experimentos: apaga algo, para medir lo que aporta (repetible): waits "
        "(la espera mira las condiciones de todas las acciones, no solo de lo que alcanza la "
        "red), second-pass (sin la segunda pasada con la tarea ampliada) o projection (la "
        "heurística no suma lo que falta de las invariantes). Con procesos o eventos",
    )
    solve_cmd.add_argument(
        "--seed",
        type=int,
        help="semilla de las búsquedas con azar (desempate aleatorio, exploración por tipos, "
        "paseos aleatorios)",
    )
    solve_cmd.add_argument(
        "--improve",
        action="store_true",
        help="mejora el plan hasta el límite de tiempo (por defecto, 60): busca planes de menor "
        "coste o, con procesos y eventos, más cortos (con preferencias, siempre)",
    )
    solve_cmd.add_argument(
        "--python",
        action="store_true",
        help="ejecuta el código Python del dominio (HPDL), si lo tiene: es código arbitrario",
    )
    solve_cmd.add_argument("--batch-size", type=int, help="tamaño de lote de evaluación")
    solve_cmd.add_argument(
        "--device",
        choices=DEVICES,
        help="dónde se evalúa la heurística (por defecto auto: Numba si está instalado)",
    )
    solve_cmd.add_argument(
        "-o", "--output", type=Path, help="fichero del plan (por defecto, stdout)"
    )
    solve_cmd.add_argument(
        "-f", "--format", choices=("ipc", "json"), default="ipc", help="formato del plan"
    )
    solve_cmd.add_argument("-q", "--quiet", action="store_true", help="sin estadísticas")

    commands.add_parser("configs", help="lista las configuraciones de búsqueda predefinidas")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada de la CLI. Devuelve el código de salida."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "parse":
            return _parse(args)
        if args.command == "check":
            return _check(args)
        if args.command == "solve":
            return _solve(args)
        return _configs()
    except PDDLError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT


def _parse(args: argparse.Namespace) -> int:
    if args.file.suffix.lower() == ".hpdl":
        document = parse_hpdl_file(args.file, locations=not args.no_loc)
    else:
        document = parse_file(args.file, locations=not args.no_loc)
    text = json.dumps(document, ensure_ascii=False, indent=None if args.compact else 2)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


def _check(args: argparse.Namespace) -> int:
    domain = read_domain(args.domain)
    problem = read_problem(args.problem, domain)
    durative = (
        f", {len(domain.durative_actions)} acciones durativas" if domain.durative_actions else ""
    )
    derived = (
        f", {len(domain.derived)} reglas de {len(domain.derived_predicates)} predicados derivados"
        if domain.derived
        else ""
    )
    if domain.processes or domain.events:
        derived += f", {len(domain.processes)} procesos, {len(domain.events)} eventos"
    if domain.tasks:
        methods = sum(len(task.methods) for task in domain.tasks)
        derived += f", {len(domain.tasks)} tareas compuestas con {methods} métodos"
    timed = (
        f", {len(problem.timed_literals)} literales iniciales temporizados"
        if problem.timed_literals
        else ""
    )
    if problem.windows:
        timed += f", {len(problem.windows)} ventanas"
    print(
        f"Dominio '{domain.name}': {len(domain.predicates)} predicados, "
        f"{len(domain.actions)} acciones{durative}{derived}, {len(domain.constants)} constantes"
    )
    network = ""
    if problem.tasks_goal is not None:
        variables = f" y {len(problem.goal_variables)} variables" if problem.goal_variables else ""
        network = f", red objetivo con {_count_tasks(problem.tasks_goal)} tareas{variables}"
    print(
        f"Problema '{problem.name}': {len(problem.objects)} objetos, "
        f"{len(problem.init)} hechos iniciales{timed}{network}"
    )
    print(f"Requisitos: {' '.join(sorted(domain.requirements | problem.requirements))}")
    return 0


def _count_tasks(network: Network) -> int:
    """El número de tareas (compuestas o acciones) de una red de tareas HPDL."""
    if isinstance(network, TaskCall):
        return 1
    if isinstance(network, Inline):
        return 0
    return sum(_count_tasks(child) for child in network.children)


def _solve(args: argparse.Namespace) -> int:
    machine = available_cores()
    cores = args.cores if args.cores is not None else min(DEFAULT_CORES, machine)
    if cores < 1:
        raise ConfigError(f"el número de núcleos tiene que ser ≥ 1 (se ha pedido {cores})")
    total = args.memory_limit if args.memory_limit is not None else default_memory_limit()
    if total is not None:
        limit_process(hard_limit_mb(total))  # el grounding y lo que se busque en este proceso
    domain = read_domain(args.domain)
    problem = read_problem(args.problem, domain)
    if args.delta is not None and args.delta <= 0:
        raise ConfigError("--delta tiene que ser positivo")
    if args.separation < 0:
        raise ConfigError("--separation no puede ser negativa")
    if args.config:
        names = list(dict.fromkeys(args.config))  # sin repetidos, en orden
        if len(names) > cores:
            raise ConfigError(
                f"se han pedido {len(names)} configuraciones pero solo {cores} núcleos; "
                "sube --cores o quita configuraciones"
            )
        configs = [PRESETS[n] for n in names]
    else:
        hierarchical = domain.language == "hpdl" or problem.language == "hpdl"
        configs = list(portfolio_for_cores(cores, hierarchical))
    if not args.quiet:
        if cores > machine:
            print(
                f"aviso: se han pedido {cores} núcleos, pero la máquina tiene {machine}",
                file=sys.stderr,
            )
        searches = ", ".join(c.name for c in configs)
        print(f"Núcleos: {cores} → {len(configs)} búsqueda(s): {searches}", file=sys.stderr)
    overrides = {
        key: value
        for key, value in (("batch_size", args.batch_size), ("device", args.device))
        if value is not None
    }
    if overrides:
        configs = [c.with_changes(**overrides) for c in configs]

    try:
        result = solve(
            domain,
            problem,
            configs,
            time_limit=args.time_limit,
            memory_limit=args.memory_limit,
            delta=args.delta,
            python=args.python,
            improve=args.improve,
            separation=args.separation,
            ablation=args.ablation,
            seed=args.seed,
        )
    except MemoryError:
        limit = "" if total is None else f" ({total:.0f} MB)"
        print(f"error: se ha agotado la memoria permitida{limit} al instanciar la tarea",
              file=sys.stderr)  # fmt: skip
        return EXIT_NO_PLAN
    if not args.quiet:
        _report(result)

    if result.plan is not None:
        text = result.plan.to_json() + "\n" if args.format == "json" else result.plan.to_ipc()
        if args.output is None:
            sys.stdout.write(text)
        else:
            args.output.write_text(text, encoding="utf-8")
        return 0
    if result.status is SearchStatus.UNSOLVABLE:
        return EXIT_UNSOLVABLE
    return EXIT_NO_PLAN


def _report(result: PlanningResult) -> None:
    task, search = result.task, result.search
    stats = search.statistics

    def err(line: str) -> None:
        print(line, file=sys.stderr)

    variables = f", {len(task.variables)} variables numéricas" if task.variables else ""
    if isinstance(task, TemporalTask) and not isinstance(task, HTNTask):
        actions = (
            f"{len(task.durative)} acciones durativas "
            f"({len(task.actions)} acciones de inicio, fin o instantáneas)"
        )
    elif isinstance(task, DiscreteTask):
        actions = (
            f"{len(task.actions) - 1} acciones, {len(task.processes)} procesos y "
            f"{len(task.events)} eventos, δ = {task.delta:g}"
        )
    elif isinstance(task, HTNTask):
        primitive = sum(1 for action in task.actions if task.is_step(action))
        actions = (
            f"{primitive} acciones, {len(task.instances)} métodos y {len(task.inlines)} "
            f"inlines instanciados"
        )
        if isinstance(task, TemporalTask):
            actions += f" ({len(task.durative)} acciones durativas, en inicio y fin)"
    else:
        actions = f"{len(task.actions)} acciones"
    err(
        f"Tarea: {len(task.facts)} hechos{variables}, {actions} "
        f"(grounding {result.grounding_time:.3f} s)"
    )
    for note in task.notes:
        err(f"Nota: {note}")
    if result.ablation:
        err(f"Ablación: {', '.join(result.ablation)}")
    if result.seed is not None:
        err(f"Semilla: {result.seed}")
    if result.portfolio is not None:
        for name, member in result.portfolio.results.items():
            mark = "*" if name == search.config_name else " "
            err(
                f" {mark} {name:22s} {member.status.value:14s} "
                f"exp={member.statistics.expanded} t={member.statistics.time:.3f} s"
            )
    by = f" ({search.config_name})" if search.config_name else ""
    err(f"Resultado: {search.status.value}{by}")
    err(
        f"Expandidos {stats.expanded}, generados {stats.generated}, "
        f"evaluados {stats.evaluated} en {stats.evaluation_batches} lotes, "
        f"callejones {stats.dead_ends}"
        + (f", podados por novedad {stats.pruned}" if stats.pruned else "")
        + (f", lote máximo {stats.largest_batch}" if stats.largest_batch > 1 else "")
        + (f", lotes en GPU {stats.gpu_batches}" if stats.gpu_batches else "")
        + f", tiempo {stats.time:.3f} s"
    )
    if result.plan is not None:
        plan = result.plan
        metric = plan.metric
        suffix = f", métrica {metric:g}" if metric is not None else ""
        if search.optimal:
            suffix += " (óptimo demostrado)"
        if plan.makespan is not None:
            err(f"Plan: {len(plan)} acciones, duración total {plan.makespan:g}{suffix}")
        else:
            err(f"Plan: {len(plan)} acciones, coste {plan.cost:g}{suffix}")
        if plan.violated:
            err(f"Preferencias incumplidas: {', '.join(plan.violated)}")
    if search.message:
        err(f"Detalle: {search.message}")


def _configs() -> int:
    membership: dict[str, list[int]] = {}
    for size, names in PORTFOLIOS.items():
        for name in names:
            membership.setdefault(name, []).append(size)
    print("Configuraciones:")
    for name, config in PRESETS.items():
        extras = []
        if config.preferred_operators:
            extras.append("acciones útiles")
        if config.lazy:
            extras.append("perezosa")
        if config.algorithm == "wastar":
            extras.append(f"peso {config.weight:g}")
        if config.tie_breaking != "fifo":
            extras.append(f"desempate {config.tie_breaking}")
        if config.exploration != "none":
            extras.append(f"exploración {config.exploration}")
        tags = []
        if name in membership:
            tags.append("núcleos " + ",".join(map(str, membership[name])))
        if config.is_optimal:
            tags.append("óptima")
        detail = f"{config.algorithm} + {config.heuristic}"
        if extras:
            detail += f" ({', '.join(extras)})"
        print(f"  {name:20s} {detail}" + (f"  [{', '.join(tags)}]" if tags else ""))
    print(f"\nPortfolios por núcleos (-j N; por defecto {DEFAULT_CORES}):")
    for size, names in PORTFOLIOS.items():
        print(f"  {size}: {', '.join(names)}")
    print("  Con otro número de núcleos se usa el portfolio más grande que quepa.")
    print("\nPortfolios de las tareas jerárquicas (HPDL):")
    for size, names in HTN_PORTFOLIOS.items():
        print(f"  {size}: {', '.join(names)}")
    return 0
