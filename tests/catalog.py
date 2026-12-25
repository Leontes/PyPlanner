"""Los problemas de prueba, sacados del catálogo PDDLDomains.

Los problemas que se resuelven en los tests son un dataset del catálogo,
``tests/dataset.toml``, en el formato de los datasets de PDDLDomains. Es una selección de
colecciones agrupada por nivel de versión de PDDL, de STRIPS (nivel 1) a PDDL+ (nivel 6),
como el dataset ``by-level`` del catálogo: cada colección es un grupo
``level<N>/<colección>``, con el nivel que calcula el analizador del catálogo (ver
``docs/es/pruebas.md``).

El catálogo es siempre el del submódulo ``vendor/PDDLDomains``, fijado en un commit. Así los
tests no dependen de ``$PDDL_DOMINIOS`` ni de otra copia instalada del paquete, y un cambio
del catálogo solo llega a PyPlanner al actualizar el submódulo. El análisis se hace en
memoria, sin la caché del catálogo: no se escribe nada en el submódulo.
"""

import os
import resource
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pddldomains import Catalog
    from pddldomains.catalog import Task
    from pddldomains.hpdl.checker import CheckResult
    from pddldomains.val import ValResult

REPO = Path(__file__).resolve().parent.parent
#: El submódulo con el catálogo.
CATALOG_REPO = REPO / "vendor" / "PDDLDomains"
#: El dataset de los problemas de prueba.
DATASET_FILE = Path(__file__).resolve().with_name("dataset.toml")
#: VAL, compilado con ``scripts/build_val.sh``.
VALIDATE = REPO / "tools" / "bin" / "Validate"
#: Las colecciones HTN (HDDL) del catálogo: las 38 de las IPC 2020 y 2023, las dos de HDDL 2.1,
#: ``propios/satellite-hddl21`` y las cuatro de ``klimax``. Un test lo comprueba, para que ninguna
#: desaparezca en silencio.
HTN_COLLECTIONS = 45


@dataclass(frozen=True)
class Instance:
    """Un problema de prueba con su dominio y su nivel de versión de PDDL."""

    level: int
    group: str
    domain: Path
    problem: Path

    @property
    def id(self) -> str:
        """Identificador para pytest: ``level1/ipc-1998/gripper-round-1-strips/p01``."""
        return f"{self.group}/{self.problem.stem}"


@cache
def catalog() -> "Catalog":
    """El catálogo del submódulo, con el paquete ``pddldomains`` del propio submódulo."""
    source = CATALOG_REPO / "src"
    if not (source / "pddldomains" / "__init__.py").exists():
        raise RuntimeError(
            f"falta el submódulo del catálogo en {CATALOG_REPO}: "
            "git submodule update --init vendor/PDDLDomains"
        )
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import pddldomains

    loaded = Path(pddldomains.__file__).resolve().parent
    if loaded != (source / "pddldomains").resolve():
        raise RuntimeError(f"pddldomains se ha importado de {loaded}, no del submódulo")
    return pddldomains.Catalog(CATALOG_REPO / "dominios")


def definition() -> dict[str, Any]:
    """La definición del dataset, comprobada con las reglas del catálogo."""
    catalog()  # importa pddldomains del submódulo
    from pddldomains.datasets import load_definition

    return load_definition(DATASET_FILE)


@cache
def instances() -> list[Instance]:
    """Los problemas de prueba, ordenados por nivel y grupo."""
    domains = catalog()  # antes de importar pddldomains: lo importa del submódulo
    from pddldomains.analysis import Analyzer
    from pddldomains.datasets import select_entries

    selections = definition()
    if "group" in selections:
        raise RuntimeError(f"{DATASET_FILE}: solo admite [[select]], con el nivel del catálogo")
    analyzer = Analyzer(domains, cache_file=None)  # sin caché: no escribe en el submódulo
    entries = [
        entry
        for selection in selections["select"]
        for entry in select_entries(domains, analyzer, selection)
    ]
    found = [
        Instance(entry.analysis.level, entry.group, entry.task.domain, entry.task.problem)
        for entry in entries
    ]
    return sorted(found, key=lambda i: (i.level, i.group, i.problem.stem))


def collection_dir(collection: str) -> Path:
    """El directorio de una colección del catálogo (``ipc-2000/blocks-strips-untyped``)."""
    return catalog().find(collection).path


def catalog_task(collection: str, problem: str) -> "Task":
    """Un problema de una colección del catálogo (``hpdl+/car-nodrag``, ``p01``)."""
    return catalog().find(collection).task(problem)


def base_of(collection: str) -> str:
    """La colección sobre la que va una colección HPDL+ del catálogo (``[origin] base`` en su
    ficha): ``smtplan/car-nodrag`` para ``hpdl+/car-nodrag``."""
    return str(catalog().find(collection).info["origin"]["base"])


def translated_problem(
    collection: str, problem: str, *, parallel: str = "brackets", flat: bool = False
) -> tuple[str, str]:
    """Un problema del catálogo traducido a HPDL con su traductor (``translate --to hpdl``): los
    textos del dominio y del problema. Un problema HDDL, con ``[ ]`` o, con
    ``parallel="angles"``, ``< >``; uno PDDL (también PDDL+), con ``flat``, con la jerarquía
    plana: una tarea con un método por acción y el objetivo en una inline al final."""
    task = catalog_task(collection, problem)
    from pddldomains.hpdl import HPDLOptions, translate_files

    translation = translate_files(
        [
            (
                task.name,
                task.domain.name,
                task.domain.read_text(encoding="utf-8"),
                task.problem.read_text(encoding="utf-8"),
            )
        ],
        HPDLOptions(parallel=parallel, flat=flat),
        collection=collection,
    )
    domain = task.domain.with_suffix(".hpdl").name
    return translation.files[domain], translation.files[f"{task.name}.hpdl"]


@contextmanager
def _our_val() -> Iterator[int]:
    """El VAL de PyPlanner (el de ``tools/bin``), no el del catálogo, para lo que lo llame el
    paquete del catálogo; da la memoria que puede usar cada llamada (MB)."""
    catalog()  # importa pddldomains del submódulo
    from pddldomains import val

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    memory = 2048 if hard == resource.RLIM_INFINITY else min(2048, hard // 2**20 - 256)
    previous = os.environ.get(val.ENV_VAR)
    os.environ[val.ENV_VAR] = str(VALIDATE.parent)
    try:
        yield memory
    finally:
        if previous is None:
            del os.environ[val.ENV_VAR]
        else:
            os.environ[val.ENV_VAR] = previous


def validate_primitive(plan: str, domain: Path, problem: Path) -> "ValResult":
    """Valida con VAL (el de ``tools/bin``) la parte primitiva de un plan de HPDL (sus acciones,
    con su instante y su duración) en un dominio y un problema PDDL, con el validador del
    catálogo: como ``pddldomains validate --task`` en una colección HPDL+, contra su base."""
    with _our_val() as memory, tempfile.TemporaryDirectory(prefix="pyplanner-val-") as temporary:
        from pddldomains import val

        path = Path(temporary) / "plan"
        path.write_text(plan, encoding="utf-8")
        return val.validate_hpdl(domain, problem, path, base=(domain, problem), memory_mb=memory)


def validate_hpdl(plan: str, domain: str, problem: str) -> "ValResult":
    """Valida con VAL la parte primitiva de un plan de HPDL contra el dominio y el problema HPDL
    aplanados (sin la jerarquía), con el validador del catálogo: como ``pddldomains validate
    --hierarchy none DOMINIO PROBLEMA PLAN``."""
    with _our_val() as memory, tempfile.TemporaryDirectory(prefix="pyplanner-val-") as temporary:
        from pddldomains import val

        folder = Path(temporary)
        paths = [folder / "domain.hpdl", folder / "problem.hpdl", folder / "plan"]
        for path, text in zip(paths, (domain, problem, plan), strict=True):
            path.write_text(text, encoding="utf-8")
        return val.validate_hpdl(*paths, memory_mb=memory)


def check_hierarchy(domain: str, problem: str, plan: str, observe: bool = False) -> "CheckResult":
    """El comprobador de HPDL+ del catálogo (``pddldomains validate --hierarchy``) con un plan de
    PyPlanner y los instantes que escribe: estructura, orden y tiempo (S0, S1 y S3) y, con
    ``observe``, lo que observan los métodos y las inlines, la protección de ``:maintain`` y el
    plan aplanado entero, con VAL (S2, S4 y S5)."""
    with _our_val() as memory:
        from pddldomains.hpdl import read_hpdl_domain, read_hpdl_problem
        from pddldomains.hpdl.checker import check_plan
        from pddldomains.hpdl.plans import read_timed_plan

        return check_plan(
            read_hpdl_domain(domain),
            read_hpdl_problem(problem),
            read_timed_plan(plan),
            observe=observe,
            memory_mb=memory,
        )


@dataclass(frozen=True)
class HTNInstance:
    """Un problema jerárquico (HDDL) del catálogo."""

    collection: str
    domain: Path
    problem: Path


@cache
def htn_instances(dataset: str = "htn-smoke-test") -> list[HTNInstance]:
    """Los problemas jerárquicos de un dataset del catálogo (por defecto, el más pequeño de
    cada colección HTN), sin escribir la caché del análisis en el submódulo."""
    domains = catalog()
    from pddldomains.analysis import Analyzer
    from pddldomains.datasets import find_definition, load_definition, select_entries

    selections = load_definition(find_definition(dataset))
    analyzer = Analyzer(domains, cache_file=None)
    found = []
    for selection in selections["select"]:
        for entry in select_entries(domains, analyzer, selection):
            problem = entry.task.problem
            collection = str(problem.parent.relative_to(CATALOG_REPO / "dominios"))
            found.append(HTNInstance(collection, entry.task.domain, problem))
    return sorted(found, key=lambda i: (i.collection, i.problem.stem))


@cache
def translated_htn(dataset: str = "htn-smoke-test") -> tuple[tuple[str, str, str], ...]:
    """Los problemas jerárquicos de un dataset traducidos a HPDL con el traductor del catálogo:
    (colección, nombre del fichero, texto), dominios y problemas."""
    catalog()  # importa pddldomains del submódulo
    from pddldomains.hpdl import translate_files

    by_collection: dict[str, list[tuple[str, str, str, str]]] = {}
    for instance in htn_instances(dataset):
        by_collection.setdefault(instance.collection, []).append(
            (
                instance.problem.stem,
                instance.domain.name,
                instance.domain.read_text(encoding="utf-8"),
                instance.problem.read_text(encoding="utf-8"),
            )
        )
    files: list[tuple[str, str, str]] = []
    for collection, problems in sorted(by_collection.items()):
        translation = translate_files(problems, collection=collection)
        files.extend((collection, name, text) for name, text in sorted(translation.files.items()))
    return tuple(files)


def translated_htn_problems(
    files: tuple[tuple[str, str, str], ...],
) -> list[tuple[str, str, str, str]]:
    """Cada problema traducido con su dominio: (colección, nombre del problema, texto del
    dominio, texto del problema). Un problema usa ``domain-<problema>.hpdl`` si lo hay y, si
    no, el ``domain.hpdl`` de su colección."""
    texts = {(collection, name): text for collection, name, text in files}
    pairs = []
    for collection, name, text in files:
        if name.startswith("domain"):
            continue
        domain = f"domain-{name}"
        if (collection, domain) not in texts:
            domain = "domain.hpdl"
        pairs.append((collection, name, texts[(collection, domain)], text))
    return pairs
