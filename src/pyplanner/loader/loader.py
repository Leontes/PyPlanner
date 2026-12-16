"""Fase 2 del parser: documento JSON → AST.

Es el punto de entrada del planificador cuando se integra en otro sistema, así que **no se
fía de su entrada**: el JSON puede venir de la fase 1 o de cualquier otro componente. Por
eso hace cuatro comprobaciones, en este orden:

1. **Estructura**: el documento cumple el esquema (:func:`pyplanner.schema.validate_document`).
2. **Requisitos**: todos los requisitos declarados existen y están soportados.
3. **Modo estricto**: toda construcción usada tiene su requisito declarado (en el problema
   cuentan los del dominio y los del problema).
4. **Semántica**:
   * nombres sin repetir;
   * tipos declarados y jerarquía sin ciclos;
   * predicados declarados y con la aridad correcta;
   * variables ligadas a un parámetro o a un cuantificador, sin ocultar otra variable;
   * funciones declaradas y con la aridad correcta; valores iniciales sin variables y sin
     repetir; ``total-time`` solo en la métrica;
   * acciones durativas: nombres distintos de los de las acciones, ``?duration`` solo en
     los efectos numéricos de ellas (ni en sus condiciones ni en su propia duración, como
     en la gramática de PDDL 2.1 y en VAL), ``#t`` solo en efectos continuos con la forma
     ``(increase|decrease f (* #t e))``, y efectos ``at start`` que no dependen de
     condiciones posteriores (``at end`` u ``over all``);
   * objetos declarados y con un tipo compatible con el del predicado;
   * predicados derivados: declarados en ``:predicates``, con la aridad y
     tipos compatibles en la cabeza de cada regla, ausentes de los efectos y del estado
     inicial, y **estratificables**: ninguno depende negativamente (bajo un número impar
     de negaciones, contando el antecedente de ``imply``) de sí mismo, directa o
     indirectamente;
   * literales iniciales temporizados: solo en dominios temporales, sobre
     predicados no derivados y sin dar a un hecho dos valores en el mismo instante;
   * problema asociado a su dominio.

Los errores indican la ruta dentro del JSON y, si el documento trae posiciones (``loc``),
la línea y la columna del PDDL original.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any, NoReturn

from pyplanner.errors import (
    PDDLError,
    SemanticError,
    SourceLocation,
    UndeclaredRequirementError,
    UnsupportedFeatureError,
)
from pyplanner.hpdl.requirements import (
    HPDL_REQUIREMENTS,
    expand_hpdl,
    first_undeclared_hpdl,
)
from pyplanner.loader.ast import (
    ALL,
    END,
    OBJECT,
    START,
    Action,
    And,
    Arithmetic,
    Atom,
    Bind,
    CodeCall,
    Comparison,
    CompoundTask,
    Constant,
    Constraint,
    ConstraintAnd,
    ConstraintForall,
    ContinuousEffect,
    Cut,
    DerivedRule,
    Domain,
    DurationConstraint,
    DurationVar,
    DurativeAction,
    DurativeAnd,
    DurativeCondition,
    DurativeEffect,
    DurativeForall,
    DurativeForallEffect,
    DurativeWhen,
    Effect,
    Equals,
    Event,
    Exists,
    Expression,
    FluentTerm,
    Forall,
    ForallEffect,
    Formula,
    Function,
    Imply,
    IsViolated,
    Maintain,
    Metric,
    Not,
    Number,
    NumericEffect,
    ObjectDecl,
    Or,
    Parameter,
    Predicate,
    Preference,
    Print,
    Problem,
    Process,
    Release,
    SortBy,
    SortKey,
    Term,
    TimedCondition,
    TimedEffect,
    TimedLiteral,
    TimePoint,
    TimeWindow,
    TotalTime,
    TrajectoryConstraint,
    TypeTest,
    Variable,
    VariableValue,
    When,
    derived_uses,
    preference_names,
)
from pyplanner.loader.calendar import Calendar, CalendarError, TimeValue
from pyplanner.loader.htn import (
    NUMBER,
    NetworkBuilder,
    Signatures,
    action_variables,
    check_supported,
    durative_document,
    durative_variables,
    goal_variables,
    numeric_equalities,
    time_points,
    when_variables,
)
from pyplanner.loader.object_fluents import (
    COMPILED_REQUIREMENTS,
    compile_domain,
    compile_problem,
    object_functions,
)
from pyplanner.names import fold, number_name
from pyplanner.requirements import (
    KNOWN_REQUIREMENTS,
    NUMERIC_EFFECTS,
    expand_requirements,
    first_undeclared,
    unknown_requirement_message,
    unsupported_requirements,
)
from pyplanner.schema import validate_document

JSON = Mapping[str, Any]


def load_domain(document: JSON) -> Domain:
    """Convierte un documento JSON de dominio en un :class:`~pyplanner.loader.ast.Domain`.

    Raises:
        SchemaValidationError: si el documento no cumple el esquema.
        UnsupportedFeatureError: si declara requisitos no soportados.
        UndeclaredRequirementError: si usa una construcción sin declarar su requisito.
        SemanticError: si el dominio no es coherente.
    """
    validate_document(document)
    ctx = _Context(document)
    if document["kind"] != "domain":
        ctx.fail("se esperaba un documento de dominio", document, "kind")
    hpdl = document.get("language") == "hpdl"
    if hpdl:
        document = time_points(numeric_equalities(document))
        check_supported(ctx, document)
        document = durative_document(document)
        requirements = ctx.hpdl_requirements(document)
        ctx.check_declared_hpdl(document, requirements)
    else:
        requirements = ctx.requirements(document)
        ctx.check_declared(document, document.get("requirements", []))
    _Names(ctx).domain(document)
    # Las funciones de objetos se compilan a predicados antes de construir el AST.
    fluents = object_functions(document)
    if fluents:
        document = compile_domain(document, fluents)
        requirements = requirements | expand_requirements(COMPILED_REQUIREMENTS)

    types = ctx.types(document.get("types", []))
    ctx.known_types = {OBJECT, *(name for name, _ in types)}
    constants = ctx.objects(document.get("constants", []), "constants", "constante")
    predicates: dict[str, Predicate] = {}
    for i, node in enumerate(document.get("predicates", [])):
        path = f"predicates[{i}]"
        name = fold(node["name"])
        predicates[name] = Predicate(name, ctx.parameters(node.get("parameters", []), path))
    functions: dict[str, Function] = {}
    for i, node in enumerate(document.get("functions", [])):
        path = f"functions[{i}]"
        name = fold(node["name"])
        parameters = ctx.parameters(node.get("parameters", []), path)
        functions[name] = Function(name, parameters, node.get("code"))

    # Dominio provisional (sin acciones) para consultar la jerarquía de tipos al comprobar.
    ctx.domain = Domain(fold(document["name"]), requirements, types, constants, (), ())
    scope = _Scope(predicates, {c.name: c.types for c in constants}, functions=functions)
    derived = tuple(
        ctx.derived_rule(node, f"derived[{i}]", scope)
        for i, node in enumerate(document.get("derived", []))
    )
    ctx.derived = frozenset(rule.predicate for rule in derived)
    ctx.check_stratified(derived, document.get("derived", []))
    actions: dict[str, Action] = {}
    signatures = Signatures(predicates, functions)
    if hpdl:
        ctx.signatures = signatures
    for i, node in enumerate(document.get("actions", [])):
        path = f"actions[{i}]"
        name = fold(node["name"])
        parameters = ctx.parameters(node.get("parameters", []), path)
        action_scope = scope.bind(parameters)
        free: tuple[Parameter, ...] = ()
        if hpdl:
            # HPDL: la precondición puede ligar variables que no son parámetros.
            free, numeric = action_variables(ctx, signatures, parameters, node, path, ctx.domain)
            action_scope = action_scope.bind((*free, *(Parameter(n, (NUMBER,)) for n in numeric)))
        precondition: Formula = And()
        effect: Effect = And()
        if "precondition" in node:
            precondition = ctx.formula(node["precondition"], f"{path}.precondition", action_scope)
        if free:
            precondition = Exists(free, precondition)
        if "effect" in node:
            effect = ctx.effect(node["effect"], f"{path}.effect", action_scope)
        actions[name] = Action(name, parameters, precondition, effect)
    durative_actions: dict[str, DurativeAction] = {}
    for i, node in enumerate(document.get("durative_actions", [])):
        path = f"durative_actions[{i}]"
        name = fold(node["name"])
        durative_actions[name] = (
            ctx.hpdl_durative_action(node, path, scope, signatures)
            if hpdl
            else ctx.durative_action(node, path, scope)
        )
    constraints = None
    if "constraints" in document:
        constraints = ctx.constraint(document["constraints"], "constraints", scope)
    processes = tuple(
        ctx.process(node, f"processes[{i}]", scope)
        for i, node in enumerate(document.get("processes", []))
    )
    events = tuple(
        ctx.event(node, f"events[{i}]", scope) for i, node in enumerate(document.get("events", []))
    )
    tasks: tuple[CompoundTask, ...] = ()
    if hpdl:
        headers = {
            fold(node["name"]): ctx.parameters(node.get("parameters", []), f"tasks[{i}]")
            for i, node in enumerate(document.get("tasks", []))
        }
        signatures = Signatures(predicates, functions, {**actions, **durative_actions}, headers)
        tasks = NetworkBuilder(ctx, signatures, ctx.domain).tasks(document.get("tasks", []), scope)

    return Domain(
        name=fold(document["name"]),
        requirements=requirements,
        types=types,
        constants=constants,
        predicates=tuple(predicates.values()),
        actions=tuple(actions.values()),
        functions=tuple(functions.values()),
        durative_actions=tuple(durative_actions.values()),
        derived=derived,
        constraints=constraints,
        object_fluents=fluents,
        processes=processes,
        events=events,
        tasks=tasks,
        customization=tuple(_customization(document).items()),
        language="hpdl" if hpdl else "pddl",
        spelling=_spelling(document),
        pyinit=document.get("pyinit"),
    )


def _customization(document: JSON) -> dict[str, TimeValue]:
    """``:customization``, con cada fecha como su texto."""
    section = document.get("customization", {})
    return {
        key: value["date"] if isinstance(value, Mapping) else value
        for key, value in section.items()
        if key != "loc"
    }


def load_problem(document: JSON, domain: Domain) -> Problem:
    """Convierte un documento JSON de problema en un :class:`~pyplanner.loader.ast.Problem`.

    El problema se comprueba contra ``domain``: tiene que referirse a él y usar solo sus
    predicados y tipos.

    Raises:
        SchemaValidationError: si el documento no cumple el esquema.
        UnsupportedFeatureError: si declara requisitos no soportados.
        UndeclaredRequirementError: si usa una construcción sin declarar su requisito.
        SemanticError: si el problema no es coherente con el dominio.
    """
    validate_document(document)
    ctx = _Context(document)
    if document["kind"] != "problem":
        ctx.fail("se esperaba un documento de problema", document, "kind")
    hpdl = document.get("language") == "hpdl"
    if hpdl != (domain.language == "hpdl"):
        ctx.fail(
            f"el problema es {'HPDL' if hpdl else 'PDDL'} y el dominio no",
            document,
            "language",
        )
    domain_name = fold(document["domain"])
    if domain_name != domain.name:
        ctx.fail(
            f"el problema es del dominio '{domain_name}', pero se ha cargado '{domain.name}'",
            document,
            "domain",
        )
    if hpdl:
        document = time_points(document)
        check_supported(ctx, document)
        requirements = ctx.hpdl_requirements(document) | domain.requirements
        ctx.check_declared_hpdl(document, requirements)
    else:
        requirements = ctx.requirements(document) | domain.requirements
        ctx.check_declared(document, requirements, frozenset(f.name for f in domain.object_fluents))
    _Names(ctx).problem(document, domain)
    if domain.object_fluents:
        document = compile_problem(document, domain.object_fluents)

    ctx.domain = domain
    ctx.derived = domain.derived_predicates
    ctx.known_types = {OBJECT, *(name for name, _ in domain.types)}
    constant_types = {c.name: c.types for c in domain.constants}
    objects = ctx.objects(document.get("objects", []), "objects", "objeto")
    predicates = {p.name: p for p in domain.predicates}
    functions = {f.name: f for f in domain.functions}
    scope = _Scope(
        predicates, {**constant_types, **{o.name: o.types for o in objects}}, functions=functions
    )

    init: dict[Atom, None] = {}  # en el orden escrito
    negated: list[tuple[Atom, JSON, str]] = []
    values: dict[FluentTerm, float] = {}
    timed: dict[tuple[float, Atom], TimedLiteral] = {}
    windows: list[TimeWindow] = []
    try:
        dates = Calendar.of({**dict(domain.customization), **_customization(document)})
    except CalendarError as error:
        ctx.fail(str(error), document.get("customization"), "customization")
    for i, node in enumerate(document.get("init", [])):
        path = f"init[{i}]"
        if node["op"] == "between":
            windows.append(ctx.window(node, path, scope, dates))
        elif node["op"] == "not":
            # Redundante (lo que no se declara es falso), pero no puede contradecir el resto.
            atom = ctx.basic_atom(node["arg"], f"{path}.arg", scope, "el estado inicial")
            negated.append((atom, node, path))
        elif node["op"] == "=":
            fluent = ctx.fluent(node["fluent"], f"{path}.fluent", scope)
            if fluent in values:
                ctx.fail(f"la función {fluent} tiene dos valores iniciales", node, path)
            values[fluent] = float(node["value"])
        elif node["op"] == "at":
            literal = ctx.timed_literal(node, path, scope, dates)
            previous = timed.setdefault((literal.time, literal.atom), literal)
            if previous.positive != literal.positive:
                ctx.fail(
                    f"el hecho {literal.atom} se añade y se borra en el mismo instante "
                    f"({literal.time:g})",
                    node,
                    path,
                )
        else:
            init.setdefault(ctx.basic_atom(node, path, scope, "el estado inicial"))
    for atom, node, path in negated:
        if atom in init:
            ctx.fail(f"el estado inicial declara {atom} cierto y falso a la vez", node, path)
    goal: Formula = And()
    if "goal" in document:  # en HPDL, el objetivo de estado es opcional
        goal = ctx.formula(document["goal"], "goal", scope)
    tasks_goal = None
    variables: tuple[Parameter, ...] = ()
    if hpdl:
        callable_actions: dict[str, Action | DurativeAction] = {a.name: a for a in domain.actions}
        callable_actions.update((a.name, a) for a in domain.durative_actions)
        headers = {t.name: t.parameters for t in domain.tasks}
        signatures = Signatures(predicates, functions, callable_actions, headers)
        variables = goal_variables(ctx, signatures, document["tasks_goal"], domain)
        tasks_goal = NetworkBuilder(ctx, signatures, domain).network(
            document["tasks_goal"], "tasks_goal", scope.bind(variables)
        )
    constraints = None
    if "constraints" in document:
        constraints = ctx.constraint(document["constraints"], "constraints", scope)
    metric = None
    if "metric" in document:
        node = document["metric"]
        ctx.preferences = (
            domain.preference_names
            | frozenset(preference_names(goal))
            | frozenset(preference_names(constraints))
        )
        expression = ctx.expression(node["expression"], "metric.expression", scope, metric=True)
        metric = Metric(node["direction"], expression)

    return Problem(
        name=fold(document["name"]),
        domain_name=domain_name,
        requirements=requirements,
        objects=objects,
        init=frozenset(init),
        goal=goal,
        values=tuple(sorted(values.items(), key=lambda item: str(item[0]))),
        metric=metric,
        timed_literals=tuple(sorted(timed.values(), key=lambda lit: (lit.time, str(lit.atom)))),
        constraints=constraints,
        tasks_goal=tasks_goal,
        goal_variables=variables,
        language="hpdl" if hpdl else "pddl",
        spelling=_spelling(document),
        init_order=tuple(init) if hpdl else (),
        windows=tuple(windows),
        calendar=dates,
        pyinit=document.get("pyinit"),
    )


def _spelling(document: JSON) -> tuple[tuple[str, str], ...]:
    """La grafía declarada de los nombres (HPDL), por nombre."""
    return tuple(
        sorted((fold(name), shown) for name, shown in document.get("spelling", {}).items())
    )


class _Names:
    """Registro de todos los nombres declarados: un nombre solo se puede declarar una vez,
    sea donde sea (dominio, problema, tipo, constante, objeto, predicado, función o acción).

    Un mismo nombre en dos sitios confunde a otras herramientas (VAL se cae si una función
    se llama como el dominio) y casi siempre es un error. La única excepción son las
    preferencias: varias pueden compartir nombre (``is-violated`` las cuenta juntas), pero
    tampoco pueden llamarse como otra cosa. Las variables (``?x``) tienen su propio ámbito.
    """

    def __init__(self, ctx: "_Context") -> None:
        self.ctx = ctx
        #: nombre → (qué es, dónde se declaró, para el mensaje)
        self.seen: dict[str, tuple[str, str]] = {OBJECT: ("tipo predefinido", "")}

    def add(self, name: str, kind: str, node: JSON, path: str, *, shared: bool = False) -> None:
        name = fold(name)
        previous = self.seen.get(name)
        if previous is not None:
            if shared and previous[0] == kind:
                return
            self.ctx.fail(
                f"el nombre '{name}' ya se ha definido previamente como {previous[0]}{previous[1]}",
                node,
                path,
            )
        loc = node.get("loc")
        self.seen[name] = (kind, f" (línea {loc['line']})" if loc else "")

    def preferences(self, node: Any, path: str) -> None:
        """Los nombres de las preferencias de un objetivo, condición o restricción."""
        if isinstance(node, Mapping):
            if node.get("op") == "preference" and "name" in node:
                self.add(node["name"], "preferencia", node, path, shared=True)
            for key, value in node.items():
                self.preferences(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                self.preferences(item, f"{path}[{i}]")

    def domain(self, document: JSON) -> None:
        self.add(document["name"], "nombre del dominio", document, "name")
        declared = {fold(node["name"]) for node in document.get("types", [])}
        for i, node in enumerate(document.get("types", [])):
            if fold(node["name"]) != OBJECT:
                self.add(node["name"], "tipo", node, f"types[{i}]")
        for i, node in enumerate(document.get("types", [])):
            parent = fold(node.get("parent", OBJECT))
            if parent not in declared and parent not in self.seen:
                self.add(parent, "tipo", node, f"types[{i}].parent")  # implícito
        for key, kind in (
            ("constants", "constante"),
            ("predicates", "predicado"),
            ("functions", "función"),
            ("actions", "acción"),
            ("durative_actions", "acción durativa"),
            ("processes", "proceso"),
            ("events", "evento"),
            ("tasks", "tarea compuesta"),
        ):
            for i, node in enumerate(document.get(key, [])):
                self.add(node["name"], kind, node, f"{key}[{i}]")
        for key in ("actions", "durative_actions"):
            for i, node in enumerate(document.get(key, [])):
                self.preferences(node, f"{key}[{i}]")

    def problem(self, document: JSON, domain: Domain) -> None:
        compiled = {f.predicate for f in domain.object_fluents}
        here = " en el dominio"
        self.seen[domain.name] = ("nombre del dominio", "")
        for name, _ in domain.types:
            self.seen[name] = ("tipo", here)
        for kind, names in (
            ("constante", [c.name for c in domain.constants]),
            ("predicado", [p.name for p in domain.predicates if p.name not in compiled]),
            (
                "función",
                [*(f.name for f in domain.functions), *(f.name for f in domain.object_fluents)],
            ),
            ("acción", [a.name for a in domain.actions]),
            ("acción durativa", [a.name for a in domain.durative_actions]),
            ("proceso", [p.name for p in domain.processes]),
            ("evento", [e.name for e in domain.events]),
            ("tarea compuesta", [t.name for t in domain.tasks]),
            ("preferencia", sorted(domain.preference_names)),
        ):
            for name in names:
                self.seen[name] = (kind, here)
        self.add(document["name"], "nombre del problema", document, "name")
        for i, node in enumerate(document.get("objects", [])):
            self.add(node["name"], "objeto", node, f"objects[{i}]")
        self.preferences(document.get("goal"), "goal")
        self.preferences(document.get("constraints"), "constraints")


class _Scope:
    """Lo que puede aparecer en una fórmula: predicados, objetos y variables ligadas."""

    def __init__(
        self,
        predicates: Mapping[str, Predicate],
        objects: Mapping[str, tuple[str, ...]],
        variables: Mapping[str, tuple[str, ...]] | None = None,
        functions: Mapping[str, Function] | None = None,
        durative: bool = False,
        condition: bool = False,
    ) -> None:
        self.predicates = predicates
        self.objects = objects
        self.variables: Mapping[str, tuple[str, ...]] = variables or {}
        self.functions: Mapping[str, Function] = functions or {}
        #: ``True`` dentro de una acción durativa, donde se puede usar ``?duration``...
        self.durative = durative
        #: ...salvo en sus condiciones (``True`` dentro de ellas).
        self.condition = condition

    def bind(self, parameters: Iterable[Parameter], *, durative: bool | None = None) -> "_Scope":
        variables = dict(self.variables)
        variables.update((p.name, p.types) for p in parameters)
        inside = self.durative if durative is None else durative
        return _Scope(
            self.predicates, self.objects, variables, self.functions, inside, self.condition
        )

    def in_condition(self) -> "_Scope":
        """El mismo ámbito, dentro de una condición de una acción durativa."""
        return _Scope(
            self.predicates, self.objects, self.variables, self.functions, self.durative, True
        )


class _Context:
    """Convierte los nodos de un documento y genera errores con ruta y posición."""

    def __init__(self, document: JSON) -> None:
        self.source: str | None = document.get("source")
        self.known_types: set[str] = {OBJECT}
        self.domain: Domain | None = None
        #: Predicados derivados del dominio: no pueden aparecer en efectos ni en el estado
        #: inicial.
        self.derived: frozenset[str] = frozenset()
        #: Nombres de las preferencias, para comprobar los ``is-violated`` de la métrica.
        self.preferences: frozenset[str] = frozenset()
        #: En HPDL, las firmas con las que se infieren los tipos de las variables propias de
        #: la condición de un ``when``.
        self.signatures: Signatures | None = None

    def fail(
        self,
        message: str,
        node: JSON | None,
        path: str,
        error: type[PDDLError] = SemanticError,
    ) -> NoReturn:
        location = None
        loc = node.get("loc") if node is not None else None
        if loc is not None:
            location = SourceLocation(loc["line"], loc["column"], self.source)
        raise error(message, location, path)

    # --- Requisitos -----------------------------------------------------------------

    def requirements(self, document: JSON) -> frozenset[str]:
        declared = [fold(r) for r in document.get("requirements", [])]
        for i, requirement in enumerate(declared):
            if requirement not in KNOWN_REQUIREMENTS:
                self.fail(unknown_requirement_message(requirement), document, f"requirements[{i}]")
        unsupported = unsupported_requirements(declared)
        if unsupported:
            self.fail(
                f"requisitos no soportados: {', '.join(unsupported)}",
                document,
                "requirements",
                UnsupportedFeatureError,
            )
        return expand_requirements(declared)

    def hpdl_requirements(self, document: JSON) -> frozenset[str]:
        """Los requisitos de un documento HPDL (con los nombres de HPDL), ya expandidos."""
        declared = [fold(r) for r in document.get("requirements", [])]
        for i, requirement in enumerate(declared):
            if requirement not in HPDL_REQUIREMENTS:
                self.fail(
                    f"requisito de HPDL desconocido '{requirement}'",
                    document,
                    f"requirements[{i}]",
                )
        return expand_hpdl(declared)

    def check_declared_hpdl(self, document: JSON, declared: Iterable[str]) -> None:
        use = first_undeclared_hpdl(document, declared)
        if use is not None:
            self.fail(
                f"{use.construct} necesita declarar el requisito {use.requirement}",
                {"loc": use.loc} if use.loc is not None else None,
                use.path,
                UndeclaredRequirementError,
            )

    def check_declared(
        self, document: JSON, declared: Iterable[str], objects: frozenset[str] | None = None
    ) -> None:
        use = first_undeclared(document, declared, objects)
        if use is not None:
            self.fail(
                f"{use.construct} necesita declarar el requisito {use.requirement}",
                {"loc": use.loc} if use.loc is not None else None,
                use.path,
                UndeclaredRequirementError,
            )

    # --- Declaraciones --------------------------------------------------------------

    def types(self, nodes: list[JSON]) -> tuple[tuple[str, str], ...]:
        """Jerarquía de tipos. Un supertipo no declarado se declara implícitamente."""
        parents: dict[str, str] = {}
        for node in nodes:
            name = fold(node["name"])
            if name == OBJECT:
                continue
            parents[name] = fold(node.get("parent", OBJECT))
        for parent in list(parents.values()):
            if parent != OBJECT and parent not in parents:
                parents[parent] = OBJECT
        for i, node in enumerate(nodes):
            seen = {fold(node["name"])}
            current = parents.get(fold(node["name"]), OBJECT)
            while current != OBJECT:
                if current in seen:
                    self.fail(
                        f"ciclo en la jerarquía de tipos: {' - '.join(seen)}", node, f"types[{i}]"
                    )
                seen.add(current)
                current = parents[current]
        return tuple(sorted(parents.items()))

    def type_spec(self, node: JSON, path: str) -> tuple[str, ...]:
        spec = node.get("type", OBJECT)
        names = [spec] if isinstance(spec, str) else list(spec)
        types = tuple(dict.fromkeys(fold(t) for t in names))
        for type_name in types:
            if type_name not in self.known_types:
                self.fail(f"tipo '{type_name}' no declarado", node, path)
        return types

    def objects(self, nodes: list[JSON], path: str, what: str) -> tuple[ObjectDecl, ...]:
        seen: dict[str, ObjectDecl] = {}
        for i, node in enumerate(nodes):
            name = fold(node["name"])
            seen[name] = ObjectDecl(name, self.type_spec(node, f"{path}[{i}]"))
        return tuple(seen.values())

    def parameters(self, nodes: list[JSON], path: str) -> tuple[Parameter, ...]:
        seen: dict[str, Parameter] = {}
        for i, parameter in enumerate(nodes):
            name = fold(parameter["name"])
            if name in seen:
                self.fail(f"parámetro '{name}' repetido", parameter, f"{path}.parameters[{i}]")
            seen[name] = Parameter(name, self.type_spec(parameter, f"{path}.parameters[{i}]"))
        return tuple(seen.values())

    # --- Fórmulas y efectos ---------------------------------------------------------

    def condition(self, node: JSON | None, path: str, scope: _Scope) -> Formula:
        """Una condición opcional: cierta si no la hay."""
        return And() if node is None else self.formula(node, path, scope)

    def inline_effect(self, node: JSON | None, path: str, scope: _Scope) -> Effect:
        """El efecto opcional de una inline: ninguno si no lo hay."""
        return And() if node is None else self.effect(node, path, scope)

    def formula(self, node: JSON, path: str, scope: _Scope) -> Formula:
        op = node["op"]
        hpdl = self.hpdl_formula(node, path, scope)
        if hpdl is not None:
            return hpdl
        if op == "preference":  # el esquema solo la admite en la capa exterior
            return Preference(
                _preference_name(node), self.formula(node["arg"], f"{path}.arg", scope)
            )
        if op in ("and", "or"):
            args = tuple(
                self.formula(arg, f"{path}.args[{i}]", scope) for i, arg in enumerate(node["args"])
            )
            return And(args) if op == "and" else Or(args)
        if op == "not":
            return Not(self.formula(node["arg"], f"{path}.arg", scope))
        if op == "imply":
            left, right = node["args"]
            return Imply(
                self.formula(left, f"{path}.args[0]", scope),
                self.formula(right, f"{path}.args[1]", scope),
            )
        if op in ("exists", "forall"):
            parameters, inner = self.quantified(node, path, scope)
            body = self.formula(node["arg"], f"{path}.arg", inner)
            return Exists(parameters, body) if op == "exists" else Forall(parameters, body)
        if op == "=":
            left, right = (self.term(fold(t), node, path, scope) for t in node["args"])
            return Equals(left, right)
        if op == "compare":
            return Comparison(
                node["comparator"],
                self.expression(node["left"], f"{path}.left", scope),
                self.expression(node["right"], f"{path}.right", scope),
            )
        atom = self.atom(node, path, scope)
        tests = tuple(
            TypeTest(Variable(fold(arg["variable"])), self.type_names(arg["type"], node, path))
            for arg in node["args"]
            if isinstance(arg, Mapping)
        )
        return And((atom, *tests)) if tests else atom

    def hpdl_formula(self, node: JSON, path: str, scope: _Scope) -> Formula | None:
        """Las fórmulas propias de HPDL; ``None`` si no lo es."""
        op = node["op"]
        if op == "cut":
            return Cut(self.formula(node["arg"], f"{path}.arg", scope))
        if op == "sortby":
            keys = tuple(
                SortKey(self.variable(key["variable"], node, path, scope), key["order"] == "desc")
                for key in node["keys"]
            )
            return SortBy(keys, self.formula(node["arg"], f"{path}.arg", scope))
        if op == "bind":
            variable = self.variable(node["variable"], node, path, scope)
            value = node["value"]
            bound: Expression | Term = (
                self.term(fold(value), node, f"{path}.value", scope)
                if isinstance(value, str)
                else self.expression(value, f"{path}.value", scope)
            )
            return Bind(variable, bound)
        if op == "print":
            shown = []
            for i, arg in enumerate(node["args"]):
                if isinstance(arg, str):
                    shown.append(str(self.term(fold(arg), node, path, scope)))
                elif "text" in arg:
                    shown.append(arg["text"])
                else:
                    shown.append(str(self.formula(arg, f"{path}.args[{i}]", scope)))
            return Print(tuple(shown))
        if op == "!=":
            left, right = (self.term(fold(t), node, path, scope) for t in node["args"])
            return Not(Equals(left, right))
        if op == "compare" and node["comparator"] == "!=":
            return Not(
                Comparison(
                    "=",
                    self.expression(node["left"], f"{path}.left", scope),
                    self.expression(node["right"], f"{path}.right", scope),
                )
            )
        return None

    def variable(self, name: str, node: JSON, path: str, scope: _Scope) -> Variable:
        term = self.term(fold(name), node, path, scope)
        if not isinstance(term, Variable):
            self.fail(f"se esperaba una variable, no '{term}'", node, path)
        return term

    def type_names(self, spec: str | list[str], node: JSON, path: str) -> tuple[str, ...]:
        names = [spec] if isinstance(spec, str) else spec
        types = tuple(dict.fromkeys(fold(name) for name in names))
        for type_name in types:
            if type_name not in self.known_types:
                self.fail(f"tipo '{type_name}' no declarado", node, path)
        return types

    def effect(self, node: JSON, path: str, scope: _Scope) -> Effect:
        op = node["op"]
        if op == "and":
            return And(
                tuple(
                    self.effect(arg, f"{path}.args[{i}]", scope)
                    for i, arg in enumerate(node["args"])
                )
            )
        if op == "not":
            return Not(self.basic_atom(node["arg"], f"{path}.arg", scope, "un efecto"))
        if op == "forall":
            parameters, inner = self.quantified(node, path, scope)
            return ForallEffect(parameters, self.effect(node["arg"], f"{path}.arg", inner))
        if op == "when":
            own: tuple[Parameter, ...] = ()
            if self.signatures is not None and self.domain is not None:
                # HPDL: la condición puede ligar variables propias; el efecto se aplica una
                # vez por cada ligadura.
                own, numeric = when_variables(
                    self,
                    self.signatures,
                    set(scope.variables),
                    node["condition"],
                    f"{path}.condition",
                    self.domain,
                )
                if own or numeric:
                    scope = scope.bind((*own, *(Parameter(n, (NUMBER,)) for n in numeric)))
            condition = self.formula(node["condition"], f"{path}.condition", scope)
            return When(condition, self.effect(node["arg"], f"{path}.arg", scope), own)
        if op in ("maintain", "release"):
            atom = self.basic_atom(node["arg"], f"{path}.arg", scope, "un efecto")
            return Maintain(atom) if op == "maintain" else Release(atom)
        if op in NUMERIC_EFFECTS:
            value = node["value"]
            if isinstance(value, str) and scope.variables.get(fold(value)) == (NUMBER,):
                # HPDL: una variable que liga bind a un número (en assign, el lector no sabe
                # si es un objeto).
                value = {"op": "variable", "name": value}
            if isinstance(value, str) or value["op"] == "undefined":
                # Un objeto o undefined: solo vale para una función de objetos, y esas ya se
                # han compilado a predicados.
                self.fail(
                    f"la función '{node['fluent']['function']}' es numérica: su valor es un número",
                    node,
                    path,
                )
            return NumericEffect(
                op,
                self.fluent(node["fluent"], f"{path}.fluent", scope),
                self.expression(value, f"{path}.value", scope),
            )
        return self.basic_atom(node, path, scope, "un efecto")

    def expression(
        self, node: JSON, path: str, scope: _Scope, *, metric: bool = False
    ) -> Expression:
        """Expresión numérica. ``total-time`` solo se admite en la métrica (``metric``)."""
        op = node["op"]
        if op == "num":
            return Number(float(node["value"]))
        if op == "fluent":
            call = self.code_call(node, path, scope)
            return call if call is not None else self.fluent(node, path, scope)
        if op == "total-time":
            if not metric:
                self.fail("'total-time' solo puede aparecer en la métrica", node, path)
            return TotalTime()
        if op == "is-violated":
            name = fold(node["name"])
            if not metric:
                self.fail("'is-violated' solo puede aparecer en la métrica", node, path)
            if name not in self.preferences:
                self.fail(
                    f"la preferencia '{name}' no aparece en el dominio ni en el problema",
                    node,
                    path,
                )
            return IsViolated(name)
        if op == "duration":
            if not scope.durative:
                self.fail("'?duration' solo puede aparecer en una acción durativa", node, path)
            if scope.condition:
                self.fail(
                    "'?duration' no puede aparecer en una condición: PDDL 2.1 solo lo admite "
                    "en la duración y en los efectos numéricos",
                    node,
                    path,
                )
            return DurationVar()
        if op == "variable":
            name = fold(node["name"])
            if scope.variables.get(name) != (NUMBER,):
                self.fail(
                    f"'{name}' no es una variable numérica (ligada con bind a un número)",
                    node,
                    path,
                )
            return VariableValue(Variable(name))
        if op == "time-point":
            return TimePoint(node["point"])
        if op == "#t":
            self.fail(
                "'#t' solo puede aparecer en un efecto continuo: "
                "(increase|decrease <función> (* #t <expresión>))",
                node,
                path,
            )
        args = tuple(
            self.expression(arg, f"{path}.args[{i}]", scope, metric=metric)
            for i, arg in enumerate(node["args"])
        )
        return Arithmetic(op, args)

    def code_call(self, node: JSON, path: str, scope: _Scope) -> CodeCall | None:
        """HPDL: ``(f … ?v …)``, con código y alguna variable numérica de ``bind`` como
        argumento (``None`` si no es así)."""
        function = scope.functions.get(fold(node["function"]))
        args = node["args"]
        if (
            function is None
            or function.code is None
            or len(args) != function.arity
            or any(isinstance(arg, Mapping) for arg in args)
            or not any(_numeric(arg, scope) for arg in args)
        ):
            return None
        return CodeCall(
            function.name,
            tuple(
                VariableValue(Variable(fold(arg)))
                if _numeric(arg, scope)
                else self.term(fold(arg), node, path, scope)
                if isinstance(arg, str)
                else Constant(number_name(arg))
                for arg in args
            ),
        )

    def fluent(self, node: JSON, path: str, scope: _Scope) -> FluentTerm:
        name = fold(node["function"])
        function = scope.functions.get(name)
        if function is None:
            self.fail(f"función '{name}' no declarada", node, path)
        args = node["args"]
        if function.code is not None and any(_numeric(arg, scope) for arg in args):
            self.fail(
                f"todavía no se admite asignar '{name}' con una variable numérica de bind como "
                "argumento",
                node,
                path,
                UnsupportedFeatureError,
            )
        if len(args) != function.arity:
            self.fail(
                f"la función '{name}' espera {function.arity} argumentos y recibe {len(args)}",
                node,
                path,
            )
        if function.code is not None and any(isinstance(arg, Mapping) for arg in args):
            self.fail(
                f"un argumento de '{name}', que tiene código Python, tiene que ser un objeto, una "
                "variable o un número",
                node,
                path,
            )
        if any(not isinstance(arg, str) for arg in args):
            if function.code is None:
                self.fail(
                    f"un número solo puede ser argumento de una función con código Python, y "
                    f"'{name}' no lo tiene",
                    node,
                    path,
                )
            # El número va como una constante con el número escrito: no hay objetos que se
            # llamen así (un nombre empieza por una letra).
            terms = tuple(
                self.term(fold(arg), node, path, scope)
                if isinstance(arg, str)
                else Constant(number_name(arg))
                for arg in args
            )
            return FluentTerm(name, terms)
        terms = tuple(self.term(fold(arg), node, path, scope) for arg in args)
        self.check_argument_types(name, terms, function.parameters, scope, node, path)
        return FluentTerm(name, terms)

    # --- PDDL 2.2 ------------------------------------------------------------------

    def derived_rule(self, node: JSON, path: str, scope: _Scope) -> DerivedRule:
        """Una regla ``:derived``: la cabeza es un predicado declarado, con la misma aridad
        y parámetros de tipos compatibles con los suyos."""
        assert self.domain is not None
        name = fold(node["predicate"])
        predicate = scope.predicates.get(name)
        if predicate is None:
            self.fail(
                f"predicado derivado '{name}' no declarado en :predicates",
                node,
                f"{path}.predicate",
            )
        parameters = self.parameters(node.get("parameters", []), path)
        if len(parameters) != predicate.arity:
            self.fail(
                f"'{name}' espera {predicate.arity} argumentos y la regla declara "
                f"{len(parameters)}",
                node,
                f"{path}.parameters",
            )
        for i, (own, declared) in enumerate(zip(parameters, predicate.parameters, strict=True)):
            if not self.domain.is_subtype(own.types, declared.types):
                self.fail(
                    f"el parámetro '{own.name}' ({' | '.join(own.types)}) no es del tipo "
                    f"{' | '.join(declared.types)} del argumento {i + 1} de '{name}'",
                    node,
                    f"{path}.parameters[{i}]",
                )
        if "code" in node:
            return DerivedRule(name, parameters, And(()), node["code"])
        condition = self.formula(node["condition"], f"{path}.condition", scope.bind(parameters))
        return DerivedRule(name, parameters, condition)

    def check_stratified(self, rules: tuple[DerivedRule, ...], nodes: list[JSON]) -> None:
        """Las reglas tienen que ser estratificables: ningún predicado derivado puede
        depender negativamente de sí mismo, ni directa ni indirectamente.

        Sin esa condición, el valor de los predicados derivados no está bien definido (por
        ejemplo, ``p`` si no ``p``).
        """
        edges: dict[str, set[str]] = {}
        negative: list[tuple[int, str, str]] = []
        for i, rule in enumerate(rules):
            for used, negated in derived_uses(rule.condition, self.derived):
                edges.setdefault(rule.predicate, set()).add(used)
                if negated:
                    negative.append((i, rule.predicate, used))
        for i, head, used in negative:
            if _reaches(edges, used, head):
                cycle = "" if used == head else f", que a su vez depende de '{head}'"
                self.fail(
                    "los predicados derivados no son estratificables: "
                    f"'{head}' depende negativamente de '{used}'{cycle}",
                    nodes[i],
                    f"derived[{i}].condition",
                )

    def basic_atom(self, node: JSON, path: str, scope: _Scope, where: str) -> Atom:
        """Un átomo de un predicado no derivado (en un efecto o en el estado inicial)."""
        if any(isinstance(arg, Mapping) and "variable" in arg for arg in node["args"]):
            self.fail(
                f"una variable con tipo (?x - T) solo puede ir en una condición, no en {where}",
                node,
                path,
            )
        atom = self.atom(node, path, scope)
        if atom.predicate in self.derived:
            self.fail(
                f"el predicado derivado '{atom.predicate}' no puede aparecer en {where}: su "
                "valor se deduce de sus reglas",
                node,
                path,
            )
        return atom

    def instant(self, value: Any, node: JSON, path: str, dates: Calendar) -> float:
        """Un instante del estado inicial: un número o, en HPDL, una fecha."""
        try:
            result = dates.instant(value["date"] if isinstance(value, Mapping) else value)
        except CalendarError as error:
            self.fail(str(error), node, path)
        if result < 0:
            self.fail(
                f'la fecha "{value["date"]}" es anterior al principio (:time-start)', node, path
            )
        return result

    def window(self, node: JSON, path: str, scope: _Scope, dates: Calendar) -> TimeWindow:
        start = self.instant(node["from"], node, f"{path}.from", dates)
        end = self.instant(node["to"], node, f"{path}.to", dates)
        if end < start:
            self.fail(f"la ventana acaba ({end:g}) antes de empezar ({start:g})", node, path)
        atom = self.basic_atom(node["literal"], f"{path}.literal", scope, "una ventana")
        every = node.get("every")
        return TimeWindow(atom, start, end, None if every is None else float(every))

    def timed_literal(self, node: JSON, path: str, scope: _Scope, dates: Calendar) -> TimedLiteral:
        assert self.domain is not None
        temporal = {":durative-actions", ":time"} & set(self.domain.requirements)
        if not temporal and self.domain.language != "hpdl":
            self.fail(
                "los literales iniciales temporizados solo tienen sentido en un dominio "
                "temporal (:durative-actions o :time)",
                node,
                path,
            )
        time = self.instant(node["time"], node, f"{path}.time", dates)
        literal = node["literal"]
        where = "un literal inicial temporizado"
        if literal["op"] == "not":
            atom = self.basic_atom(literal["arg"], f"{path}.literal.arg", scope, where)
            return TimedLiteral(time, atom, positive=False)
        return TimedLiteral(time, self.basic_atom(literal, f"{path}.literal", scope, where))

    # --- Procesos y eventos (PDDL+) --------------------------------------------------

    def process(self, node: JSON, path: str, scope: _Scope) -> Process:
        parameters = self.parameters(node.get("parameters", []), path)
        inner = scope.bind(parameters)
        precondition: Formula = And()
        effect: DurativeEffect = DurativeAnd()
        if "precondition" in node:
            precondition = self.formula(node["precondition"], f"{path}.precondition", inner)
        if "effect" in node:
            effect = self.process_effect(node["effect"], f"{path}.effect", inner)
        return Process(fold(node["name"]), parameters, precondition, effect)

    def process_effect(self, node: JSON, path: str, scope: _Scope) -> DurativeEffect:
        """Efectos continuos (``(increase|decrease f (* #t e))``), y ``and`` y ``forall`` de
        ellos."""
        op = node["op"]
        if op == "and":
            return DurativeAnd(
                tuple(
                    self.process_effect(arg, f"{path}.args[{i}]", scope)
                    for i, arg in enumerate(node["args"])
                )
            )
        if op == "forall":
            parameters, inner = self.quantified(node, path, scope)
            return DurativeForallEffect(
                parameters, self.process_effect(node["arg"], f"{path}.arg", inner)
            )
        return self.continuous_effect(node, path, scope)

    def event(self, node: JSON, path: str, scope: _Scope) -> Event:
        parameters = self.parameters(node.get("parameters", []), path)
        inner = scope.bind(parameters)
        precondition: Formula = And()
        effect: Effect = And()
        if "precondition" in node:
            precondition = self.formula(node["precondition"], f"{path}.precondition", inner)
        if "effect" in node:
            effect = self.effect(node["effect"], f"{path}.effect", inner)
        return Event(fold(node["name"]), parameters, precondition, effect)

    # --- Acciones durativas ---------------------------------------------------------

    def durative_action(self, node: JSON, path: str, scope: _Scope) -> DurativeAction:
        parameters = self.parameters(node.get("parameters", []), path)
        inner = scope.bind(parameters, durative=True)
        duration = tuple(
            self.duration_constraint(c, f"{path}.duration[{i}]", inner)
            for i, c in enumerate(node["duration"])
        )
        condition: DurativeCondition = DurativeAnd()
        effect: DurativeEffect = DurativeAnd()
        if "condition" in node:
            condition = self.timed_condition(node["condition"], f"{path}.condition", inner)
        if "effect" in node:
            effect = self.timed_effect(node["effect"], f"{path}.effect", inner)
        return DurativeAction(fold(node["name"]), parameters, duration, condition, effect)

    def hpdl_durative_action(
        self, node: JSON, path: str, scope: _Scope, signatures: Signatures
    ) -> DurativeAction:
        """Como en PDDL, pero cada momento de la condición puede ligar variables que no son
        parámetros: pasan a un ``exists`` de ese momento."""
        assert self.domain is not None
        parameters = self.parameters(node.get("parameters", []), path)
        node, objects, numeric = durative_variables(
            self, signatures, parameters, node, path, self.domain
        )
        free = [p for group in objects.values() for p in group]
        inner = scope.bind((*free, *(Parameter(n, (NUMBER,)) for n in numeric)))
        action = self.durative_action(node, path, inner)
        if not free:
            return action
        by_time = {_TIMES[time]: group for time, group in objects.items() if group}

        def bound(condition: DurativeCondition) -> DurativeCondition:
            if isinstance(condition, TimedCondition) and condition.time in by_time:
                return replace(condition, arg=Exists(by_time[condition.time], condition.arg))
            return condition

        assert isinstance(action.condition, DurativeAnd)
        args = tuple(bound(arg) for arg in action.condition.args)  # type: ignore[arg-type]
        return replace(action, condition=DurativeAnd(args))

    def duration_constraint(self, node: JSON, path: str, scope: _Scope) -> DurationConstraint:
        value = self.expression(node["value"], f"{path}.value", scope)
        if _uses_duration(value):
            self.fail("la duración no puede depender de '?duration'", node, f"{path}.value")
        return DurationConstraint(node["comparator"], value, node.get("time"))

    def timed_condition(self, node: JSON, path: str, scope: _Scope) -> DurativeCondition:
        op = node["op"]
        if op == "and":
            return DurativeAnd(
                tuple(
                    self.timed_condition(arg, f"{path}.args[{i}]", scope)
                    for i, arg in enumerate(node["args"])
                )
            )
        if op == "forall":
            parameters, inner = self.quantified(node, path, scope)
            return DurativeForall(
                parameters, self.timed_condition(node["arg"], f"{path}.arg", inner)
            )
        if op == "preference":  # el esquema garantiza que envuelve una condición con momento
            arg = self.timed_condition(node["arg"], f"{path}.arg", scope)
            assert isinstance(arg, TimedCondition)
            return Preference(_preference_name(node), arg)
        time = _TIMES[op]
        return TimedCondition(time, self.formula(node["arg"], f"{path}.arg", scope.in_condition()))

    # --- Restricciones de trayectoria (PDDL 3) ---------------------------------------

    def constraint(self, node: JSON, path: str, scope: _Scope) -> Constraint:
        """Una restricción: el esquema ya garantiza la forma (sin anidar operadores modales
        ni preferencias, y sin preferencias en las del dominio)."""
        op = node["op"]
        if op == "and":
            return ConstraintAnd(
                tuple(
                    self.constraint(arg, f"{path}.args[{i}]", scope)
                    for i, arg in enumerate(node["args"])
                )
            )
        if op == "forall":
            parameters, inner = self.quantified(node, path, scope)
            return ConstraintForall(parameters, self.constraint(node["arg"], f"{path}.arg", inner))
        if op == "preference":
            arg = self.constraint(node["arg"], f"{path}.arg", scope)
            return Preference(_preference_name(node), arg)
        formulas: tuple[Formula, ...]
        if "arg" in node:
            formulas = (self.formula(node["arg"], f"{path}.arg", scope),)
        else:
            formulas = tuple(
                self.formula(arg, f"{path}.args[{i}]", scope) for i, arg in enumerate(node["args"])
            )
        if op == "hold-during":
            if node["from"] > node["to"]:
                self.fail("'hold-during' necesita un intervalo con inicio ≤ fin", node, path)
            times: tuple[float, ...] = (float(node["from"]), float(node["to"]))
        elif "time" in node:
            times = (float(node["time"]),)
        else:
            times = ()
        return TrajectoryConstraint(op, formulas, times)

    def timed_effect(self, node: JSON, path: str, scope: _Scope) -> DurativeEffect:
        op = node["op"]
        if op == "and":
            return DurativeAnd(
                tuple(
                    self.timed_effect(arg, f"{path}.args[{i}]", scope)
                    for i, arg in enumerate(node["args"])
                )
            )
        if op == "forall":
            parameters, inner = self.quantified(node, path, scope)
            return DurativeForallEffect(
                parameters, self.timed_effect(node["arg"], f"{path}.arg", inner)
            )
        if op == "when":
            condition = self.timed_condition(node["condition"], f"{path}.condition", scope)
            arg = self.timed_effect(node["arg"], f"{path}.arg", scope)
            if START in _effect_times(arg) and _condition_times(condition) - {START}:
                self.fail(
                    "un efecto 'at start' solo puede depender de condiciones 'at start'",
                    node,
                    path,
                )
            return DurativeWhen(condition, arg)
        if op in ("at-start", "at-end"):
            return TimedEffect(_TIMES[op], self.effect(node["arg"], f"{path}.arg", scope))
        return self.continuous_effect(node, path, scope)

    def continuous_effect(self, node: JSON, path: str, scope: _Scope) -> ContinuousEffect:
        """``(increase|decrease f #t)`` o ``(increase|decrease f (* ... #t ...))``: el ritmo es
        1 o el producto del resto de factores."""
        value = node["value"]
        form = "(increase|decrease <función> (* #t <expresión>))"
        if value["op"] == "#t":
            rate: Expression = Number(1.0)
        elif value["op"] == "*" and sum(arg["op"] == "#t" for arg in value["args"]) == 1:
            factors = tuple(
                self.expression(arg, f"{path}.value.args[{i}]", scope)
                for i, arg in enumerate(value["args"])
                if arg["op"] != "#t"
            )
            rate = factors[0] if len(factors) == 1 else Arithmetic("*", factors)
        else:
            self.fail(f"un efecto continuo tiene la forma {form}", node, f"{path}.value")
        fluent = self.fluent(node["fluent"], f"{path}.fluent", scope)
        return ContinuousEffect(node["op"], fluent, rate)

    def quantified(
        self, node: JSON, path: str, scope: _Scope
    ) -> tuple[tuple[Parameter, ...], _Scope]:
        parameters = self.parameters(node["parameters"], path)
        for i, parameter in enumerate(parameters):
            if parameter.name in scope.variables:
                self.fail(
                    f"la variable '{parameter.name}' ya está ligada fuera del cuantificador",
                    node["parameters"][i],
                    f"{path}.parameters[{i}]",
                )
        return parameters, scope.bind(parameters)

    def atom(self, node: JSON, path: str, scope: _Scope) -> Atom:
        name = fold(node["predicate"])
        predicate = scope.predicates.get(name)
        if predicate is None:
            self.fail(f"predicado '{name}' no declarado", node, path)
        args = node["args"]
        if len(args) != predicate.arity:
            self.fail(
                f"'{name}' espera {predicate.arity} argumentos y recibe {len(args)}", node, path
            )
        terms = tuple(
            self.term(fold(arg["variable"] if isinstance(arg, Mapping) else arg), node, path, scope)
            for arg in args
        )
        self.check_argument_types(name, terms, predicate.parameters, scope, node, path)
        return Atom(name, terms)

    def check_argument_types(
        self,
        name: str,
        terms: tuple[Term, ...],
        parameters: tuple[Parameter, ...],
        scope: _Scope,
        node: JSON,
        path: str,
    ) -> None:
        """Las constantes de ``terms`` tienen que ser del tipo de los ``parameters``."""
        assert self.domain is not None
        for position, (term, parameter) in enumerate(zip(terms, parameters, strict=True)):
            if isinstance(term, Constant):
                own = scope.objects[term.name]
                if not self.domain.is_subtype(own, parameter.types):
                    self.fail(
                        f"'{term.name}' ({' | '.join(own)}) no es del tipo "
                        f"{' | '.join(parameter.types)} que espera el argumento "
                        f"{position + 1} de '{name}'",
                        node,
                        path,
                    )

    def term(self, name: str, node: JSON, path: str, scope: _Scope) -> Term:
        if name.startswith("?"):
            if name not in scope.variables:
                self.fail(
                    f"la variable '{name}' no está ligada (no es un parámetro ni una variable "
                    "cuantificada)",
                    node,
                    path,
                )
            return Variable(name)
        if name not in scope.objects:
            self.fail(f"objeto o constante '{name}' no declarado", node, path)
        return Constant(name)


def _numeric(arg: object, scope: _Scope) -> bool:
    """``True`` si ``arg`` es una variable numérica de ``bind`` (HPDL)."""
    return isinstance(arg, str) and scope.variables.get(fold(arg)) == (NUMBER,)


#: Momento de cada operador temporal del JSON.
_TIMES = {"at-start": START, "at-end": END, "over-all": ALL}


def _reaches(edges: Mapping[str, set[str]], start: str, goal: str) -> bool:
    """``True`` si hay un camino (quizá vacío) de ``start`` a ``goal``."""
    seen, pending = {start}, [start]
    while pending:
        current = pending.pop()
        if current == goal:
            return True
        for following in edges.get(current, ()):
            if following not in seen:
                seen.add(following)
                pending.append(following)
    return False


def _uses_duration(expression: Expression) -> bool:
    if isinstance(expression, DurationVar):
        return True
    if isinstance(expression, Arithmetic):
        return any(_uses_duration(arg) for arg in expression.args)
    return False


def _condition_times(condition: DurativeCondition) -> set[str]:
    """Momentos en que se comprueba alguna parte de la condición."""
    if isinstance(condition, TimedCondition):
        return {condition.time}
    if isinstance(condition, DurativeForall):
        return _condition_times(condition.arg)
    if isinstance(condition, Preference):
        assert isinstance(condition.arg, TimedCondition)
        return {condition.arg.time}
    return set().union(*(_condition_times(arg) for arg in condition.args))  # type: ignore[arg-type]


def _effect_times(effect: DurativeEffect) -> set[str]:
    """Momentos en que actúa alguna parte del efecto (``all`` para los continuos)."""
    if isinstance(effect, TimedEffect):
        return {effect.time}
    if isinstance(effect, ContinuousEffect):
        return {ALL}
    if isinstance(effect, DurativeForallEffect | DurativeWhen):
        return _effect_times(effect.arg)
    return set().union(*(_effect_times(arg) for arg in effect.args))  # type: ignore[arg-type]


def _preference_name(node: JSON) -> str | None:
    """Nombre de una preferencia, en minúsculas como el resto de nombres (``None`` si no
    tiene)."""
    name = node.get("name")
    return None if name is None else fold(str(name))
