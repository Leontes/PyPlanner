# Formato JSON de entrada (versión 12)

[English](../en/json-format.md) · **Español**

El planificador recibe los dominios y problemas en JSON. Este documento es el contrato para
cualquier componente que quiera generar ese JSON sin pasar por PDDL. El esquema formal
está en [`src/pyplanner/schema/pddl.schema.json`](../../src/pyplanner/schema/pddl.schema.json)
(JSON Schema 2020-12). Si este documento y el esquema no coinciden, manda el esquema.

## Flujo

```
fichero PDDL ──(fase 1: pyplanner.pddl)──► JSON ──(fase 2: pyplanner.loader)──► AST
                                            ▲
                     otro componente ───────┘
```

- **Fase 1** (`parse_pddl`, `parse_file`, `pyplanner parse`): solo sintaxis. Conserva la
  estructura del PDDL.
- **Fase 2** (`load_domain`, `load_problem`): valida el documento con el esquema, comprueba
  los requisitos y hace la validación semántica. No da por bueno el JSON que recibe.
- **Conversor inverso** (`write_pddl`): JSON → PDDL, por ejemplo para validar con VAL.

## Convenciones

- Cada documento es un dominio (`"kind": "domain"`), un problema (`"kind": "problem"`) o
  un plan (`"kind": "plan"`, la salida del planificador).
- `version` es la versión del formato:
  - v1: STRIPS;
  - v2: PDDL 1.2, subconjunto ADL;
  - v3: PDDL 2.1 numérico y costes de acción (`:action-costs`);
  - v4: PDDL 2.1 temporal (acciones durativas);
  - v5: PDDL 2.2 (predicados derivados y literales iniciales temporizados);
  - v6: PDDL 3 (restricciones de trayectoria, preferencias, `is-violated` y funciones de
    objetos);
  - v7: PDDL+ (procesos, eventos y literales negados en el estado inicial);
  - v8: HPDL, el lenguaje jerárquico de SIADEX, en documentos con `"language": "hpdl"` (ver
    [HPDL](#hpdl-v8));
  - v9: planes jerárquicos, con su descomposición;
  - v10: `maintain` y `release` en los efectos de una acción durativa, y las fechas de los pasos
    de un plan con calendario;
  - v11: números como argumentos de una función, en HPDL (los de las funciones con código
    Python, como `(doble 21)`);
  - v12 (actual): los instantes de la descomposición de un plan jerárquico con tiempo (ver
    [Plan](#plan-salida)).

  Cada versión solo **añade** construcciones, así que un documento v1 sigue siendo
  válido.
- Los nombres empiezan por una letra y siguen con letras, dígitos, `-` o `_`. Hasta la v7, las
  letras son las del alfabeto inglés; desde la v8, de cualquier alfabeto. La fase 2 pasa a
  minúsculas las letras ASCII, porque PDDL y HPDL no las distinguen. En HPDL, como en SIADEX,
  las demás letras sí se distinguen.
- **Cada nombre se declara una sola vez, en cualquier sitio:** el dominio, el problema, los
  tipos (incluido `object`), las constantes, los objetos, los predicados, las funciones,
  las acciones, los procesos, los eventos y las tareas compuestas (v8) no pueden compartir
  nombre. El error dice qué era el nombre repetido
  (`el nombre 'satellite' ya se ha definido previamente como nombre del dominio`). La única
  excepción son las preferencias, que pueden compartir nombre entre sí (pero no con otra
  cosa). Las variables (`?x`) tienen su propio ámbito.
- Los argumentos de un átomo son cadenas: una **variable** si empieza por `?` y un
  **objeto o constante** en otro caso.
- Los nodos de fórmulas y efectos llevan un campo `op` que indica su tipo.
- Cualquier nodo puede llevar `loc` (`{"line", "column"}`) con su posición en el PDDL
  original, y el documento puede llevar `source` con el nombre del fichero. Ambos son
  opcionales y solo sirven para los mensajes de error.
- No se admiten campos que no estén en el esquema (`additionalProperties: false`).

## Dominio

| Campo | Obligatorio | Contenido |
|-------|-------------|-----------|
| `version`, `kind`, `name` | sí | |
| `requirements` | no | lista de requisitos (`":strips"`…). Vacía equivale a `:strips` |
| `types` | no | `[{"name": "truck", "parent": "vehicle"}, {"name": "place"}, ...]`; sin `parent`, el supertipo es `object` |
| `constants` | no | `[{"name": "home", "type": "place"}, ...]` |
| `predicates` | no | `[{"name": "at", "parameters": [{"name": "?x", "type": "truck"}, ...]}, ...]` |
| `functions` | no | funciones numéricas, con la misma forma que `predicates` (v3) |
| `actions` | no | ver abajo |
| `durative_actions` | no | acciones durativas (v4); ver [Acciones durativas](#acciones-durativas-v4) |
| `derived` | no | reglas de predicados derivados (v5); ver [PDDL 2.2](#pddl-22-v5) |
| `constraints` | no | restricciones de trayectoria duras (v6); ver [PDDL 3](#pddl-3-v6) |
| `processes`, `events` | no | procesos y eventos (v7); ver [PDDL+](#pddl-v7) |

Una acción tiene `name`, `parameters` y, opcionalmente, `precondition` (una fórmula) y
`effect` (un efecto). Si falta alguno de los dos, se toma como vacío. Las acciones y las
acciones durativas comparten espacio de nombres.

## Problema

| Campo | Obligatorio | Contenido |
|-------|-------------|-----------|
| `version`, `kind`, `name` | sí | |
| `domain` | sí | nombre del dominio; tiene que coincidir con el dominio cargado |
| `goal` | sí (en HPDL, no) | fórmula. En HPDL es un objetivo de estado opcional, que se comprueba al acabar |
| `tasks_goal` | en HPDL, sí | la red objetivo (v8); ver [HPDL](#hpdl-v8) |
| `requirements` | no | se suman a los del dominio |
| `objects` | no | como `constants`. No pueden repetir ningún nombre del dominio (ni una constante) |
| `init` | no | lista de átomos sin variables, de valores iniciales `{"op": "=", "fluent": …, "value": 3.5}` (v3), de literales iniciales temporizados `{"op": "at", "time": 10, "literal": …}` (v5) y de literales negados `{"op": "not", "arg": <átomo>}` (v7, redundantes) |
| `metric` | no | `{"direction": "minimize" \| "maximize", "expression": …}` (v3) |
| `constraints` | no | restricciones de trayectoria, que pueden ser preferencias (v6); ver [PDDL 3](#pddl-3-v6) |

## Tipos (v2)

- `type` es opcional en constantes, objetos y parámetros (de acciones, predicados y
  cuantificadores). Si falta, el tipo es `object`.
- Una lista de tipos equivale a `(either ...)`: `{"name": "?x", "type": ["truck", "plane"]}`.
- Un supertipo que no se declara como tipo se declara implícitamente, con supertipo
  `object`.
- La fase 2 comprueba que las constantes y los objetos que aparecen en los átomos tienen
  un tipo compatible con el del predicado.

## Modo estricto

Toda construcción tiene que tener su requisito declarado, en el dominio o en el problema.
Las reglas están en `pyplanner/requirements.py`:

| Construcción | Requisito |
|--------------|-----------|
| `types`, o `type` en cualquier declaración | `:typing` |
| `not` sobre un átomo o una igualdad, en una fórmula | `:negative-preconditions` |
| `not` sobre una fórmula compuesta, `or`, `imply` | `:disjunctive-preconditions` |
| `exists` | `:existential-preconditions` |
| `forall` en una fórmula | `:universal-preconditions` |
| `=` | `:equality` |
| `forall` o `when` en un efecto | `:conditional-effects` |
| `functions`, valores iniciales, `compare`, efectos numéricos, `metric` | `:numeric-fluents` |
| perfil de costes de acción: `functions` y sus valores iniciales, `increase` de `(total-cost)` con un número o una función, `minimize (total-cost)` | `:numeric-fluents` o `:action-costs` |
| `durative_actions` | `:durative-actions` |
| duración con `<=` o `>=`, varias restricciones o `time` | `:duration-inequalities` |
| efecto continuo | `:continuous-effects` |
| `derived` | `:derived-predicates` |
| literal inicial temporizado (`at` en `init`) | `:timed-initial-literals` |
| `constraints` y sus operadores modales | `:constraints` |
| `preference`, `is-violated` | `:preferences` |
| funciones con `type`, términos de función como argumento, `assign` de un objeto o `undefined`, valores iniciales de objeto | `:object-fluents` |
| métrica de números, aritmética e `is-violated` | `:numeric-fluents` o `:preferences` |
| `processes`, `events` | `:time` |

- `not` en un efecto es un borrado STRIPS y no necesita nada, y un literal negado en
  `init`, tampoco.
- Los efectos continuos de un proceso necesitan `:time` y `:numeric-fluents`, no
  `:continuous-effects` (que es el de las acciones durativas).
- `:adl` y `:quantified-preconditions` equivalen a sus requisitos componentes, y
  `:fluents` equivale a `:numeric-fluents`.

## Fórmulas y efectos

| `op` | Campos | Dónde puede aparecer | Desde |
|------|--------|----------------------|-------|
| `atom` | `predicate`, `args` | fórmulas, efectos, `init` | v1 |
| `and` | `args` (lista de nodos) | fórmulas, efectos | v1 |
| `not` | `arg` (un átomo) | efectos (borrado) | v1 |
| `not` | `arg` (una fórmula) | fórmulas | v2 |
| `or` | `args` | fórmulas | v2 |
| `imply` | `args` (exactamente 2) | fórmulas | v2 |
| `exists`, `forall` | `parameters` (al menos 1), `arg` (una fórmula) | fórmulas | v2 |
| `=` | `args` (exactamente 2 términos) | fórmulas | v2 |
| `forall` | `parameters`, `arg` (un efecto) | efectos | v2 |
| `when` | `condition` (fórmula), `arg` (solo `atom`, `not`, `and` y efectos numéricos) | efectos | v2 |
| `compare` | `comparator` (`<`, `<=`, `=`, `>=`, `>`), `left`, `right` (expresiones) | fórmulas | v3 |
| `increase`, `decrease`, `assign`, `scale-up`, `scale-down` | `fluent` (término de función), `value` (expresión) | efectos | v3 |

## Expresiones numéricas (v3)

| `op` | Campos | Notas |
|------|--------|-------|
| `num` | `value` | número |
| `fluent` | `function`, `args` | término de función, p. ej. `{"op": "fluent", "function": "fuel", "args": ["?a"]}` |
| `+`, `*` | `args` (dos o más) | |
| `-` | `args` (uno o dos) | con uno, cambio de signo |
| `/` | `args` (dos) | |
| `total-time` | — | duración del plan; **solo en la métrica**. En un plan secuencial, cada acción dura una unidad |
| `duration` | — | `?duration`, la duración de la acción (v4); **solo dentro de una acción durativa**, y no en su propia duración |
| `#t` | — | tiempo transcurrido (v4); **solo en un efecto continuo** |

- `=` entre dos objetos o variables es la igualdad de `:equality` (`{"op": "=", "args": […]}`);
  entre expresiones es una comparación (`{"op": "compare", "comparator": "=", …}`).
- Los efectos numéricos se evalúan con los valores del estado **anterior** a la acción.
- Una función sin valor inicial está indefinida.

Otras restricciones:

- Una variable cuantificada no puede llevar el nombre de otra variable ya ligada (un
  parámetro o un cuantificador exterior). Dos cuantificadores hermanos sí pueden usar el
  mismo nombre.
- La condición de `when` se evalúa sobre el estado **anterior** a la acción.

## Acciones durativas (v4)

Una acción durativa tiene `name`, `parameters`, `duration` y, opcionalmente, `condition` y
`effect` (si faltan, son vacíos):

```json
{
  "name": "drive",
  "parameters": [{"name": "?t", "type": "truck"}, {"name": "?from", "type": "place"}, {"name": "?to", "type": "place"}],
  "duration": [{"comparator": "=", "value": {"op": "fluent", "function": "time-to-drive", "args": ["?from", "?to"]}}],
  "condition": {"op": "and", "args": [
    {"op": "at-start", "arg": {"op": "atom", "predicate": "at", "args": ["?t", "?from"]}},
    {"op": "over-all", "arg": {"op": "atom", "predicate": "road", "args": ["?from", "?to"]}}
  ]},
  "effect": {"op": "and", "args": [
    {"op": "at-start", "arg": {"op": "not", "arg": {"op": "atom", "predicate": "at", "args": ["?t", "?from"]}}},
    {"op": "at-end", "arg": {"op": "atom", "predicate": "at", "args": ["?t", "?to"]}},
    {"op": "decrease", "fluent": {"op": "fluent", "function": "fuel", "args": ["?t"]},
     "value": {"op": "*", "args": [{"op": "#t"}, {"op": "num", "value": 2}]}}
  ]}
}
```

- **`duration`** es la conjunción de las restricciones de duración, cada una
  `{"comparator": "=" | "<=" | ">=", "value": <expresión>}`. Con `"time": "start" | "end"`,
  la expresión se evalúa al empezar o al terminar la acción (`(at end (<= ?duration …))`);
  sin `time`, al empezar. Vacía si la acción no tiene restricciones (`:duration ()`).
- **Condiciones** (`condition`):

  | `op` | Campos | Significado |
  |------|--------|-------------|
  | `at-start`, `at-end` | `arg` (fórmula) | cierta al empezar / al terminar |
  | `over-all` | `arg` (fórmula) | cierta durante toda la acción (sin incluir los extremos) |
  | `and` | `args` (condiciones) | |
  | `forall` | `parameters`, `arg` (una condición) | |

- **Efectos** (`effect`):

  | `op` | Campos | Significado |
  |------|--------|-------------|
  | `at-start`, `at-end` | `arg` (`atom`, `not`, `and` o efecto numérico) | al empezar / al terminar |
  | `increase`, `decrease` | `fluent`, `value` con `#t` | **efecto continuo**: `value` es `#t` o un producto con `#t` como factor (`(* #t 2)`); la función cambia a ese ritmo mientras dura la acción |
  | `and` | `args` (efectos) | |
  | `forall` | `parameters`, `arg` (un efecto) | |
  | `when` | `condition` (una condición con momentos), `arg` (efectos con momento o continuos) | un efecto `at start` solo puede depender de condiciones `at start` |

- `?duration` (`{"op": "duration"}`) puede aparecer en los valores de los efectos numéricos
  de la acción, pero no en sus condiciones ni en su propia duración. Así lo define la
  gramática de PDDL 2.1, y VAL no valida planes de dominios que lo usen en condiciones.
- En PDDL, `(at start X)` se distingue de un átomo del predicado `at` porque `X` es una
  lista.
- El conversor inverso escribe una condición o un efecto ausentes como `(and)`, porque VAL
  no acepta `:condition ()`.

## PDDL 2.2 (v5)

**Predicados derivados.** Cada regla `(:derived (p ?x - t …) <fórmula>)` es un elemento de
`derived`:

```json
{"predicate": "fed", "parameters": [{"name": "?l", "type": "line"}],
 "condition": {"op": "exists", "parameters": [{"name": "?x", "type": "device"}],
               "arg": {"op": "atom", "predicate": "closed", "args": ["?x"]}}}
```

- El predicado se declara también en `predicates`. La regla tiene su misma aridad, y cada
  parámetro, un tipo compatible con el declarado.
- Varias reglas del mismo predicado se suman: el átomo es cierto si lo hace cierto alguna.
- La condición es una fórmula cualquiera, con las variables de la cabeza ligadas, y puede
  usar otros predicados derivados (también el suyo: reglas recursivas).
- Un predicado derivado puede aparecer en precondiciones, condiciones y objetivos, pero
  **no en efectos ni en `init`**: su valor se deduce siempre de los demás hechos.
- Las reglas tienen que ser **estratificables**: ningún predicado derivado puede depender
  negativamente de sí mismo, directa o indirectamente. Una dependencia es negativa si el
  átomo está bajo un número impar de `not` (el antecedente de `imply` cuenta como uno).

**Literales iniciales temporizados** (TIL). `(at 10 (visible a s))` en `:init` es
`{"op": "at", "time": 10, "literal": <átomo>}`, y `(at 20 (not (visible a s)))` lleva
`{"op": "not", "arg": <átomo>}` como `literal`.

- En el instante `time` (≥ 0), el hecho pasa a ser cierto (o falso, con `not`) sin que lo
  cause ninguna acción.
- Solo en dominios temporales (`:durative-actions`): en un plan secuencial no hay tiempo.
- No pueden afectar a predicados derivados, ni dar a un hecho los dos valores en el mismo
  instante. Repetir un mismo literal no tiene efecto.
- En PDDL, `(at <número> …)` es siempre un TIL: un objeto no puede llamarse como un número.

## PDDL 3 (v6)

**Preferencias.** `{"op": "preference", "name": "p1", "arg": …}`; `name` es opcional (una
preferencia sin nombre no se puede citar en la métrica). Varias preferencias pueden
compartir nombre, y una dentro de un `forall` lo comparte con todas sus instancias. Solo
pueden ir:

- en la conjunción exterior (`and`, `forall`) del objetivo y de las precondiciones, con una
  fórmula como `arg`;
- en las condiciones de una acción durativa, envolviendo una condición con momento
  (`at-start`, `at-end` u `over-all`);
- en las restricciones del problema, envolviendo una restricción.

Nunca dentro de `or`, `not`, `imply`, `exists` ni de otra preferencia.

**Restricciones de trayectoria.** Se cumplen sobre la secuencia de estados del plan (el
inicial y el que deja cada paso). Los operadores modales no se anidan: van directamente en
`constraints` o dentro de `and`, `forall` y (solo en el problema) `preference`.

| `op` | Campos | Significado |
|------|--------|-------------|
| `at-end` | `arg` | φ en el estado final |
| `always` | `arg` | φ en todos los estados |
| `sometime` | `arg` | φ en algún estado |
| `at-most-once` | `arg` | φ es cierta en un solo tramo de estados seguidos, como mucho |
| `sometime-after` | `args` [φ, ψ] | si φ en un estado, ψ en ese o en uno posterior |
| `sometime-before` | `args` [φ, ψ] | si φ en un estado, ψ en uno estrictamente anterior |
| `within` | `time`, `arg` | φ en algún estado de instante ≤ `time` |
| `hold-after` | `time`, `arg` | φ en todos los estados de instante > `time` |
| `hold-during` | `from`, `to`, `arg` | φ en todos los estados de instante en [`from`, `to`) |
| `always-within` | `time`, `args` [φ, ψ] | cada vez que φ, ψ en un plazo de `time` |

En un dominio sin acciones durativas, el instante de un estado es el número de pasos del
plan hasta él. Los instantes son ≥ 0, y en `hold-during`, `from` ≤ `to`. Las restricciones
del dominio son siempre duras: no admiten preferencias.

**Funciones de objetos** (`:object-fluents`, PDDL 3.1). Una función con `type` (un tipo o
una lista de tipos) toma objetos como valor: `{"name": "loc", "parameters": […], "type":
"place"}`. Sin `type`, es numérica.

- Un argumento de un átomo o de una igualdad puede ser un término de función:
  `{"op": "atom", "predicate": "at", "args": [{"op": "fluent", "function": "loc", "args":
  ["?r"]}]}`.
- `{"op": "assign", "fluent": …, "value": …}` toma como valor un objeto, una variable, otro
  término de función o `{"op": "undefined"}`.
- Valor inicial: `{"op": "=", "fluent": …, "value": "a"}`.
- `=` entre un término y un objeto o una variable es una igualdad (`"op": "="`); entre dos
  funciones, la fase 1 no sabe si son numéricas y la escribe como comparación (`compare`),
  que la fase 2 interpreta según las declaraciones.

La fase 2 las **compila a predicados** antes de construir el AST (ver
`pyplanner/loader/object_fluents.py`): `(loc ?r) - place` pasa a ser el predicado `(loc ?r
?value - place)`, y cada término se sustituye por una variable ligada con `exists` (o con
`forall` y `when` en los efectos). No se admiten en la métrica, en las duraciones ni en los
efectos continuos. Como VAL no admite funciones de objetos, los planes se validan contra el
documento compilado, escrito con el conversor inverso.

**`is-violated`.** `{"op": "is-violated", "name": "p1"}` es el número de incumplimientos de
la preferencia `p1` (de todas sus instancias), y solo puede aparecer en la métrica. El
nombre tiene que ser el de alguna preferencia del dominio o del problema.

## PDDL+ (v7)

**Procesos.** `(:process p :parameters (…) :precondition <fórmula> :effect <efecto>)` es un
elemento de `processes`. Mientras se cumple la precondición, sus efectos continuos cambian
las funciones con el paso del tiempo:

```json
{"name": "moving", "parameters": [],
 "precondition": {"op": "atom", "predicate": "running", "args": []},
 "effect": {"op": "increase", "fluent": {"op": "fluent", "function": "d", "args": []},
            "value": {"op": "*", "args": [{"op": "#t"},
                                          {"op": "fluent", "function": "v", "args": []}]}}}
```

- El efecto solo tiene efectos continuos (`increase` o `decrease` con `#t`, con la misma
  forma que los de las acciones durativas: `#t` o `(* #t <expresión>)`), y `and` y
  `forall` de ellos.
- La precondición es una fórmula sin preferencias.

**Eventos.** `(:event e :parameters (…) :precondition <fórmula> :effect <efecto>)` es un
elemento de `events`, con la forma de una acción: sucede en cuanto se cumple su
precondición, con efectos instantáneos (sin `#t`).

**Literales negados en el estado inicial.** `(not (p))` en `:init` (válido en PDDL 3.1) es
`{"op": "not", "arg": <átomo>}`. Es redundante, porque lo que no se declara es falso, pero
no puede negar un hecho que el mismo `init` declara cierto.

## HPDL (v8)

Un documento HPDL lleva `"language": "hpdl"`; sin ese campo, o con `"pddl"`, es PDDL. Los genera
la fase 1 de HPDL (`pyplanner parse dominio.hpdl`); el lenguaje está descrito en
[HPDL](hpdl.md). Lo de esta sección solo puede aparecer en un documento HPDL: en uno PDDL, la
validación da un error que dice dónde.

**Documento.**

| Campo | Dónde | Contenido |
|-------|-------|-----------|
| `language` | dominio y problema | `"hpdl"` |
| `spelling` | dominio y problema | grafía declarada de los nombres que no la tienen en minúsculas: `{"camión": "Camión"}` |
| `tasks` | dominio | tareas compuestas |
| `tasks_goal` | problema (obligatoria) | la red objetivo |
| `tasks_goal_meta` | problema | metadatos de la red objetivo |
| `customization` | dominio y problema | `{"time_unit": "minutes", "time_format": "%d/%m/%Y %H:%M:%S", "time_start": …, "time_horizon_limit": …, "time_horizon_relative": …}` |
| `pyinit` | dominio y problema | el código de `:PyInit` |

Un dominio HPDL puede llevar además `processes` y `events`, con el mismo formato que en PDDL+ (ver
[PDDL+](#pddl-v7)).

**Tareas y métodos.**

```json
{"name": "llevar", "parameters": [{"name": "?v", "type": "vehiculo"}], "cut": true,
 "methods": [{"name": "directo", "precondition": <fórmula>, "network": <red>}]}
```

- `cut` y `random` son opcionales. Con `cut`, el primer método que se cumple descarta los
  demás; con `random`, se prueban en orden aleatorio.
- Tareas y métodos pueden llevar `meta`: `[{"name": "nota", "text": "…"}]`.
- La precondición de un método es opcional (cierta si falta) y puede usar variables que no son
  parámetros de la tarea.

**Redes.** Cada nodo tiene `kind`:

| `kind` | Campos | En HPDL |
|--------|--------|---------|
| `task` | `name`, `args`, `immediate` | `(t a ?x)`; con `immediate`, `! (t a ?x)` |
| `sequence` | `children`, `constraints` | `( … )` |
| `parallel` | `children`, `constraints` | `[ … ]` |
| `permutation` | `children`, `constraints` | `< … >` |
| `inline` | `condition`, `effect`, `cut`, `immediate` | `(:inline φ ε)`; con `cut`, `(:!inline φ ε)` |
| `achieve` | `condition`, `immediate` | `(:achieve φ)` |

`constraints` son las restricciones de tiempo de un bloque, que valen para cada una de sus
tareas, también las de los bloques que tiene dentro: `{"variable": "start" | "end" | "duration", "comparator": "<=", "value": <expresión>}`.

**Fórmulas, efectos y expresiones.**

- Fórmulas:
  - `{"op": "cut", "arg": φ}`;
  - `{"op": "sortby", "keys": [{"variable": "?d", "order": "asc"}], "arg": φ}`;
  - `{"op": "bind", "variable": "?d", "value": <expresión o término>}`;
  - `{"op": "print", "args": [{"text": "…"}, "?x", <fórmula>]}`;
  - `{"op": "!=", "args": [t1, t2]}`, y `compare` con `"comparator": "!="`.
- Los argumentos de átomos y tareas pueden ser, además de términos, variables con tipo:
  `{"variable": "?y", "type": "pieza"}`.
- Efectos: `{"op": "maintain", "arg": <átomo>}` y `{"op": "release", "arg": <átomo>}`; desde la
  v10, también en un momento de una acción durativa (`at-start`, `at-end`).
- Expresiones: `{"op": "variable", "name": "?d"}`; y `abs` y `sqrt` (un argumento) y `pow`
  (dos), con `args`.

**Tiempo.**

- Condiciones de las acciones durativas:
  - `{"op": "between", "from": "at-start", "to": {"time": <expresión>}, "arg": φ}`;
  - `{"op": "at-time", "time": <expresión>, "arg": φ}`;
  - `at-start` con `"implicit": true` si la condición no tenía momento.
- Efectos: `{"op": "at-time", "time": <expresión>, "arg": <efecto>}`.
- Estado inicial: `{"op": "between", "from": 10, "to": 20, "every": 5, "literal": <átomo>}`.
  Los instantes pueden ser fechas, `{"date": "01/01/2026 08:00:00"}`, también en `at`.
- Ningún instante puede ser negativo.

**Otros.**

- `functions` y `derived` pueden llevar `code`, su código Python. Un derivado con código no
  tiene `condition`.
- Desde la v11, un argumento de una función puede ser un número (`"args": [21]`).
- `actions` y `durative_actions` pueden llevar `meta`.
- Un tipo puede tener varios supertipos (`"parent": ["b", "c"]`).

## Ejemplo

```json
{
  "version": 1,
  "kind": "domain",
  "name": "blocks",
  "requirements": [":strips"],
  "predicates": [
    {"name": "holding", "parameters": [{"name": "?x"}]},
    {"name": "clear", "parameters": [{"name": "?x"}]},
    {"name": "ontable", "parameters": [{"name": "?x"}]},
    {"name": "handempty", "parameters": []}
  ],
  "actions": [
    {
      "name": "put-down",
      "parameters": [{"name": "?x"}],
      "precondition": {"op": "atom", "predicate": "holding", "args": ["?x"]},
      "effect": {"op": "and", "args": [
        {"op": "not", "arg": {"op": "atom", "predicate": "holding", "args": ["?x"]}},
        {"op": "atom", "predicate": "clear", "args": ["?x"]},
        {"op": "atom", "predicate": "handempty", "args": []},
        {"op": "atom", "predicate": "ontable", "args": ["?x"]}
      ]}
    }
  ]
}
```

## Plan (salida)

El planificador devuelve los planes con `"kind": "plan"` (`pyplanner solve -f json`), en la
versión actual del formato:

```json
{
  "version": 11,
  "kind": "plan",
  "domain": "blocks",
  "problem": "blocks-4-0",
  "cost": 6,
  "steps": [
    {"name": "pick-up", "args": ["b"]},
    {"name": "stack", "args": ["b", "a"]}
  ]
}
```

- `cost`: suma de los costes de las acciones. Sin una métrica que se pueda usar como
  coste, es el número de acciones.
- `metric` (opcional, v3): valor de la métrica del problema, cuando los costes de las
  acciones la representan (ver [motor-busqueda.md](motor-busqueda.md#motor-numérico)).
  Es el valor inicial de la métrica más `cost`, y coincide con el que calcula VAL. Con
  preferencias (v6), suma además los pesos de las incumplidas, y `cost` es solo la
  contribución de las acciones.
- `violated` (opcional, v6): instancias de preferencias del objetivo y de las restricciones
  que el plan incumple, como `"nombre arg1 arg2"` (ver
  [motor-busqueda.md](motor-busqueda.md#preferencias-y-búsqueda-anytime)).
- `makespan` (opcional, v4): en un plan con tiempo, su duración total (en uno jerárquico, hasta
  que acaba su red, ver [HPDL](hpdl.md)). Cada paso lleva entonces su instante, `time`, y, si es
  una acción durativa, su duración, `duration`:
  `{"name": "drive", "args": ["t1", "a", "b"], "time": 0, "duration": 12.5}`.

Un plan jerárquico (HPDL, v9) lleva además el identificador de cada acción (`id`) y la
descomposición de la red objetivo, como el formato jerárquico de las IPC (ver
[HPDL](hpdl.md#resolver)). Si el problema tiene un calendario, cada acción lleva también las
fechas en que empieza y acaba, en su formato (`start_date` y, si es durativa, `end_date`; v10):

```json
{
  "version": 11,
  "kind": "plan",
  "domain": "Taller",
  "problem": "Lunes",
  "cost": 3,
  "steps": [
    {"name": "cargar", "args": ["P1", "T1"], "id": 2},
    {"name": "tornear", "args": ["P1"], "id": 5},
    {"name": "descargar", "args": ["P1", "T1"], "id": 4}
  ],
  "decomposition": {
    "root": [1],
    "tasks": [
      {"id": 1, "name": "Fabricar", "args": ["P1"], "method": "en-torno", "subtasks": [2, 3, 4]},
      {"id": 3, "name": "Mecanizar", "args": ["P1"], "method": "rápido", "subtasks": [5]}
    ]
  }
}
```

- `root`: las tareas de la red objetivo, por identificador.
- `tasks`: cada tarea compuesta del plan, con el método que la descompone y sus subtareas
  (acciones u otras tareas compuestas), por identificador. Las inlines no son tareas: no
  salen. Los nombres van con su grafía declarada.

Un plan jerárquico con tiempo (v12) lleva además, en `decomposition`, los instantes que el plan
no dice de otra forma, para que un comprobador externo pueda comprobar las precondiciones de
los métodos y las condiciones de las inlines (los mismos que la sección `; instants` del plan
en texto: ver [HPDL](hpdl.md#resolver)):

```json
"methods": {"1": 0},
"ends": {"1": 7},
"inlines": [{"id": 2, "parent": 1, "position": 0, "time": 0}]
```

- `methods`: el instante del método de cada tarea compuesta, por su identificador.
- `ends`: el fin de cada tarea compuesta: el primer instante que no es anterior al fin de nada
  de lo de dentro ni a las cotas inferiores de su fin (las de sus restricciones de tiempo y las
  que le piden otras tareas que lo consultan a través de un instante guardado).
- `inlines`: las inlines, en el orden del plan: su identificador (que no va en `root` ni en
  `subtasks`), la tarea compuesta en cuya red están (`"root"`: la red objetivo), su posición
  entre las inlines de esa red (desde 0, en el orden escrito, con efectos o sin ellos) y su
  instante.

## Errores

Todos los errores heredan de `pyplanner.errors.PDDLError` y llevan, si se conocen, la
posición en el PDDL (`location`) y la ruta en el JSON (`path`, p. ej.
`actions[0].effect.args[1]`).

| Error | Fase | Causa |
|-------|------|-------|
| `PDDLSyntaxError` | 1 | PDDL mal formado |
| `SchemaValidationError` | 2 | el JSON no cumple el esquema, o no es JSON |
| `UnsupportedFeatureError` | 1 y 2 | requisito o construcción que esta versión no soporta |
| `UndeclaredRequirementError` | 1 (dominios) y 2 | construcción usada sin declarar su requisito (modo estricto) |
| `SemanticError` | 2 | predicado sin declarar, aridad incorrecta, variable libre, objeto desconocido, nombre repetido, dominio que no coincide, tipo no declarado o incompatible, ciclo de tipos… |
