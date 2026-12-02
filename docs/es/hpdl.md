# HPDL

[English](../en/hpdl.md) · **Español**

PyPlanner lee **HPDL** (HTN-PDDL), el lenguaje jerárquico del planificador
[SIADEX](https://github.com/UGR-IntelligentSystemsGroup/HPDL-Planner): lo pasa a JSON (fase 1),
lo comprueba y lo convierte en su AST (fase 2). **Todavía no lo resuelve.** El motor jerárquico
está en preparación, y `pyplanner solve` lo dice y termina con el código 2.

```bash
pyplanner parse dominio.hpdl -o dominio.json   # fase 1: HPDL → JSON
pyplanner check dominio.hpdl problema.hpdl     # fases 1 y 2: comprueba y resume la tarea
```

```python
from pyplanner.frontend import read_domain, read_problem

domain = read_domain("dominio.hpdl")           # .hpdl: HPDL; .pddl: PDDL; .json: ya convertido
problem = read_problem("problema.hpdl", domain)
for task in domain.tasks:
    print(task.name, [method.name for method in task.methods])
```

La referencia es el manual de HTN-PDDL 1.1. Donde el manual no es preciso, se sigue lo que hace
SIADEX, salvo en lo que tiene fallos, donde se sigue el manual o PDDL.

## Qué añade HPDL a PDDL

- **Tareas compuestas** (`:task`), con sus métodos dentro (`:method`). Cada método tiene una
  precondición y una red de tareas (`:tasks`). Los métodos se prueban en el orden en que están
  escritos. Si van en un corte, `(! (:method …) …)`, el primero cuya precondición se cumple
  descarta los demás. Con `:random`, se prueban en orden aleatorio.
- **Redes de tareas** en árbol:
  - `( t1 t2 )`: en secuencia;
  - `[ t1 t2 ]`: sin orden entre ellas, en el orden escrito y sin volver atrás sobre él;
  - `< t1 t2 >`: sin orden, probando todos los órdenes e intercalando sus subtareas;
  - `! t`: `t` empieza justo al acabar lo anterior, sin que se intercale nada;
  - inlines `(:inline φ ε)`: acciones sin nombre que no salen en el plan. Si φ no se cumple,
    fallan. `(:!inline φ ε)`, según el manual, nunca falla: si φ no se cumple, no hace nada.
- **Red objetivo.** El problema tiene una red objetivo (`:tasks-goal :tasks <red>`) y,
  opcionalmente, un objetivo de estado (`:goal`) que se comprueba al acabar.
- **En las fórmulas:**
  - el corte `(! φ)`, que se queda con la primera ligadura;
  - `(:sortby ?v :asc|:desc φ)`, que ordena las ligaduras;
  - `(bind ?v <expresión>)`;
  - `(:print …)`, que siempre es cierto;
  - la desigualdad `!=`;
  - variables con tipo dentro de un literal (`(en ?y - pieza)`), que restringen la ligadura a
    ese tipo.
- **En los efectos:** `(:maintain <átomo>)` hace cierto el átomo y lo protege, y
  `(not (:maintain <átomo>))` quita la protección.
- **En las expresiones:** `:abs`, `:sqrt`, `:pow` y variables numéricas (las que liga `bind`).
- **Tiempo** (acciones durativas con `between` y `at <expresión>`, ventanas
  `(between a and b [and every n] <átomo>)` en el estado inicial, fechas y `:customization`),
  **código Python** (`{ … }` y `:PyInit`) y **metadatos** (`:meta`). La fase 1 los lee
  todos; la fase 2 todavía no admite el tiempo ni el código.

## Nombres

- Los nombres admiten letras de cualquier alfabeto (`Peña`, `Almacén`).
- Como en SIADEX, no se distinguen mayúsculas en las letras ASCII, pero sí en las demás:
  `CAMIÓN` y `camión` son el mismo nombre, pero `PEÑA` y `Peña` son distintos.
- El documento JSON guarda la grafía declarada de cada nombre (`spelling`), para escribir los
  planes con ella.
- Los ficheros se leen en UTF-8 y, si no lo son, en Latin-1, que es lo que usa SIADEX.

## Requisitos

Los de HPDL son distintos de los de PDDL. Como en PDDL, toda construcción tiene que tener su
requisito declarado:

| Requisito | Para |
|-----------|------|
| `:typing` | la sección `:types`, listas con tipos y variables con tipo en un literal |
| `:negative-preconditions` | `not` sobre un átomo, una igualdad o una comparación |
| `:disjunctive-preconditions` | `or`, `imply` y `not` sobre una fórmula compuesta |
| `:existential-preconditions`, `:universal-preconditions` | `exists` y `forall` en una fórmula |
| `:equality` | `=` y `!=` entre objetos |
| `:conditional-effects` | `forall` y `when` en un efecto |
| `:fluents` | funciones, comparaciones, efectos numéricos, valores iniciales y `bind` de un número |
| `:derived-predicates` | `:derived` |
| `:durative-actions` | acciones durativas (implica `:fluents`) |
| `:timed-initial-literals` | `at` y `between` en el estado inicial |
| `:metatags` | `:meta` |
| `:htn-expansion` | las tareas compuestas y la red objetivo |

`:adl` implica `:strips`, `:typing`, `:negative-preconditions`,
`:disjunctive-preconditions`, `:equality`, `:quantified-preconditions` y
`:conditional-effects`. `:quantified-preconditions` implica las dos de los cuantificadores.

## Variables

En HPDL, la precondición de un método liga variables que no son parámetros de su tarea, y su
red las usa. Lo mismo pasa con las condiciones de las inlines y con la red objetivo. La fase 2
convierte esas variables en variables del método, o del problema en el caso de la red objetivo.
Su tipo se decide así:
1. si hay un tipo escrito (`?y - T`), ese;
2. si no, el más específico de los argumentos de predicados, funciones y tareas donde aparece;
3. si no aparece en ninguno, `object`.

Dos tipos sin relación entre sí son un error. Las variables que liga `bind` a un número son
numéricas, y no pueden usarse además como objetos.

En una acción, las variables libres de la precondición pasan a un `exists`. Todavía no pueden
salir en su efecto.

## Comprobaciones

Además de las de PDDL (nombres únicos, tipos, aridades, variables ligadas…):
- las tareas compuestas tienen nombres únicos;
- los métodos de una tarea tienen nombres distintos, aunque pueden llamarse como cualquier otra
  cosa, porque van dentro de su tarea;
- cada tarea de una red es una tarea compuesta o una acción declarada, con su aridad y sus
  tipos;
- una variable con tipo solo puede ir en una condición;
- un problema HPDL necesita un dominio HPDL.

## Lo que todavía no se admite

La fase 1 lo lee, pero la fase 2 da un error de «todavía no» con:
- el tiempo de HPDL: acciones durativas, restricciones de tiempo en las redes, literales
  temporizados y `:customization`;
- el código Python: funciones y derivados con código, y `:PyInit`;
- `(:achieve …)`, que el manual no explica y SIADEX no implementa;
- las funciones de objetos;
- la herencia múltiple de tipos (`a - (either b c)`).

## JSON

Los documentos HPDL llevan `"language": "hpdl"` y la versión 8 del formato. Están descritos en
[Formato JSON](formato-json.md#hpdl-v8).

## Probarlo con el catálogo

El catálogo [PDDLDomains](https://github.com/Leontes/PDDLDomains) traduce sus colecciones HTN
de HDDL a HPDL (`pddldomains translate --to hpdl`). Los tests de PyPlanner traducen el problema
más pequeño de cada colección, lo leen con las dos fases y comparan la estructura con el lector
de HPDL del catálogo (`tests/test_hpdl_corpus.py`).
