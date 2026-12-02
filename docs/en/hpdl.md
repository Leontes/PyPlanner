# HPDL

**English** · [Español](../es/hpdl.md)

PyPlanner reads **HPDL** (HTN-PDDL), the hierarchical language of the
[SIADEX](https://github.com/UGR-IntelligentSystemsGroup/HPDL-Planner) planner. It converts it to
JSON (phase 1), checks it and turns it into its AST (phase 2). **It does not solve it yet.** The
hierarchical engine is in preparation, and `pyplanner solve` says so and exits with code 2.

```bash
pyplanner parse domain.hpdl -o domain.json    # phase 1: HPDL → JSON
pyplanner check domain.hpdl problem.hpdl      # phases 1 and 2: check the task and summarize it
```

```python
from pyplanner.frontend import read_domain, read_problem

domain = read_domain("domain.hpdl")           # .hpdl: HPDL; .pddl: PDDL; .json: already converted
problem = read_problem("problem.hpdl", domain)
for task in domain.tasks:
    print(task.name, [method.name for method in task.methods])
```

The reference is the HTN-PDDL 1.1 manual. Where the manual is not precise, PyPlanner follows
what SIADEX does, except where SIADEX has bugs, where it follows the manual or PDDL.

## What HPDL adds to PDDL

- **Compound tasks** (`:task`), with their methods inside (`:method`). Each method has a
  precondition and a task network (`:tasks`). Methods are tried in the order they are written.
  When they are wrapped in a cut, `(! (:method …) …)`, the first one whose precondition holds
  discards the rest. With `:random`, they are tried in random order.
- **Task networks**, as trees:
  - `( t1 t2 )`: in sequence;
  - `[ t1 t2 ]`: unordered, in the written order and without backtracking over it;
  - `< t1 t2 >`: unordered, trying every order and interleaving their subtasks;
  - `! t`: `t` starts right when the previous element ends, with nothing in between;
  - inlines `(:inline φ ε)`: actions without a name that are not part of the plan. If φ does
    not hold, they fail. According to the manual, `(:!inline φ ε)` never fails: if φ does not
    hold, it does nothing.
- **Goal network.** The problem has a goal network (`:tasks-goal :tasks <network>`) and,
  optionally, a state goal (`:goal`) that is checked at the end.
- **In formulas:**
  - the cut `(! φ)`, which keeps the first binding;
  - `(:sortby ?v :asc|:desc φ)`, which orders the bindings;
  - `(bind ?v <expression>)`;
  - `(:print …)`, which is always true;
  - the inequality `!=`;
  - typed variables inside a literal (`(at ?y - piece)`), which restrict the binding to that
    type.
- **In effects:** `(:maintain <atom>)` makes the atom true and protects it, and
  `(not (:maintain <atom>))` removes the protection.
- **In expressions:** `:abs`, `:sqrt`, `:pow` and numeric variables (the ones `bind` binds).
- **Time** (durative actions with `between` and `at <expression>`, windows
  `(between a and b [and every n] <atom>)` in the initial state, dates and `:customization`),
  **Python code** (`{ … }` and `:PyInit`) and **metadata** (`:meta`). Phase 1 reads all of them;
  phase 2 does not accept time or code yet.

## Names

- Names may use letters of any alphabet (`Peña`, `Almacén`).
- As in SIADEX, case does not matter for ASCII letters, but it does for the others: `CAMIÓN`
  and `camión` are the same name, but `PEÑA` and `Peña` are different.
- The JSON document keeps the declared spelling of each name (`spelling`), to write plans with
  it.
- Files are read as UTF-8 and, if they are not, as Latin-1, which is what SIADEX uses.

## Requirements

HPDL has its own requirements, different from PDDL's. As in PDDL, every construct must have its
requirement declared:

| Requirement | For |
|-------------|-----|
| `:typing` | the `:types` section, typed lists and typed variables in a literal |
| `:negative-preconditions` | `not` over an atom, an equality or a comparison |
| `:disjunctive-preconditions` | `or`, `imply` and `not` over a compound formula |
| `:existential-preconditions`, `:universal-preconditions` | `exists` and `forall` in a formula |
| `:equality` | `=` and `!=` between objects |
| `:conditional-effects` | `forall` and `when` in an effect |
| `:fluents` | functions, comparisons, numeric effects, initial values and `bind` of a number |
| `:derived-predicates` | `:derived` |
| `:durative-actions` | durative actions (implies `:fluents`) |
| `:timed-initial-literals` | `at` and `between` in the initial state |
| `:metatags` | `:meta` |
| `:htn-expansion` | compound tasks and the goal network |

`:adl` implies `:strips`, `:typing`, `:negative-preconditions`,
`:disjunctive-preconditions`, `:equality`, `:quantified-preconditions` and
`:conditional-effects`. `:quantified-preconditions` implies the two quantifier requirements.

## Variables

In HPDL, a method's precondition binds variables that are not parameters of its task, and its
network uses them. The same happens with inline conditions and with the goal network. Phase 2
turns those variables into variables of the method, or of the problem for the goal network.
Their type is chosen like this:
1. if there is a written type (`?y - T`), that one;
2. otherwise, the most specific one among the arguments of the predicates, functions and tasks
   where the variable appears;
3. if it appears in none, `object`.

Two unrelated types are an error. The variables that `bind` binds to a number are numeric, and
they cannot also be used as objects.

In an action, the free variables of the precondition go into an `exists`. They cannot appear
in its effect yet.

## Checks

On top of PDDL's (unique names, types, arities, bound variables…):
- compound tasks have unique names;
- the methods of a task have different names, although they may share a name with anything
  else, because they live inside their task;
- every task in a network is a declared compound task or action, with its arity and types;
- a typed variable can only appear in a condition;
- an HPDL problem needs an HPDL domain.

## What is not accepted yet

Phase 1 reads it, but phase 2 gives a "not yet" error for:
- HPDL time: durative actions, time constraints in networks, timed literals and
  `:customization`;
- Python code: functions and derived predicates with code, and `:PyInit`;
- `(:achieve …)`, which the manual does not explain and SIADEX does not implement;
- object functions;
- multiple type inheritance (`a - (either b c)`).

## JSON

HPDL documents carry `"language": "hpdl"` and version 8 of the format. They are described in
[JSON format](json-format.md#hpdl-v8).

## Trying it with the catalog

The [PDDLDomains](https://github.com/Leontes/PDDLDomains) catalog translates its HTN
collections from HDDL to HPDL (`pddldomains translate --to hpdl`). PyPlanner's tests translate
the smallest problem of each collection, read it with both phases and compare the structure
with the catalog's HPDL reader (`tests/test_hpdl_corpus.py`).
