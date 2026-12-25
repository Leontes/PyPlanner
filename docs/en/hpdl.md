# HPDL

**English** · [Español](../es/hpdl.md)

PyPlanner reads **HPDL** (HTN-PDDL), the hierarchical language of the
[SIADEX](https://github.com/UGR-IntelligentSystemsGroup/HPDL-Planner) planner. It converts it to
JSON (phase 1), checks it and turns it into its AST (phase 2). Then it **solves** it with a
hierarchical progression search, and the plan comes with its decomposition (see
[Solving](#solving)). It does not accept all of HPDL: what is missing (the intermediate
instants of a durative action, `(:achieve …)`, `siadex.add_literal`…) is in
[What is not accepted yet](#what-is-not-accepted-yet). It also accepts HPDL+: HPDL with PDDL+
processes and events, which SIADEX does not have (see
[Processes and events](#processes-and-events)).

```bash
pyplanner parse domain.hpdl -o domain.json    # phase 1: HPDL → JSON
pyplanner check domain.hpdl problem.hpdl      # phases 1 and 2: check the task and summarize it
pyplanner solve domain.hpdl problem.hpdl      # search for a plan and its decomposition
```

```python
from pyplanner.frontend import read_domain, read_problem
from pyplanner.planner import solve
from pyplanner.search import PRESETS

domain = read_domain("domain.hpdl")  # .hpdl: HPDL; .pddl: PDDL; .json: already converted
problem = read_problem("problem.hpdl", domain)
for task in domain.tasks:
    print(task.name, [method.name for method in task.methods])
result = solve(domain, problem, [PRESETS["gbfs-tff-pref"]])
if result.plan is not None:
    print(result.plan.to_ipc())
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
  - the inequality `!=`. With a numeric function on one side, `=` and `!=` compare numbers:
    `(= (valor ?x) ?v)`, with `?v` bound to a number by `bind`;
  - typed variables inside a literal (`(at ?y - piece)`), which restrict the binding to that
    type.
- **In effects:** `(:maintain <atom>)` makes the atom true and protects it, and
  `(not (:maintain <atom>))` removes the protection.
- **In expressions:** `:abs`, `:sqrt`, `:pow` and numeric variables (the ones `bind` binds).
- **Time** (durative actions with `between` and `at <expression>`, windows
  `(between a and b [and every n] <atom>)` in the initial state, dates and `:customization`),
  **Python code** (`{ … }` and `:PyInit`) and **metadata** (`:meta`). Phase 1 reads all of them;
  phase 2, almost all of time and all the code.

## Processes and events

PyPlanner adds PDDL+ processes and events to HPDL, with their syntax as is: this is **HPDL+**,
as PDDL+ is PDDL with processes and events. They are not in the manual nor in SIADEX:

```lisp
(:process llenar :parameters () :precondition (abierto)
  :effect (increase (nivel) (* #t 1)))
(:event rebosa :parameters () :precondition (and (abierto) (>= (nivel) 8))
  :effect (and (not (abierto)) (lleno)))
```

- They need the `:time` requirement, as in PDDL+.
- **They belong to the world, not to the agent:** a process acts while its precondition holds,
  and an event happens as soon as its precondition holds. They are not tasks: they do not go in
  networks nor in the plan. The hierarchy only decides the actions.
- That is why they accept nothing of search control: no cut, `:sortby`, `bind`, `:print` or
  `:maintain`. Their variables have to be parameters or quantified, as in PDDL.
- Continuous effects (`#t`) go in processes and in durative actions.

**When solving**, time is discretized, as in the PDDL+ engine (see
[Search engine](search-engine.md#hierarchical-search-with-processes-and-events)):

- **Time can pass between any two steps.** An inline whose condition does not hold yet means
  "wait until it holds": nothing else is needed to wait for something.

  ```lisp
  (:method llenar :precondition ()
    :tasks ((abrir) (:inline (>= (nivel) 5) ()) (cerrar)))   ; closes when it reaches 5
  ```

- There is no waiting if nothing is going to change (no durative actions running and no
  processes with a rate other than 0), nor with an empty network: **the plan ends with the
  network**. If the state goal needs waiting, an inline at the end.
- **Separation:** actions and inlines with effects let ε = 0.01 pass after them, as in PDDL+,
  because VAL does not accept two actions at the same instant. The written effect counts: an
  inline that changes something nobody reads leaves it too. Methods and inlines without effects
  are an instant.
- After each change, events fire in cascade, and an event cannot break a `:maintain` protection:
  if it does, that path is not valid.
- A method precondition is only required when the method is applied, even if processes change
  it later. The search may wait before applying it, and with a method cut the first one that
  holds at that instant is used.
- `[ ]` overlaps, as with durative actions: what follows can go while one lasts.
- The plan gives the instant and duration of each action and the decomposition. Waits do not
  appear.
- The first plan is rarely the shortest: with `--improve`, the search improves it until the
  time limit (waits cost what they advance).
- A task without processes or events stays on the temporal engine, unless it does not accept
  its continuous effects (a rate that grows with time, or a stored instant, for example): then it
  goes to discretized time, with a note.

**HPDL time** then goes on the clock, which only moves forward: what has been done does not move.

- A lower bound on `?start` is a wait, and an upper bound a deadline: if it is missed, that path
  is not valid. Those on `?end` and `?duration` of a durative action, the same, when it ends (an
  instantaneous action ends when it starts).
- A compound task with constraints is an interval, as in the temporal engine: it starts with its
  method, what it contains has to end within its deadline, and it does not end before its lower
  bound, even if nothing is left inside it.
- An immediate task (`! t`) starts right after what precedes it (ε later), but does not delay
  it: if `t` cannot start then, that path is not valid.
- Timed initial literals and the windows of the initial state happen at their instant, as
  events. What reads what they change goes ε later. Processes and events are triggered by them
  too: a timed literal can switch a process on or trigger an event, even if no action consults
  it. An event that deletes a fact with a window closes it, like an action, until the next one
  opens.
- A stored instant is a number, the value of the clock: in an action, when it happens; in a
  durative action, at start, `?end` is its start plus its duration, and at end, `?start` is its
  end minus it. In an inline, `?start` is the instant of the method of its compound task, and
  `?end` is not accepted yet: it is not known until the task ends.

```lisp
(:method m :precondition ()
  :tasks ((:inline () (assign (inicio) ?start))           ; the instant of the method
          (calentar)
          ((>= ?start (+ (inicio) 15)) (servir))))          ; 15 after starting
```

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
| `:time` | processes and events (from PDDL+; not in the manual) |
| `:continuous-effects` | accepted (domains that come from PDDL+ bring it), but not required: continuous effects of a durative action only need `:durative-actions` |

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

In an action, the free variables of the precondition go into an `exists`. The object ones
cannot appear in its effect yet; the numeric ones of `bind` can.

## Checks

On top of PDDL's (unique names, types, arities, bound variables…):
- compound tasks have unique names;
- the methods of a task have different names, although they may share a name with anything
  else, because they live inside their task;
- every task in a network is a declared compound task or action, with its arity and types;
- a typed variable can only appear in a condition;
- an HPDL problem needs an HPDL domain.

## Solving

`pyplanner solve` and `solve()` do three things with an HPDL task:

1. **They ground** the actions, methods and inlines that may be useful. Only what is
   reachable from the goal network and can be realized is grounded: a method is kept if its
   precondition is reachable and every task in its network can be realized. This also binds
   the variables of a method that only appear in its subtasks.
2. **They search by progression.** A state is the state of the world plus the pending task
   network. Each step applies, on one of the first tasks of the network, an action, an inline
   or a method (which replaces the task with the method's network). The goal is the empty
   network in a state that satisfies the problem's `:goal`, if there is one.
3. **They validate the plan** by replaying the steps on the network, and **rebuild its
   decomposition**.

The heuristic is the **relaxed composition**: a classical task in which each method achieves
its task if it achieves every task in its network. h_FF, h_add or goal-count are computed on
it, and they estimate the cost of realizing the pending tasks. A pending task that cannot be
realized even there is a dead end. By default, a portfolio of its own for hierarchical tasks
is launched (`pyplanner configs` shows it). The details are in
[Search engine](search-engine.md#hierarchical-search-hpdl).

**Semantics.** PyPlanner follows the manual and what SIADEX does:
- `[ ]` is the written order: SIADEX does not backtrack over it or interleave its tasks;
- `< >` tries every order and interleaves the subtasks of its elements;
- a `!` task must come right after the previous one. If a compound task has `!`, the first
  tasks of the method that decomposes it have it too;
- an inline that does not hold makes the method fail; according to the manual, a `:!inline`
  does not: if its condition does not hold, it does nothing;
- with a method cut, `(! (:method …) …)`, only the first method, in the written order, whose
  precondition holds is used, but with all its bindings. Even if its network cannot be
  realized, it discards the following ones;
- with `:random`, methods are tried in a shuffled order. SIADEX shuffles them with the time;
  PyPlanner uses a fixed seed, so every run gives the same plan;
- a cut in a formula, `(! φ)`, keeps the first binding of φ given the variables already bound
  (Prolog's `once`, which is what SIADEX does): if something fails afterwards, a later
  literal or a subtask, no other binding of what the cut binds is tried, but the bindings of
  what was bound before it still are. If a method precondition fails this way, the next
  method is tried (except with a method cut). In an inline, the cut applies to the variables
  the inline binds; a `:!inline` whose condition gives no binding does nothing;
- `(:sortby ?v :asc|:desc … φ)` orders the bindings of φ by its keys, one after the other and
  each in its own direction: numbers by value and objects by name;
- **the order of bindings** is a declared order: the order of `:init`, as written, and then
  the order in which each fact last became true (an added fact goes to the end, even if it
  was already true; the facts added by one action, in the written order of its effect).
  `:sortby` leaves ties in that order. SIADEX stores the state in a hash table and binds in
  the order it traverses it, which depends on its size: in small states it usually matches
  this order, but not always. Outside a cut, the order only decides which alternatives are
  tried first;
- the condition of a conditional effect (`when`) can bind variables of its own, those that are
  not bound outside it: its effect is applied once for each binding, in that order. With a
  cut, only the first one; with `:sortby`, in the order of its keys. Of several assignments
  (`assign`, `scale-up`, `scale-down`) to one variable, the last one counts; `increase` and
  `decrease` add up, and the added facts go to the end in the order of the bindings. As in
  PDDL, the condition is evaluated in the state before the action. SIADEX applies the effects
  one after another: a `when` written after a `(not (p a))` no longer sees `(p a)`;
- according to the manual, `(:maintain <atom>)` makes the atom true and protects it: while
  it is protected, no action or inline that deletes it can be applied (with a conditional
  delete, if its condition holds). `(not (:maintain <atom>))` removes the protection, and an
  action that removes it can delete the atom in the same step. In a durative action it goes at a
  moment, like any effect: `(at start (:maintain (p)))`;
- `bind` of a number replaces the variable with its expression, evaluated in the same state as
  the condition that binds it. If a method precondition binds it and one of its inlines uses
  it, it keeps the value it had when the method was applied. If the expression has no value,
  the `bind` fails, as in SIADEX.

Methods and inlines cost nothing: the cost of the plan is the cost of its actions.

**Durative actions.** Their `at start`, `over all` and `at end` conditions and effects are
those of PDDL 2.1 (SIADEX checks the `at end` ones at the start), and
`(between at start and at end φ)` requires φ from beginning to end. The duration can be 0. In
time:
- in `( )`, an element starts when the previous one has ended;
- those of `[ ]` and `< >` can overlap. Those of `[ ]` are searched in the written order, as in
  SIADEX: each one starts being searched when everything in the previous ones has started. That
  is not the order in time: if they do not depend on each other, they can start together;
- an action can start at the very instant another one it depends on ends, with no separation,
  as in SIADEX. PDDL 2.1 needs a separation, and VAL requires it. `--separation 0.01`
  (`solve(..., separation=0.01)`) leaves it between the steps that depend on each other and after
  the actions and the inlines with effects, so that VAL accepts the plan; nothing else changes;
- a domain with continuous effects (`#t`) is HPDL+, and follows its semantics, as with
  processes: after each step that changes something (an action, the start or the end of a
  durative one, an inline with effects) goes ε = 0.01, also after what goes before in the
  network, and two steps that change something never coincide. In `[ ]`, each element starts
  after the steps of the previous ones, except the ends of their durative actions. The option
  does not change this separation;
- an action does not overlap itself, with the same arguments, as in PDDL 2.1: two equal tasks of
  `[ ]` go one after the other (SIADEX runs them at the same time);
- a method is applied at an instant, when its precondition already holds, and its tasks do not
  start before it; an inline, likewise. SIADEX does not order them in time, and a task can start
  before the fact its method depends on exists;
- an immediate task, `! t`, starts at the instant what goes before it ends (with a separation,
  at most that far), which is delayed if needed. If what goes before it is a block, everything
  last in it ends at the same time. At the beginning of the plan, `t` starts at 0.

**Time constraints.** `((<= ?end 10) (t))` bounds the start (`?start`), the end (`?end`) or the
duration (`?duration`) of a task, and several of them with `and`. Their values can use functions,
and they are evaluated when the task starts.
- Those of a block hold for each of its tasks separately, also for those of the blocks inside it:
  `( (= ?start 10) (a) (b) )` has no solution if `a` takes any time.
- A compound task is an interval that starts with its method and contains its subtasks, which so
  inherit its bounds. `(= ?duration 12)` does not stretch them, but what goes after it in `( )`
  waits for the interval to end (in SIADEX, only for the subtasks).
- `<` and `>` leave a margin of 0.01. SIADEX works with integers: for it, `(> ?start 3)` is 4.

**Stored instants.** An action can store when it starts or ends in a function, and the constraints
of other tasks can use it to synchronize with it:

```lisp
(:durative-action paint :parameters (?p - part) :duration (= ?duration 5)
  :condition (at start (free)) :effect (at start (assign (end ?p) ?end)))

[ (paint P1) ((>= ?start (+ (end P1) 2)) (pack P1)) ]   ; at least 2 after painting it
[ (paint P1) ((= ?end (end P1)) (air)) ]                ; they end at the same time
```

- What is stored is **a reference**, not a number, as in SIADEX: if `paint` is delayed, so is what
  depends on it.
- In an inline, `?start` and `?end` are those of the compound task that contains it (in SIADEX, a
  segmentation fault): it starts with its method and ends with the last thing inside. In the goal
  network, those of the plan.
- The last assignment counts, in the order in which the tasks are carried out. Before the first one,
  the value of the initial state; if there is none, the task that asks for it cannot be done yet.
- Asking for the instant does not force the task to go after it: `((<= ?start (end P1)) (t))` can
  start before `paint`.
- A stored instant can be used, plus or minus a number, in the constraints on `?start` and `?end`
  and in an `assign` to another function, and be moved with `increase` and `decrease`.

**Windows and timed literals.** In the initial state, `(at 5 p)` makes `p` true at instant 5, and
`(between 8 and 16 p)`, only from 8 to 16, both included. With `and every 16` it repeats, and 16 is
the time between the end of a window and the beginning of the next one.
- An `over all` condition needs the whole action to fit in a window; the others, only their
  instant. So does the precondition of a method: it is applied when the window opens.
- Windows that touch or overlap are one. In SIADEX, each condition has to fit in a single one of
  those written.
- `(not p)` holds outside the windows, with their ends (in SIADEX, never).
- If an action changes it too, `p` is true because of the action or of the window: closing the
  window does not delete what the action did. An action that deletes it closes it until the next one.
- The plan ends with its network, and the state goal is checked then: the last step of the
  network does not go before the timed literals the search has used, and one that comes later
  does not count.

**`:customization`.** `:time-unit`, `:time-format` (that of C's `strftime`) and `:time-start` give
meaning to dates, which go between quotes wherever an instant of the initial state goes. Months and
years are those of the calendar, and there are no time zones. `:time-horizon-limit` (an instant)
and `:time-horizon-relative` (how long after the beginning) say until when windows repeat; they do
not bound the actions. What the problem says prevails over the domain. Without a horizon, windows
have no end, unless they have to be unfolded: then they repeat until 1000 units after the last
written instant, and `solve` says so. All of them are unfolded if that gives up to 1000 timed
literals: the heuristic then sees when each one opens, and plans come out shorter. With more, only
those of a fact that some action deletes, or that decides more than whether a step can be taken (a
conditional effect, a cut, a derived predicate or the goal); the others go by their intervals, which
is exact and needs no horizon.

If the search runs out, `solve` only says that there is no plan (`unsolvable`) when that is proved.
With unfolded windows there are two cases where it is not; the result is then `failed`, and the
detail says which one it is:
- windows without a horizon have been cut short: there may be a plan later;
- two facts that are asked for both true and false change at the same instant: only one order
  between them has been tried. Keeping the two changes apart avoids it.

**The plan** is written in the format of the IPC hierarchical track: the actions with their
identifier, `root` with the tasks of the goal network and one line per compound task, with the
method that decomposes it and its subtasks, in the order they are written in the network. Names
keep their declared spelling:

```text
==>
2 cargar P1 T1
5 tornear P1
4 descargar P1 T1
root 1
1 Fabricar P1 -> en-torno 2 3 4
3 Mecanizar P1 -> rápido 5
<==
; cost = 3 (unit cost)
```

With time (durative actions, or processes and events), each action carries its time and its
duration, and the plan, its total duration: until its network ends, also with what goes after
the last action (an inline that waits, a method or a compound task its constraints stretch),
because the goal is checked then. After `<==` there is also a section of comments,
which pandaPIparser and VAL ignore, with the instants of the decomposition: with them, an
external checker can check the preconditions of the methods and the conditions of the inlines.

```text
==>
3 0.000000: (cargar P1 T1) [2.000000]
4 2.000000: (tornear P1) [5.000000]
root 1
1 Fabricar P1 -> en-torno 3 4
<==
; instants
; method 1 0.000000
; end 1 7.000000
; inline 2 1 0 0.000000
; makespan = 7
```

- `method <id> <t>`: the instant of the method of compound task `<id>`.
- `end <id> <t>`: its end, the first instant that is not before the end of anything inside nor
  before the lower bounds of its end: those of its time constraints and those that other tasks
  that read it through a stored instant require.
- `inline <id> <parent> <k> <t>`: inline `<id>`, the `k`-th one (from 0, in written order, with
  or without effects) of the network of the method of `<parent>` (`root`: the goal network), at
  instant `<t>`. Inlines have an identifier, but they do not go in the decomposition lines.
- The instants, with six decimals, like the actions. A plan without time has no such section.

If the problem has a calendar (`:time-format`, `:time-start` and `:time-unit`), the plan also
gives, in one comment per action, the dates when it starts and ends:

```text
; 3 (cargar P1 T1) 01/03/2027 08:00:00 - 01/03/2027 10:00:00
```

With `-f json`, the plan also carries the decomposition (see
[JSON format](json-format.md#plan-output)).

**Python code.** A function or a derived predicate can have code, and `:PyInit`, code that runs
before:

```lisp
(:PyInit { import math })
(:functions (distancia ?x1 ?y1 ?x2 ?y2) { return math.hypot(?x2 - ?x1, ?y2 - ?y1) })
(:action ir :parameters (?a ?b - sitio)
  :precondition (< (distancia 0 0 3 4) 6) …)
```

- It is arbitrary code of the domain, so it only runs if asked: `solve --python`, or `python=True`
  in the API. Without that, a task with code gives an error that says so. Reading the file
  (`parse`, `check`) never runs it.
- As in SIADEX, the body is wrapped in `def distancia(x1, y1, x2, y2):` and the `?` outside strings
  are removed (so, in the code, `?x1` and `x1` are the same variable). Objects arrive as strings,
  with their declared name, and numbers as `float`; the arguments are objects, variables or numbers,
  not other functions. It has to return a number or a boolean.
- An argument can also be a variable that `bind` binds to a number:
  `(and (bind ?n (nivel)) (< (doble ?n) 5))`. If its value is fixed (a number, or functions that
  no action changes), the function is computed when grounding, as with a written number. If it can
  change, it is computed in the search, like code that reads the state (see the `siadex` module
  below): in the same parts of the domain, and the heuristic takes it as satisfiable.
- It is Python 3 (SIADEX uses Python 2.7: what was written for it may need changes). If the code
  fails or does not give a number, `solve` stops with an error that says which function and with
  which arguments (SIADEX warns and gives 0).
- The result is assumed to depend only on the arguments (unless it reads the state: see the `siadex`
  module below): it is computed once per arguments, when grounding. If an action assigns the
  function, from then on it is worth what was assigned, as in SIADEX.

A derived predicate with code, as in SIADEX, receives the bound arguments and, in place of each
free variable, an empty list that it fills with its values:

```lisp
(:derived (vecino ?x ?y - casilla) {
if ?x == "c1":
    ?y.extend(["c2", "c3"])
})
(:task mover :parameters (?x - casilla)
  (:method siguiente :precondition (! (vecino ?x ?y)) :tasks ((ir ?x ?y))))
```

- With several free variables, all the combinations count, in SIADEX's order: the last value of
  each variable comes first (with `?y` = `[b, c]` and `?z` = `[d, e]`, they come out b e, c e, b d
  and c d). What it returns does not count.
- With all the arguments bound, it is true if what it returns is (in SIADEX it is always false).
- What it gives has to be declared objects of the argument's type: creating objects is not
  accepted.
- It is also assumed to depend only on the arguments. Before grounding, it is called in each way
  it is queried (which arguments arrive bound, from left to right, as HPDL evaluates them), and
  what it gives becomes facts of the initial state, in the order they come out: a cut keeps the
  first one, as in SIADEX.

The `siadex` module (`import siadex`) gives access to the state:

```lisp
(:functions (cargadas) {
import siadex
return len(siadex.get_lunifiers(("cargado", None, "camion1")))
})
```

- `get_lunifiers((predicate, arg1, …))`: the facts true in the current state that match the pattern,
  one list per fact with the values of the `None`s (objects, with their declared name), in the order
  of the facts (that of `:init` and then the order in which they became true). Without `None`,
  `[[]]` if the fact is true and `[]` if not. In SIADEX it prints the bindings and returns an empty
  tuple.
- A function or a derived predicate whose code names `get_lunifiers` reads the state: it is not
  computed when grounding, but in the search, each time it is needed (keeping the results per
  state). It can go in the preconditions of actions and methods and in the conditions of inlines;
  when grounding, and for the heuristic, it counts as satisfiable. If the code of another function
  calls `get_lunifiers` without naming it (from a function of `:PyInit`, for example), it gives an
  error.
- `ver()` gives the version of PyPlanner.
- `add_literal`, which in SIADEX adds a fact to the state from a condition, is not accepted yet:
  calling it gives an error.

## What is not accepted yet

Phase 1 reads it, but phase 2 gives a "not yet" error for:
- of HPDL time, the intermediate instants of a durative action (`(at 5 …)`,
  `(between at 2 and at 5 …)`);
- `(:achieve …)`, which the manual does not explain and SIADEX does not implement;
- object functions;
- multiple type inheritance (`a - (either b c)`).

And when solving:
- with processes or events, `?end` in an inline and windows that repeat so often that they are
  not unfolded (more than 1000 timed literals);
- `siadex.add_literal` (calling it gives an error), and code that reads the state
  (`siadex.get_lunifiers`) outside the preconditions of actions and methods and the conditions of
  inlines: in an effect, in the condition of a `when` or of a `:!inline`, or in a durative action;
- a stored instant in a condition, in a duration or in the effect of a `when`, the difference
  between two (`(- (end P1) (start P1))`) and, without processes or events, a stored instant in a
  task with variable durations used in the effects;
- a numeric variable bound by `bind` can only be used in the condition that binds it, after
  the `bind`, in the effect of that action or inline and, if a method precondition binds it,
  in the method's inlines: using it anywhere else (in another inline, if an inline binds it)
  gives a "not yet" error;
- so does a typed variable inside `or`, `not`, `imply` or a quantifier;
- so does a numeric variable of `bind` in a time constraint, if the method precondition binds it to
  a value that some action changes;
- a numeric variable of `bind` with a value that changes, as an argument of a function with code,
  outside the preconditions of actions and methods and the conditions of inlines (like code that
  reads the state), and as an argument of a function with code that some action assigns or of the
  function that an effect assigns;
- a variable bound by the condition of a durative action without being a parameter can only be
  used at that moment (`at start`, `over all` or `at end`), not at the others nor in the effects;
- so do the cut and `:sortby` in the condition of a `when` with variables of its own inside a
  `forall`;
- some tasks are too large to ground, even though only what the goal network asks for is
  grounded: those that choose among many combinations of objects that depend on the state (in
  monroe, satellite-gtohp or freecell, hundreds of thousands of actions). The search then ends
  at the memory limit.

## JSON

HPDL documents carry `"language": "hpdl"`; what HPDL adds to the format belongs to its
version 8, and the decomposition of plans to version 9. They are described in
[JSON format](json-format.md#hpdl-v8).

## Trying it with the catalog

The [PDDLDomains](https://github.com/Leontes/PDDLDomains) catalog translates its HTN collections
from HDDL to HPDL, each one to `DIR/<collection>/`, with a `domain.hpdl` and one file per
problem:

```bash
pddldomains translate --to hpdl ipc-2020-htn-total-order/transport -o hpdl
pyplanner solve hpdl/ipc-2020-htn-total-order/transport/domain.hpdl \
    hpdl/ipc-2020-htn-total-order/transport/p01.hpdl
```

By default, the translator writes HDDL's partial order as `[ ]`, which in HPDL is the written
order. Some partial-order problems only have a solution with another order: to solve them as
in HDDL, translate with `< >` (`--parallel angles`).

The collections in HPDL+ are already in HPDL, in `hpdl+/`: hierarchies that guide, written by
hand on SMTPlan's PDDL+ collections (car-nodrag and the four generator ones) and on
`propios/drones` and `propios/settlers`. The card of each says which collection it is built on
(`[origin] base`), and `pddldomains validate --task <collection>/<problem> <plan>` validates the
primitive part of a plan against it with VAL. To compare, `translate --to hpdl --flat` writes
the flat hierarchy of a PDDL+ domain: a task with one method per action and the goal in a final
inline. The catalog also translates HPDL+ to HDDL+, HDDL with the processes and events of PDDL+
(`translate --to hddl`).

PyPlanner's tests use these collections (see
[Test problems](tests.md#the-hierarchical-tests)).
