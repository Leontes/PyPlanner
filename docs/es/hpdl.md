# HPDL

[English](../en/hpdl.md) · **Español**

PyPlanner lee **HPDL** (HTN-PDDL), el lenguaje jerárquico del planificador
[SIADEX](https://github.com/UGR-IntelligentSystemsGroup/HPDL-Planner): lo pasa a JSON (fase 1),
lo comprueba y lo convierte en su AST (fase 2). Después lo **resuelve** con una búsqueda
jerárquica por progresión, y el plan sale con su descomposición (ver [Resolver](#resolver)).
No admite todo HPDL: lo que falta (los instantes intermedios de una acción durativa,
`(:achieve …)`, `siadex.add_literal`…) está en
[Lo que todavía no se admite](#lo-que-todavía-no-se-admite). Además, admite HPDL+: HPDL con los
procesos y los eventos de PDDL+, que SIADEX no tiene (ver
[Procesos y eventos](#procesos-y-eventos)).

```bash
pyplanner parse dominio.hpdl -o dominio.json   # fase 1: HPDL → JSON
pyplanner check dominio.hpdl problema.hpdl     # fases 1 y 2: comprueba y resume la tarea
pyplanner solve dominio.hpdl problema.hpdl     # busca un plan y su descomposición
```

```python
from pyplanner.frontend import read_domain, read_problem
from pyplanner.planner import solve
from pyplanner.search import PRESETS

domain = read_domain("dominio.hpdl")  # .hpdl: HPDL; .pddl: PDDL; .json: ya convertido
problem = read_problem("problema.hpdl", domain)
for task in domain.tasks:
    print(task.name, [method.name for method in task.methods])
result = solve(domain, problem, [PRESETS["gbfs-tff-pref"]])
if result.plan is not None:
    print(result.plan.to_ipc())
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
  - la desigualdad `!=`. Con una función numérica a un lado, `=` y `!=` comparan números:
    `(= (valor ?x) ?v)`, con `?v` ligada por `bind` a un número;
  - variables con tipo dentro de un literal (`(en ?y - pieza)`), que restringen la ligadura a
    ese tipo.
- **En los efectos:** `(:maintain <átomo>)` hace cierto el átomo y lo protege, y
  `(not (:maintain <átomo>))` quita la protección.
- **En las expresiones:** `:abs`, `:sqrt`, `:pow` y variables numéricas (las que liga `bind`).
- **Tiempo** (acciones durativas con `between` y `at <expresión>`, ventanas
  `(between a and b [and every n] <átomo>)` en el estado inicial, fechas y `:customization`),
  **código Python** (`{ … }` y `:PyInit`) y **metadatos** (`:meta`). La fase 1 los lee
  todos; la fase 2, casi todo el tiempo y todo el código.

## Procesos y eventos

PyPlanner añade a HPDL los procesos y los eventos de PDDL+, con su sintaxis tal cual: es
**HPDL+**, como PDDL+ es PDDL con procesos y eventos. No están en el manual ni en SIADEX:

```lisp
(:process llenar :parameters () :precondition (abierto)
  :effect (increase (nivel) (* #t 1)))
(:event rebosa :parameters () :precondition (and (abierto) (>= (nivel) 8))
  :effect (and (not (abierto)) (lleno)))
```

- Necesitan el requisito `:time`, como en PDDL+.
- **Son del mundo, no del agente:** un proceso actúa mientras se cumple su precondición, y un
  evento ocurre en cuanto se cumple la suya. No son tareas: no van en las redes ni en el plan.
  La jerarquía solo decide las acciones.
- Por eso no admiten nada del control de la búsqueda: ni el corte, ni `:sortby`, ni `bind`, ni
  `:print`, ni `:maintain`. Sus variables tienen que ser parámetros o estar cuantificadas, como
  en PDDL.
- Los efectos continuos (`#t`) van en los procesos y en las acciones durativas.

**Al resolver**, el tiempo va discretizado, como en el motor de PDDL+ (ver
[Motor de búsqueda](motor-busqueda.md#búsqueda-jerárquica-con-procesos-y-eventos)):

- **El tiempo puede pasar entre dos pasos cualesquiera.** Una inline cuya condición todavía no
  se cumple es «esperar hasta que se cumpla»: no hace falta nada más para esperar a algo.

  ```lisp
  (:method llenar :precondition ()
    :tasks ((abrir) (:inline (>= (nivel) 5) ()) (cerrar)))   ; cierra al llegar a 5
  ```

- No se espera si no va a cambiar nada (sin acciones durativas en curso ni procesos con un ritmo
  distinto de 0), ni con la red vacía: **el plan acaba con la red**. Si el objetivo de estado
  necesita esperar, una inline al final.
- **Separación:** las acciones y las inlines con efectos dejan pasar ε = 0,01 detrás, como en
  PDDL+, porque VAL no admite dos acciones en el mismo instante. Cuenta el efecto escrito: una
  inline que cambia algo que nadie lee también la deja. Los métodos y las inlines sin efectos son
  un instante.
- Tras cada cambio, los eventos se disparan en cascada, y un evento no puede romper una
  protección de `:maintain`: si lo hace, ese camino no vale.
- La precondición de un método solo se exige al aplicarlo, aunque los procesos la cambien
  después. La búsqueda puede esperar antes de aplicarlo, y con corte de métodos vale el primero
  que se cumple en ese instante.
- `[ ]` se solapa, como con las acciones durativas: lo siguiente puede ir mientras dura una.
- El plan da el instante y la duración de cada acción y la descomposición. Las esperas no salen.
- El primer plan no suele ser el más corto: con `--improve`, la búsqueda lo mejora hasta el
  límite de tiempo (las esperas cuestan lo que avanzan).
- Una tarea sin procesos ni eventos sigue en el motor temporal, salvo que este no admita sus
  efectos continuos (un ritmo que crece con el tiempo, o un instante guardado, por ejemplo):
  entonces va al tiempo discretizado, con una nota.

**El tiempo de HPDL** va entonces en el reloj, que solo avanza: lo que ya se ha hecho no se mueve.

- Una cota inferior de `?start` es una espera, y una superior, un plazo: si se pasa, ese camino
  no vale. Las de `?end` y `?duration` de una acción durativa, igual, al acabar (una acción
  instantánea acaba cuando empieza).
- Una tarea compuesta con restricciones es un intervalo, como en el motor temporal: empieza con su
  método, lo que tiene dentro tiene que acabar en su plazo y no acaba antes de su cota inferior,
  aunque ya no le quede nada dentro.
- Una tarea inmediata (`! t`) empieza justo tras lo anterior (ε después), pero no lo retrasa: si
  `t` no puede empezar entonces, ese camino no vale.
- Los literales temporizados y las ventanas del estado inicial ocurren en su instante, como
  eventos. Lo que lee lo que cambian va ε después. También los disparan los procesos y los
  eventos: un literal temporizado puede encender un proceso o disparar un evento, aunque
  ninguna acción lo consulte. Un evento que borra un hecho con ventana la cierra, como una
  acción, hasta que se abre la siguiente.
- Un instante guardado es un número, el valor del reloj: en una acción, cuándo se hace; en una
  durativa, al empezar, `?end` es su inicio más su duración, y al acabar, `?start` es su fin menos
  ella. En una inline, `?start` es el instante del método de su tarea compuesta, y `?end` todavía
  no se admite: no se sabe hasta que acaba.

```lisp
(:method m :precondition ()
  :tasks ((:inline () (assign (inicio) ?start))           ; el instante del método
          (calentar)
          ((>= ?start (+ (inicio) 15)) (servir))))          ; 15 después de empezar
```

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
| `:time` | procesos y eventos (de PDDL+; no está en el manual) |
| `:continuous-effects` | se admite (lo traen los dominios de PDDL+), pero no se exige: los efectos continuos de una acción durativa solo necesitan `:durative-actions` |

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

En una acción, las variables libres de la precondición pasan a un `exists`. Las de objetos
todavía no pueden salir en su efecto; las numéricas de `bind`, sí.

## Comprobaciones

Además de las de PDDL (nombres únicos, tipos, aridades, variables ligadas…):
- las tareas compuestas tienen nombres únicos;
- los métodos de una tarea tienen nombres distintos, aunque pueden llamarse como cualquier otra
  cosa, porque van dentro de su tarea;
- cada tarea de una red es una tarea compuesta o una acción declarada, con su aridad y sus
  tipos;
- una variable con tipo solo puede ir en una condición;
- un problema HPDL necesita un dominio HPDL.

## Resolver

`pyplanner solve` y `solve()` hacen tres cosas con una tarea HPDL:

1. **Instancian** las acciones, los métodos y las inlines que pueden servir. Solo se
   instancia lo que se alcanza desde la red objetivo y se puede realizar: un método vale si
   su precondición es alcanzable y todas las tareas de su red se pueden realizar. Así quedan
   ligadas también las variables de un método que solo aparecen en sus subtareas.
2. **Buscan por progresión.** Un estado es el estado del mundo más la red de tareas
   pendiente. Cada paso aplica, sobre una de las primeras tareas de la red, una acción, una
   inline o un método (que cambia la tarea por la red del método). El objetivo es la red
   vacía en un estado que cumple el `:goal` del problema, si lo hay.
3. **Validan el plan** repitiendo los pasos sobre la red y **reconstruyen su
   descomposición**.

La heurística es la **composición relajada**: una tarea clásica en la que cada método
consigue su tarea si consigue todas las de su red. Sobre ella se calculan h_FF, h_add o
goal-count, que estiman lo que cuesta realizar las tareas pendientes. Una tarea pendiente
que no se puede realizar ni así es un callejón sin salida. Por defecto se lanza un portfolio
propio de las tareas jerárquicas (`pyplanner configs` lo muestra). Los detalles están en
[Motor de búsqueda](motor-busqueda.md#búsqueda-jerárquica-hpdl).

**Semántica.** Se sigue el manual y lo que hace SIADEX:
- `[ ]` es el orden escrito: SIADEX no vuelve atrás sobre él ni intercala sus tareas;
- `< >` prueba todos los órdenes e intercala las subtareas de sus elementos;
- una tarea `!` tiene que ir justo después de lo anterior. Si una tarea compuesta lleva `!`,
  lo llevan las primeras tareas del método con que se descompone;
- una inline que no se cumple hace fallar el método; una `:!inline`, según el manual, no:
  si su condición no se cumple, no hace nada;
- con corte de métodos, `(! (:method …) …)`, solo se usa el primer método, en el orden
  escrito, cuya precondición se cumple, pero con todas sus ligaduras. Aunque su red no se
  pueda realizar, descarta los siguientes;
- con `:random`, los métodos se prueban en un orden barajado. SIADEX los baraja con la hora;
  PyPlanner, con una semilla fija, así que cada ejecución da el mismo plan;
- el corte en una fórmula, `(! φ)`, se queda con la primera ligadura de φ dadas las variables
  ya ligadas (el `once` de Prolog, que es lo que hace SIADEX): si después falla algo, un
  literal posterior o una subtarea, no se prueba otra ligadura de lo que liga el corte, pero
  sí las de lo ligado antes. Si la precondición de un método falla así, se prueba el método
  siguiente (salvo con corte de métodos). En una inline, el corte se aplica a las variables
  que liga ella; una `:!inline` cuya condición no da ninguna ligadura no hace nada;
- `(:sortby ?v :asc|:desc … φ)` ordena las ligaduras de φ por sus claves, una detrás de
  otra y cada una en su sentido: los números por su valor y los objetos por su nombre;
- **el orden de las ligaduras** es un orden declarado: el de `:init`, tal como está escrito,
  y después el orden en que cada hecho se ha hecho cierto por última vez (un hecho que se
  añade va al final, aunque ya fuera cierto; los que añade una acción, en el orden escrito
  de su efecto). `:sortby` deja los empates en ese orden. SIADEX guarda el estado en una
  tabla hash y liga en el orden en que la recorre, que depende de su tamaño: en los estados
  pequeños suele coincidir con este, pero no siempre. Fuera de un corte, el orden solo decide
  qué alternativas se prueban antes;
- la condición de un efecto condicional (`when`) puede ligar variables propias, las que no
  están ligadas fuera: su efecto se aplica una vez por cada ligadura, en ese orden. Con un
  corte, solo la primera; con `:sortby`, en el orden de sus claves. De varias asignaciones
  (`assign`, `scale-up`, `scale-down`) a una variable vale la última; los `increase` y
  `decrease` se suman, y los hechos que se añaden van al final en el orden de las ligaduras.
  Como en PDDL, la condición se evalúa en el estado anterior a la acción. SIADEX aplica los
  efectos uno detrás de otro: un `when` escrito detrás de un `(not (p a))` ya no ve `(p a)`;
- `(:maintain <átomo>)`, según el manual, hace cierto el átomo y lo protege: mientras está
  protegido, no se puede aplicar una acción ni una inline que lo borre (con un borrado
  condicional, si se cumple su condición). `(not (:maintain <átomo>))` quita la protección,
  y una acción que la quita puede borrar el átomo en el mismo paso. En una acción durativa va en
  un momento, como cualquier efecto: `(at start (:maintain (p)))`;
- `bind` de un número sustituye la variable por su expresión, evaluada en el mismo estado
  que la condición que la liga. Si la liga la precondición de un método y la usa una de sus
  inlines, vale lo que valía al aplicar el método. Si la expresión no tiene valor, el `bind`
  falla, como en SIADEX.

Los métodos y las inlines no cuestan nada: el coste del plan es el de sus acciones.

**Acciones durativas.** Sus condiciones y efectos `at start`, `over all` y `at end` son los de
PDDL 2.1 (SIADEX mira las `at end` al empezar), y `(between at start and at end φ)` exige φ de
principio a fin. La duración puede ser 0. En el tiempo:
- en `( )`, un elemento empieza cuando ha acabado el anterior;
- los de `[ ]` y `< >` se pueden solapar. Los de `[ ]` se buscan en el orden escrito, como en
  SIADEX: cada uno empieza a buscarse cuando ha empezado todo lo de los anteriores. Ese orden
  no es el del tiempo: si no dependen uno de otro, pueden empezar a la vez;
- una acción puede empezar en el mismo instante en que acaba otra de la que depende, sin
  separación, como en SIADEX. En PDDL 2.1 hace falta una separación, y VAL la exige.
  `--separation 0.01` (`solve(..., separation=0.01)`) la deja entre los pasos que dependen uno
  de otro y detrás de las acciones y las inlines con efectos, para que VAL acepte el plan; lo
  demás no cambia;
- un dominio con efectos continuos (`#t`) es HPDL+, y sigue su semántica, como con procesos:
  detrás de cada paso que cambia algo (una acción, el inicio o el fin de una durativa, una inline
  con efectos) va ε = 0,01, también detrás de lo que va antes en la red, y dos pasos que cambian
  algo nunca coinciden. En `[ ]`, cada elemento empieza después de los pasos de los anteriores,
  salvo los fines de sus durativas. La opción no cambia esta separación;
- una acción no se solapa consigo misma, con los mismos argumentos, como en PDDL 2.1: dos tareas
  iguales de `[ ]` van una detrás de otra (SIADEX las hace a la vez);
- un método se aplica en un instante, cuando ya se cumple su precondición, y sus tareas no
  empiezan antes; una inline, igual. SIADEX no los ordena en el tiempo, y una tarea puede
  empezar antes de que exista el hecho del que depende su método;
- una tarea inmediata, `! t`, empieza en el instante en que acaba lo anterior (con separación,
  como mucho a esa distancia), que se retrasa si hace falta. Si lo anterior es un bloque, todo lo
  último de él acaba a la vez. Al principio del plan, `t` empieza en 0.

**Restricciones de tiempo.** `((<= ?end 10) (t))` limita el inicio (`?start`), el fin (`?end`) o
la duración (`?duration`) de una tarea, y con `and`, varios. Sus valores pueden usar funciones, y
se evalúan al empezar la tarea.
- Las de un bloque valen para cada una de sus tareas por separado, también para las de los bloques
  que tiene dentro: `( (= ?start 10) (a) (b) )` no tiene solución si `a` dura algo.
- Una tarea compuesta es un intervalo que empieza con su método y contiene a sus subtareas, que
  heredan así sus límites. `(= ?duration 12)` no las estira, pero lo que va detrás en `( )`
  espera a que acabe el intervalo (en SIADEX, solo a las subtareas).
- `<` y `>` dejan un margen de 0,01. SIADEX trabaja con enteros: para él, `(> ?start 3)` es 4.

**Instantes guardados.** Una acción puede guardar cuándo empieza o acaba en una función, y las
restricciones de otras tareas, usarla para sincronizarse con ella:

```lisp
(:durative-action pintar :parameters (?p - pieza) :duration (= ?duration 5)
  :condition (at start (libre)) :effect (at start (assign (fin ?p) ?end)))

[ (pintar P1) ((>= ?start (+ (fin P1) 2)) (embalar P1)) ]   ; al menos 2 después de pintarla
[ (pintar P1) ((= ?end (fin P1)) (ventilar)) ]              ; acaban a la vez
```

- Se guarda **una referencia**, no un número, como en SIADEX: si `pintar` se retrasa, lo que
  depende de ella también.
- En una inline, `?start` y `?end` son los de la tarea compuesta que la contiene (en SIADEX, un
  fallo de segmentación): empieza con su método y acaba con lo último que hay dentro. En la red
  objetivo, los del plan.
- Vale la última asignación en el orden en que se hacen las tareas. Antes de la primera, el valor
  del estado inicial; si no lo hay, la tarea que lo consulta no se puede hacer todavía.
- Consultar el instante no obliga a ir después: `((<= ?start (fin P1)) (t))` puede empezar antes que
  `pintar`.
- Un instante guardado se puede usar, más o menos un número, en las restricciones de `?start` y
  `?end` y en un `assign` sobre otra función, y mover con `increase` y `decrease`.

**Ventanas y literales temporizados.** En el estado inicial, `(at 5 p)` hace cierto `p` en el
instante 5, y `(between 8 and 16 p)`, solo de 8 a 16, los dos incluidos. Con `and every 16` se
repite, y 16 es lo que pasa entre el fin de una ventana y el principio de la siguiente.
- Una condición `over all` necesita que la acción entera quepa en una ventana; las demás, solo su
  instante. La precondición de un método, también: se aplica cuando se abre.
- Las ventanas que se tocan o se pisan son una. En SIADEX, cada condición tiene que caber en una
  sola de las escritas.
- `(not p)` vale fuera de las ventanas, con sus extremos (en SIADEX, nunca).
- Si además lo cambia una acción, `p` es cierto por la acción o por la ventana: que se cierre la
  ventana no borra lo que ha hecho la acción. Una acción que lo borra la cierra hasta la siguiente.
- El plan acaba con su red, y el objetivo de estado se mira entonces: lo último de la red no va
  antes de los literales temporizados que ha usado la búsqueda, y uno que llega después no cuenta.

**`:customization`.** `:time-unit`, `:time-format` (el de `strftime` de C) y `:time-start` dan
sentido a las fechas, que van entre comillas donde va un instante del estado inicial. Los meses y
los años son los del calendario, y no hay zonas horarias. `:time-horizon-limit` (un instante) y
`:time-horizon-relative` (cuánto después del principio) dicen hasta cuándo se repiten las ventanas;
no limitan las acciones. Lo que diga el problema manda sobre el dominio. Sin horizonte, las ventanas
no tienen fin, salvo si hay que desplegarlas: entonces se repiten hasta 1000 unidades después del
último instante escrito, y `solve` lo avisa. Se despliegan todas si salen hasta 1000 literales
temporizados: así la heurística ve cuándo se abre cada una, y los planes salen más cortos. Si salen
más, solo las de un hecho que borra alguna acción, o que decide algo más que si se puede dar un paso
(un efecto condicional, un corte, un derivado o el objetivo); las demás van por sus intervalos, que
es exacto y no necesita horizonte.

Si la búsqueda se agota, `solve` solo dice que no hay plan (`unsolvable`) si está demostrado. Con
las ventanas desplegadas hay dos casos en que no lo está; entonces el resultado es `failed`, y el
detalle dice cuál es:
- las ventanas sin horizonte se han cortado: puede haber un plan más tarde;
- dos hechos que se consultan ciertos y también falsos cambian en el mismo instante: solo se ha
  probado un orden entre ellos. Se evita separando los dos cambios.

**El plan** sale en el formato de la competición jerárquica de las IPC: las acciones con su
identificador, `root` con las tareas de la red objetivo y una línea por cada tarea compuesta,
con el método que la descompone y sus subtareas, en el orden en que están escritas en la red.
Los nombres van con su grafía declarada:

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

Con tiempo (acciones durativas, o procesos y eventos), cada acción lleva su instante y su
duración, y el plan, su duración total: hasta que acaba su red, también con lo que va detrás de
la última acción (una inline que espera, un método o una tarea compuesta que alargan sus
restricciones), porque el objetivo se mira entonces. Detrás de `<==` va además una sección de
comentarios, que pandaPIparser y VAL ignoran, con los instantes de la descomposición: con ellos,
un comprobador externo puede comprobar las precondiciones de los métodos y las condiciones de las
inlines.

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

- `method <id> <t>`: el instante del método de la tarea compuesta `<id>`.
- `end <id> <t>`: su fin, el primer instante que no es anterior al fin de nada de lo de dentro
  ni a las cotas inferiores de su fin: las de sus restricciones de tiempo y las que le piden
  otras tareas que lo consultan a través de un instante guardado.
- `inline <id> <padre> <k> <t>`: la inline `<id>`, la `k`-ésima (desde 0, en el orden escrito,
  con efectos o sin ellos) de la red del método de `<padre>` (`root`: la red objetivo), en el
  instante `<t>`. Las inlines tienen identificador, pero no van en las líneas de la
  descomposición.
- Los instantes, con seis decimales, como las acciones. Un plan sin tiempo no lleva la sección.

Si el problema tiene un calendario (`:time-format`, `:time-start` y `:time-unit`), el plan da
también, en un comentario por acción, las fechas en que empieza y acaba:

```text
; 3 (cargar P1 T1) 01/03/2027 08:00:00 - 01/03/2027 10:00:00
```

Con `-f json`, el plan lleva además la descomposición (ver
[Formato JSON](formato-json.md#plan-salida)).

**Código Python.** Una función o un derivado pueden tener código, y `:PyInit`, código que se
ejecuta antes:

```lisp
(:PyInit { import math })
(:functions (distancia ?x1 ?y1 ?x2 ?y2) { return math.hypot(?x2 - ?x1, ?y2 - ?y1) })
(:action ir :parameters (?a ?b - sitio)
  :precondition (< (distancia 0 0 3 4) 6) …)
```

- Es código arbitrario del dominio, así que solo se ejecuta si se pide: `solve --python`, o
  `python=True` en la API. Sin eso, una tarea con código da un error que lo dice. Leer el fichero
  (`parse`, `check`) nunca lo ejecuta.
- Como en SIADEX, el cuerpo se envuelve en `def distancia(x1, y1, x2, y2):` y se quitan los `?`
  fuera de las cadenas (así que, en el código, `?x1` y `x1` son la misma variable). Los objetos
  llegan como cadenas, con su nombre declarado, y los números, como `float`; los argumentos son
  objetos, variables o números, no otras funciones. Tiene que devolver un número o un booleano.
- Un argumento puede ser también una variable que liga `bind` a un número:
  `(and (bind ?n (nivel)) (< (doble ?n) 5))`. Si su valor es fijo (un número, o funciones que
  ninguna acción cambia), la función se calcula al instanciar, como con un número escrito. Si
  puede cambiar, se calcula en la búsqueda, como el código que lee el estado (ver el módulo
  `siadex` más abajo): en las mismas partes del dominio, y la heurística la da por cumplible.
- Es Python 3 (SIADEX usa Python 2.7: lo escrito para él puede necesitar retoques). Si el código
  falla o no da un número, `solve` para con un error que dice qué función y con qué argumentos
  (SIADEX avisa y da 0).
- Se supone que el resultado solo depende de los argumentos (salvo si lee el estado: ver el módulo
  `siadex` más abajo): se calcula una vez por argumentos, al instanciar. Si una acción asigna la
  función, desde entonces vale lo asignado, como en SIADEX.

Un derivado con código, como en SIADEX, recibe los argumentos ligados y, en lugar de cada variable
libre, una lista vacía que rellena con sus valores:

```lisp
(:derived (vecino ?x ?y - casilla) {
if ?x == "c1":
    ?y.extend(["c2", "c3"])
})
(:task mover :parameters (?x - casilla)
  (:method siguiente :precondition (! (vecino ?x ?y)) :tasks ((ir ?x ?y))))
```

- Con varias variables libres valen todas las combinaciones, en el orden de SIADEX: el último valor
  de cada variable va primero (con `?y` = `[b, c]` y `?z` = `[d, e]`, salen b e, c e, b d y c d). Lo
  que devuelve no cuenta.
- Con todos los argumentos ligados, es cierto si lo que devuelve lo es (en SIADEX es siempre
  falso).
- Los valores que da tienen que ser objetos declarados del tipo del argumento: crear objetos no se
  admite.
- También se supone que solo depende de los argumentos. Antes de instanciar, se le llama de cada
  forma en que se consulta (qué argumentos llegan ligados, de izquierda a derecha, como los evalúa
  HPDL), y lo que da son hechos del estado inicial, en el orden en que salen: un corte se queda con
  el primero, como en SIADEX.

El módulo `siadex` (`import siadex`) da acceso al estado:

```lisp
(:functions (cargadas) {
import siadex
return len(siadex.get_lunifiers(("cargado", None, "camion1")))
})
```

- `get_lunifiers((predicado, arg1, …))`: los hechos ciertos en el estado actual que encajan con el
  patrón, una lista por hecho con los valores de los `None` (los objetos, con su nombre declarado),
  en el orden de los hechos (el de `:init` y, después, el orden en que se han hecho ciertos). Sin
  `None`, `[[]]` si el hecho es cierto y `[]` si no. En SIADEX imprime las ligaduras y devuelve una
  tupla vacía.
- Una función o un derivado cuyo código nombra `get_lunifiers` lee el estado: no se calcula al
  instanciar, sino en la búsqueda, cada vez que hace falta (guardando los resultados por estado).
  Puede ir en las precondiciones de las acciones y los métodos y en las condiciones de las inlines;
  al instanciar, y para la heurística, cuenta como que se puede cumplir. Si el código de otra
  función llama a `get_lunifiers` sin nombrarlo (desde una función de `:PyInit`, por ejemplo), da un
  error.
- `ver()` da la versión de PyPlanner.
- `add_literal`, que en SIADEX añade un hecho al estado desde una condición, todavía no se admite:
  llamarlo da un error.

## Lo que todavía no se admite

La fase 1 lo lee, pero la fase 2 da un error de «todavía no» con:
- del tiempo de HPDL, los instantes intermedios de una acción durativa (`(at 5 …)`,
  `(between at 2 and at 5 …)`);
- `(:achieve …)`, que el manual no explica y SIADEX no implementa;
- las funciones de objetos;
- la herencia múltiple de tipos (`a - (either b c)`).

Y al resolver:
- con procesos o eventos, `?end` en una inline y las ventanas que se repiten tanto que no se
  despliegan (más de 1000 literales temporizados);
- `siadex.add_literal` (llamarlo da un error), y el código que lee el estado
  (`siadex.get_lunifiers`) fuera de las precondiciones de las acciones y los métodos y de las
  condiciones de las inlines: en un efecto, en la condición de un `when` o de una `:!inline`, o
  en una acción durativa;
- un instante guardado en una condición, en una duración o en el efecto de un `when`, la
  diferencia entre dos (`(- (fin P1) (inicio P1))`) y, sin procesos ni eventos, un instante
  guardado en una tarea con duraciones variables usadas en los efectos;
- una variable numérica de `bind` solo se puede usar en la condición que la liga, después del
  `bind`, en el efecto de esa acción o inline y, si la liga la precondición de un método, en
  sus inlines: usarla en otra parte (en otra inline, si la liga una inline) da un error de
  «todavía no»;
- una variable con tipo dentro de `or`, `not`, `imply` o un cuantificador, también;
- una variable numérica de `bind` en una restricción de tiempo, si la liga la precondición del
  método a un valor que cambia alguna acción, también;
- una variable numérica de `bind` con un valor que cambia, como argumento de una función con
  código, fuera de las precondiciones de las acciones y los métodos y de las condiciones de las
  inlines (como el código que lee el estado), y como argumento de una función con código que
  alguna acción asigna o de la función que asigna un efecto;
- una variable que liga la condición de una acción durativa sin ser un parámetro solo se puede
  usar en ese momento (`at start`, `over all` o `at end`), no en los demás ni en los efectos;
- el corte y `:sortby` en la condición de un `when` con variables propias dentro de un
  `forall`, también;
- algunas tareas son demasiado grandes para instanciarlas, aunque solo se instancia lo que
  se pide desde la red objetivo: las que eligen entre muchas combinaciones de objetos que
  dependen del estado (en monroe, satellite-gtohp o freecell, cientos de miles de acciones).
  La búsqueda termina entonces por el límite de memoria.

## JSON

Los documentos HPDL llevan `"language": "hpdl"`; lo que añade HPDL al formato es de su
versión 8, y la descomposición de los planes, de la 9. Están descritos en
[Formato JSON](formato-json.md#hpdl-v8).

## Probarlo con el catálogo

El catálogo [PDDLDomains](https://github.com/Leontes/PDDLDomains) traduce sus colecciones HTN de
HDDL a HPDL, cada una a `DIR/<colección>/`, con un `domain.hpdl` y un fichero por problema:

```bash
pddldomains translate --to hpdl ipc-2020-htn-total-order/transport -o hpdl
pyplanner solve hpdl/ipc-2020-htn-total-order/transport/domain.hpdl \
    hpdl/ipc-2020-htn-total-order/transport/p01.hpdl
```

El traductor escribe por defecto el orden parcial de HDDL como `[ ]`, que en HPDL es el orden
escrito. Algunos problemas de orden parcial solo tienen solución con otro orden: para
resolverlos como en HDDL hay que traducir con `< >` (`--parallel angles`).

Las colecciones en HPDL+ ya están en HPDL, en `hpdl+/`: jerarquías que guían, escritas a mano
sobre las colecciones PDDL+ de SMTPlan (car-nodrag y las cuatro de generator) y sobre
`propios/drones` y `propios/settlers`. La ficha de cada una dice sobre qué colección va
(`[origin] base`), y `pddldomains validate --task <colección>/<problema> <plan>` valida con VAL la
parte primitiva de un plan contra ella. Para comparar, `translate --to hpdl --flat` escribe la
jerarquía plana de un dominio PDDL+: una tarea con un método por acción y el objetivo en una
inline al final. El catálogo traduce también HPDL+ a HDDL+, HDDL con los procesos y los eventos
de PDDL+ (`translate --to hddl`).

Las pruebas de PyPlanner usan estas colecciones (ver
[Problemas de prueba](pruebas.md#las-pruebas-jerárquicas)).
