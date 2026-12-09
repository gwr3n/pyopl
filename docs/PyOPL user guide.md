# PyOPL User Guide

## Table of Contents
- [Core Concepts](#core-concepts)
- [1. Declarations](#1-declarations)
  - [Decision Variables (`dvar`)](#decision-variables-dvar)
  - [Ranges (`range`)](#ranges-range)
  - [Parameters (`param`)](#parameters-param)
  - [Sets (`set`)](#sets-set)
  - [Tuple Types and Sets of Tuples](#tuple-types-and-sets-of-tuples)
  - [Tuple arrays](#tuple-arrays)
  - [Data Input (`.dat` files)](#data-input-dat-files)
  - [Nested Tuples, Sets, and Parameter Indexing](#nested-tuples-sets-and-parameter-indexing)
- [2. Objective Section](#2-objective-section)
- [3. Constraints Section](#3-constraints-section)
  - [Simple Constraints](#simple-constraints)
  - [Boolean logic in constraints (and/or/not)](#boolean-logic-in-constraints-andornot)
  - [Cardinality over comparisons](#cardinality-over-comparisons)
  - [Reified cardinality (boolean equality to a cardinality condition)](#reified-cardinality-boolean-equality-to-a-cardinality-condition)
  - [Implication Constraints (`=>`)](#implication-constraints)
  - [Conditional Expressions](#conditional-expressions)
  - [Boolean Objectives and Constraints](#boolean-objectives-and-constraints)
  - [Boolean Expression Trees in Constraints](#boolean-expression-trees-in-constraints)
  - [Field Access](#field-access)
  - [Multi-indexed and Tuple-indexed Constraints](#multi-indexed-and-tuple-indexed-constraints)
  - [`forall` Constraints](#forall-constraints)
  - [`sum` Expressions](#sum-expressions)
  - [If/Else Constraints](#ifelse-constraints)
- [Expressions](#expressions)
- [Comments](#comments)
- [Example Models](#example-models)
  - [1) Typed set indexing and tuple-indexed variable](#1-typed-set-indexing-and-tuple-indexed-variable)
  - [2) Tuple arrays and field access](#2-tuple-arrays-and-field-access)
  - [3) Cardinality and reification](#3-cardinality-and-reification)
  - [4) Implications](#4-implications)
- [Error Handling](#error-handling)
- [Solving a Model](#solving-a-model)
  - [Solver settings](#solver-settings)
  - [Exporting Python, LP, and MPS files](#exporting-python-lp-and-mps-files)
- [Limitations](#limitations)
- [GenAI Assistants](#genai-assistants)
- [PyOPL IDE](#pyopl-ide)
  - [Launching the IDE](#launching-the-ide)
  - [Collapsible model sections](#collapsible-model-sections)
- [PyOPL CLI](#pyopl-cli)
- [PyOPL MCP](#pyopl-mcp)
- [Rhetor MCP](#rhetor-mcp)
- [Rhetor Agent](#rhetor-agent)

This guide describes the syntax and features of the Optimisation Programming Language (OPL) as implemented in PyOPL. PyOPL is a Python library and IDE for defining and solving optimization problems. The PyOPL compiler translates OPL models into code for use with either the Gurobi Optimizer or the open-source HiGHS solver. You can choose which solver to use. The HiGHS backend uses `highspy` directly for LP and MIP models. PyOPL also supports tuple types, sets of tuples, tuple field access, multi-indexed variables, advanced sum/forall constructs, and semantic error handling.

## Core Concepts

An OPL model consists of three main sections:
1. **Declarations**: Define decision variables, parameters, sets, ranges, and tuple types/sets of tuples.
2. **Objective**: Specify the function to minimize or maximize (supports sum/forall, tuple field access).
3. **Constraints**: Define the conditions that must be satisfied (supports multi-indexed, tuple-indexed, advanced constructs).

---

## 1. Declarations

### Decision Variables (`dvar`)

Decision variables are the unknowns to be determined by the optimizer. They can be scalar, multi-indexed, or tuple-indexed, and support non-negative types and multi-dimensional indexing.

- **Scalar Decision Variable:**
    ```opl
    dvar float x;
    dvar int y;
    dvar boolean z;
    dvar int+ yplus;      // non-negative integer
    dvar float+ xpos;     // non-negative float
    ```
    Declares `x` as a continuous variable, `y` as an integer variable, `z` as a binary variable, and `yplus`, `xpos` as non-negative variables.

  - **Explicit interval domain:**
    ```opl
    dvar int quantity in 0..capacity;
    dvar float flow[Arcs] in minFlow..maxFlow;
    dvar int load[i in Items] in lower[i]..upper[i];
    ```
    Numeric decision variables can declare lower and upper bounds with `in lower..upper`. Bounds must be numeric expressions independent of decision variables. They may use parameters, and iterator-indexed bounds may refer to the declaration iterator. For `int+` and `float+`, the effective lower bound is the maximum of zero and the declared lower bound. Boolean variables cannot declare an explicit interval because their domain is fixed to `{0, 1}`.

- **Indexed Decision Variable:**
    ```opl
    dvar float flow[1..2][1..3];
    dvar boolean assign[1..5];
    dvar int x[i in Items, j in Cities];
    dvar float y[i in 1..N][j in 1..M];
    dvar float x[arcs]; // tuple-indexed
    ```
    Declares `flow` as a 2D array, `assign` as a 1D array, and shows use of named ranges/sets and multi-indexing.

- Index expressions in variable/parameter indexing can be integer expressions (e.g., t-1, (i+j), -k) and tuple field access, provided the expression is integer-valued by type inference.

- Decision-variable types are restricted to `boolean`, `int`, `int+`, `float`, and `float+`. A tuple may index a decision variable (`dvar float x[arcs]`), but a tuple type cannot itself be used as a decision-variable type (`dvar Arc x` is rejected).

- Tuple arrays are supported as first-class data (see “Tuple arrays” below).

### Ranges (`range`)
Ranges define integer sequences for indexing and iteration. Bounds can be integer expressions or parameter names.
```opl
range Items = 1..5;
range MyRange = 10..(N-1);
```
Important:
- Named ranges must be declared in the model with explicit bounds (inline). Model-time “external ranges” declared as `range T;` are parsed but not supported by the code generators at loop sites. Always provide bounds in the model (e.g., `range T = 1..N;`). Data files can still provide scalar parameters N used in range expressions.
- Bounds must be non-negative literals when they are literal numbers. Negative literal bounds (e.g., `-1..10`) are rejected; use expressions like `(1 - k)..N` if you need a computed negative.

### Parameters (`param`)
Parameters are known values provided to the model. They can be scalar or indexed, and can be declared as external (value from `.dat`) either implicitly or explicitly.

- **Scalar Parameter:**
    ```opl
    param float C;           // external, value from .dat
    param int num_items = ...; // explicit external
    float alpha = 5.0;       // inline value
    int+ n = ...;            // non-negative, external
    ```
- **Indexed Parameter:**
    ```opl
    param float weight[1..5];
    param float value[1..5];
    param float costs[1..2][1..3];
    param float d[i in Items, j in Cities] = ...; // explicit external
    ```
    Use `= ...;` for explicit external parameters (value must be provided in `.dat`).

- New: Tuple-indexed, set×range, and set×set parameters are supported. You can use:
  - Inline model lists, or
  - .dat key-value dictionaries with tuple or string keys, or
  - Row-major list-of-rows for 2D parameters when set order is known.

### Sets (`set`)
Sets are collections of elements. You can declare a set (to be assigned in a `.dat` file or later), or define its contents directly in the model:
```opl
set MySet; // Declaration only (data provided in .dat file)
set Cities = {"A", "B", "C"}; // Set assignment with explicit values
```
Sets can be used as indices for variables and parameters. When declared without assignment, the set values must be provided in a `.dat` file. When assigned in the model, the set is immediately available.

- Typed scalar sets (e.g., strings) are supported:
```opl
{string} Cities = { "A", "B", "C" };
{string} Warehouses;         // external typed set
{string} Products = ...;     // external typed set via .dat
```
Typed scalar sets can be used as indices for variables/parameters; parameters indexed by such sets can be supplied in .dat as:
- A list (row-major) in set order, or
- A dict keyed by element labels.

Note:
- Code generation emits a helper index map `<SetName>_index` for typed scalar sets to support list-backed parameters internally. This is not part of the OPL syntax, but may appear in generated code.
- In addition to `{string}`, typed scalar sets `{int}`, `{float}`, and `{boolean}` are also supported.

### Tuple Types and Sets of Tuples

PyOPL provides robust, first-class support for tuple types, sets of tuples, and tuple field access throughout all model constructs. **Nested tuple types and sets of nested tuples are fully supported, including as indices for variables and parameters, in both models and data files.**

```opl
dvar float x[arcs];
dvar float y[nested];
param float w[arcs] = [1.5, 2.5];
```
- Use dot access for fields, e.g. `a.cost` (where `a` is a tuple of type `Arc`) and `o.pair.i` (where `o` is a nested tuple).
- Positional tuple-field access like `a[2]` is not part of the OPL syntax; use dot access.
- Tuple literals can contain integer, float, string, Boolean, and nested tuple values. Empty (`<>`) and singleton (`<1>`) tuples are supported.
- PyOPL validates tuple schemas before code generation. Unknown tuple types, duplicate field names, incorrect arity, invalid primitive or nested field values, and malformed tuple-array records produce `SemanticError` diagnostics rather than silently truncating or guessing a schema.

#### Basic Tuple Example
```opl
tuple Arc { string start; string end; float cost; }
{Arc} arcs = { <"A", "B", 10.0>, <"B", "C", 12.5> };
dvar float x[arcs];
param float w[arcs] = [1.5, 2.5];
```

Boolean and nested values can be used directly:
```opl
tuple Flag { boolean enabled; }
tuple Item { int id; Flag flag; }
{Item} items = { <1, <true>>, <2, <false>> };
```

Tuple-set comprehensions support arithmetic components and indexed parameter lookups:
```opl
range Items = 1..3;
int Cost[Items] = [10, 20, 30];
tuple Row { int id; int next; int shiftedCost; }
{Row} Rows = { <i, i + 1, Cost[i] - 1> | i in Items };
```

### Tuple arrays
Tuple arrays are data-only arrays whose leaves are tuple records. They support one or more named set or range dimensions.
```opl
range Rows = 1..2;
range Cols = 1..2;
tuple Arc { int from; int to; float cost; }

Arc Arr[Rows][Cols] = ...;

// Access fields
Arr[i][j].cost
```

Corresponding `.dat` data uses nested arrays:
```opl
Arr = [
  [<1, 1, 1.0>, <1, 2, 2.0>],
  [<2, 1, 3.0>, <2, 2, 4.0>]
];
```

Notes:
- Tuple arrays may be indexed by named ranges, typed scalar sets, or a combination of them.
- PyOPL normalizes tuple arrays internally for both Gurobi and HiGHS. Use OPL dot syntax such as `Arr[i][j].cost`; generated Python representation is an implementation detail.
- Positional tuple indexing (e.g., `a[2]`) is not supported in OPL; always use dot access.

### Data Input (`.dat` files)

Parameters, sets, and ranges can be assigned values in a separate `.dat` file. Supported types include numbers, strings, booleans, lists, nested lists, sets, and range data.

**Example `mydata.dat`:**
```opl
my_param = 50;
my_set = {1, 2, 3};
my_array = [10, 20];
my_2d_array = [[1, 2], [3, 4]];
Items = 1..5; // range data
```

Tuple literals can appear at any depth inside data arrays, which is how multidimensional tuple arrays are supplied.

Additional supported forms:
- Range data (integer) assignment:
```opl
Items = 1..5;            // creates a range_data entry (used for validation/data, not for loops)
```
Note: range bounds in .dat must be non-negative integers.

- Key-value arrays supporting string or tuple keys, mapping to scalar or array values:
```opl
v = [
  <"A","B",10.0>  1.5,
  <"B","C",12.5>  2.5
];

Demand = [
  "StoreA" [10, 12, 8],
  "StoreB" [ 9, 11, 7]
];
```
- 2D parameters indexed by set×range or set×set can be given as:
  - Dict-of-lists keyed by the first index, or
  - Row-major list-of-rows if the set order is known from the model or data.

Backends normalize these shapes internally for robust lookup by labels or tuple keys.

### Nested Tuples, Sets, and Parameter Indexing

PyOPL supports tuple types, including nested, singleton, and empty tuples, as first-class objects for sets, data, and parameter indexing. This section uses a single example to illustrate all concepts step by step.

#### 1. Declaring Nested Tuple Types and Sets

```opl
tuple Inner { int i; int j; }
tuple Outer { Inner pair; float value; }
{Outer} items = { <<1,2>, 3.5>, <<2,3>, 4.0> };
float v[items] = ...; // From .dat file
```
- Here, `Inner` and `Outer` are tuple types; `items` is a set of `Outer` tuples, each containing an `Inner` tuple and a float.
- Empty tuple literals `< >` and singleton tuples (e.g., `<1>`) are supported in sets and as tuple fields.

#### 2. Providing Data in a `.dat` File

You can assign values to sets and parameters externally in a `.dat` file using either list or key-value style.

**List assignment (order must match set):**
```opl
items = { <<1,2>, 3.5>, <<2,3>, 4.0> };
v = [10.0, 20.0];
```

**Key-value assignment (order-independent, recommended for tuple keys):**
```opl
v = [
    <<1,2>, 3.5>   10.0,
    <<2,3>, 4.0>   20.0
];
```
- Both forms are supported for all parameter types indexed by sets (including nested tuples).
- Key-value assignment is especially useful for sparse or tuple-indexed data.

#### 3. Declaring and Using Parameters Indexed by Nested Tuple Sets

```opl
float v[items] = ...; // Value provided in .dat file
dvar float x[items];        // Decision variable indexed by set of nested tuples
```
- Parameters and variables can be indexed by any set of tuples, including nested, singleton, or empty tuples.
- Tuple field access uses dot notation, including for nested fields (e.g., `o.pair.i`, `o.value`).

**Example usage in constraints/objective:**
```opl
forall(o in items)
    x[o] >= v[o] + o.value;
minimize sum(o in items) o.pair.i * x[o];
```

#### Notes
- All tuple literal forms (nested, singleton, empty) are supported in both model and data files.
- This mechanism works for any level of tuple nesting.

---

## 2. Objective Section

The objective defines the function to optimize. Only one objective is allowed.

- **Maximize:**
    ```opl
    maximize x + y;
    ```

- Boolean objectives are allowed; True maps to 1, False to 0.
- Note: Backends expect linear objectives. To use boolean/comparison logic in an objective, linearize via sums of reified comparisons or explicit binaries. For example:
  - Preferred: `minimize sum(i in I) (x[i] >= 1);` (compiled via auxiliary binaries)
  - Avoid raw comparison as the entire objective (e.g., `minimize (x > 0);`) with Gurobi; instead reify or sum indicators.

- min/max aggregates (convex forms)                             
  - In objectives: supported as convex forms only:
    - `minimize max(i in I) expr(i)` and `maximize min(i in I) expr(i)` are rewritten with an auxiliary and epigraph/hypograph constraints.
  - In constraints: supported convex placements:
    - `max(i in I) expr(i) <= rhs`, `lhs >= max(i in I) expr(i)`,
      `min(i in I) expr(i) >= rhs`, `lhs <= min(i in I) expr(i)`.
  - Other placements (equality with max/min, nested non-convex uses) are not supported.

---

## 3. Constraints Section

PyOPL supports rich boolean and arithmetic composition beyond basic comparisons.

- Linear equalities/inequalities
- Not-equal (`!=`) for both boolean and numeric
- Boolean logic: and/or/not trees, including mixed with comparisons
- Implication constraints (=>)
- Cardinality constraints (sum of comparisons)
- Reified constraints and reified cardinality
- Multi-indexed, tuple-indexed constraints; tuple field access in expressions
- Conditional (ternary) expressions with ground (non-dvar) condition

### Simple Constraints
```opl
subject to {
    x <= 10;
    y >= 5;
    x + y == 20;
    x != y;
}
```
Supported operators: `<=`, `>=`, `==`, `!=`, `<`, `>`
- `!=` between two boolean variables is compiled as XOR: `a != b` → `a + b == 1`.
- `!=` between numeric (or mixed numeric/boolean coerced) expressions uses a disjunctive big-M formulation with automatically tightened M based on inferred bounds and declarations; a conservative fallback is used if unknown.

### Boolean logic in constraints (and/or/not)
Note: Use operators `&&`, `||`, and `!` in models. The textual words `and`, `or`, `not` are not recognized by the parser.

```opl
subject to {
  // All must hold:
  (x1 == 1 && x2 == 0 && y - z <= 3) == true;

  // At least one must hold:
  (a + b >= 2 || c == 1) == true;

  // Negation
  !(p == q) == true;
}
```
- Backends introduce auxiliary binaries and linear linking constraints to respect these semantics.

### Cardinality over comparisons
Sum of comparisons can be used directly:
```opl
subject to {
  // At least K of these comparisons hold:
  sum(t in 1..T) (demand[t] >= threshold) >= K;

  // Exactly K hold:
  sum(i in I) (x[i] <= 0) == K;
}
```
Pattern is recognized and compiled using auxiliary binaries for each comparison term and a cardinality inequality/equality across them.

### Reified cardinality (boolean equality to a cardinality condition)
You can bind a boolean variable to a cardinality threshold:
```opl
subject to {
  b == (sum(i in I) (x[i] >= 1) >= 2);
}
```
This compiles to a standard cardinality reification with tight linking.

### Implication Constraints (`=>`)
Use the implication operator to model logical relationships:
```opl
subject to {
  (x > 0) => (y == 1);
  (a + b >= z) => (u - v <= 5);
  ((p == 1 && q == 1) == true) => (r <= 10);
  (p == 1) => ((q == 1) => (r <= 10));
}
```
Implication is right-associative, so `A => B => C` means `A => (B => C)`. Both backends normalize nested implication as `!A || B`, and every comparison auxiliary is linked in both directions to its predicate.

Numerical semantics:
- Boolean and integer-affine predicates are represented exactly. Strict integer comparisons use a unit separation: `x > y` becomes `x >= y + 1`.
- Continuous strict predicates use `STRICT_COMPARISON_EPSILON` from `pyopl.numerical_policy`. The margin is intentionally larger than solver feasibility tolerances.
- Continuous values between a predicate boundary and its epsilon-separated complement form an infeasible dead zone. This is the standard MILP approximation needed because an open strict-inequality feasible set cannot be represented exactly by closed linear constraints.

Backend notes:
- Gurobi backend:
  - Uses complementary indicator constraints to reify antecedents and a native indicator to activate the consequent.
  - Generic implication handling does not use an arbitrary fallback big-M.
- HiGHS backend:
  - Uses sparse linear big-M rows with automatically inferred bounds.
  - Rejects affine implication forms without finite variable bounds instead of generating an invalid or arbitrary formulation.
  - Supports composite and nested Boolean antecedents and consequents through auxiliary binaries.

### Conditional Expressions
Use conditional (ternary) expressions in objectives and constraints:
```opl
minimize (x > 0) ? x : 0;
subject to {
    y == (z > 5) ? 1 : 0;
}
```
Only ground (non-dvar) conditions are allowed in conditional expressions.

### Boolean Objectives and Constraints
You can use boolean-valued expressions in objectives and constraints. For example:
```opl
maximize (x > 0);
subject to {
    (x == 1);
}
```
Boolean objectives are interpreted as integer (1 for true, 0 for false).

### Boolean Expression Trees in Constraints
- Gurobi: complex boolean formulas (`and`, `or`, `not`, and nested implication) are compiled to exactly linked auxiliary binaries and native indicators.
- HiGHS: supports the same Boolean compositions and compiles them to sparse linear constraints with auxiliary binaries, provided required affine bounds are finite.

### Field Access
Use dot notation to access tuple fields in constraints (including nested fields):
```opl
subject to {
    forall(a in arcs)
        x[a] >= a.cost;
    forall(o in nested)
        y[o] >= o.value;
    forall(o in nested)
        y[o] >= o.pair.i;
}
```

### Multi-indexed and Tuple-indexed Constraints
Constraints can be indexed over multiple ranges, sets, or sets of tuples, including nested tuples:
```opl
subject to {
    forall(i in Items, j in Cities: i != j)
        x[i] + d[i, j] >= 0;
    forall(a in arcs)
        x[a] >= w[a];
    forall(o in nested)
        y[o] >= o.value;
}
```

### `forall` Constraints
Apply a constraint over a range, set, or set of tuples, with support for multiple iterators and index constraints.
```opl
subject to {
    forall (i in Items)
        x[i] <= 100;
    forall (i in Items, j in Items: i != j)
        x[i] + x[j] <= 1;
    forall (a in arcs)
        x[a] >= w[a];
}
```

### `sum` Expressions
Summation over a range, set, or set of tuples (including nested tuples), with support for multiple iterators and index constraints.
```opl
minimize sum (i in Items) (cost[i] * x[i]);
minimize sum (i in Items, j in Items: i != j) (cost[i][j] * x[i][j]);
minimize sum (a in arcs) (a.cost * x[a]);
minimize sum (o in nested) (o.value * y[o]);
```
- Tuple field access is supported in the sum/forall body, objectives, and constraints.

### If/Else Constraints
You can guard groups of constraints with a ground (non-decision) condition:
```opl
subject to {
  if (N >= 5) {
    x <= 10;
  } else {
    x <= 7;
  }
  // Inside forall, the condition can reference the iterators:
  forall(t in 1..T)
    if (t >= 2) { x[t] >= x[t-1]; }
}
```
Conditions must not reference decision variables. Inside `forall`, iterator variables are allowed.

---

## Expressions

Expressions can include:
- **Numbers:** `10`, `3.14`, `1e-3`
- **Variable Names:** `x`, `my_param`
- **Indexed Variables:** `flow[i][j]`, `weight[k]`, `x[i in Items, j in Cities]`, `x[a]` where `a` is a tuple, `y[o]` where `o` is a nested tuple
- **Operators:** `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<=`, `>=`, `<`, `>`
- **Unary Minus:** `-x`
- **Parentheses:** `(x + y)`
- **Boolean values:** `true`, `false` (converted to `1` or `0` in arithmetic)
- **Tuple Field Access:** Use dot notation to access tuple fields in expressions.
    - `a.cost` (where `a` is a tuple of type `Arc`)
    - `o.pair.i` (nested tuple field access)
    - Supported in sum/forall, objectives, and constraints.
- **Functions:**
  - Unary algebraic functions: `sqrt(x)`, `exp(x)`, `log(x)`, `sin(x)`, `cos(x)`, `tan(x)`, `abs(x)`, `floor(x)`, `ceil(x)`, `round(x)`.
  - `sqrt`, `exp`, `log`, `sin`, `cos`, and `tan` return floats.
  - `floor`, `ceil`, and `round` return ints.
  - `abs` returns an int for integer input and a float for float input.
  - `minl(a, b, c, ...)`, `maxl(a, b, c, ...)` over a list of numeric arguments.

These functions are fully supported for ground/computed parameter expressions. Nonlinear uses involving decision variables may parse, but linear/MIP backends cannot generally solve expressions such as `exp(x)` or `sin(x)` where `x` is a decision variable.

Additional notes:
- Index expressions can be arithmetic or field accesses when their values match the indexed domain:
  - `x[t-1]`, `s[(i+j)]`, `y[-k]`, `cost[a.to]`.
- Computed parameters can use tuple fields as indices:
  ```opl
  int Selected[a in Arcs] = Cost[a.to];
  ```
- Tuple arrays and tuple fields are accessible everywhere:
  - `Arr[a].value`, `Arr[i][j].cost`, `o.pair.i`.

---

## Comments


OPL supports several comment styles:
- Single-line: `// comment` or `# comment`
- Multi-line:
    ```opl
    /* multi-line
       comment */
    ```

---

## Example Models

### 1) Typed set indexing and tuple-indexed variable

A compact transportation-style example that shows typed scalar sets and a small tuple type. It demonstrates declaring a set of arcs (tuple-indexed), supplying tuple-indexed parameters, creating tuple-indexed decision variables, using tuple field access in the objective and constraints, and minimizing a linear cost over the tuple index.

```opl
{string} Cities = {"A","B","C"};

tuple Arc { string s; string t; float cost; }
{Arc} arcs = { <"A","B",10.0>, <"B","C",12.5> };

dvar float+ x[arcs];      // tuple-indexed decision variables
param float w[arcs] = [1.5, 2.5];

minimize sum(a in arcs) (a.cost * x[a]);
subject to {
  forall(a in arcs) x[a] >= w[a];
}
```

### 2) Tuple arrays and field access

This example shows how to declare a tuple array (records indexed by a set) and how to reference tuple fields in constraints. The tuple array acts like a small database of records (Order), indexed by a set of Orders; the model uses O[o].demand to build constraints that reference record fields.

```opl
tuple Order { int id; float demand; }
{Order} Orders = { <1, 10.0>, <2, 8.0> };

Order O[Orders] = ...;   // from .dat: records map
dvar float+ ship[Orders];

minimize sum(o in Orders) ship[o];
subject to {
  forall(o in Orders) ship[o] >= O[o].demand;
}
```

For multidimensional tuple arrays, repeat the named dimensions and provide nested `.dat` arrays as shown in the [Tuple arrays](#tuple-arrays) section.

### 3) Cardinality and reification

A small combinatorial example showing boolean decision variables over a typed set, direct summation of boolean terms to express cardinality constraints (e.g., at least K selected), and reification of a boolean variable to a cardinality condition (b is true iff at least 3 items selected).

```opl
{string} Items = {"A","B","C","D"};
dvar boolean y[Items];

// At least two items selected
subject to {
  sum(i in Items) (y[i] == 1) >= 2;
}

// Reified: b is true iff at least 3 items selected
dvar boolean b;
subject to {
  b == (sum(i in Items) (y[i] == 1) >= 3);
}
```

### 4) Implications

A tiny example that illustrates implication constraints (antecedent => consequent). It demonstrates common indicator-like patterns where a continuous variable's activation implies a boolean variable (or vice versa). Backends encode these using indicator constraints when supported or via tightened big‑M otherwise.

```opl
dvar float+ x;
dvar boolean z;

subject to {
  (x >= 5) => (z == 1);    // if x active then z on
  (z == 1) => (x <= 20);   // indicator pattern
}
```

---

## Error Handling

PyOPL provides robust semantic error messages for undeclared symbols, type mismatches, illegal operations, and more. Errors include line numbers when available, and diagnostics are shown in both the API and IDE output.

- .dat file diagnostics include precise line numbers for unexpected EOF and token-context errors.  

---

## Solving a Model


To solve a model, use the `solve` function:
```python
from pyopl import solve
results = solve('model.mod', 'data.dat')
print(results)
```


By default, PyOPL uses Gurobi as the solver. You can also select the open-source HiGHS solver for linear and mixed-integer programming (MIP) with the `solver` argument. Both solvers are selectable in the API and the IDE.

```python
results = solve('model.mod', 'data.dat', solver='gurobi')  # Use Gurobi (default)
results = solve('model.mod', 'data.dat', solver='highs')   # Use HiGHS (LP or MIP)
```

- `solver='gurobi'` (default): Uses Gurobi for linear and mixed-integer models (requires Gurobi license).
- `solver='highs'`: Uses `highspy` directly for linear and mixed-integer models.

### Solver settings

Pass backend-native solver parameters with the optional `solver_settings` dictionary. Gurobi keys are passed to `Model.setParam`; HiGHS keys are passed to `Highs.setOptionValue`.

```python
from pyopl import solve

gurobi_results = solve(
  "model.mod",
  "data.dat",
  solver="gurobi",
  solver_settings={"TimeLimit": 60.0, "MIPGap": 0.001, "Threads": 4},
)

highs_results = solve(
  "model.mod",
  "data.dat",
  solver="highs",
  solver_settings={"time_limit": 60.0, "mip_rel_gap": 0.001, "presolve": "on"},
)
```

The repository provides [`gurobi.json`](https://github.com/gwr3n/pyopl/blob/main/gurobi.json) and [`highs.json`](https://github.com/gwr3n/pyopl/blob/main/highs.json) settings templates. The HiGHS template lists every option field exposed by `highspy` 1.16.0 with its default value. JSON cannot encode infinity, so `"Infinity"` and `"-Infinity"` represent the numeric defaults for `objective_bound`, `objective_target`, and `time_limit`; PyOPL converts those values before passing them to `Highs.setOptionValue`. A JSON `null` in custom settings still means “retain the backend default.” When `solver_settings` is omitted, PyOPL uses its normal default solver configuration. The IDE loads `highs.json` from its current working directory; API callers pass its contents explicitly through `solver_settings`.

Settings are backend-specific. Use HiGHS-native names such as `output_flag`, `simplex_iteration_limit`, and `mip_max_nodes`; set `presolve` to `"choose"`, `"on"`, or `"off"`, not a boolean. The former `disp` and `maxiter` names are not supported. Invalid names or values are reported by Gurobi or HiGHS; PyOPL does not translate parameter names between solvers. Do not store credentials or secrets in solver settings files.

Backend time limits such as HiGHS `time_limit` and Gurobi `TimeLimit` apply to optimization after PyOPL has parsed, materialized, and compiled the OPL model. They are not whole-process limits. Large generic models with substantial indexed data may therefore spend significant time compiling before the solver timer starts. PyOPL reports the compilation and optimization phases separately in solver output.

The `solve` function returns a dictionary with the following keys:
- `status`: Optimization status (e.g., 'OPTIMAL', 'INFEASIBLE')
- `solution`: Variable values (if optimal)
- `objective_value`: Objective value (if optimal)
- `stats`: Solver statistics (MIPGap, Runtime, etc.)
- `message`: Error or status messages

Gurobi or HiGHS output will be printed, including variable values and objective value if optimal.

### Batch solving

Use `batch_solve` to solve multiple data instances from a ZIP archive or a root folder. Each model folder is an
independent batch and must contain exactly one `.mod` file and at least one `.dat` file. Folders may be nested,
so one input can contain several model batches:

```text
batch.zip
  production/model.mod
  production/january.dat
  production/february.dat
  experiments/scenario/model.mod
  experiments/scenario/baseline.dat
```

Every `.dat` file is solved independently against the `.mod` file in its folder. Model folders and data files are
processed in case-insensitive path order. A failed instance is recorded with status `ERROR` and processing continues
for the remaining instances. Files that are not part of a valid model folder are ignored. Common macOS and Windows
filesystem metadata files are ignored as well.

The optional `highs.json` or `gurobi.json` file supplies backend-native solver settings for the selected solver. An
invalid configuration for the selected solver stops the batch with an error; a configuration for the other solver is
ignored. The function writes `<name>.json` and `<name>.md` beside the input ZIP or root folder. The JSON report contains an
`instances` list with `model`, `data`, `solver`, status, objective, statistics, and any error message. It also contains
`models`, listing every processed model; the legacy singular `model` field is retained when the input has only one
model. For CLI batch solving, Ctrl-C requests a graceful stop after the current instance finishes; completed
instances remain in the reports and a later run resumes from them. An interrupted CLI run exits with status 130.

```python
from pyopl.batch_solve import batch_solve

report = batch_solve("batch.zip", solver="highs")
# Or solve the same layout directly from a folder:
report = batch_solve("batch", solver="highs")
for instance in report["instances"]:
    print(instance["model"], instance["data"], instance["status"])
```

### Exporting Python, LP, and MPS files

PyOPL can export the compiled Python source for a model, or lower a model to its linear problem representation and export a solver file through HiGHS. Python export is useful for inspecting or reusing the generated backend code; LP/MPS export is useful for inspecting the generated linear/MIP model or passing it to another solver tool.

```python
from pyopl.pyopl_core import OPLCompiler
from pyopl.highs_codegen_csc import HighsCSCCodeGenerator
from pyopl.linear_problem_highs import export_linear_problem

model_text = open("model.mod", encoding="utf-8").read()
data_text = open("data.dat", encoding="utf-8").read()

ast, python_code, data = OPLCompiler().compile_model(model_text, data_text, solver="highs")
open("model.py", "w", encoding="utf-8").write(python_code)

problem = HighsCSCCodeGenerator(ast, data).build_problem()

export_linear_problem(problem, "model.lp")
export_linear_problem(problem, "model.mps")
```

The CLI provides the same export path with `--out py`, `--out lp`, or `--out mps`. Python export can be printed to stdout or written to a file; LP and MPS export require `--out-file`.

```sh
python -m pyopl solve model.mod data.dat --out py --out-file model.py
python -m pyopl solve model.mod data.dat --out lp --out-file model.lp
python -m pyopl solve model.mod data.dat --out mps --out-file model.mps
```

Solver specifics:
- Gurobi (default): linear and mixed-integer models; uses indicator constraints for many logical patterns and big-M encodings with automatic tightening.
- HiGHS: linear and mixed-integer programs through `highspy`; boolean/logic and implications are compiled via big-M with automatic tightening; some composite boolean antecedents for implications may be limited.

Facilities for converting MPS/LP to OPL are available in repo [`mps-to-opl`](https://github.com/gwr3n/mps-to-opl).

---

## Limitations
- Tuple types are data schemas and cannot be used as `dvar` types. Use scalar decision variables indexed by tuple sets instead.
- Named tuple initialization (`#<field:value, ...>#`), tuple `key` fields, and sorted tuple sets are not yet supported.
- HiGHS backend:
  - Some composite boolean implication antecedents are supported via big‑M and auxiliaries; prefer simple forms for robustness.
  - Capabilities for larger MIP models depend on your HiGHS version.
- Non-linear arithmetic over decision variables (e.g., `variable*variable`, `exp(x)` for decision variable `x`), piecewise linear, SOS, `<=>` bi-implication, global constraints, and user-defined functions are not supported.
- Big-M tightening uses declared types, simple expression spans, and collected bounds; when information is insufficient, conservative fallback M is used.

---

## GenAI Assistants

PyOPL includes optional generative assistants that can scaffold OPL models and `.dat` files from natural‑language descriptions and iteratively refine drafts. These helpers live under `pyopl/genai/` and use retrieval over bundled examples and grammar to keep outputs close to valid PyOPL/OPL.

What they do:
- Turn a problem description into a first model/data draft.
- Refine or repair a draft based on errors or feedback.
- Ground generation with the bundled example models (`pyopl/opl_models/`) and grammar artifacts (`pyopl/grammars/`).

Available strategies (choose based on preference):
- pyopl_standard: Single‑pass baseline generation.
- pyopl_chain_of_thought: Multi‑step rationale before emitting code.
- pyopl_tree_of_thoughts: Explore multiple alternatives and pick the best draft.
- pyopl_reflexion: Generate → critique → revise in short loops.
- pyopl_cafa: Single‑shot generation with optional few‑shot retrieval; compiles and writes files, with optional alignment assessment and usage/cost tracking.
- pyopl_chain_of_experts: Specialist prompts (modeling, data, validation) with aggregation.
- pyopl_generative: Iterative model/data synthesis with few‑shot retrieval, compile‑and‑revise loops, optional alignment check. This is also available as an agentic skill in folder [agent](../agent/.github/).

All strategies feature OpenAI/Gemini/Ollama support.

To enable GenAI features, set at least one of the following environment variables before launching Rhetor:
- ```OPENAI_API_KEY``` — for OpenAI models
- ```ELM_API_KEY``` — for models accessed through the ELM proxy
- ```GEMINI_API_KEY``` — for Google Gemini
- or install and run ollama locally.

### Saving reviewed exemplars

In the IDE, **File > Save Exemplar...** uses the selected GenAI provider and model to distill the full model and up to the first 32 KiB of UTF-8 data into a concise problem description. The IDE session is not sent. Three retrieved exemplar triplets are supplied as style references when available.

The proposed description opens in an editable review tab. The Model and Data tabs provide syntax-highlighted, read-only previews of the full content that will be saved locally. No exemplar files are written until **Accept & Save** is selected; cancelling, closing the window, or pressing Escape discards the draft. The saved `.md` contains the reviewed problem description rather than the raw session transcript.

Typical usage (Python):
```python
from pyopl.pyopl_generative import generative_solve

prompt = """
Formulate a simple binary knapsack model with capacity 10 and 4 items.
Return both model (.mod) and data (.dat).
"""

prompt = (
        "A small inventory routing problem involves a company that must deliver a single product "
        "from a central warehouse to several retail stores over a planning horizon. "
        "Each store has a limited storage capacity and a known demand for each period. "
        "The company must decide how much inventory to deliver to each store and when, "
        "while minimizing the total cost of transportation and inventory holding, "
        "and ensuring that no store runs out of stock or exceeds its storage capacity."
    )
model_file = "/content/gen_pyopl_model.mod"
data_file = "/content/gen_pyopl_data.dat"

assessment = generative_solve(prompt, model_file, data_file, "gpt-5", llm_provider="openai")
print("Assessment of alignment:", assessment)
```

Feedback on an existing model/data pair uses one shared implementation across all strategies. If feedback proposes revised model or data content, PyOPL combines partial revisions with the unchanged companion file, compiles the complete candidate, checks alignment with the request and original files, and attempts bounded repair before returning the revision. Revisions that still fail validation are withheld.

```python
from pyopl import generative_feedback

result = generative_feedback(
  "Add the missing capacity constraint without changing the objective.",
  model_file,
  data_file,
  validation_iterations=3,
)

print(result["feedback"])
if "revised_model" in result:
  print(result["revised_model"])
```

Validation is enabled by default. Advanced callers can set `validate_revisions=False` to receive unvalidated proposals or `alignment_check=False` to require compilation only.

Notes and tips:
- These assistants generate text; compile and solve using the usual API (`solve(...)`) and fix any semantic errors the compiler reports.
- Retrieval grounding uses:
  - Example models: `pyopl/opl_models/*/*.mod`
  - Grammar files: `pyopl/grammars/PyOPL_GBNF`, `pyopl/grammars/JSON_SCHEMA_AST.json`
- LLM provider setup is external to PyOPL; configure your preferred client/credentials as required by your environment before calling these helpers.

---

## PyOPL IDE

PyOPL includes a graphical IDE for editing, running, and debugging OPL models and data files. The IDE features:

- Syntax highlighting for OPL models and data files
- Line numbers and explicit collapsible model sections
- Side-by-side model and data editors
- Output panel for solver results, errors, messages, and detailed solver statistics (the 'stats' field)
- File tree for easy switching between model and data
- Solver selection (Gurobi or HiGHS) — choose your preferred solver from the menu
- Font size adjustment and modern UI

### Launching the IDE

You can launch the IDE from the command line or if installed as a package:

```sh
python -m pyopl
```

This will open the PyOPL IDE window. You can open `.mod` (model) and `.dat` (data) files, edit them, and run your model directly from the interface. You can select either Gurobi or HiGHS as the solver from the IDE's menu bar. The IDE provides syntax highlighting, error diagnostics, and a modern UI for rapid prototyping and learning.

When the IDE solves a model, it looks in the current working directory for `gurobi.json` when Gurobi is selected or `highs.json` when HiGHS is selected. If the corresponding file exists, the IDE loads its top-level JSON object and passes it as the solver settings. If the file is absent, default solver settings apply. Invalid JSON or a top-level value other than an object stops the solve and reports an error.

### Collapsible model sections

The IDE recognizes a comment containing `§` as an explicit section header when the comment starts a line. All three PyOPL comment styles are supported:

```opl
// § Variables
dvar float x;

/* § Objective */
minimize x;

subject to {
  # § Bounds
  x >= 0;
  x <= 10;
}
```

Click the triangle beside a section header to collapse or expand it. The header remains visible. A section ends before the next `§` header, at the end of the file, or immediately before the closing brace of the block containing the header. Trailing empty lines remain expanded. Nested braces are respected, and the containing block's final `}` remains visible. Ordinary comments and inline markers such as `x >= 0; // § Bounds` do not create sections.

Section headers are ordinary comments and do not change model semantics. When an editor contains no collapsible sections, the gutter contracts to line-number-only width.

---

## PyOPL CLI

PyOPL provides a command-line interface that complements the IDE for scripting, automation, and CI workflows. Key points:

- Default behavior: running `python -m pyopl` with no arguments still launches the IDE.
- Subcommands:
  - `ide`: launch the IDE; enable verbose/diagnostic logging with `--debug` (explicit to this subcommand).
  - `solve <model.mod> [data.dat]`: compile and solve/export a model from the command line. Choose solver with `--solver highs|gurobi` and output format with `--out json|py|lp|mps` (use `--out-file` to write to a file; `lp` and `mps` require it). For a solve, pass a settings object from a file with `--solver-settings <file.json>`.
  - `batch-solve <archive.zip|root-folder>`: solve every folder containing exactly one `.mod` file and one or more `.dat` files, including nested folders, with `--solver highs|gurobi` (default: `highs`). Each data file is an independent instance; failed instances are recorded while other instances continue. Optional `highs.json` or `gurobi.json` files provide solver settings. Writes `.json` and `.md` reports beside the input.
  - `batch-compare <left.zip> <right.zip>`: compare data instances with matching filenames across two batch archives using `--strategy abstract|concrete` (default: `abstract`). Each archive must contain exactly one model. Writes paired `.json` and `.md` reports beside the left archive.
  - `compare <left.mod> <right.mod>`: compare two models for MILP equivalence. Select `--strategy abstract|concrete` (default: `abstract`). Abstract comparison first compares model schemas and can use optional `--left-data` and `--right-data` to ground finite indexed schemas; concrete comparison compares the instantiated matrix models. Use `--observable-mapping <mapping.json>` for a manual affine-observable mapping, or `--generate-mapping` with `--provider <openai|elm|google|ollama>` and `--llm-model <model>` to generate one. Add `--mapping-out-file <path>` to save generated JSON, and use `genai generate-mapping` to generate a mapping without comparison. Use `--out-file <path>` to write the comparison JSON to a file.
  - `genai`: generative AI utilities with nested commands:
    - `list-models`: list available LLM models for a provider (openai/elm/google/ollama).
    - `generate`: produce a draft `.mod` and `.dat` from a natural-language prompt.
    - `ask`: request feedback on an existing model/data pair.
    - `insight`: generate model+data from a prompt, run the solver on the generated files, then ask the GenAI assistant to translate the solver results into a clear, non-technical Markdown report (writes to stdout or `--out-file`).

Usage examples:

```sh
# Solve a model and print JSON
python -m pyopl solve opl_models/lot_sizing/lot_sizing.mod opl_models/lot_sizing/lot_sizing.dat --out json

# Solve with backend-native HiGHS settings from a JSON file
python -m pyopl solve model.mod data.dat --solver highs --solver-settings highs.json --out json

# Solve with backend-native Gurobi settings from a JSON file
python -m pyopl solve model.mod data.dat --solver gurobi --solver-settings gurobi.json --out json

# Export the compiled HiGHS model to LP or MPS
python -m pyopl solve opl_models/lot_sizing/lot_sizing.mod opl_models/lot_sizing/lot_sizing.dat --out lp --out-file tmp/lot_sizing.lp
python -m pyopl solve opl_models/lot_sizing/lot_sizing.mod opl_models/lot_sizing/lot_sizing.dat --out mps --out-file tmp/lot_sizing.mps

# Solve all data instances in a batch archive
python -m pyopl batch-solve knapsack.zip --solver highs
python -m pyopl batch-solve knapsack.zip --solver gurobi

# A batch archive may contain multiple nested model folders
# (for example, production/model.mod + production/*.dat and
# experiments/scenario/model.mod + experiments/scenario/*.dat)
python -m pyopl batch-solve models.zip --solver highs
python -m pyopl batch-solve models --solver highs

# Compare matching data instances in two archives
python -m pyopl batch-compare baseline.zip candidate.zip --strategy abstract
python -m pyopl batch-compare baseline.zip candidate.zip --strategy concrete

# Compare two concrete model instances
python -m pyopl compare left.mod right.mod --strategy concrete --left-data left.dat --right-data right.dat --out-file tmp/comparison.json

# Compare with a manual or generated affine-observable mapping
python -m pyopl compare left.mod right.mod --strategy concrete --left-data left.dat --right-data right.dat --observable-mapping mapping.json
python -m pyopl compare left.mod right.mod --strategy concrete --left-data left.dat --right-data right.dat --generate-mapping --provider openai --llm-model gpt-5 --mapping-out-file tmp/mapping.json
python -m pyopl genai generate-mapping left.mod right.mod --left-data left.dat --right-data right.dat --provider openai --llm-model gpt-5 --out-file tmp/mapping.json

# Compare parameterized model schemas without instantiating data
python -m pyopl compare left.mod right.mod --strategy abstract

# Generate insight (GenAI) and save to Markdown
python -m pyopl genai insight "$(cat opl_models/lot_sizing/lot_sizing.md)" --provider openai --llm-model gpt-5.4 --out-file tmp/lot_insight.md
```

Notes:
- LP/MPS export uses PyOPL's HiGHS linear-problem lowering and HiGHS model writer. It requires `highspy` to be installed.
- `compare` returns JSON with `strategy`, `status`, `equivalent`, `level`, `reason`, `proof_steps`, and `counterexample`. The IDE's Compare models dialog exposes the same concrete/abstract strategy selector. Concrete comparison first tries normalized graph isomorphism, then falls back to projected MILP comparison when models share binary decision variables but use different continuous auxiliary formulations. A successful fallback reports level `projected_milp_proven`.
- The `genai insight` pipeline uses the configured LLM provider and model to produce a model and data draft (saved in `tmp/`), solves it with the selected solver, then asks the assistant to produce a lay-language summary and suggested next steps in Markdown. Environment credentials (e.g., `OPENAI_API_KEY`) must be set for remote providers.
- Generated affine-observable mappings are grounded to the supplied finite model/data instances and must reference compiled column names. Manual and generated mappings are mutually exclusive; review generated JSON before using it for equivalence certification because an LLM can still propose an incomplete or semantically inappropriate correspondence.
- CLI unit tests are included in the repository (`test/test_cli.py`) and mock GenAI calls to keep tests deterministic.

---

## PyOPL MCP

PyOPL MCP exposes core PyOPL compiler/solver functionality as MCP tools so external clients (IDEs, editors, automation) can call compile, solve, export, and compare operations over stdio-based MCP servers.

- **Purpose**: Provide programmatic access to compilation, solving, Python code export, and model equivalence comparison for OPL models using in-memory model/data strings.
- **Exposed tools**:
  - **read_pyopl_grammar_tool**: Return the bundled grammar text.
  - **solve_strings_tool**: Compile and solve a model from `model_text` and optional `data_text`.
  - **export_py_strings_tool**: Compile `model_text` and optional `data_text` to generated Python source and return it as a string.
  - **compare_model_strings_tool**: Compare two OPL models from strings using `strategy="concrete"` or `strategy="abstract"`, matching the IDE's Compare models workflow. Pass `observable_mapping_json` for a manual mapping, or set `generate_mapping=true` and choose `provider` and `model_name` to generate one. Returns `strategy`, `status`, `equivalent`, `level`, `reason`, `proof_steps`, and `counterexample`.
  - **generate_observable_mapping_tool**: Generate reusable affine-observable mapping JSON from two model strings and optional data strings. Pass the returned JSON to `compare_model_strings_tool` as `observable_mapping_json`.
- **Not exposed as MCP tools**: File-path helpers such as `solve_files_tool` and `export_py_files_tool` are retained in the Python module for trusted local/internal use, but are not registered as MCP tools by default for security reasons.
- **Solver mapping**: Default solver alias `highs` → HiGHS; `gurobi` → Gurobi. See the tool `solver` parameter for selection.
- **Solver settings**: `solve_strings_tool` accepts an optional `solver_settings` JSON object containing backend-native parameter names and values. For example, use `{"time_limit": 60.0}` with `solver="highs"` or `{"TimeLimit": 60.0}` with `solver="gurobi"`. Unlike the IDE, the MCP tool does not discover settings files; the client supplies the object directly.
- **Mapping boundary**: Generated mappings are grounded to supplied finite instances, not all future parameter valuations. The comparison path parses the mapping and rejects unknown compiled columns; generated output should still be reviewed before it is used as a proof input.
- **Quick start (VS Code MCP example - .vscode/mcp.json)**:
```json
{
  "servers": {
    "PyOPL MCP": {
      "type": "stdio",
      "command": "${workspaceFolder}/venv/bin/python",
      "args": ["-m", "pyopl.pyopl_mcp"]
    }
  }
}
```
- **Run locally**:
```bash
python -m pyopl.pyopl_mcp
```
- **Files**: Implementation and tool list in pyopl_mcp.py.
- **Notes**: Errors from the compiler/solver/comparison engine are propagated to the caller; generated Python code is returned (not written) so the client can persist it as desired.

---

## Rhetor MCP

Rhetor MCP exposes the Generative (GenAI) assistants, model discovery helpers, live Rhetor IDE editor access, and higher-level pipelines as MCP tools for IDEs and automation.

- **Purpose**: Let external clients call GenAI-powered pipelines to generate OPL models/data, request feedback, list LLM models/providers, and run a combined generate→solve→summarize pipeline.
- **Exposed tools**:
  - **read_ide_editors_tool**: Read the current `model_text` and `data_text` from the running Rhetor IDE. Requires the Rhetor desktop IDE and its local MCP bridge to be running.
  - **write_ide_editors_tool**: Replace `model_text`, `data_text`, or both in the running Rhetor IDE and return both editor contents. Omit an editor argument to leave it unchanged; at least one editor argument is required.
  - **list_providers_tool**: Return canonical supported LLM provider identifiers: `openai`, `elm`, `google`, and `ollama`.
  - **list_models_tool**: List models for a provider. Accepts an optional `provider` and an optional `prefix` to filter model names. The `gemini` provider alias is normalized to `google`.
  - **list_methods_tool**: Return `(display_name, method_id)` pairs for the available generative strategies, such as `pyopl_generative` and `pyopl_chain_of_thought`.
  - **generate_tool**: Produce `.mod` and `.dat` files from a natural-language `prompt` at the supplied `model_file` and `data_file` paths. Accepts optional `llm_model`, `provider`, and `iterations` arguments and returns generation statistics and metadata.
  - **ask_tool**: Send a feedback `prompt` about an existing model/data pair at `model_file` and `data_file` to the selected LLM provider. Returns text feedback or structured feedback metadata.
  - **insight_tool**: Generate model/data from a `prompt`, solve it, and request a lay-language Markdown summary. Accepts optional `provider`, `llm_model`, `iterations`, and `solver` arguments and returns artifact paths, generation statistics, solver results, feedback, and Markdown.
- **Provider and model config**: `provider` aliases normalized (e.g., `gemini` → `google`). Pass `llm_model` and `provider` args to select backend.
- **Solver config**: `insight_tool` accepts `highs` or `gurobi` through its `solver` argument. The default is `highs`.
- **Prerequisites**:
  - Set credentials for remote providers (e.g., `OPENAI_API_KEY`, `ELM_API_KEY`, `GEMINI_API_KEY`) or run an Ollama instance for `ollama` support.
  - `read_ide_editors_tool` and `write_ide_editors_tool` require a running Rhetor IDE; the other tools can run directly through the stdio MCP server.
- **Quick start (VS Code MCP example - .vscode/mcp.json)**:
```json
{
  "servers": {
    "Rhetor MCP": {
      "type": "stdio",
      "command": "${workspaceFolder}/venv/bin/python",
      "args": ["-m", "pyopl.rhetor_mcp"]
    }
  }
}
```
- **Run locally**:
```bash
python -m pyopl.rhetor_mcp
```
- **Behavioral notes**:
  - Long-running generation may use async/GraphChain backends when available; otherwise runs in worker threads.
  - `generate_tool` writes generated artifacts to the paths supplied by the caller.
  - `insight_tool` writes generated artifacts to a persistent temp directory (prefixed `pyopl_mcp_`) so the caller can inspect the `.mod`/`.dat` files afterwards. The caller is responsible for cleanup.
  - `insight_tool` catches solver and feedback failures and includes an error payload in the returned `results` or `feedback` field.
- **Files & internals**: See rhetor_mcp.py and the genai package for strategy implementations and model listing helpers.
- **Security**: Keep API keys secret and prefer environment variables in CI/IDE launch configurations rather than embedding them in project files.

---

## Rhetor Agent

The [`agent`](../agent/) folder provides a portable GitHub Copilot agent configuration for PyOPL modeling. Its structure separates the agent profile from the workflow skills:

- [`agent/.github/agents/pyopl-modeller.agent.md`](../agent/.github/agents/pyopl-modeller.agent.md): The PyOPL Modeller agent profile, which defines shared modeling, clarification, validation, and tool-use guidance and routes tasks to the appropriate skill.
- [`agent/.github/skills/pyopl-generate/SKILL.md`](../agent/.github/skills/pyopl-generate/SKILL.md): Generates a complete `.mod` and matching `.dat` file from a natural-language optimization problem. It looks up the PyOPL grammar, retrieves up to three relevant complete exemplars, formulates and documents the model, compiles it, and performs bounded syntax and semantic-alignment revisions. It can also run a representative solve when runtime evidence is useful.
- [`agent/.github/skills/pyopl-ask/SKILL.md`](../agent/.github/skills/pyopl-ask/SKILL.md): Reviews, explains, critiques, or minimally corrects an existing model/data pair. It reads the complete files, gathers only the validation evidence relevant to the question, and validates any proposed replacement pair. When behavior must be preserved, it can use model equivalence comparison rather than inferring equivalence from similar output.

### Workflow and tool use

Both skills treat the user's problem statement and files as the semantic source of truth. Compiler success proves that PyOPL accepts a model; it does not prove that the formulation matches the intended optimization problem. Likewise, a feasible or optimal solve is runtime evidence, not proof of modeling correctness.

The skills use PyOPL MCP tools according to the task:

- `read_pyopl_grammar_tool` supplies authoritative syntax guidance.
- `export_py_strings_tool` performs compile-only validation of complete model/data strings.
- `solve_strings_tool` checks feasibility, objective values, or assignments when those results matter.
- `compare_model_strings_tool` checks preservation of MILP behavior for revisions that are intended to be equivalent.

If PyOPL MCP is unavailable, the instructions direct the agent to use the local PyOPL compiler or CLI. The skills explicitly prohibit calls to Rhetor MCP's `generate_tool`, `ask_tool`, and `insight_tool`, avoiding recursive GenAI delegation and keeping the workflow portable.

### Using the agent folder

Copy the contents of [`agent/.github`](../agent/.github/) into the `.github` directory of the Copilot workspace where models will be authored, preserving the `agents/pyopl-modeller.agent.md` and `skills/pyopl-generate/` and `skills/pyopl-ask/` paths. Select the PyOPL Modeller agent for the task. It routes optimization-problem formulation to `pyopl-generate` and questions, validation, debugging, or correction of existing models to `pyopl-ask`. Configure PyOPL MCP for grammar lookup and validation; the skills do not call Rhetor MCP. Target model/data paths, additional exemplar folders, desired solve behavior, and consequential assumptions can be supplied in the request.

Generated or revised artifacts are presented as valid only after complete-pair compilation and an alignment review. If the bounded revision budget is exhausted, the agent retains the latest artifacts but reports the remaining compiler or alignment issue instead of claiming success.