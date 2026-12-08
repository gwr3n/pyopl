# pyopl - Python Optimisation Programming Language

Core package badges:

[![Codecov](https://img.shields.io/codecov/c/gh/gwr3n/pyopl/main)](https://codecov.io/gh/gwr3n/pyopl)
[![Python package](https://img.shields.io/github/actions/workflow/status/gwr3n/pyopl/python-package.yml?branch=main&label=python%20package)](https://github.com/gwr3n/pyopl/actions/workflows/python-package.yml) 
[![Lint and type-check](https://img.shields.io/github/actions/workflow/status/gwr3n/pyopl/lint-type.yml?branch=main&label=lint%20%2B%20type-check)](https://github.com/gwr3n/pyopl/actions/workflows/lint-type.yml) 
[![Rhetor on PyPI](https://img.shields.io/pypi/v/rhetor)](https://pypi.org/project/rhetor/)
[![Python versions](https://img.shields.io/pypi/pyversions/rhetor)](https://pypi.org/project/rhetor/)
[![Downloads](https://img.shields.io/pypi/dm/rhetor)](https://pypistats.org/packages/rhetor) 
[![Release](https://img.shields.io/github/v/release/gwr3n/pyopl)](https://github.com/gwr3n/pyopl/releases) 
[![Wheel](https://img.shields.io/pypi/wheel/rhetor)](https://pypi.org/project/rhetor/)
[![License](https://img.shields.io/github/license/gwr3n/pyopl?v=2)](LICENSE.txt)

Quality and tooling:

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000?logo=python)](https://github.com/psf/black) 
[![flake8](https://img.shields.io/badge/code%20style-flake8-blue?logo=python)](https://github.com/pycqa/flake8)
[![Ruff](https://img.shields.io/badge/lint-ruff-1f79ff?logo=python)](https://github.com/astral-sh/ruff) 
[![mypy](https://img.shields.io/badge/type--checked-mypy-blue?logo=python)](https://github.com/python/mypy) 
[![lizard](https://img.shields.io/badge/complexity-lizard-orange?logo=python)](https://github.com/terryyin/lizard)
[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit) 
[![security: pip-audit](https://img.shields.io/badge/security-pip--audit-008080.svg)](https://github.com/pypa/pip-audit) 
[![secrets: Betterleaks](https://img.shields.io/badge/secrets-Betterleaks-24292e.svg?logo=github)](https://github.com/betterleaks/betterleaks)
[![AI-Assisted](https://img.shields.io/badge/code%20assistant-GitHub%20Copilot-24292e?logo=githubcopilot&logoColor=white)](https://github.com/features/copilot)

Project/community:

[![Issues](https://img.shields.io/github/issues/gwr3n/pyopl)](https://github.com/gwr3n/pyopl/issues) 
[![PRs](https://img.shields.io/github/issues-pr/gwr3n/pyopl)](https://github.com/gwr3n/pyopl/pulls) 
[![Stars](https://img.shields.io/github/stars/gwr3n/pyopl?style=social)](https://github.com/gwr3n/pyopl/stargazers)

Docs:

[![Docs](https://img.shields.io/badge/docs-user%20guide-blue)](docs/PyOPL%20user%20guide.md)
[![arXiv](https://img.shields.io/badge/arXiv-2601.17670-B31B1B.svg)](https://arxiv.org/abs/2601.17670)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Using_PyOPL_and_Rhetor_in_Google_Colab.ipynb)


`pyopl` is a Python library for parsing and solving OPL-like [1] mathematical programming models using either Gurobi or the open-source HiGHS solver. PyOPL supports a rich subset of Optimisation Programming Language (OPL) syntax for linear and mixed-integer programming.

[1] Van Hentenryck, P. (1999). The OPL optimization programming language. London, England: MIT Press.

## Installation

The GitHub project and importable compiler package are named `pyopl`; the published PyPI distribution is named `rhetor`.

Install via pip (recommended):

```
pip install rhetor
```

Or clone the repository and install locally:

```
git clone https://github.com/gwr3n/pyopl.git
cd pyopl
pip install .
```

Dependencies are managed in `pyproject.toml`. Install development tools with `pip install -e ".[dev]"`.

PyOPL requires Python 3.11+

You can use either Gurobi or HiGHS as the solver. Both solvers are selectable in the API and the Rhetor IME. PyOPL provides robust support for tuple/nested tuple data, advanced boolean logic, implication, and field access in both models and data files.

## Usage

### Solving an OPL Model

You can use the `solve` function to load and solve an OPL model (and optional data file). Choose the solver with the `solver` argument:

```python
from pyopl import solve
results = solve('model.mod', 'data.dat', solver='gurobi')  # Use Gurobi (default)
results = solve('model.mod', 'data.dat', solver="highs")   # Use HiGHS
```

#### Example

[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Using_PyOPL_and_Rhetor_in_Google_Colab.ipynb)

Suppose you have the following files:

- `knapsack.mod` (your OPL model)
- `knapsack.dat` (your data file)

You can solve the model as follows:


```python
from pyopl import solve

model = "knapsack.mod"
data = "knapsack.dat"

results = solve(model, data)
print(results)
```


This will print the parsed AST, the generated solver code, and the solution output from the selected solver. The `solve` function returns a dictionary with the following keys:
- `status`: The status of the optimization (e.g., 'OPTIMAL', 'INFEASIBLE', etc.)
- `solution`: A dictionary of variable names and their values (if optimal)
- `objective_value`: The value of the objective function (if optimal)
- `stats`: Additional statistics (e.g., MIPGap, Runtime, NodeCount, IterCount)
- `message`: Any error or status messages

Below, we provide model and data file for our knapsack example.

Example contents for `knapsack.mod`:
```opl
// knapsack.mod
int+ n = ...;               // non-negative integer parameter
float+ c = ...;             // non-negative float parameter
float+ w[1..n] = ...;       // indexed parameter
float+ v[1..n] = ...;

dvar boolean x[1..n];       // decision variables (item selectors)

maximize sum(i in 1..n) v[i] * x[i]; // objective function

subject to {
    sum(i in 1..n) w[i] * x[i] <= c; // knapsack capacity constraint
}
```

Example contents for `knapsack.dat`:
```opl
// knapsack.dat
n = 4;               // number of items
c = 10;              // knapsack capacity
w = [2, 3, 4, 5];    // item weights
v = [3, 4, 5, 6];    // item values
```

See `tools/examples.py` for a repository of examples. 

### Classical problems from the Operational Research literature

| Problem | Notebook |
| --- | --- |
| [Stigler's Diet Problem](https://www.linkedin.com/pulse/stiglers-diet-problem-revisited-pyopl-roberto-rossi-qgbge/) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Stigler_Diet_Problem_in_PyOPL.ipynb) |
| [Dantzig's Truck Dispatching Problem](https://www.linkedin.com/pulse/dantzig-ramsers-truck-dispatching-problem-revisited-pyopl-rossi-zufxe/) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Dantzig_Truck_Dispatching_Problem_in_PyOPL.ipynb) |
| [Wagner-Whitin's Dynamic Lot Sizing Problem](https://www.linkedin.com/pulse/wagner-whitins-dynamic-lot-sizing-problem-roberto-rossi-to2ue/) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Wagner_Whitin_Economic_Lot_Size_in_PyOPL.ipynb) |
| [Dantzig-Fulkerson-Johnson's Large Scale TSP](https://www.linkedin.com/pulse/dantzig-fulkerson-johnsons-large-scale-problem-roberto-rossi-pjxye/) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gwr3n/pyopl/blob/main/ipynb/Dantzig_Fulkerson_Johnson_Large_Scale_TSP_in_PyOPL.ipynb) |

### Benchmarks

| Benchmark | Instances |
| --- | --- |
| [MIPLIB-PyOPL](https://github.com/gwr3n/MIPLIB-PyOPL) | 219 |

## PyOPL IME

PyOPL includes [Rhetor](https://gwr3n.github.io/rhetor), a GenAI-first integrated modelling environment (IME) for creating, revising, solving, exporting, and versioning OPL models and data files.

![Demo](https://github.com/gwr3n/rhetor/raw/main/sudoku.gif)

The IME features:

- GenAI-first modelling workflows for generating models, revising existing model/data pairs, asking questions about a formulation, and explaining solutions with OpenAI, ELM, Google/Gemini, or Ollama models when configured
- Optional visual prompt attachments for supported GenAI workflows, including images and short PDFs
- Session-based model version tracking: each run/request can keep a timestamped snapshot that can be previewed, diffed against the current editors, restored, renamed, or deleted
- Output and session panels for reviewing recent runs, generated artifacts, model/data snapshots, and GenAI interactions
- Syntax-highlighted model and data editors with open, save, save-as, undo, redo, find, and replace
- Integrated solve workflow with Gurobi or HiGHS selection, solver logs, elapsed-time status, and optional solver-progress display
- Export support for compiled Python, LP, and MPS artifacts where supported by the selected backend
- Light/dark themes and configurable editor font sizes, with settings saved between sessions

### Launching the IME

Running PyOPL with no subcommand launches the IME:

```sh
python -m pyopl
```

If installed as a package, the `pyopl` console command can be used in place of `python -m pyopl`.

This opens the Rhetor IME window. You can open `.mod` model files and optional `.dat` data files, generate or revise formulations with GenAI assistance, edit them directly, solve them from the interface, export generated artifacts, and choose either Gurobi or HiGHS from the Solve menu. File > Import model... reads linear `.lp` or `.mps` files with HiGHS and opens timestamped `.mod` and `.dat` files in the current working directory's `tmp/` folder. Conversion runs in a separate process so the progress dialog remains responsive even during the native HiGHS read. Stop terminates the worker and removes incomplete outputs. Large data files opened from the file menu, drag-and-drop, exemplars, or a saved session display a progress bar and load in scheduled chunks to keep the interface responsive; syntax highlighting and fold detection are disabled for very large editor text. Indicator constraints, quadratic objectives, and semi-continuous/semi-integer variables are not supported by this importer.

### Sessions and Model Versions

Rhetor keeps an IME session history in a `.pyopl_session` file in the current working directory. Session entries preserve output history and associated model/data snapshots, so you can track how a model changes over an interactive, GenAI-assisted modelling session. From the session list, use the context menu to preview a saved snapshot, diff it against the current editors, restore it into the editors, rename the session entry, or delete it.



## PyOPL CLI

PyOPL also includes a command-line interface for solving models, exporting generated artifacts, and using GenAI helpers from scripts or terminals.

Basic usage:

```sh
python -m pyopl solve model.mod data.dat --solver highs --out json
```

The CLI supports:

- `python -m pyopl solve <model.mod> [data.dat]` to compile and solve a model
- `python -m pyopl import <source.lp|source.mps>` to import a linear model into timestamped `.mod` and `.dat` files in `tmp/` (use `--model-file` and `--data-file` together to choose paths). A terminal progress bar appears on stderr (indeterminate while HiGHS reads the file); Ctrl-C terminates the import and removes incomplete outputs.
- `python -m pyopl compare <left.mod> <right.mod>` to compare two models for MILP equivalence
- `--solver highs|gurobi` to choose the backend solver
- `--out json|py|lp|mps` to print results, export generated Python, or write LP/MPS solver files
- `--out-file <path>` to write output to a file

Examples:

```sh
python -m pyopl solve knapsack.mod knapsack.dat --solver highs --out json
python -m pyopl solve knapsack.mod knapsack.dat --solver highs --out lp --out-file knapsack.lp
python -m pyopl solve knapsack.mod knapsack.dat --solver highs --out mps --out-file knapsack.mps
```



## PyOPL MCP

PyOPL MCP exposes core PyOPL compiler/solver functionality as MCP tools so external clients (IDEs, editors, automation) can call compile, solve, export, and compare operations over stdio-based MCP servers.

- **Purpose**: Provide programmatic access to compilation, solving, Python code export, and model equivalence comparison for OPL models using in-memory model/data strings.
- **Exposed tools**:
  - **read_pyopl_grammar_tool**: Return the bundled grammar text.
  - **solve_strings_tool**: Compile and solve a model from `model_text` and optional `data_text`.
  - **export_py_strings_tool**: Compile `model_text` and optional `data_text` to generated Python source and return it as a string.
  - **compare_model_strings_tool**: Compare two OPL models from strings using the selectable `concrete` or `abstract` strategy, matching the IDE's Compare models workflow. Pass `observable_mapping_json` for a manual affine-observable mapping, or set `generate_mapping=true` and select `provider` and `model_name` to generate one with GenAI. These options are mutually exclusive. Concrete comparison can prove projected equivalence over shared or affine-related binary observables when formulations use different auxiliaries. Returns `strategy`, `status`, `equivalent`, `level`, `reason`, `proof_steps`, and `counterexample`.
  - **generate_observable_mapping_tool**: Generate reusable affine-observable mapping JSON from two model strings and optional data strings. The returned JSON can be passed to `compare_model_strings_tool` as `observable_mapping_json`.
- **Not exposed as MCP tools**: File-path helpers such as `solve_files_tool` and `export_py_files_tool` are retained in the Python module for trusted local/internal use, but are not registered as MCP tools by default for security reasons.
- **Solver mapping**: Default solver alias `highs` → HiGHS; `gurobi` → Gurobi. See the tool `solver` parameter for selection.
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



## VS Code extension

[pyopl](vsix/pyopl-0.1.0.vsix) is a VS Code extension for PyOPL `.mod` model files and `.dat` data files. It provides syntax highlighting, debounced compile diagnostics, and commands to solve a model with Gurobi or HiGHS.

Install the extension via the menu item `Install from VSIX...`, select a Python interpreter with **Python: Select Interpreter**, and install Rhetor/PyOPL in that environment. 

Choose **PyOPL: Solve with Gurobi** or **PyOPL: Solve with HiGHS** from the Command Palette, then select the model and data files. Alternatively, select exactly one `.mod` and one `.dat` file together in the Explorer, right-click either selected file, and choose **PyOPL: Solve Selected Pair with Gurobi** or **PyOPL: Solve Selected Pair with HiGHS**.



## Rhetor Agent

The [`agent`](../agent/) folder provides a portable GitHub Copilot agent configuration for PyOPL modeling.



## User Guide

A comprehensive [User Guide](docs/PyOPL%20user%20guide.md) is available in the `docs` folder of the repository.



## Code complexity

The codebase comprises 31,015 lines of executable code with 90% test coverage.
Additionally, we maintained an average function length of 13.7 lines and a CCN of 4.6 across 2,153 functions without a single complexity warning.
We use [Lizard](https://github.com/terryyin/lizard) to measure code complexity.

No thresholds exceeded: `cyclomatic_complexity > 15`, `length > 1000`, `nloc > 1000000`, or `parameter_count > 100`.

| Total nloc | Avg. NLOC | Avg. CCN | Avg. token | Function count | Warning count | Function rate | NLOC rate |
|-----------:|----------:|---------:|-----------:|---------------:|--------------:|--------------:|----------:|
| 31,015     | 13.7      | 4.6      | 109.1      | 2,153          | 0             | 0.00          | 0.00      |



## Citation

**Rossi, R. & Prestwich, S. D. (2026).**  
*Grammar-Aware Literate Generative Mathematical Programming with Compiler-in-the-Loop*.  
[arXiv:2601.17670 [cs.PL]](https://arxiv.org/abs/2601.17670)

```bibtex
@misc{rossi2026grammar,
  title={Grammar-Aware Literate Generative Mathematical Programming with Compiler-in-the-Loop},
  author={Roberto Rossi and Steven D. Prestwich},
  year={2026},
  eprint={2601.17670},
  archivePrefix={arXiv},
  primaryClass={cs.PL},
  url={https://arxiv.org/abs/2601.17670},
}
```

