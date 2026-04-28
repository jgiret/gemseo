---
status: draft
description: "Running GEMSEO under WebAssembly / Pyodide."
tags: ['wasm', 'pyodide', 'browser']
search:
  boost: 1
---

<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# Running GEMSEO in the browser (WebAssembly / Pyodide)

GEMSEO can run inside [Pyodide](https://pyodide.org/), the CPython
distribution compiled to WebAssembly that powers in-browser Python. This
makes it possible to embed an MDO scenario directly in a web page, an
interactive notebook, or any host that loads Pyodide — no server-side Python
required.

The Pyodide environment is more constrained than a regular CPython install:
some C extensions have no pre-built WASM wheels, and the operating-system
primitives that `multiprocessing` relies on are not available. GEMSEO
detects this environment automatically and degrades gracefully.

## Installing

Pyodide ships a pre-built numpy, scipy, pandas, matplotlib, scikit-learn,
sympy, networkx, and pydantic; everything else GEMSEO needs is pure Python.
Install GEMSEO without optional extras:

```python
import micropip
await micropip.install("gemseo")
```

Do **not** install `gemseo[all]` or `gemseo[hdf5]` in Pyodide — those extras
pull in C extensions (`h5py`, `nlopt`, `openturns`, `xxhash`, `minisom`,
`spgl1`) that have no Pyodide wheel.

## What works

- **Building a `DesignSpace`**, including saving and loading via
  [`to_json`][gemseo.algos.design_space.DesignSpace.to_json] /
  [`from_json`][gemseo.algos.design_space.DesignSpace.from_json].
- **Building and running an `OptimizationProblem`** with the scipy-based
  optimizers (SLSQP, L-BFGS-B, COBYLA, ...). The scipy DOE samplers
  (`PYDOE_FULLFACT`, `OT_*` are not available; `PyDOE3`-based samplers are
  pure Python and work after `micropip.install("pyDOE3")`).
- **In-memory caches** ([`SimpleCache`][gemseo.caches.simple_cache.SimpleCache] and
  [`MemoryFullCache`][gemseo.caches.memory_full_cache.MemoryFullCache]).
- **`Database` persistence** via
  [`to_pickle`][gemseo.algos.database.Database.to_pickle] /
  [`from_pickle`][gemseo.algos.database.Database.from_pickle] — a portable,
  dependency-free alternative to HDF5.
- **Discipline composition, MDA, MDF / IDF / DisciplinaryOpt formulations**,
  and any post-processor that depends only on numpy + matplotlib.

## What does not work

| Feature | Why | Workaround |
| --- | --- | --- |
| `HDF5Cache`, `to_hdf` / `from_hdf` on `DesignSpace`, `Database`, `OptimizationProblem` | `h5py` requires the HDF5 C library, which has no Pyodide wheel | Use `to_json` / `from_json` (DesignSpace) or `to_pickle` / `from_pickle` (Database). |
| Parallel discipline / DOE execution with `n_processes > 1` | Pyodide does not support `multiprocessing` (no fork / spawn) | GEMSEO transparently falls back to single-threaded execution and emits a one-time warning. Code that does not depend on real concurrency runs unmodified. |
| `NLOPT_*` optimizers | `nlopt` is a C++ extension | Use the scipy-based optimizers (e.g. `SLSQP`, `L-BFGS-B`, `COBYLA`). |
| OpenTURNS-based DOE / sensitivity / distributions / polynomial chaos | `openturns` is a C++ extension | Use scipy / numpy alternatives where available; advanced UQ is not available in the browser. |
| `SOM` post-processor | `minisom` is not in the Pyodide package set | Install with `micropip.install("minisom")` if you need it (best-effort). |
| `XLSDiscipline` | Requires `xlwings` and the Excel COM interface | No browser equivalent. |
| `subprocess`-based wrappers (executable runners, HPC job schedulers) | Pyodide cannot spawn processes | Wrap the computation in a Python discipline directly. |
| `xxhash`-backed cache keys | `xxhash` is a C extension | GEMSEO transparently falls back to a stdlib `hashlib.blake2b` digest. Cache files written under the two backends are **not interchangeable** — keep one consistent backend per project. |

## Detecting Pyodide

A single `IS_PYODIDE` flag tells you whether the runtime is the WebAssembly
build:

```python
from gemseo.utils.platform import IS_PYODIDE

if IS_PYODIDE:
    print("Running in the browser")
```

The flag is `True` when `sys.platform == "emscripten"`.

## Verifying compatibility outside the browser

GEMSEO ships a tox environment that exercises the no-extras code path on a
regular CPython install — useful for catching regressions in CI without
needing a Pyodide runner:

```console
tox -e no-extras
```

The environment installs GEMSEO with only its required dependencies (no
`[hdf5]`, no `[all]`) and runs the regression suite that locks the WebAssembly
compatibility behaviours in place.
