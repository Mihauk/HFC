# HFC

Simulation framework for distributed hyperbolic Floquet codes.

This repository provides Python utilities for loading hyperbolic Floquet code lattices, validating their combinatorial structure, converting them into graph representations, and loading pre-generated Stim circuits for simulation workflows.

## Features

- Load supported hyperbolic Floquet code families from bundled/external dataset layouts
- Validate lattice structure for `{8,3}` tilings
- Convert lattices into `networkx` graphs for downstream analysis and partitioning
- Map edges to plaquettes and logical loops for QEC-aware workflows
- Load pre-built Stim circuits generated from external hyperbolic Floquet datasets
- Ship test coverage for lattice loading and topological consistency checks

## Supported codes

The current built-in code metadata includes:

| Code | Parameters |
| --- | --- |
| `H16` | `[[16, 4, 2]]` |
| `H64` | `[[64, 10, 4]]` |
| `H144` | `[[144, 20, 6]]` |
| `H400` | `[[400, 52, 8]]` |
| `H2160` | `[[2160, 272, 10]]` |

## Project layout

```text
.
├── hfc/
│   ├── lattice_gen.py   # lattice + circuit loading helpers
│   ├── types.py         # shared dataclasses
│   └── utils.py         # parsing and filesystem helpers
├── tests/               # lattice validation tests
├── data/
│   ├── fahimniya/       # expected clone of HyperbolicFloquetQECC data
│   └── higgott/         # expected clone of hyperbolic-floquet-data
└── pyproject.toml
```

## Requirements

- Python `3.11+`
- Core Python dependencies are declared in `pyproject.toml`
- External lattice/circuit datasets are expected on disk for the full workflow

Primary runtime dependencies:

- `stim`
- `pymatching`
- `numpy`
- `scipy`
- `networkx`
- `pymetis`
- `matplotlib`
- `joblib`

## Installation

Clone the repository and install it in editable mode:

```bash
git clone <your-repo-url>
cd HFC
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## External data dependencies

This package expects two research-data repositories to be available locally:

### 1. Fahimniya lattice data

Used by `load_fahimniya_lattice(...)`.

Expected location:

```text
data/fahimniya/
```

Repository referenced by the code:

- `https://github.com/fahimniya/HyperbolicFloquetQECC`

The loader looks for code lattices under:

```text
data/fahimniya/Lattices/Octagonal/distance-maximizing/<CODE_NAME>
```

### 2. Higgott Stim circuit data

Used by `load_higgott_circuit(...)`.

Expected location:

```text
data/higgott/
```

Repository referenced by the code:

- `https://github.com/oscarhiggott/hyperbolic-floquet-data`

The circuit loader looks under:

```text
data/higgott/circuits/8.8.8/
```

## Quick start

### Load and validate a lattice

```python
from hfc.lattice_gen import load_fahimniya_lattice

lattice = load_fahimniya_lattice("H16")
errors = lattice.validate()

print(lattice.n_qubits)     # 16
print(lattice.k_logical)    # 4
print(lattice.distance)     # 2
print(errors)               # []
```

### Build a graph view

```python
from hfc.lattice_gen import build_networkx_graph, load_fahimniya_lattice

lattice = load_fahimniya_lattice("H64")
graph = build_networkx_graph(lattice)

print(graph.number_of_nodes())
print(graph.number_of_edges())
```

### Inspect logical-loop structure

```python
from hfc.lattice_gen import (
    get_edge_to_faces,
    get_loop_edge_weights,
    get_loops_as_edge_indices,
    load_fahimniya_lattice,
)

lattice = load_fahimniya_lattice("H16")

edge_to_faces = get_edge_to_faces(lattice)
loop_edges = get_loops_as_edge_indices(lattice)
loop_weights = get_loop_edge_weights(lattice)
```

### List available codes

```python
from hfc.lattice_gen import list_available_codes

print(list_available_codes())
```

### Load a pre-generated Stim circuit

```python
from hfc.lattice_gen import load_higgott_circuit

circuit = load_higgott_circuit(
    n_qubits=16,
    k_logical=4,
    fine_graining=1,
    basis="Z",
    noise_model="SDEM3",
    p=0.0,
    num_sub_rounds=96,
)

print(circuit.num_qubits)
```

## Public API

### `hfc.lattice_gen`

- `load_fahimniya_lattice(code_name, data_dir=None)` loads a lattice into `LatticeData`
- `build_networkx_graph(lattice)` converts a lattice to a `networkx.Graph`
- `get_edge_to_faces(lattice)` maps each edge to its incident plaquettes
- `get_loops_as_edge_indices(lattice)` converts logical loops into edge-index form
- `get_loop_edge_weights(lattice)` counts how often each edge appears in nontrivial loops
- `load_higgott_circuit(...)` loads a matching `.stim` circuit from local circuit data
- `list_available_codes(data_dir=None)` enumerates discovered lattices

### `hfc.types`

- `LatticeData` stores geometry, coloring, faces, and logical-loop metadata
- `PartitionData` stores graph partition assignments and cut-edge statistics
- `NoiseConfig` stores local/nonlocal noise parameters
- `DecodingResult` stores logical error counts and derived rates

## Running tests

Run the test suite with:

```bash
pytest
```

Notes:

- Tests that require lattice data are skipped automatically when `data/fahimniya` is missing
- The current test suite focuses on lattice loading, structural validation, and Euler-characteristic checks

## Current status

This repository currently exposes the data-loading and topology-analysis layer of the larger simulation workflow. It already includes dataclasses for partitioning, noise configuration, and decoding results, which suggests the package is being built out toward distributed simulation and decoding experiments.

## License

MIT
