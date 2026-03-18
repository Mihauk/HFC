# HFC — Distributed Hyperbolic Floquet Code Simulator

A Python simulation pipeline for **distributed hyperbolic Floquet codes** with **QEC-aware graph partitioning**. This framework reproduces the distributed QEC results of Sutcliffe et al. [[1]](#references), replaces their QEC-agnostic recursive spectral bisection with novel QEC-aware partitioning strategies, and quantifies the resulting threshold and sub-threshold improvements.

Built on top of Stim [[2]](#references) for circuit simulation and PyMatching [[3]](#references) for MWPM decoding, the package provides an end-to-end workflow: lattice loading, Floquet circuit construction, graph partitioning, decoding, and threshold analysis.

## Supported Codes

Hyperbolic Floquet codes on `{8,8,8}` colour codes from the `{8,3}` hyperbolic tiling, using lattice data from Fahimniya et al. [[4]](#references) and circuit data from Higgott & Breuckmann [[5]](#references):

| Code | n | k | d | Genus | Edges | Faces |
|------|---|---|---|-------|-------|-------|
| H16 | 16 | 4 | 2 | 2 | 24 | 6 |
| H64 | 64 | 10 | 4 | 5 | 96 | 24 |
| H144 | 144 | 20 | 6 | 10 | 216 | 54 |
| H400 | 400 | 52 | 8 | 26 | 600 | 150 |
| H2160 | 2160 | 272 | 10 | 136 | 3240 | 810 |

## Architecture

Six modules forming a complete simulation pipeline:

```text
lattice_gen.py ──> circuit_builder.py ──> decoder.py ──> analysis.py
                         │                    │
               partitioner_baseline.py   partitioner_qec.py
```

| Module | Purpose |
|--------|---------|
| **`lattice_gen.py`** | Load Fahimniya lattice data and Higgott Stim circuits; build NetworkX graphs |
| **`circuit_builder.py`** | Construct Stim Floquet circuits with MPP-based colour measurements, detectors, and observables; support uniform and distributed (non-local) noise via `DEPOLARIZE2` |
| **`partitioner_baseline.py`** | Reproduce the Sutcliffe et al. [[1]](#references) baseline: METIS k-way partitioning and recursive spectral bisection (Fiedler vector) with QPU size constraints |
| **`partitioner_qec.py`** | **Novel contribution**: QEC-aware partitioning with multi-objective cost function, METIS+FM refinement, simulated annealing, and dual-graph seeded strategies |
| **`decoder.py`** | MWPM decoding via PyMatching [[3]](#references) with non-uniform edge weights; noise sweeps and partition comparison utilities |
| **`analysis.py`** | Threshold estimation (1D and 2D sweeps), error suppression fitting (Lambda), MegaQuOp resource estimates, and publication-quality plotting |

## QEC-Aware Cost Function

The novel QEC-aware partitioning minimises a weighted cost over four objectives:

```
C(P) = alpha * C_cut + beta * C_stab + gamma * C_logical + delta * C_seam
```

| Term | Description |
|------|-------------|
| `C_cut` | Total number of non-local (inter-QPU) edges |
| `C_stab` | Stabiliser fragmentation: sum of `frag(f)^2` over plaquettes, where `frag(f)` counts distinct QPUs touching face `f` minus one |
| `C_logical` | Logical operator exposure: boundary crossings for non-contractible loops |
| `C_seam` | Seam clustering: sum of `nl(v)^2` over vertices to spread boundary load evenly |

Three optimisation strategies are provided:
1. **METIS + Fiduccia-Mattheyses refinement** — fast incremental boundary swaps with delta-cost computation
2. **Simulated annealing** — Metropolis criterion with geometric cooling
3. **Dual-graph seeded partitioning** — partition the face graph first to preserve stabiliser integrity

## Installation

```bash
git clone https://github.com/Mihauk/HFC.git
cd HFC
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

### Requirements

- Python 3.11+
- Runtime: `stim`, `pymatching`, `numpy`, `scipy`, `networkx`, `pymetis`, `matplotlib`, `joblib`
- Development: `pytest`, `jupyter`, `black`, `ruff`, `mypy`

## External Data Dependencies

### 1. Fahimniya Lattice Data

Lattice adjacency matrices, plaquettes, and non-trivial loops from the `HyperbolicFloquetQECC` repository [[4]](#references).

```bash
# Clone into data/fahimniya/
git clone https://github.com/fahimniya/HyperbolicFloquetQECC data/fahimniya
```

Expected structure: `data/fahimniya/Lattices/Octagonal/distance-maximizing/{H16,H64,...}/`

### 2. Higgott Circuit Data

Pre-built Stim circuits from the `hyperbolic-floquet-data` repository [[5]](#references).

```bash
# Clone into data/higgott/
git clone https://github.com/oscarhiggott/hyperbolic-floquet-data data/higgott
```

Expected structure: `data/higgott/circuits/8.8.8/`

## Quick Start

### Load a lattice and build a Floquet circuit

```python
from hfc import load_fahimniya_lattice, build_floquet_circuit, NoiseConfig

lattice = load_fahimniya_lattice("H64")
circuit = build_floquet_circuit(lattice, rounds=8, noise=NoiseConfig(p_local=1e-3))

print(f"{circuit.num_qubits} qubits, {circuit.num_detectors} detectors, "
      f"{circuit.num_observables} observables")
```

### Partition and decode with distributed noise

```python
from hfc import (
    load_fahimniya_lattice, partition_spectral_bisection,
    build_and_decode, NoiseConfig,
)

lattice = load_fahimniya_lattice("H64")
partition = partition_spectral_bisection(lattice, seed=42)
result = build_and_decode(
    lattice, rounds=8,
    noise=NoiseConfig(p_local=1e-3, p_nonlocal=1e-2),
    partition=partition, n_shots=10_000,
)
print(f"Logical error rate: {result.logical_error_rate:.4f}")
```

### QEC-aware partitioning

```python
from hfc import (
    load_fahimniya_lattice, QECCostWeights,
    partition_simulated_annealing, compute_qec_cost,
)

lattice = load_fahimniya_lattice("H64")
weights = QECCostWeights(alpha=1.0, beta=2.0, gamma=1.5, delta=0.5)
partition = partition_simulated_annealing(
    lattice, n_partitions=4, weights=weights, seed=42,
)
cost, breakdown = compute_qec_cost(lattice, partition.membership, weights)
print(f"QEC cost: {cost:.1f} (cut={breakdown['C_cut']:.0f}, "
      f"stab={breakdown['C_stab']:.0f}, logical={breakdown['C_logical']:.0f})")
```

### Threshold analysis

```python
import numpy as np
from hfc import load_fahimniya_lattice, partition_spectral_bisection, sweep_1d_threshold

lattice = load_fahimniya_lattice("H64")
partition = partition_spectral_bisection(lattice, seed=42)

result = sweep_1d_threshold(
    lattice, partition,
    p_values=np.logspace(-3.5, -1.5, 10),
    p_nonlocal_ratio=10.0, n_rounds=4, n_shots=10_000,
)
```

## Notebooks

Interactive Jupyter notebooks demonstrate each module:

| Notebook | Description |
|----------|-------------|
| `01_lattice_exploration.ipynb` | Lattice loading, validation, and graph visualisation |
| `02_circuit_builder.ipynb` | Floquet circuit construction and noise models |
| `03_partitioner_baseline.ipynb` | Spectral bisection and METIS baseline reproduction |
| `04_partitioner_qec.ipynb` | QEC-aware partitioning strategies and cost analysis |
| `05_decoder.ipynb` | MWPM decoding with uniform and distributed noise |
| `06_analysis.ipynb` | Threshold estimation, Lambda fitting, and publication plots |

## Running Tests

```bash
pytest                    # 129 tests
pytest --cov=hfc          # with coverage
pytest -k "test_decoder"  # run subset
```

Tests requiring lattice data are skipped automatically when `data/fahimniya/` is absent.

## Project Layout

```text
.
├── hfc/
│   ├── __init__.py               # public API re-exports
│   ├── types.py                  # LatticeData, PartitionData, NoiseConfig, DecodingResult
│   ├── utils.py                  # file parsing and filesystem helpers
│   ├── lattice_gen.py            # lattice loading, graph construction, circuit loading
│   ├── circuit_builder.py        # Stim Floquet circuit builder with MPP measurements
│   ├── partitioner_baseline.py   # METIS + recursive spectral bisection
│   ├── partitioner_qec.py        # QEC-aware partitioning (novel)
│   ├── decoder.py                # PyMatching MWPM decoder wrapper
│   └── analysis.py               # threshold sweeps, fitting, plotting
├── tests/                        # 129 unit and integration tests
├── notebooks/                    # 6 interactive Jupyter notebooks
├── data/
│   ├── fahimniya/                # Fahimniya lattice data (external)
│   └── higgott/                  # Higgott Stim circuit data (external)
└── pyproject.toml
```

## References

1. **Sutcliffe, J. M., Sheridan, L., Stace, T. M., & Nautrup, H. P.** (2025). Hyperbolic Floquet Codes in a Distributed Architecture. *arXiv:2501.14029v3*. [https://arxiv.org/abs/2501.14029](https://arxiv.org/abs/2501.14029)

2. **Gidney, C.** (2021). Stim: a fast stabilizer circuit simulator. *Quantum*, 5, 497. [https://github.com/quantumlib/Stim](https://github.com/quantumlib/Stim)

3. **Higgott, O.** (2023). PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching. *ACM Transactions on Quantum Computing*, 4(1), 1-16. [https://github.com/oscarhiggott/PyMatching](https://github.com/oscarhiggott/PyMatching)

4. **Fahimniya, A., Hosseinidehaj, N., & Sanders, B. C.** (2025). Hyperbolic Floquet quantum error correcting codes. *Quantum*, 9, 1608. [https://github.com/fahimniya/HyperbolicFloquetQECC](https://github.com/fahimniya/HyperbolicFloquetQECC)

5. **Higgott, O. & Breuckmann, N. P.** (2024). Constructions and performance of hyperbolic and semi-hyperbolic Floquet codes. *PRX Quantum*, 5, 040327. [https://github.com/oscarhiggott/hyperbolic-floquet-data](https://github.com/oscarhiggott/hyperbolic-floquet-data)

6. **Karypis, G. & Kumar, V.** (1998). A fast and high quality multilevel scheme for partitioning irregular graphs. *SIAM Journal on Scientific Computing*, 20(1), 359-392.

7. **Newman, M. E. J.** (2018). *Networks*. Oxford University Press.

## License

MIT

## Author

Abhishek Raj — Postdoctoral Associate, Computer Science, Stony Brook University (SUNY)
