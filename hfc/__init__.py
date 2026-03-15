"""Simulation framework for distributed hyperbolic Floquet codes."""

__version__ = "0.1.0"

from hfc.types import (
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_NAMES,
    KNOWN_CODES,
    DecodingResult,
    LatticeData,
    NoiseConfig,
    PartitionData,
)
from hfc.lattice_gen import load_fahimniya_lattice
from hfc.circuit_builder import build_floquet_circuit, build_distributed_circuit
from hfc.partitioner_baseline import (
    classify_edges,
    partition_metis,
    partition_quality,
    partition_spectral_bisection,
)
from hfc.partitioner_qec import (
    QECCostWeights,
    compute_qec_cost,
    partition_dual_seeded,
    partition_metis_fm,
    partition_simulated_annealing,
)
from hfc.decoder import (
    build_and_decode,
    compare_partitions,
    decode_circuit,
    sweep_noise,
    sweep_rounds,
)

__all__ = [
    "COLOR_BLUE",
    "COLOR_GREEN",
    "COLOR_RED",
    "COLOR_NAMES",
    "KNOWN_CODES",
    "DecodingResult",
    "LatticeData",
    "NoiseConfig",
    "PartitionData",
    "load_fahimniya_lattice",
    "build_floquet_circuit",
    "build_distributed_circuit",
    "classify_edges",
    "partition_metis",
    "partition_quality",
    "partition_spectral_bisection",
    "QECCostWeights",
    "compute_qec_cost",
    "partition_dual_seeded",
    "partition_metis_fm",
    "partition_simulated_annealing",
    "build_and_decode",
    "compare_partitions",
    "decode_circuit",
    "sweep_noise",
    "sweep_rounds",
]
