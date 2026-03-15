"""Module E: MWPM decoding with PyMatching for hyperbolic Floquet codes.

Provides a clean API for sampling and decoding Stim circuits with
both uniform and non-uniform (distributed) noise. PyMatching
automatically picks up non-uniform edge weights from the detector
error model when the circuit has per-edge noise rates.
"""

from __future__ import annotations

import logging

import numpy as np
import pymatching
import stim

from hfc.circuit_builder import build_distributed_circuit, build_floquet_circuit
from hfc.types import DecodingResult, LatticeData, NoiseConfig, PartitionData

logger = logging.getLogger(__name__)


def decode_circuit(
    circuit: stim.Circuit,
    n_shots: int = 10000,
    code_name: str = "",
    noise_config: NoiseConfig | None = None,
    n_rounds: int = 0,
    partition_method: str | None = None,
) -> DecodingResult:
    """Sample a Stim circuit and decode with PyMatching MWPM.

    PyMatching builds its matching graph from the circuit's detector
    error model, automatically using the correct edge weights for
    non-uniform noise.

    Args:
        circuit: Stim circuit with detectors and observables.
        n_shots: Number of shots to sample.
        code_name: Code identifier for the result.
        noise_config: Noise configuration (for metadata).
        n_rounds: Number of Floquet rounds (for metadata).
        partition_method: Partition method name (for metadata).

    Returns:
        DecodingResult with logical error counts.
    """
    matching = pymatching.Matching.from_stim_circuit(circuit)

    sampler = circuit.compile_detector_sampler()
    det_samples, obs_samples = sampler.sample(
        n_shots, separate_observables=True
    )

    predictions = matching.decode_batch(det_samples)

    # Count errors: any observable mispredicted
    n_obs = obs_samples.shape[1] if obs_samples.ndim > 1 else 1
    mismatches = predictions != obs_samples
    n_errors = int(mismatches.any(axis=1).sum())

    per_obs_errors = [int(mismatches[:, i].sum()) for i in range(n_obs)]

    return DecodingResult(
        code_name=code_name,
        noise_config=noise_config or NoiseConfig(),
        n_shots=n_shots,
        n_errors=n_errors,
        n_rounds=n_rounds,
        per_observable_errors=per_obs_errors,
        partition_method=partition_method,
    )


def build_and_decode(
    lattice: LatticeData,
    rounds: int,
    noise: NoiseConfig,
    partition: PartitionData | None = None,
    n_shots: int = 10000,
) -> DecodingResult:
    """Build a Floquet circuit and decode it.

    Args:
        lattice: Lattice specification.
        rounds: Number of Floquet rounds (must be even).
        noise: Noise configuration.
        partition: Optional partition for distributed noise.
        n_shots: Number of shots.

    Returns:
        DecodingResult with full metadata.
    """
    # Clamp noise probabilities to max valid DEPOLARIZE2 range (15/16)
    max_p = 15.0 / 16.0 - 1e-6
    p_local = min(noise.p_local, max_p)
    p_nonlocal = min(noise.p_nonlocal, max_p) if noise.p_nonlocal is not None else None
    clamped_noise = NoiseConfig(p_local=p_local, p_nonlocal=p_nonlocal)

    if partition is not None and clamped_noise.p_nonlocal is not None:
        circuit = build_distributed_circuit(
            lattice,
            partition,
            rounds=rounds,
            p_local=clamped_noise.p_local,
            p_nonlocal=clamped_noise.p_nonlocal,
        )
    else:
        circuit = build_floquet_circuit(lattice, rounds=rounds, noise=clamped_noise)

    return decode_circuit(
        circuit,
        n_shots=n_shots,
        code_name=lattice.name,
        noise_config=noise,
        n_rounds=rounds,
        partition_method=partition.method if partition else None,
    )


def sweep_noise(
    lattice: LatticeData,
    rounds: int,
    p_values: list[float] | np.ndarray,
    partition: PartitionData | None = None,
    p_nonlocal_ratio: float | None = None,
    n_shots: int = 10000,
) -> list[DecodingResult]:
    """Sweep physical error rate and decode at each point.

    Args:
        lattice: Lattice specification.
        rounds: Number of Floquet rounds.
        p_values: Physical error rates to sweep.
        partition: Optional partition for distributed noise.
        p_nonlocal_ratio: If set and partition provided, p_nonlocal = p * ratio.
        n_shots: Shots per noise point.

    Returns:
        List of DecodingResult, one per p value.
    """
    results = []
    for p in p_values:
        p_nonlocal = p * p_nonlocal_ratio if p_nonlocal_ratio and partition else None
        # Clamp to max valid DEPOLARIZE2 probability (15/16)
        if p_nonlocal is not None:
            p_nonlocal = min(p_nonlocal, 15.0 / 16.0 - 1e-6)
        noise = NoiseConfig(p_local=min(float(p), 15.0 / 16.0 - 1e-6), p_nonlocal=p_nonlocal)
        result = build_and_decode(
            lattice, rounds, noise, partition=partition, n_shots=n_shots
        )
        results.append(result)
    return results


def sweep_rounds(
    lattice: LatticeData,
    noise: NoiseConfig,
    round_values: list[int],
    partition: PartitionData | None = None,
    n_shots: int = 10000,
) -> list[DecodingResult]:
    """Sweep round count at fixed noise and decode.

    Args:
        lattice: Lattice specification.
        noise: Noise configuration.
        round_values: Round counts to sweep (must be even).
        partition: Optional partition for distributed noise.
        n_shots: Shots per round count.

    Returns:
        List of DecodingResult, one per round count.
    """
    results = []
    for rounds in round_values:
        result = build_and_decode(
            lattice, rounds, noise, partition=partition, n_shots=n_shots
        )
        results.append(result)
    return results


def compare_partitions(
    lattice: LatticeData,
    partitions: dict[str, PartitionData],
    rounds: int,
    p_local: float,
    p_nonlocal: float,
    n_shots: int = 10000,
) -> dict[str, DecodingResult]:
    """Compare decoding performance across different partitions.

    Args:
        lattice: Lattice specification.
        partitions: Dict mapping strategy name to PartitionData.
        rounds: Number of Floquet rounds.
        p_local: Local error rate.
        p_nonlocal: Non-local error rate.
        n_shots: Shots per partition.

    Returns:
        Dict mapping strategy name to DecodingResult.
    """
    noise = NoiseConfig(p_local=p_local, p_nonlocal=p_nonlocal)
    results = {}
    for name, partition in partitions.items():
        result = build_and_decode(
            lattice, rounds, noise, partition=partition, n_shots=n_shots
        )
        results[name] = result
    return results
