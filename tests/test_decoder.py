"""Tests for Module E: MWPM decoder."""

import pytest

from hfc.circuit_builder import build_floquet_circuit
from hfc.decoder import (
    build_and_decode,
    compare_partitions,
    decode_circuit,
    sweep_noise,
    sweep_rounds,
)
from hfc.partitioner_baseline import partition_metis
from hfc.types import DecodingResult, LatticeData, NoiseConfig, PartitionData

from tests.conftest import requires_data


@requires_data
class TestDecodeCircuit:
    def test_noiseless_zero_errors(self, h16: LatticeData):
        circuit = build_floquet_circuit(h16, rounds=2)
        result = decode_circuit(circuit, n_shots=100, code_name="H16")
        assert result.n_errors == 0
        assert result.logical_error_rate == 0.0

    def test_noisy_has_errors(self, h16: LatticeData):
        noise = NoiseConfig(p_local=0.01)
        circuit = build_floquet_circuit(h16, rounds=4, noise=noise)
        result = decode_circuit(circuit, n_shots=5000)
        # At 1% noise, should have some errors
        assert result.n_errors > 0
        assert result.n_shots == 5000

    def test_per_observable_errors(self, h16: LatticeData):
        noise = NoiseConfig(p_local=0.01)
        circuit = build_floquet_circuit(h16, rounds=4, noise=noise)
        result = decode_circuit(circuit, n_shots=1000)
        assert len(result.per_observable_errors) == h16.k_logical
        assert len(result.per_observable_rates) == h16.k_logical


@requires_data
class TestBuildAndDecode:
    def test_uniform_noise(self, h16: LatticeData):
        noise = NoiseConfig(p_local=0.001)
        result = build_and_decode(h16, rounds=2, noise=noise, n_shots=500)
        assert isinstance(result, DecodingResult)
        assert result.code_name == "H16"
        assert result.n_rounds == 2
        assert result.partition_method is None

    def test_distributed_noise(self, h16: LatticeData):
        partition = partition_metis(h16, 2)
        noise = NoiseConfig(p_local=0.001, p_nonlocal=0.01)
        result = build_and_decode(
            h16, rounds=2, noise=noise, partition=partition, n_shots=500
        )
        assert result.partition_method == "metis"
        assert result.code_name == "H16"

    def test_metadata_populated(self, h16: LatticeData):
        noise = NoiseConfig(p_local=0.005)
        result = build_and_decode(h16, rounds=4, noise=noise, n_shots=100)
        assert result.noise_config.p_local == 0.005
        assert result.n_rounds == 4
        assert result.n_shots == 100


@requires_data
class TestSweepNoise:
    def test_correct_count(self, h16: LatticeData):
        p_values = [0.001, 0.005, 0.01]
        results = sweep_noise(h16, rounds=2, p_values=p_values, n_shots=100)
        assert len(results) == 3

    def test_ler_increases_with_noise(self, h16: LatticeData):
        p_values = [0.001, 0.05]
        results = sweep_noise(h16, rounds=4, p_values=p_values, n_shots=2000)
        # Higher noise should generally produce more errors
        assert results[1].logical_error_rate >= results[0].logical_error_rate

    def test_distributed_sweep(self, h16: LatticeData):
        partition = partition_metis(h16, 2)
        p_values = [0.001, 0.01]
        results = sweep_noise(
            h16, rounds=2, p_values=p_values,
            partition=partition, p_nonlocal_ratio=10.0, n_shots=100
        )
        assert len(results) == 2
        assert results[0].noise_config.p_nonlocal == pytest.approx(0.01)
        assert results[1].noise_config.p_nonlocal == pytest.approx(0.1)


@requires_data
class TestSweepRounds:
    def test_correct_count(self, h16: LatticeData):
        noise = NoiseConfig(p_local=0.001)
        results = sweep_rounds(
            h16, noise, round_values=[2, 4, 6], n_shots=100
        )
        assert len(results) == 3
        assert [r.n_rounds for r in results] == [2, 4, 6]


@requires_data
class TestComparePartitions:
    def test_compare_two(self, h16: LatticeData):
        p1 = partition_metis(h16, 2)
        p2 = PartitionData(
            membership=[0] * 8 + [1] * 8,
            n_partitions=2,
        )
        results = compare_partitions(
            h16,
            {"metis": p1, "manual": p2},
            rounds=2,
            p_local=0.001,
            p_nonlocal=0.01,
            n_shots=100,
        )
        assert "metis" in results
        assert "manual" in results
        assert isinstance(results["metis"], DecodingResult)
