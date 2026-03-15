"""Tests for Module C: partitioner_baseline."""

import pytest

from hfc.partitioner_baseline import (
    classify_edges,
    partition_metis,
    partition_quality,
    partition_spectral_bisection,
)
from hfc.types import LatticeData, PartitionData

from tests.conftest import requires_data


# ---------------------------------------------------------------------------
# classify_edges
# ---------------------------------------------------------------------------


@requires_data
class TestClassifyEdges:
    def test_all_same_partition(self, h16: LatticeData):
        membership = [0] * h16.n_qubits
        local, nonlocal_ = classify_edges(h16, membership)
        assert len(local) == h16.n_edges
        assert len(nonlocal_) == 0

    def test_all_different(self, h16: LatticeData):
        membership = list(range(h16.n_qubits))
        local, nonlocal_ = classify_edges(h16, membership)
        assert len(local) == 0
        assert len(nonlocal_) == h16.n_edges

    def test_hand_crafted(self, h16: LatticeData):
        membership = [0] * 8 + [1] * 8
        local, nonlocal_ = classify_edges(h16, membership)
        assert len(local) + len(nonlocal_) == h16.n_edges
        assert len(nonlocal_) > 0
        assert len(local) > 0
        # Verify correctness
        for idx in local:
            i, j = h16.edges[idx]
            assert membership[i] == membership[j]
        for idx in nonlocal_:
            i, j = h16.edges[idx]
            assert membership[i] != membership[j]


# ---------------------------------------------------------------------------
# partition_metis
# ---------------------------------------------------------------------------


@requires_data
class TestPartitionMetis:
    def test_single_partition(self, h16: LatticeData):
        p = partition_metis(h16, 1)
        assert p.n_partitions == 1
        assert all(m == 0 for m in p.membership)
        assert p.n_local_edges == h16.n_edges
        assert p.n_nonlocal_edges == 0
        assert p.method == "metis"

    def test_two_partitions(self, h16: LatticeData):
        p = partition_metis(h16, 2)
        assert p.n_partitions == 2
        assert len(p.membership) == h16.n_qubits
        assert set(p.membership) == {0, 1}
        assert p.n_local_edges + p.n_nonlocal_edges == h16.n_edges
        assert p.n_nonlocal_edges > 0
        # Balance: METIS should produce roughly equal parts
        sizes = p.partition_sizes()
        assert max(sizes.values()) <= 10  # At most 10 of 16

    def test_four_partitions_h64(self, h64: LatticeData):
        p = partition_metis(h64, 4)
        assert p.n_partitions == 4
        assert len(p.membership) == h64.n_qubits
        assert set(p.membership) == {0, 1, 2, 3}
        sizes = p.partition_sizes()
        assert all(s > 0 for s in sizes.values())

    def test_with_edge_weights(self, h16: LatticeData):
        weights = [1] * h16.n_edges
        # Make some edges very expensive to cut
        weights[0] = 100
        weights[1] = 100
        p = partition_metis(h16, 2, edge_weights=weights)
        assert p.n_partitions == 2
        assert p.n_local_edges + p.n_nonlocal_edges == h16.n_edges

    def test_invalid_n_partitions(self, h16: LatticeData):
        with pytest.raises(ValueError):
            partition_metis(h16, 0)


# ---------------------------------------------------------------------------
# partition_spectral_bisection
# ---------------------------------------------------------------------------


@requires_data
class TestPartitionSpectralBisection:
    def test_small_code_single_partition(self, h16: LatticeData):
        # H16 has 16 qubits, fits in one QPU (21 data qubits)
        p = partition_spectral_bisection(h16, n_qpu_qubits=32, seed=42)
        assert p.n_partitions == 1
        assert p.n_nonlocal_edges == 0
        assert p.method == "spectral"

    def test_forced_bisection(self, h16: LatticeData):
        # Force partitioning by using small QPU size
        p = partition_spectral_bisection(h16, n_qpu_qubits=12, seed=42)
        assert p.n_partitions >= 2
        sizes = p.partition_sizes()
        # Each partition should be at most floor(2/3 * 12) = 8
        assert all(s <= 8 for s in sizes.values())
        assert p.n_local_edges + p.n_nonlocal_edges == h16.n_edges

    def test_h64_partition(self, h64: LatticeData):
        p = partition_spectral_bisection(h64, n_qpu_qubits=32, seed=42)
        assert p.n_partitions >= 2
        sizes = p.partition_sizes()
        assert all(s <= 21 for s in sizes.values())
        assert p.method == "spectral"

    def test_reproducible_with_seed(self, h64: LatticeData):
        p1 = partition_spectral_bisection(h64, n_qpu_qubits=32, seed=42)
        p2 = partition_spectral_bisection(h64, n_qpu_qubits=32, seed=42)
        assert p1.membership == p2.membership


# ---------------------------------------------------------------------------
# partition_quality
# ---------------------------------------------------------------------------


@requires_data
class TestPartitionQuality:
    def test_single_partition_metrics(self, h16: LatticeData):
        p = partition_metis(h16, 1)
        q = partition_quality(h16, p)
        assert q["edge_cut"] == 0
        assert q["nonlocal_fraction"] == 0.0
        assert q["max_plaquette_frag"] == 0
        assert q["mean_plaquette_frag"] == 0.0
        assert q["seam_score"] == 0
        assert q["balance_ratio"] == 1.0
        # H16 is a genus-2 surface — the full graph is NOT planar
        assert len(q["is_planar"]) == 1

    def test_two_partition_metrics(self, h16: LatticeData):
        p = partition_metis(h16, 2)
        q = partition_quality(h16, p)
        assert q["edge_cut"] > 0
        assert q["edge_cut"] == p.n_nonlocal_edges
        assert q["max_plaquette_frag"] >= 0
        assert q["seam_score"] > 0
        assert q["balance_ratio"] >= 1.0
        assert "logical_crossings" in q
        assert len(q["logical_crossings"]) == len(h16.nontrivial_loops)

    def test_plaquette_frag_hist(self, h64: LatticeData):
        p = partition_metis(h64, 4)
        q = partition_quality(h64, p)
        hist = q["plaquette_frag_hist"]
        total = sum(hist.values())
        assert total == h64.n_faces


# ---------------------------------------------------------------------------
# Integration with circuit builder
# ---------------------------------------------------------------------------


@requires_data
class TestIntegration:
    def test_metis_partition_builds_circuit(self, h16: LatticeData):
        from hfc.circuit_builder import build_distributed_circuit

        p = partition_metis(h16, 2)
        circ = build_distributed_circuit(
            h16, p, rounds=2, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h16.k_logical
        assert circ.num_detectors > 0

    def test_spectral_partition_builds_circuit(self, h64: LatticeData):
        from hfc.circuit_builder import build_distributed_circuit

        p = partition_spectral_bisection(h64, n_qpu_qubits=32, seed=42)
        circ = build_distributed_circuit(
            h64, p, rounds=2, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h64.k_logical
