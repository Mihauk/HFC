"""Tests for Module D: QEC-aware graph partitioning."""

import pytest

from hfc.partitioner_baseline import classify_edges, partition_metis
from hfc.partitioner_qec import (
    QECCostWeights,
    compute_qec_cost,
    partition_dual_seeded,
    partition_metis_fm,
    partition_simulated_annealing,
)
from hfc.types import LatticeData, PartitionData

from tests.conftest import requires_data


# ---------------------------------------------------------------------------
# QEC cost function
# ---------------------------------------------------------------------------


@requires_data
class TestQECCost:
    def test_single_partition_zero_cost(self, h16: LatticeData):
        membership = [0] * h16.n_qubits
        w = QECCostWeights()
        total, bd = compute_qec_cost(h16, membership, w)
        assert total == 0.0
        assert bd["c_cut"] == 0.0
        assert bd["c_stab"] == 0.0
        assert bd["c_logical"] == 0.0
        assert bd["c_seam"] == 0.0

    def test_cost_components_positive(self, h16: LatticeData):
        membership = [0] * 8 + [1] * 8
        w = QECCostWeights()
        total, bd = compute_qec_cost(h16, membership, w)
        assert total > 0.0
        assert bd["c_cut"] > 0
        assert bd["c_stab"] >= 0
        assert bd["c_seam"] > 0

    def test_custom_weights(self, h16: LatticeData):
        membership = [0] * 8 + [1] * 8
        w1 = QECCostWeights(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)
        w2 = QECCostWeights(alpha=0.0, beta=1.0, gamma=0.0, delta=0.0)

        total1, bd1 = compute_qec_cost(h16, membership, w1)
        total2, bd2 = compute_qec_cost(h16, membership, w2)

        # With only alpha, total == c_cut
        assert total1 == bd1["c_cut"]
        # With only beta, total == c_stab
        assert total2 == bd2["c_stab"]
        # Breakdowns should be the same regardless of weights
        assert bd1["c_cut"] == bd2["c_cut"]

    def test_c_cut_matches_classify(self, h64: LatticeData):
        p = partition_metis(h64, 4)
        w = QECCostWeights()
        _, bd = compute_qec_cost(h64, p.membership, w)
        assert bd["c_cut"] == p.n_nonlocal_edges


# ---------------------------------------------------------------------------
# Strategy A: METIS + FM refinement
# ---------------------------------------------------------------------------


@requires_data
class TestMetisFM:
    def test_valid_partition(self, h64: LatticeData):
        p = partition_metis_fm(h64, 4)
        assert p.n_partitions == 4
        assert len(p.membership) == h64.n_qubits
        assert set(p.membership) <= {0, 1, 2, 3}
        assert p.n_local_edges + p.n_nonlocal_edges == h64.n_edges
        assert p.method == "metis_fm"

    def test_respects_max_cluster_size(self, h64: LatticeData):
        p = partition_metis_fm(h64, 4, max_cluster_size=21)
        sizes = p.partition_sizes()
        assert all(s <= 21 for s in sizes.values())

    def test_cost_leq_metis(self, h64: LatticeData):
        w = QECCostWeights()
        p_base = partition_metis(h64, 4)
        p_fm = partition_metis_fm(h64, 4, weights=w)
        cost_base, _ = compute_qec_cost(h64, p_base.membership, w)
        cost_fm, _ = compute_qec_cost(h64, p_fm.membership, w)
        # FM should not make things worse
        assert cost_fm <= cost_base

    def test_h16_two_parts(self, h16: LatticeData):
        p = partition_metis_fm(h16, 2)
        assert p.n_partitions == 2
        sizes = p.partition_sizes()
        assert all(s > 0 for s in sizes.values())


# ---------------------------------------------------------------------------
# Strategy B: Simulated Annealing
# ---------------------------------------------------------------------------


@requires_data
class TestSimulatedAnnealing:
    def test_valid_partition(self, h64: LatticeData):
        p = partition_simulated_annealing(h64, 4, seed=42, n_steps=2000)
        assert p.n_partitions == 4
        assert len(p.membership) == h64.n_qubits
        assert p.n_local_edges + p.n_nonlocal_edges == h64.n_edges
        assert p.method == "sa"

    def test_reproducible_with_seed(self, h16: LatticeData):
        p1 = partition_simulated_annealing(h16, 2, seed=123, n_steps=1000)
        p2 = partition_simulated_annealing(h16, 2, seed=123, n_steps=1000)
        assert p1.membership == p2.membership

    def test_respects_max_cluster_size(self, h64: LatticeData):
        p = partition_simulated_annealing(
            h64, 4, max_cluster_size=21, seed=42, n_steps=2000
        )
        sizes = p.partition_sizes()
        assert all(s <= 21 for s in sizes.values())


# ---------------------------------------------------------------------------
# Strategy C: Dual-graph seeded
# ---------------------------------------------------------------------------


@requires_data
class TestDualSeeded:
    def test_valid_partition(self, h64: LatticeData):
        p = partition_dual_seeded(h64, 4)
        assert p.n_partitions == 4
        assert len(p.membership) == h64.n_qubits
        assert p.n_local_edges + p.n_nonlocal_edges == h64.n_edges
        assert p.method == "dual_seeded"

    def test_h16_two_parts(self, h16: LatticeData):
        p = partition_dual_seeded(h16, 2)
        assert p.n_partitions == 2
        sizes = p.partition_sizes()
        assert all(s > 0 for s in sizes.values())

    def test_respects_max_cluster_size(self, h64: LatticeData):
        p = partition_dual_seeded(h64, 4, max_cluster_size=21)
        sizes = p.partition_sizes()
        assert all(s <= 21 for s in sizes.values())


# ---------------------------------------------------------------------------
# Integration with circuit builder
# ---------------------------------------------------------------------------


@requires_data
class TestIntegration:
    def test_fm_builds_circuit(self, h16: LatticeData):
        from hfc.circuit_builder import build_distributed_circuit

        p = partition_metis_fm(h16, 2)
        circ = build_distributed_circuit(
            h16, p, rounds=2, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h16.k_logical

    def test_sa_builds_circuit(self, h16: LatticeData):
        from hfc.circuit_builder import build_distributed_circuit

        p = partition_simulated_annealing(h16, 2, seed=42, n_steps=500)
        circ = build_distributed_circuit(
            h16, p, rounds=2, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h16.k_logical

    def test_dual_builds_circuit(self, h16: LatticeData):
        from hfc.circuit_builder import build_distributed_circuit

        p = partition_dual_seeded(h16, 2)
        circ = build_distributed_circuit(
            h16, p, rounds=2, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h16.k_logical
