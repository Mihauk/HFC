"""Tests for circuit_builder module."""

import numpy as np
import pytest
import stim

from hfc.circuit_builder import (
    SUB_ROUND_ORDER,
    _classify_faces,
    _compute_observables_nullspace,
    _gf2_nullspace,
    _gf2_rank,
    _gf2_rref,
    _get_face_edge_positions,
    build_distributed_circuit,
    build_floquet_circuit,
)
from hfc.types import (
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_RED,
    LatticeData,
    NoiseConfig,
    PartitionData,
)
from tests.conftest import requires_data


# ---------------------------------------------------------------------------
# GF(2) linear algebra tests
# ---------------------------------------------------------------------------


class TestGF2LinearAlgebra:
    """Tests for GF(2) null space and rank computation."""

    def test_rref_identity(self):
        M = np.eye(3, dtype=np.int8)
        rref, pivots = _gf2_rref(M)
        assert pivots == [0, 1, 2]
        np.testing.assert_array_equal(rref, np.eye(3, dtype=np.int8))

    def test_rref_rank_deficient(self):
        # Row 2 = row 0 XOR row 1
        M = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.int8)
        rref, pivots = _gf2_rref(M)
        assert len(pivots) == 2  # rank 2

    def test_nullspace_full_rank(self):
        M = np.eye(3, dtype=np.int8)
        null = _gf2_nullspace(M)
        assert null.shape[0] == 0  # no null space

    def test_nullspace_rank_deficient(self):
        # Rank 2, 3 columns -> null space dim 1
        M = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.int8)
        null = _gf2_nullspace(M)
        assert null.shape[0] == 1
        # Verify it's in the null space
        product = (M @ null[0]) % 2
        np.testing.assert_array_equal(product, np.zeros(3, dtype=np.int8))

    def test_nullspace_large(self):
        # 4x6 matrix with rank 3 -> null space dim 3
        M = np.array([
            [1, 0, 1, 0, 1, 0],
            [0, 1, 0, 1, 0, 1],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 1],  # = row0 XOR row1
        ], dtype=np.int8)
        null = _gf2_nullspace(M)
        # Verify all null vectors are in the null space
        for v in null:
            product = (M @ v) % 2
            np.testing.assert_array_equal(product, np.zeros(4, dtype=np.int8))

    def test_rank(self):
        M = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.int8)
        assert _gf2_rank(M) == 2


# ---------------------------------------------------------------------------
# Face classification tests
# ---------------------------------------------------------------------------


@requires_data
class TestFaceClassification:
    """Tests for face classification by edge colors."""

    def test_all_faces_classified(self, h16: LatticeData):
        face_groups = _classify_faces(h16)
        total = sum(len(v) for v in face_groups.values())
        assert total == h16.n_faces

    def test_two_colors_per_face(self, h16: LatticeData):
        face_groups = _classify_faces(h16)
        for pair in face_groups:
            assert len(pair) == 2
            assert pair[0] < pair[1]  # sorted

    def test_three_face_types(self, h16: LatticeData):
        face_groups = _classify_faces(h16)
        expected_pairs = {
            (COLOR_GREEN, COLOR_BLUE),
            (COLOR_BLUE, COLOR_RED),
            (COLOR_GREEN, COLOR_RED),
        }
        assert set(face_groups.keys()) == expected_pairs

    def test_h16_face_distribution(self, h16: LatticeData):
        """H16 has 6 faces: 2 per face type."""
        face_groups = _classify_faces(h16)
        for pair, faces in face_groups.items():
            assert len(faces) == 2, f"Face type {pair} has {len(faces)} faces, expected 2"


@requires_data
class TestFaceEdgePositions:
    """Tests for face edge position mapping."""

    def test_h16_edge_positions_exist(self, h16: LatticeData):
        color_edge_order = {}
        for color in SUB_ROUND_ORDER:
            color_edge_order[color] = [
                idx for idx, c in enumerate(h16.edge_colors) if c == color
            ]
        face_edge_pos = _get_face_edge_positions(h16, color_edge_order)
        assert len(face_edge_pos) == h16.n_faces

    def test_four_edges_per_color_per_face(self, h16: LatticeData):
        """Each octagonal face has 4 edges of each of its 2 colors."""
        color_edge_order = {}
        for color in SUB_ROUND_ORDER:
            color_edge_order[color] = [
                idx for idx, c in enumerate(h16.edge_colors) if c == color
            ]
        face_edge_pos = _get_face_edge_positions(h16, color_edge_order)
        face_groups = _classify_faces(h16)

        for pair, faces in face_groups.items():
            for fi in faces:
                for color in pair:
                    positions = face_edge_pos[fi].get(color, [])
                    assert len(positions) == 4, (
                        f"Face {fi} (type {pair}) has {len(positions)} "
                        f"edges of color {color}, expected 4"
                    )


# ---------------------------------------------------------------------------
# Circuit construction tests (noiseless)
# ---------------------------------------------------------------------------


@requires_data
class TestBuildFloquet:
    """Tests for noiseless Floquet circuit construction."""

    def test_minimum_rounds(self, h16: LatticeData):
        with pytest.raises(ValueError, match="at least 2"):
            build_floquet_circuit(h16, rounds=1)

    def test_odd_rounds_rejected(self, h16: LatticeData):
        with pytest.raises(ValueError, match="even"):
            build_floquet_circuit(h16, rounds=3)

    def test_basic_structure(self, h16: LatticeData):
        circ = build_floquet_circuit(h16, rounds=2)
        assert isinstance(circ, stim.Circuit)
        # 6 sub-rounds * 8 edges/sub-round + 16 terminal = 64 measurements
        assert circ.num_measurements == 6 * 8 + 16

    def test_observable_count(self, h16: LatticeData):
        """Should have k_logical observables."""
        circ = build_floquet_circuit(h16, rounds=2)
        assert circ.num_observables == h16.k_logical

    def test_zero_noise_zero_fires(self, h16: LatticeData):
        """Noiseless circuit: no detector fires, no observable flips."""
        circ = build_floquet_circuit(h16, rounds=2)
        det_sampler = circ.compile_detector_sampler()
        det_samples, obs_samples = det_sampler.sample(
            500, separate_observables=True
        )
        assert det_samples.sum() == 0, "Detectors fired at zero noise"
        assert obs_samples.sum() == 0, "Observables flipped at zero noise"

    def test_zero_noise_multiple_rounds(self, h16: LatticeData):
        """Verify zero fires at different round counts."""
        for rounds in [2, 4, 6, 8]:
            circ = build_floquet_circuit(h16, rounds=rounds)
            det_sampler = circ.compile_detector_sampler()
            det_samples, obs_samples = det_sampler.sample(
                200, separate_observables=True
            )
            assert det_samples.sum() == 0, f"Det fires at rounds={rounds}"
            assert obs_samples.sum() == 0, f"Obs flips at rounds={rounds}"

    def test_detector_count_scaling(self, h16: LatticeData):
        """Detector count should grow with rounds."""
        det_counts = {}
        for rounds in [2, 4, 6]:
            circ = build_floquet_circuit(h16, rounds=rounds)
            det_counts[rounds] = circ.num_detectors
        assert det_counts[4] > det_counts[2]
        assert det_counts[6] > det_counts[4]

    def test_measurement_count(self, h16: LatticeData):
        """Total measurements = rounds * 3 * m + n."""
        for rounds in [2, 4]:
            circ = build_floquet_circuit(h16, rounds=rounds)
            expected = rounds * 3 * h16.n_edges_per_color + h16.n_qubits
            assert circ.num_measurements == expected


@requires_data
class TestBuildFloquetH64:
    """Tests for H64 circuit construction."""

    def test_observable_count(self, h64: LatticeData):
        circ = build_floquet_circuit(h64, rounds=2)
        assert circ.num_observables == h64.k_logical  # 10

    def test_zero_noise_zero_fires(self, h64: LatticeData):
        circ = build_floquet_circuit(h64, rounds=2)
        det_sampler = circ.compile_detector_sampler()
        det_samples, obs_samples = det_sampler.sample(
            200, separate_observables=True
        )
        assert det_samples.sum() == 0
        assert obs_samples.sum() == 0


# ---------------------------------------------------------------------------
# Noisy circuit tests
# ---------------------------------------------------------------------------


@requires_data
class TestNoisyCircuit:
    """Tests for circuits with noise."""

    def test_noisy_circuit_runs(self, h16: LatticeData):
        """Noisy circuit should compile and sample without error."""
        noise = NoiseConfig(p_local=0.001)
        circ = build_floquet_circuit(h16, rounds=4, noise=noise)
        assert circ.num_observables == h16.k_logical
        det_sampler = circ.compile_detector_sampler()
        det_samples, obs_samples = det_sampler.sample(
            100, separate_observables=True
        )
        # With noise, we expect SOME fires (not zero)
        assert det_samples.shape == (100, circ.num_detectors)
        assert obs_samples.shape == (100, circ.num_observables)

    def test_noisy_vs_noiseless_measurements(self, h16: LatticeData):
        """Noisy and noiseless circuits should have same measurement count."""
        circ_clean = build_floquet_circuit(h16, rounds=4)
        noise = NoiseConfig(p_local=0.01)
        circ_noisy = build_floquet_circuit(h16, rounds=4, noise=noise)
        assert circ_clean.num_measurements == circ_noisy.num_measurements
        assert circ_clean.num_detectors == circ_noisy.num_detectors
        assert circ_clean.num_observables == circ_noisy.num_observables

    def test_higher_noise_more_errors(self, h16: LatticeData):
        """Higher noise should produce more detector fires on average."""
        n_shots = 5000
        rates = {}
        for p in [0.0001, 0.01]:
            noise = NoiseConfig(p_local=p)
            circ = build_floquet_circuit(h16, rounds=4, noise=noise)
            det_sampler = circ.compile_detector_sampler()
            det_samples, _ = det_sampler.sample(n_shots, separate_observables=True)
            rates[p] = det_samples.any(axis=1).mean()
        assert rates[0.01] > rates[0.0001], (
            f"Higher noise p=0.01 ({rates[0.01]:.4f}) should have more "
            f"det fires than p=0.0001 ({rates[0.0001]:.4f})"
        )


# ---------------------------------------------------------------------------
# Distributed (partitioned) circuit tests
# ---------------------------------------------------------------------------


@requires_data
class TestDistributedCircuit:
    """Tests for distributed circuit construction."""

    def test_distributed_builds(self, h16: LatticeData):
        """Distributed circuit should build without error."""
        # Simple partition: first 8 qubits -> QPU 0, rest -> QPU 1
        membership = [0] * 8 + [1] * 8
        partition = PartitionData(
            membership=membership,
            n_partitions=2,
        )
        circ = build_distributed_circuit(
            h16, partition, rounds=4, p_local=0.001, p_nonlocal=0.01
        )
        assert circ.num_observables == h16.k_logical

    def test_distributed_runs(self, h16: LatticeData):
        """Distributed circuit should sample without error."""
        membership = [0] * 8 + [1] * 8
        partition = PartitionData(
            membership=membership,
            n_partitions=2,
        )
        circ = build_distributed_circuit(
            h16, partition, rounds=4, p_local=0.001, p_nonlocal=0.01
        )
        det_sampler = circ.compile_detector_sampler()
        det_samples, obs_samples = det_sampler.sample(
            100, separate_observables=True
        )
        assert det_samples.shape[1] == circ.num_detectors
        assert obs_samples.shape[1] == circ.num_observables
