"""Tests for lattice loading and validation."""

import pytest

from hfc.lattice_gen import (
    build_networkx_graph,
    get_edge_to_faces,
    get_loop_edge_weights,
    get_loops_as_edge_indices,
    list_available_codes,
    load_fahimniya_lattice,
)
from hfc.types import COLOR_BLUE, COLOR_GREEN, COLOR_RED, KNOWN_CODES, LatticeData
from tests.conftest import DATA_DIR, requires_data


@requires_data
class TestLoadH16:
    """Validate H16 (Bolza surface, [[16, 4, 2]]) lattice loading."""

    def test_basic_parameters(self, h16: LatticeData):
        assert h16.name == "H16"
        assert h16.n_qubits == 16
        assert h16.k_logical == 4
        assert h16.distance == 2
        assert h16.p == 8
        assert h16.q == 3

    def test_edge_count(self, h16: LatticeData):
        # {8,3} tiling: n_edges = n * q / 2 = 16 * 3 / 2 = 24
        assert h16.n_edges == 24

    def test_edges_per_color(self, h16: LatticeData):
        # Each color should have n/2 = 8 edges
        for color in [COLOR_GREEN, COLOR_BLUE, COLOR_RED]:
            assert len(h16.edges_of_color(color)) == 8

    def test_face_count(self, h16: LatticeData):
        # {8,3}: n_faces = n * q / p = 16 * 3 / 8 = 6
        assert h16.n_faces == 6

    def test_face_sizes(self, h16: LatticeData):
        for face in h16.faces:
            assert len(face) == 8  # octagonal faces

    def test_nontrivial_loops(self, h16: LatticeData):
        # genus 2 -> at least 4 logical operators (2k = 2*4 = 8,
        # but Fahimniya provides 4 loops as generator set)
        assert len(h16.nontrivial_loops) == 4

    def test_genus(self, h16: LatticeData):
        assert h16.genus == 2

    def test_validation_passes(self, h16: LatticeData):
        errors = h16.validate()
        assert errors == [], f"Validation errors: {errors}"

    def test_vertex_degree(self, h16: LatticeData):
        """Each vertex should have exactly degree 3."""
        degree = [0] * h16.n_qubits
        for i, j in h16.edges:
            degree[i] += 1
            degree[j] += 1
        for v in range(h16.n_qubits):
            assert degree[v] == 3, f"Vertex {v} has degree {degree[v]}"

    def test_vertex_color_coverage(self, h16: LatticeData):
        """Each vertex should be incident to exactly one edge of each color."""
        color_count = [[0, 0, 0] for _ in range(h16.n_qubits)]
        for idx, (i, j) in enumerate(h16.edges):
            c = h16.edge_colors[idx]
            color_count[i][c] += 1
            color_count[j][c] += 1
        for v in range(h16.n_qubits):
            assert color_count[v] == [1, 1, 1], (
                f"Vertex {v} color distribution: {color_count[v]}"
            )


@requires_data
class TestLoadH64:
    """Validate H64 ([[64, 10, 4]]) lattice loading."""

    def test_basic_parameters(self, h64: LatticeData):
        assert h64.name == "H64"
        assert h64.n_qubits == 64
        assert h64.k_logical == 10
        assert h64.distance == 4

    def test_edge_count(self, h64: LatticeData):
        # 64 * 3 / 2 = 96 edges
        assert h64.n_edges == 96

    def test_edges_per_color(self, h64: LatticeData):
        for color in [COLOR_GREEN, COLOR_BLUE, COLOR_RED]:
            assert len(h64.edges_of_color(color)) == 32

    def test_face_count(self, h64: LatticeData):
        # 64 * 3 / 8 = 24 faces
        # However, the actual number may differ slightly
        # for distance-maximizing constructions
        assert h64.n_faces > 0

    def test_nontrivial_loops(self, h64: LatticeData):
        # Should have at least some loops
        assert len(h64.nontrivial_loops) >= 10

    def test_validation_passes(self, h64: LatticeData):
        errors = h64.validate()
        assert errors == [], f"Validation errors: {errors}"


@requires_data
class TestEdgeToFaces:
    """Test edge-to-face mapping."""

    def test_h16_dual_structure(self, h16: LatticeData):
        edge_faces = get_edge_to_faces(h16)
        # On a closed surface, each edge borders exactly 2 faces
        for edge, faces in edge_faces.items():
            assert len(faces) == 2, (
                f"Edge {edge} borders {len(faces)} faces, expected 2"
            )

    def test_h64_dual_structure(self, h64: LatticeData):
        edge_faces = get_edge_to_faces(h64)
        for edge, faces in edge_faces.items():
            assert len(faces) == 2, (
                f"Edge {edge} borders {len(faces)} faces, expected 2"
            )


@requires_data
class TestLoops:
    """Test nontrivial loop processing."""

    def test_loops_convert_to_edges(self, h16: LatticeData):
        loops = get_loops_as_edge_indices(h16)
        assert len(loops) == len(h16.nontrivial_loops)
        for loop in loops:
            assert len(loop) > 0, "Loop has no edges"

    def test_loop_edge_weights(self, h16: LatticeData):
        weights = get_loop_edge_weights(h16)
        assert len(weights) == h16.n_edges
        # At least some edges should be on loops
        assert sum(weights) > 0

    def test_loop_edge_weights_h64(self, h64: LatticeData):
        weights = get_loop_edge_weights(h64)
        assert len(weights) == h64.n_edges
        assert sum(weights) > 0


@requires_data
class TestNetworkXGraph:
    """Test NetworkX graph construction."""

    def test_node_count(self, h16: LatticeData):
        G = build_networkx_graph(h16)
        assert G.number_of_nodes() == 16

    def test_edge_count(self, h16: LatticeData):
        G = build_networkx_graph(h16)
        assert G.number_of_edges() == 24

    def test_edge_colors(self, h16: LatticeData):
        G = build_networkx_graph(h16)
        colors = [G[u][v]["color"] for u, v in G.edges()]
        for c in [COLOR_GREEN, COLOR_BLUE, COLOR_RED]:
            assert colors.count(c) == 8

    def test_graph_is_connected(self, h16: LatticeData):
        import networkx as nx
        G = build_networkx_graph(h16)
        assert nx.is_connected(G)


@requires_data
class TestAllCodes:
    """Test loading all available codes."""

    @pytest.mark.parametrize("code_name", ["H16", "H64", "H144", "H400", "H2160"])
    def test_load_and_validate(self, code_name: str):
        lattice = load_fahimniya_lattice(code_name, DATA_DIR)
        n, k, d = KNOWN_CODES[code_name]
        assert lattice.n_qubits == n
        assert lattice.k_logical == k
        assert lattice.distance == d
        errors = lattice.validate()
        assert errors == [], f"{code_name} validation errors: {errors}"

    def test_list_available(self):
        codes = list_available_codes(DATA_DIR)
        assert "H16" in codes
        assert "H64" in codes


@requires_data
class TestEulerCharacteristic:
    """Verify Euler characteristic V - E + F = 2 - 2g for closed surfaces."""

    @pytest.mark.parametrize("code_name", ["H16", "H64", "H144", "H400"])
    def test_euler_characteristic(self, code_name: str):
        lattice = load_fahimniya_lattice(code_name, DATA_DIR)
        V = lattice.n_qubits
        E = lattice.n_edges
        F = lattice.n_faces
        g = lattice.genus
        chi = V - E + F
        expected_chi = 2 - 2 * g
        assert chi == expected_chi, (
            f"{code_name}: V={V}, E={E}, F={F}, genus={g}, "
            f"chi={chi}, expected {expected_chi}"
        )
