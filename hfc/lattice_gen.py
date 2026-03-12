"""Module A: Lattice loading and generation for hyperbolic Floquet codes.

Loads lattice data from the Fahimniya HyperbolicFloquetQECC repository
and constructs LatticeData instances for use in circuit building and
partitioning.

Supported codes (from Fahimniya data):
    H16:   [[16,   4,  2]]  -- Bolza surface, genus 2
    H64:   [[64,  10,  4]]  -- genus 5
    H144:  [[144, 20,  6]]  -- genus 10
    H400:  [[400, 52,  8]]  -- genus 26
    H2160: [[2160, 272, 10]] -- genus 136
"""

from __future__ import annotations

import re
from pathlib import Path

import networkx as nx

try:
    import stim
except ImportError:
    stim = None  # type: ignore[assignment]

from hfc.types import (
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_RED,
    KNOWN_CODES,
    LatticeData,
)
from hfc.utils import (
    build_adjacency_list,
    build_edge_lookup,
    find_fahimniya_data_dir,
    loop_to_edge_set,
    parse_adjacency_matrix,
    parse_nontriv_loops,
    parse_plaquettes,
)


def load_fahimniya_lattice(
    code_name: str,
    data_dir: str | Path | None = None,
) -> LatticeData:
    """Load a hyperbolic Floquet code lattice from Fahimniya repository data.

    Args:
        code_name: Code identifier, e.g. "H16", "H64", "H144", "H400", "H2160".
        data_dir: Path to the cloned fahimniya repository root.
                  If None, searches common locations.

    Returns:
        A fully populated LatticeData instance.
    """
    lattice_dir = find_fahimniya_data_dir(code_name, data_dir)

    # Load colored edge lists
    green_edges = parse_adjacency_matrix(lattice_dir / "green_adj_mat.txt")
    blue_edges = parse_adjacency_matrix(lattice_dir / "blue_adj_mat.txt")
    red_edges = parse_adjacency_matrix(lattice_dir / "red_adj_mat.txt")

    # Merge into a single edge list with color assignments
    edges: list[tuple[int, int]] = []
    edge_colors: list[int] = []
    edges_by_color: dict[int, list[tuple[int, int]]] = {
        COLOR_GREEN: green_edges,
        COLOR_BLUE: blue_edges,
        COLOR_RED: red_edges,
    }

    for color, color_edges in edges_by_color.items():
        for e in color_edges:
            edges.append(e)
            edge_colors.append(color)

    # Load plaquettes (faces)
    faces = parse_plaquettes(lattice_dir / "plaquettes.txt")

    # Load non-contractible loops
    nontrivial_loops = parse_nontriv_loops(lattice_dir / "nontriv_loops.txt")

    # Determine number of qubits from the data
    max_vertex = 0
    for i, j in edges:
        max_vertex = max(max_vertex, i, j)
    n_qubits = max_vertex + 1

    # Look up known code parameters
    if code_name in KNOWN_CODES:
        n, k, d = KNOWN_CODES[code_name]
        assert n == n_qubits, (
            f"Expected {n} qubits for {code_name}, found {n_qubits}"
        )
    else:
        # Try to parse from README if present
        k, d = _parse_readme_params(lattice_dir, n_qubits)

    lattice = LatticeData(
        name=code_name,
        n_qubits=n_qubits,
        k_logical=k,
        distance=d,
        p=8,
        q=3,
        edges=edges,
        edge_colors=edge_colors,
        edges_by_color=edges_by_color,
        faces=faces,
        nontrivial_loops=nontrivial_loops,
        fine_graining_level=1,
    )

    return lattice


def _parse_readme_params(
    lattice_dir: Path, n_qubits: int
) -> tuple[int, int]:
    """Try to extract k and d from the README.md in a lattice directory."""
    readme = lattice_dir / "README.md"
    if readme.exists():
        text = readme.read_text()
        # Look for pattern like [[16, 4, 2]]
        match = re.search(r"\[\[(\d+),\s*(\d+),\s*(\d+)\]\]", text)
        if match:
            n, k, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
            assert n == n_qubits
            return k, d
    # Fallback: compute genus from Euler characteristic
    # For {8,3}: genus g = n/16 + 1, k = 2g
    g = n_qubits // 16 + 1
    k = 2 * g
    return k, 0  # distance unknown


def build_networkx_graph(lattice: LatticeData) -> nx.Graph:
    """Create a NetworkX graph from a LatticeData instance.

    The graph has:
    - One node per qubit (vertex), with node attribute 'id'.
    - One edge per code edge, with attributes 'color' (int) and
      'color_name' (str), plus 'edge_idx' (index into lattice.edges).
    """
    G = nx.Graph()
    G.add_nodes_from(range(lattice.n_qubits))

    for idx, (i, j) in enumerate(lattice.edges):
        color = lattice.edge_colors[idx]
        G.add_edge(
            i, j,
            color=color,
            color_name={0: "green", 1: "blue", 2: "red"}[color],
            edge_idx=idx,
        )

    return G


def get_edge_to_faces(lattice: LatticeData) -> dict[tuple[int, int], list[int]]:
    """Map each edge to the faces (plaquettes) it borders.

    For a properly constructed {8,3} tiling, each edge borders exactly
    2 faces (since the tiling is on a closed surface).

    Returns:
        Dict mapping (i, j) edge -> list of face indices.
    """
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for e in lattice.edges:
        edge_to_faces[e] = []

    for face_idx, face_verts in enumerate(lattice.faces):
        n = len(face_verts)
        for vi in range(n):
            v1 = face_verts[vi]
            v2 = face_verts[(vi + 1) % n]
            key = (min(v1, v2), max(v1, v2))
            if key in edge_to_faces:
                edge_to_faces[key].append(face_idx)

    return edge_to_faces


def get_loops_as_edge_indices(
    lattice: LatticeData,
) -> list[list[int]]:
    """Convert nontrivial loops from vertex sequences to edge index lists.

    Each loop is returned as a list of indices into lattice.edges.
    """
    edge_lookup = build_edge_lookup(lattice.edges)
    result = []
    for loop_verts in lattice.nontrivial_loops:
        edge_indices = loop_to_edge_set(loop_verts, edge_lookup)
        result.append(edge_indices)
    return result


def get_loop_edge_weights(lattice: LatticeData) -> list[int]:
    """Compute per-edge weight: how many nontrivial loops pass through each edge.

    This is used by the QEC-aware partitioner to penalize cutting edges
    that participate in many logical error chains.

    Returns:
        List of length n_edges, where entry i is the number of
        nontrivial loops passing through edge i.
    """
    weights = [0] * lattice.n_edges
    loops_as_edges = get_loops_as_edge_indices(lattice)
    for loop_edges in loops_as_edges:
        for edge_idx in loop_edges:
            weights[edge_idx] += 1
    return weights


def load_higgott_circuit(
    n_qubits: int,
    k_logical: int,
    fine_graining: int = 1,
    basis: str = "Z",
    noise_model: str = "SDEM3",
    p: float = 0.0,
    num_sub_rounds: int = 96,
    data_dir: str | Path | None = None,
) -> "stim.Circuit":
    """Load a pre-built Stim circuit from the Higgott repository.

    Args:
        n_qubits: Number of data qubits in the code.
        k_logical: Number of logical qubits.
        fine_graining: Fine-graining level (l parameter).
        basis: Measurement basis ("X" or "Z").
        noise_model: One of "SDEM3", "EM3", "SD6", "DP1".
        p: Physical error rate.
        num_sub_rounds: Number of sub-rounds in the circuit.
        data_dir: Path to the cloned higgott repository.

    Returns:
        A stim.Circuit loaded from the .stim file.
    """
    if stim is None:
        raise ImportError("stim is required to load circuits")

    if data_dir is None:
        candidates = [
            Path("data/higgott"),
            Path("../data/higgott"),
            Path(__file__).parent.parent / "data" / "higgott",
        ]
        for c in candidates:
            if c.exists():
                data_dir = c
                break
        if data_dir is None:
            raise FileNotFoundError(
                "Could not find Higgott data directory. "
                "Clone https://github.com/oscarhiggott/hyperbolic-floquet-data "
                "into data/higgott/"
            )
    data_dir = Path(data_dir)

    # Compute distance from parameters CSV or known values
    # The directory structure is: circuits/8.8.8/k={k}_{hash}/
    # We need to find the right subdirectory
    circuits_dir = data_dir / "circuits" / "8.8.8"
    if not circuits_dir.exists():
        raise FileNotFoundError(f"Circuits directory not found: {circuits_dir}")

    # Find directory matching k value
    target_dir = None
    for d in circuits_dir.iterdir():
        if d.is_dir() and d.name.startswith(f"k={k_logical}_"):
            target_dir = d
            break
    if target_dir is None:
        raise FileNotFoundError(
            f"No circuit directory found for k={k_logical} in {circuits_dir}"
        )

    # Build filename pattern
    p_str = f"{p}" if p == 0.0 else f"{p}"
    pattern = (
        f"semi_hyperbolic_floquet_l={fine_graining}_n={n_qubits}_k={k_logical}_"
        f"d=*_basis={basis}_num_sub_rounds={num_sub_rounds}_"
        f"noise_model={noise_model}_p={p_str}.stim"
    )

    # Search for matching file
    matches = list(target_dir.glob(pattern))
    if not matches:
        # Try with different distance values
        all_stim = list(target_dir.glob("*.stim"))
        prefix = (
            f"semi_hyperbolic_floquet_l={fine_graining}_n={n_qubits}_"
            f"k={k_logical}_"
        )
        matches = [f for f in all_stim if f.name.startswith(prefix)
                    and f"basis={basis}" in f.name
                    and f"noise_model={noise_model}" in f.name]

    if not matches:
        raise FileNotFoundError(
            f"No circuit file found matching pattern in {target_dir}. "
            f"Pattern: {pattern}"
        )

    circuit_path = matches[0]
    return stim.Circuit.from_file(str(circuit_path))


def list_available_codes(data_dir: str | Path | None = None) -> list[str]:
    """List all available code names in the Fahimniya data directory."""
    if data_dir is None:
        candidates = [
            Path("data/fahimniya"),
            Path("../data/fahimniya"),
            Path(__file__).parent.parent / "data" / "fahimniya",
        ]
        for c in candidates:
            if c.exists():
                data_dir = c
                break
        if data_dir is None:
            return []
    data_dir = Path(data_dir)
    lattice_base = data_dir / "Lattices" / "Octagonal" / "distance-maximizing"
    if not lattice_base.exists():
        return []
    return sorted([d.name for d in lattice_base.iterdir() if d.is_dir()])
