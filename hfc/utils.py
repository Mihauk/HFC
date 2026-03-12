"""I/O helpers and utility functions for parsing Fahimniya data files."""

from __future__ import annotations

from pathlib import Path


def parse_adjacency_matrix(filepath: str | Path) -> list[tuple[int, int]]:
    """Parse a colored adjacency matrix file from Fahimniya data.

    File format: one edge per line, two space-separated vertex indices.
    Example line: "0 3" means an edge between vertices 0 and 3.

    Returns edges as sorted tuples (i, j) with i < j.
    """
    edges = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            i, j = int(parts[0]), int(parts[1])
            edges.append((min(i, j), max(i, j)))
    return edges


def parse_plaquettes(filepath: str | Path) -> list[list[int]]:
    """Parse plaquettes file from Fahimniya data.

    File format: one plaquette per line, space-separated vertex indices
    forming an ordered cycle around the face.
    Example: "0 1 4 10 15 14 6 2" is an octagonal face.

    Returns list of vertex lists, each defining a face.
    """
    faces = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vertices = [int(x) for x in line.split()]
            faces.append(vertices)
    return faces


def parse_nontriv_loops(filepath: str | Path) -> list[list[int]]:
    """Parse non-contractible loops file from Fahimniya data.

    File format: one loop per line, space-separated vertex indices
    forming a path on the surface. The path visits vertices in order,
    with edges between consecutive vertices (and between last and first).

    Returns list of vertex-sequence loops.
    """
    loops = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vertices = [int(x) for x in line.split()]
            loops.append(vertices)
    return loops


def loop_to_edge_set(
    loop_vertices: list[int],
    edge_lookup: dict[tuple[int, int], int],
) -> list[int]:
    """Convert a vertex-sequence loop to a list of edge indices.

    Args:
        loop_vertices: Ordered vertex indices forming a closed path.
        edge_lookup: Maps (min(i,j), max(i,j)) -> edge index.

    Returns:
        List of edge indices traversed by the loop.
    """
    edge_indices = []
    n = len(loop_vertices)
    for idx in range(n):
        v1 = loop_vertices[idx]
        v2 = loop_vertices[(idx + 1) % n]
        key = (min(v1, v2), max(v1, v2))
        if key in edge_lookup:
            edge_indices.append(edge_lookup[key])
    return edge_indices


def build_edge_lookup(
    edges: list[tuple[int, int]],
) -> dict[tuple[int, int], int]:
    """Build a dictionary mapping edge (i, j) -> index in edges list."""
    return {e: idx for idx, e in enumerate(edges)}


def build_adjacency_list(
    n_vertices: int, edges: list[tuple[int, int]]
) -> dict[int, list[int]]:
    """Build adjacency list from edge list."""
    adj: dict[int, list[int]] = {v: [] for v in range(n_vertices)}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def find_fahimniya_data_dir(
    code_name: str,
    base_dir: str | Path | None = None,
) -> Path:
    """Locate the Fahimniya data directory for a given code.

    Searches in common locations if base_dir is not specified.
    """
    if base_dir is not None:
        path = Path(base_dir)
    else:
        # Default locations to search
        candidates = [
            Path("data/fahimniya"),
            Path("../data/fahimniya"),
            Path(__file__).parent.parent / "data" / "fahimniya",
        ]
        path = None
        for c in candidates:
            if c.exists():
                path = c
                break
        if path is None:
            raise FileNotFoundError(
                "Could not find Fahimniya data directory. "
                "Clone https://github.com/fahimniya/HyperbolicFloquetQECC "
                "into data/fahimniya/"
            )

    lattice_dir = path / "Lattices" / "Octagonal" / "distance-maximizing" / code_name
    if not lattice_dir.exists():
        raise FileNotFoundError(
            f"Lattice data not found at {lattice_dir}. "
            f"Available codes: H16, H64, H144, H400, H2160"
        )
    return lattice_dir
