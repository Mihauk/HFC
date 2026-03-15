"""Module C: Baseline graph partitioning for distributed hyperbolic Floquet codes.

Implements two partitioning strategies:
1. Recursive spectral bisection (Sutcliffe et al. baseline)
2. METIS k-way partitioning (general-purpose baseline)

Both produce PartitionData instances compatible with circuit_builder.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import networkx as nx
import numpy as np
import pymetis
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from hfc.lattice_gen import (
    build_networkx_graph,
    get_edge_to_faces,
    get_loops_as_edge_indices,
)
from hfc.types import LatticeData, PartitionData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Edge classification
# ---------------------------------------------------------------------------


def classify_edges(
    lattice: LatticeData,
    membership: list[int],
) -> tuple[list[int], list[int]]:
    """Classify edges as local or non-local given a partition membership.

    Args:
        lattice: The lattice whose edges to classify.
        membership: QPU assignment for each qubit (vertex).

    Returns:
        (local_edge_indices, nonlocal_edge_indices)
    """
    local: list[int] = []
    nonlocal_: list[int] = []
    for idx, (i, j) in enumerate(lattice.edges):
        if membership[i] == membership[j]:
            local.append(idx)
        else:
            nonlocal_.append(idx)
    return local, nonlocal_


# ---------------------------------------------------------------------------
# METIS wrapper
# ---------------------------------------------------------------------------


def partition_metis(
    lattice: LatticeData,
    n_partitions: int,
    edge_weights: list[int] | None = None,
) -> PartitionData:
    """Partition the lattice using METIS k-way partitioning.

    Args:
        lattice: Lattice to partition.
        n_partitions: Number of partitions (QPUs).
        edge_weights: Optional per-edge weights (index-aligned with
            lattice.edges). Higher weight = more costly to cut.

    Returns:
        PartitionData with method="metis".
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    if n_partitions == 1:
        local = list(range(lattice.n_edges))
        return PartitionData(
            membership=[0] * lattice.n_qubits,
            n_partitions=1,
            local_edge_indices=local,
            nonlocal_edge_indices=[],
            method="metis",
        )

    n = lattice.n_qubits
    # Build CSR adjacency for pymetis (supports edge weights)
    adj_map: dict[int, dict[int, int]] = {v: {} for v in range(n)}
    for idx, (i, j) in enumerate(lattice.edges):
        w = edge_weights[idx] if edge_weights is not None else 1
        adj_map[i][j] = w
        adj_map[j][i] = w

    # Convert to CSR format for pymetis
    xadj = [0]
    adjncy = []
    eweights = []
    for v in range(n):
        neighbors = sorted(adj_map[v].keys())
        for nb in neighbors:
            adjncy.append(nb)
            eweights.append(adj_map[v][nb])
        xadj.append(len(adjncy))

    if edge_weights is not None:
        # CSR with edge weights requires xadj/adjncy API
        cut_count, membership = pymetis.part_graph(
            nparts=n_partitions,
            xadj=xadj,
            adjncy=adjncy,
            eweights=eweights,
        )
    else:
        # Use Pythonic adjacency (no deprecation warning)
        adj_list: list[list[int]] = [[] for _ in range(n)]
        for i, j in lattice.edges:
            adj_list[i].append(j)
            adj_list[j].append(i)
        cut_count, membership = pymetis.part_graph(
            nparts=n_partitions,
            adjacency=adj_list,
        )

    local, nonlocal_ = classify_edges(lattice, membership)
    return PartitionData(
        membership=list(membership),
        n_partitions=n_partitions,
        local_edge_indices=local,
        nonlocal_edge_indices=nonlocal_,
        method="metis",
    )


# ---------------------------------------------------------------------------
# Spectral bisection
# ---------------------------------------------------------------------------


def _fiedler_vector(G: nx.Graph, seed: int | None = None) -> np.ndarray:
    """Compute the Fiedler vector (eigenvector of 2nd-smallest eigenvalue of L).

    For small graphs (< 32 vertices), uses dense eigendecomposition.
    For larger graphs, uses sparse ARPACK via scipy.
    """
    n = G.number_of_nodes()
    nodes = sorted(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}

    # Build sparse Laplacian
    rows, cols, data = [], [], []
    for u, v in G.edges():
        i, j = node_to_idx[u], node_to_idx[v]
        rows.extend([i, j, i, j])
        cols.extend([j, i, i, j])
        data.extend([-1, -1, 1, 1])

    L = csr_matrix((data, (rows, cols)), shape=(n, n), dtype=float)

    if n <= 32:
        # Dense for small graphs
        L_dense = L.toarray()
        eigenvalues, eigenvectors = np.linalg.eigh(L_dense)
        fiedler = eigenvectors[:, 1]
    else:
        # Sparse: find 2 smallest eigenvalues
        rng = np.random.RandomState(seed)
        v0 = rng.rand(n)
        eigenvalues, eigenvectors = eigsh(L, k=2, which="SM", v0=v0)
        # eigsh returns in ascending order for SM
        fiedler = eigenvectors[:, 1]

    return fiedler, nodes


def _bisect(
    G: nx.Graph,
    seed: int | None = None,
) -> tuple[list[int], list[int]]:
    """Bisect graph G using the Fiedler vector.

    Returns two lists of node IDs.
    """
    fiedler, nodes = _fiedler_vector(G, seed)
    median = np.median(fiedler)

    part_a = []
    part_b = []
    for i, v in enumerate(nodes):
        if fiedler[i] <= median:
            part_a.append(v)
        else:
            part_b.append(v)

    # Ensure both parts are non-empty
    if not part_a:
        part_a.append(part_b.pop())
    if not part_b:
        part_b.append(part_a.pop())

    return part_a, part_b


def _recursive_bisect(
    G: nx.Graph,
    max_size: int,
    seed: int | None = None,
) -> list[list[int]]:
    """Recursively bisect graph until all parts have at most max_size vertices.

    Returns list of vertex groups (partitions).
    """
    if G.number_of_nodes() <= max_size:
        return [sorted(G.nodes())]

    if G.number_of_nodes() <= 2:
        return [sorted(G.nodes())]

    part_a, part_b = _bisect(G, seed)

    results = []
    for part in [part_a, part_b]:
        subgraph = G.subgraph(part).copy()
        if subgraph.number_of_nodes() > max_size:
            results.extend(
                _recursive_bisect(subgraph, max_size, seed)
            )
        else:
            results.append(sorted(part))

    return results


def partition_spectral_bisection(
    lattice: LatticeData,
    n_qpu_qubits: int = 32,
    seed: int | None = None,
) -> PartitionData:
    """Partition using recursive spectral bisection (Sutcliffe et al. baseline).

    Recursively bisects the lattice graph using the Fiedler vector until
    every partition has at most floor(2/3 * n_qpu_qubits) data qubits,
    matching the Sutcliffe et al. constraint (3/2)|V_i| < n_qpu_qubits.

    Args:
        lattice: Lattice to partition.
        n_qpu_qubits: Total QPU capacity in qubits (default 32).
            Data qubits per QPU limited to floor(2/3 * n_qpu_qubits).
        seed: Random seed for reproducibility.

    Returns:
        PartitionData with method="spectral".
    """
    max_data_qubits = (2 * n_qpu_qubits) // 3  # ~21 for n_qpu=32

    if lattice.n_qubits <= max_data_qubits:
        local = list(range(lattice.n_edges))
        return PartitionData(
            membership=[0] * lattice.n_qubits,
            n_partitions=1,
            local_edge_indices=local,
            nonlocal_edge_indices=[],
            method="spectral",
        )

    G = build_networkx_graph(lattice)
    parts = _recursive_bisect(G, max_data_qubits, seed)

    # Build membership array
    membership = [0] * lattice.n_qubits
    for part_id, vertices in enumerate(parts):
        for v in vertices:
            membership[v] = part_id

    n_partitions = len(parts)
    local, nonlocal_ = classify_edges(lattice, membership)

    # Check planarity of each partition subgraph
    for part_id, vertices in enumerate(parts):
        sub = G.subgraph(vertices)
        is_planar, _ = nx.check_planarity(sub)
        if not is_planar:
            logger.warning(
                "Partition %d (%d vertices) is not planar",
                part_id,
                len(vertices),
            )

    return PartitionData(
        membership=membership,
        n_partitions=n_partitions,
        local_edge_indices=local,
        nonlocal_edge_indices=nonlocal_,
        method="spectral",
    )


# ---------------------------------------------------------------------------
# Partition quality metrics
# ---------------------------------------------------------------------------


def partition_quality(
    lattice: LatticeData,
    partition: PartitionData,
) -> dict[str, Any]:
    """Compute quality metrics for a partition.

    Returns dict with:
        edge_cut: number of non-local edges
        nonlocal_fraction: fraction of edges that are non-local
        max_plaquette_frag: worst-case plaquette fragmentation
        mean_plaquette_frag: average plaquette fragmentation
        plaquette_frag_hist: histogram {frag_value: count}
        logical_crossings: list of boundary crossings per nontrivial loop
        min_logical_crossings: minimum over all loops
        seam_score: sum of nl(v)^2 over all vertices
        max_partition_size: largest partition size
        min_partition_size: smallest partition size
        balance_ratio: max_size / min_size
        is_planar: list of bools, one per partition
    """
    membership = partition.membership
    metrics: dict[str, Any] = {}

    # Edge cut
    metrics["edge_cut"] = partition.n_nonlocal_edges
    metrics["nonlocal_fraction"] = partition.nonlocal_fraction

    # Plaquette fragmentation: for each face, count distinct QPUs - 1
    frag_values = []
    for face_verts in lattice.faces:
        qpus = set(membership[v] for v in face_verts)
        frag_values.append(len(qpus) - 1)

    metrics["max_plaquette_frag"] = max(frag_values) if frag_values else 0
    metrics["mean_plaquette_frag"] = (
        sum(frag_values) / len(frag_values) if frag_values else 0.0
    )
    # Histogram
    hist: dict[int, int] = {}
    for f in frag_values:
        hist[f] = hist.get(f, 0) + 1
    metrics["plaquette_frag_hist"] = hist

    # Logical crossings
    nonlocal_set = set(partition.nonlocal_edge_indices)
    loops_as_edges = get_loops_as_edge_indices(lattice)
    crossings = []
    for loop_edges in loops_as_edges:
        c = sum(1 for e in loop_edges if e in nonlocal_set)
        crossings.append(c)
    metrics["logical_crossings"] = crossings
    metrics["min_logical_crossings"] = min(crossings) if crossings else 0

    # Seam score: sum of nl(v)^2
    nl_count = [0] * lattice.n_qubits
    for eidx in partition.nonlocal_edge_indices:
        i, j = lattice.edges[eidx]
        nl_count[i] += 1
        nl_count[j] += 1
    metrics["seam_score"] = sum(c * c for c in nl_count)

    # Partition sizes and balance
    sizes = partition.partition_sizes()
    size_values = list(sizes.values())
    metrics["max_partition_size"] = max(size_values)
    metrics["min_partition_size"] = min(size_values)
    metrics["balance_ratio"] = (
        max(size_values) / min(size_values) if min(size_values) > 0 else float("inf")
    )

    # Planarity check
    G = build_networkx_graph(lattice)
    planar_flags = []
    for pid in range(partition.n_partitions):
        verts = [v for v, m in enumerate(membership) if m == pid]
        sub = G.subgraph(verts)
        is_planar, _ = nx.check_planarity(sub)
        planar_flags.append(is_planar)
    metrics["is_planar"] = planar_flags

    return metrics
