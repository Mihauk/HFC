"""Module D: QEC-aware graph partitioning for distributed hyperbolic Floquet codes.

Implements the novel contribution: multi-objective cost function that
considers stabilizer integrity, logical operator exposure, and seam
clustering, plus three optimization strategies:

    A. METIS + Fiduccia-Mattheyses (FM) local refinement
    B. Simulated annealing with QEC cost
    C. Dual-graph (stabilizer-seeded) partitioning
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from hfc.lattice_gen import (
    build_networkx_graph,
    get_edge_to_faces,
    get_loops_as_edge_indices,
)
from hfc.partitioner_baseline import classify_edges, partition_metis
from hfc.types import LatticeData, PartitionData
from hfc.utils import build_adjacency_list, build_edge_lookup

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cost function weights
# ---------------------------------------------------------------------------


@dataclass
class QECCostWeights:
    """Hyperparameters for the QEC-aware cost function.

    C(P) = alpha * C_cut + beta * C_stab + gamma * C_logical + delta * C_seam
    """

    alpha: float = 1.0  # edge cut weight
    beta: float = 1.0  # stabilizer fragmentation weight
    gamma: float = 1.0  # logical operator exposure weight
    delta: float = 0.5  # seam clustering weight


# ---------------------------------------------------------------------------
# Precomputed structures for efficient cost evaluation
# ---------------------------------------------------------------------------


@dataclass
class _Precomputed:
    """Cached data structures to avoid recomputation during refinement."""

    edge_lookup: dict[tuple[int, int], int]
    adj_list: dict[int, list[int]]
    loops_as_edges: list[list[int]]
    vertex_to_faces: dict[int, list[int]]  # vertex -> face indices
    vertex_to_edges: dict[int, list[int]]  # vertex -> edge indices
    edge_to_loops: dict[int, list[int]]  # edge_idx -> loop indices


def _build_precomputed(lattice: LatticeData) -> _Precomputed:
    """Build cached data structures for a lattice."""
    edge_lookup = build_edge_lookup(lattice.edges)
    adj_list = build_adjacency_list(lattice.n_qubits, lattice.edges)
    loops_as_edges = get_loops_as_edge_indices(lattice)

    # vertex -> faces
    vertex_to_faces: dict[int, list[int]] = {v: [] for v in range(lattice.n_qubits)}
    for fi, face_verts in enumerate(lattice.faces):
        for v in face_verts:
            vertex_to_faces[v].append(fi)

    # vertex -> edges
    vertex_to_edges: dict[int, list[int]] = {v: [] for v in range(lattice.n_qubits)}
    for eidx, (i, j) in enumerate(lattice.edges):
        vertex_to_edges[i].append(eidx)
        vertex_to_edges[j].append(eidx)

    # edge -> loops
    edge_to_loops: dict[int, list[int]] = {}
    for li, loop_edges in enumerate(loops_as_edges):
        for eidx in loop_edges:
            edge_to_loops.setdefault(eidx, []).append(li)

    return _Precomputed(
        edge_lookup=edge_lookup,
        adj_list=adj_list,
        loops_as_edges=loops_as_edges,
        vertex_to_faces=vertex_to_faces,
        vertex_to_edges=vertex_to_edges,
        edge_to_loops=edge_to_loops,
    )


# ---------------------------------------------------------------------------
# QEC cost function
# ---------------------------------------------------------------------------


def compute_qec_cost(
    lattice: LatticeData,
    membership: list[int],
    weights: QECCostWeights,
    precomputed: _Precomputed | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute the QEC-aware cost for a partition.

    C(P) = alpha * C_cut + beta * C_stab + gamma * C_logical + delta * C_seam

    Args:
        lattice: The lattice being partitioned.
        membership: QPU assignment per vertex.
        weights: Cost function hyperparameters.
        precomputed: Cached data structures (built if None).

    Returns:
        (total_cost, breakdown_dict) where breakdown has keys
        'c_cut', 'c_stab', 'c_logical', 'c_seam'.
    """
    if precomputed is None:
        precomputed = _build_precomputed(lattice)

    # C_cut: number of nonlocal edges
    c_cut = 0
    for i, j in lattice.edges:
        if membership[i] != membership[j]:
            c_cut += 1

    # C_stab: sum of frag(f)^2
    c_stab = 0
    for face_verts in lattice.faces:
        qpus = set(membership[v] for v in face_verts)
        frag = len(qpus) - 1
        c_stab += frag * frag

    # C_logical: sum of crossings per loop
    c_logical = 0
    for loop_edges in precomputed.loops_as_edges:
        for eidx in loop_edges:
            i, j = lattice.edges[eidx]
            if membership[i] != membership[j]:
                c_logical += 1

    # C_seam: sum of nl(v)^2
    nl_count = [0] * lattice.n_qubits
    for eidx, (i, j) in enumerate(lattice.edges):
        if membership[i] != membership[j]:
            nl_count[i] += 1
            nl_count[j] += 1
    c_seam = sum(c * c for c in nl_count)

    breakdown = {
        "c_cut": float(c_cut),
        "c_stab": float(c_stab),
        "c_logical": float(c_logical),
        "c_seam": float(c_seam),
    }

    total = (
        weights.alpha * c_cut
        + weights.beta * c_stab
        + weights.gamma * c_logical
        + weights.delta * c_seam
    )

    return total, breakdown


# ---------------------------------------------------------------------------
# Incremental cost delta for FM refinement
# ---------------------------------------------------------------------------


def _compute_delta_cost(
    lattice: LatticeData,
    membership: list[int],
    vertex: int,
    to_part: int,
    weights: QECCostWeights,
    precomputed: _Precomputed,
) -> float:
    """Compute the change in QEC cost when moving vertex to to_part.

    This is an incremental computation that only examines structures
    affected by the vertex move.
    """
    from_part = membership[vertex]
    if from_part == to_part:
        return 0.0

    delta = 0.0

    # --- Delta C_cut ---
    # For each edge incident on vertex, check if its nonlocal status changes
    delta_cut = 0
    for eidx in precomputed.vertex_to_edges[vertex]:
        i, j = lattice.edges[eidx]
        other = j if i == vertex else i
        other_part = membership[other]

        was_nonlocal = from_part != other_part
        will_be_nonlocal = to_part != other_part

        if was_nonlocal and not will_be_nonlocal:
            delta_cut -= 1
        elif not was_nonlocal and will_be_nonlocal:
            delta_cut += 1
    delta += weights.alpha * delta_cut

    # --- Delta C_stab ---
    # Only faces containing this vertex are affected
    delta_stab = 0
    for fi in precomputed.vertex_to_faces[vertex]:
        face_verts = lattice.faces[fi]
        # Current fragmentation
        qpus_old = set(membership[v] for v in face_verts)
        frag_old = len(qpus_old) - 1

        # New fragmentation (temporarily change vertex's partition)
        qpus_new = set(
            to_part if v == vertex else membership[v] for v in face_verts
        )
        frag_new = len(qpus_new) - 1

        delta_stab += frag_new * frag_new - frag_old * frag_old
    delta += weights.beta * delta_stab

    # --- Delta C_logical ---
    # Only loops through vertex's edges are affected
    delta_logical = 0
    affected_loops: set[int] = set()
    for eidx in precomputed.vertex_to_edges[vertex]:
        for li in precomputed.edge_to_loops.get(eidx, []):
            affected_loops.add(li)

    for li in affected_loops:
        loop_edges = precomputed.loops_as_edges[li]
        old_crossings = 0
        new_crossings = 0
        for eidx in loop_edges:
            i, j = lattice.edges[eidx]
            mi = to_part if i == vertex else membership[i]
            mj = to_part if j == vertex else membership[j]
            if membership[i] != membership[j]:
                old_crossings += 1
            if mi != mj:
                new_crossings += 1
        delta_logical += new_crossings - old_crossings
    delta += weights.gamma * delta_logical

    # --- Delta C_seam ---
    # Affected vertices: vertex itself and all its neighbors
    delta_seam = 0
    affected_verts = {vertex}
    for nb in precomputed.adj_list[vertex]:
        affected_verts.add(nb)

    for v in affected_verts:
        # Old nl count
        old_nl = 0
        new_nl = 0
        for eidx in precomputed.vertex_to_edges[v]:
            ei, ej = lattice.edges[eidx]
            other = ej if ei == v else ei
            # Old membership
            mv_old = membership[v]
            mo_old = membership[other]
            if mv_old != mo_old:
                old_nl += 1
            # New membership (vertex is the one moving)
            mv_new = to_part if v == vertex else membership[v]
            mo_new = to_part if other == vertex else membership[other]
            if mv_new != mo_new:
                new_nl += 1
        delta_seam += new_nl * new_nl - old_nl * old_nl
    delta += weights.delta * delta_seam

    return delta


# ---------------------------------------------------------------------------
# Strategy A: METIS + FM refinement
# ---------------------------------------------------------------------------


def partition_metis_fm(
    lattice: LatticeData,
    n_partitions: int,
    weights: QECCostWeights | None = None,
    max_cluster_size: int = 21,
    max_passes: int = 15,
) -> PartitionData:
    """QEC-aware partition: METIS initialization + FM local refinement.

    Args:
        lattice: Lattice to partition.
        n_partitions: Number of partitions (QPUs).
        weights: QEC cost function weights (default: equal weights).
        max_cluster_size: Maximum data qubits per partition.
        max_passes: Maximum FM refinement passes.

    Returns:
        PartitionData with method="metis_fm".
    """
    if weights is None:
        weights = QECCostWeights()

    # Initialize with METIS
    init_part = partition_metis(lattice, n_partitions)
    membership = list(init_part.membership)

    precomputed = _build_precomputed(lattice)
    adj_list = precomputed.adj_list

    # Partition sizes
    sizes: dict[int, int] = {}
    for m in membership:
        sizes[m] = sizes.get(m, 0) + 1

    best_membership = list(membership)
    best_cost, _ = compute_qec_cost(lattice, membership, weights, precomputed)

    for pass_num in range(max_passes):
        improved = False

        # Find boundary vertices
        boundary_verts = []
        for v in range(lattice.n_qubits):
            for nb in adj_list[v]:
                if membership[nb] != membership[v]:
                    boundary_verts.append(v)
                    break

        # Try moving each boundary vertex
        for v in boundary_verts:
            from_part = membership[v]

            # Don't leave source partition empty
            if sizes[from_part] <= 1:
                continue

            # Find adjacent partitions
            adj_parts: set[int] = set()
            for nb in adj_list[v]:
                if membership[nb] != from_part:
                    adj_parts.add(membership[nb])

            best_delta = 0.0
            best_target = -1

            for target in adj_parts:
                # Check size constraint
                if sizes[target] >= max_cluster_size:
                    continue

                delta = _compute_delta_cost(
                    lattice, membership, v, target, weights, precomputed
                )

                if delta < best_delta:
                    best_delta = delta
                    best_target = target

            if best_target >= 0:
                # Accept the move
                sizes[from_part] -= 1
                sizes[best_target] += 1
                membership[v] = best_target
                improved = True

        current_cost, _ = compute_qec_cost(
            lattice, membership, weights, precomputed
        )
        if current_cost < best_cost:
            best_cost = current_cost
            best_membership = list(membership)

        if not improved:
            break

    local, nonlocal_ = classify_edges(lattice, best_membership)
    return PartitionData(
        membership=best_membership,
        n_partitions=n_partitions,
        local_edge_indices=local,
        nonlocal_edge_indices=nonlocal_,
        method="metis_fm",
    )


# ---------------------------------------------------------------------------
# Strategy B: Simulated Annealing
# ---------------------------------------------------------------------------


def partition_simulated_annealing(
    lattice: LatticeData,
    n_partitions: int,
    weights: QECCostWeights | None = None,
    max_cluster_size: int = 21,
    n_steps: int = 10000,
    T_init: float = 10.0,
    alpha: float = 0.995,
    seed: int | None = None,
) -> PartitionData:
    """QEC-aware partition via simulated annealing.

    Args:
        lattice: Lattice to partition.
        n_partitions: Number of partitions (QPUs).
        weights: QEC cost function weights.
        max_cluster_size: Maximum data qubits per partition.
        n_steps: Number of SA steps.
        T_init: Initial temperature.
        alpha: Geometric cooling factor.
        seed: Random seed for reproducibility.

    Returns:
        PartitionData with method="sa".
    """
    if weights is None:
        weights = QECCostWeights()

    rng = np.random.RandomState(seed)

    # Initialize with METIS
    init_part = partition_metis(lattice, n_partitions)
    membership = list(init_part.membership)

    precomputed = _build_precomputed(lattice)
    adj_list = precomputed.adj_list

    sizes: dict[int, int] = {}
    for m in membership:
        sizes[m] = sizes.get(m, 0) + 1

    current_cost, _ = compute_qec_cost(lattice, membership, weights, precomputed)
    best_cost = current_cost
    best_membership = list(membership)

    # Find initial boundary vertices
    boundary_set: set[int] = set()
    for v in range(lattice.n_qubits):
        for nb in adj_list[v]:
            if membership[nb] != membership[v]:
                boundary_set.add(v)
                break

    T = T_init
    for step in range(n_steps):
        if not boundary_set:
            break

        # Pick a random boundary vertex
        boundary_list = list(boundary_set)
        v = boundary_list[rng.randint(len(boundary_list))]
        from_part = membership[v]

        # Find adjacent partitions
        adj_parts = set()
        for nb in adj_list[v]:
            if membership[nb] != from_part:
                adj_parts.add(membership[nb])

        if not adj_parts:
            continue

        # Pick random target
        target = list(adj_parts)[rng.randint(len(adj_parts))]

        # Check constraints
        if sizes[from_part] <= 1 or sizes[target] >= max_cluster_size:
            T *= alpha
            continue

        delta = _compute_delta_cost(
            lattice, membership, v, target, weights, precomputed
        )

        # Metropolis criterion
        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            sizes[from_part] -= 1
            sizes[target] += 1
            membership[v] = target
            current_cost += delta

            if current_cost < best_cost:
                best_cost = current_cost
                best_membership = list(membership)

            # Update boundary set
            _update_boundary(v, membership, adj_list, boundary_set)
            for nb in adj_list[v]:
                _update_boundary(nb, membership, adj_list, boundary_set)

        T *= alpha

    local, nonlocal_ = classify_edges(lattice, best_membership)
    return PartitionData(
        membership=best_membership,
        n_partitions=n_partitions,
        local_edge_indices=local,
        nonlocal_edge_indices=nonlocal_,
        method="sa",
    )


def _update_boundary(
    v: int,
    membership: list[int],
    adj_list: dict[int, list[int]],
    boundary_set: set[int],
) -> None:
    """Update boundary set membership for a single vertex."""
    is_boundary = any(membership[nb] != membership[v] for nb in adj_list[v])
    if is_boundary:
        boundary_set.add(v)
    else:
        boundary_set.discard(v)


# ---------------------------------------------------------------------------
# Strategy C: Dual-graph seeded partitioning
# ---------------------------------------------------------------------------


def partition_dual_seeded(
    lattice: LatticeData,
    n_partitions: int,
    max_cluster_size: int = 21,
) -> PartitionData:
    """QEC-aware partition by partitioning the dual (face) graph first.

    Partitions faces (stabilizers) directly, ensuring plaquette integrity,
    then assigns vertices to the QPU containing the majority of their
    adjacent faces.

    Args:
        lattice: Lattice to partition.
        n_partitions: Number of partitions (QPUs).
        max_cluster_size: Maximum data qubits per partition.

    Returns:
        PartitionData with method="dual_seeded".
    """
    n_faces = lattice.n_faces

    # Build dual graph: nodes = faces, edges = shared vertices
    dual = nx.Graph()
    dual.add_nodes_from(range(n_faces))

    # For each pair of faces sharing at least one vertex, add a weighted edge
    vertex_to_faces: dict[int, list[int]] = {
        v: [] for v in range(lattice.n_qubits)
    }
    for fi, face_verts in enumerate(lattice.faces):
        for v in face_verts:
            vertex_to_faces[v].append(fi)

    # Count shared vertices between face pairs
    shared_count: dict[tuple[int, int], int] = {}
    for v in range(lattice.n_qubits):
        faces_of_v = vertex_to_faces[v]
        for a_idx in range(len(faces_of_v)):
            for b_idx in range(a_idx + 1, len(faces_of_v)):
                fa, fb = faces_of_v[a_idx], faces_of_v[b_idx]
                key = (min(fa, fb), max(fa, fb))
                shared_count[key] = shared_count.get(key, 0) + 1

    for (fa, fb), w in shared_count.items():
        dual.add_edge(fa, fb, weight=w)

    # Partition the dual graph with METIS
    if n_faces <= n_partitions:
        face_membership = list(range(n_faces)) + [0] * (n_partitions - n_faces)
    else:
        # Build adjacency for pymetis
        adj_list: list[list[int]] = [[] for _ in range(n_faces)]
        for fa, fb in dual.edges():
            adj_list[fa].append(fb)
            adj_list[fb].append(fa)

        import pymetis

        _, face_membership = pymetis.part_graph(
            nparts=n_partitions,
            adjacency=adj_list,
        )
        face_membership = list(face_membership)

    # Assign each vertex to the QPU with the majority of its faces
    membership = [0] * lattice.n_qubits
    for v in range(lattice.n_qubits):
        # Count votes per QPU from adjacent faces
        votes: dict[int, int] = {}
        for fi in vertex_to_faces[v]:
            qpu = face_membership[fi]
            votes[qpu] = votes.get(qpu, 0) + 1

        # Pick QPU with most votes (break ties by smallest QPU id)
        best_qpu = max(votes, key=lambda q: (votes[q], -q))
        membership[v] = best_qpu

    # Post-process: enforce max_cluster_size by moving oversize vertices
    sizes: dict[int, int] = {}
    for m in membership:
        sizes[m] = sizes.get(m, 0) + 1

    adj = build_adjacency_list(lattice.n_qubits, lattice.edges)

    for v in range(lattice.n_qubits):
        if sizes[membership[v]] > max_cluster_size:
            current = membership[v]
            # Find adjacent partition with room
            for nb in adj[v]:
                alt = membership[nb]
                if alt != current and sizes.get(alt, 0) < max_cluster_size:
                    sizes[current] -= 1
                    sizes[alt] += 1
                    membership[v] = alt
                    break

    local, nonlocal_ = classify_edges(lattice, membership)
    return PartitionData(
        membership=membership,
        n_partitions=n_partitions,
        local_edge_indices=local,
        nonlocal_edge_indices=nonlocal_,
        method="dual_seeded",
    )
