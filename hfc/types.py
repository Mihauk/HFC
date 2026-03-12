"""Shared data structures for the HFC simulation framework."""

from __future__ import annotations

from dataclasses import dataclass, field


# Known code parameters: {code_name: (n, k, d)}
KNOWN_CODES: dict[str, tuple[int, int, int]] = {
    "H16": (16, 4, 2),
    "H64": (64, 10, 4),
    "H144": (144, 20, 6),
    "H400": (400, 52, 8),
    "H2160": (2160, 272, 10),
}

# Edge color names and indices
COLOR_GREEN = 0
COLOR_BLUE = 1
COLOR_RED = 2
COLOR_NAMES = {COLOR_GREEN: "green", COLOR_BLUE: "blue", COLOR_RED: "red"}


@dataclass
class LatticeData:
    """Complete lattice specification for a hyperbolic Floquet code.

    The lattice is defined on a {p, q} hyperbolic tiling where p is
    the polygon size and q is the vertex degree. For {8, 3} tilings,
    each face is an octagon and each vertex has degree 3.

    Edges are 3-colored (green=0, blue=1, red=2) so that each vertex
    is incident to exactly one edge of each color.
    """

    name: str  # e.g. "H64", "H144-f3"
    n_qubits: int  # number of data qubits (= vertices)
    k_logical: int  # number of encoded logical qubits (= 2*genus)
    distance: int  # code distance

    # Tessellation parameters
    p: int = 8  # polygon size ({8,3} tiling)
    q: int = 3  # vertex degree

    # Edge data: list of (i, j) pairs with i < j
    edges: list[tuple[int, int]] = field(default_factory=list)
    # Color of each edge (index into edges list): 0=green, 1=blue, 2=red
    edge_colors: list[int] = field(default_factory=list)

    # Edges grouped by color for convenient access
    edges_by_color: dict[int, list[tuple[int, int]]] = field(default_factory=dict)

    # Face (plaquette) data: each face is an ordered list of vertex indices
    faces: list[list[int]] = field(default_factory=list)

    # Non-contractible loops as vertex sequences
    # Each loop is a list of vertex indices forming a closed path
    nontrivial_loops: list[list[int]] = field(default_factory=list)

    # Fine-graining level (1 = base hyperbolic, >1 = semi-hyperbolic)
    fine_graining_level: int = 1

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def genus(self) -> int:
        """Surface genus, derived from k = 2g."""
        return self.k_logical // 2

    @property
    def n_edges_per_color(self) -> int:
        """For a {p,q} tiling with n vertices, each color has n*q/(2*3) = n/2 edges."""
        return self.n_qubits // 2

    def edges_of_color(self, color: int) -> list[tuple[int, int]]:
        """Return edges of a specific color."""
        return self.edges_by_color.get(color, [])

    def validate(self) -> list[str]:
        """Check internal consistency. Returns list of error messages (empty if valid)."""
        errors = []

        # Check edge count: n * q / 2 = n * 3 / 2
        expected_edges = self.n_qubits * self.q // 2
        if len(self.edges) != expected_edges:
            errors.append(
                f"Expected {expected_edges} edges for {self.n_qubits} qubits "
                f"with q={self.q}, got {len(self.edges)}"
            )

        # Check color count
        if len(self.edge_colors) != len(self.edges):
            errors.append(
                f"edge_colors length {len(self.edge_colors)} != "
                f"edges length {len(self.edges)}"
            )

        # Check edges per color: should be n/2 each
        for c in range(3):
            n_c = sum(1 for ec in self.edge_colors if ec == c)
            expected = self.n_qubits // 2
            if n_c != expected:
                errors.append(
                    f"Color {COLOR_NAMES[c]} has {n_c} edges, expected {expected}"
                )

        # Check vertex degree: each vertex should appear in exactly q=3 edges
        degree = [0] * self.n_qubits
        for i, j in self.edges:
            if i >= self.n_qubits or j >= self.n_qubits:
                errors.append(f"Edge ({i},{j}) references vertex >= {self.n_qubits}")
                continue
            degree[i] += 1
            degree[j] += 1
        for v, d in enumerate(degree):
            if d != self.q:
                errors.append(f"Vertex {v} has degree {d}, expected {self.q}")

        # Check each vertex has exactly one edge of each color
        color_degree: list[list[int]] = [[0] * 3 for _ in range(self.n_qubits)]
        for idx, (i, j) in enumerate(self.edges):
            c = self.edge_colors[idx]
            if i < self.n_qubits:
                color_degree[i][c] += 1
            if j < self.n_qubits:
                color_degree[j][c] += 1
        for v in range(self.n_qubits):
            for c in range(3):
                if color_degree[v][c] != 1:
                    errors.append(
                        f"Vertex {v} has {color_degree[v][c]} "
                        f"{COLOR_NAMES[c]} edges, expected 1"
                    )

        # Check face count: n * q / p = n * 3 / 8 for {8,3}
        expected_faces = self.n_qubits * self.q // self.p
        if len(self.faces) != expected_faces:
            errors.append(
                f"Expected {expected_faces} faces, got {len(self.faces)}"
            )

        # Check face sizes
        for idx, face in enumerate(self.faces):
            if len(face) != self.p:
                errors.append(
                    f"Face {idx} has {len(face)} vertices, expected {self.p}"
                )

        # Check nontrivial loops count: should be 2*genus = k
        # (Fahimniya may provide different numbers of loops)
        if self.nontrivial_loops and len(self.nontrivial_loops) < self.k_logical:
            errors.append(
                f"Only {len(self.nontrivial_loops)} nontrivial loops, "
                f"expected at least {self.k_logical} (= 2*genus)"
            )

        return errors


@dataclass
class PartitionData:
    """Result of graph partitioning for distributed code deployment."""

    membership: list[int]  # QPU assignment per qubit (vertex)
    n_partitions: int  # number of QPUs
    local_edge_indices: list[int] = field(default_factory=list)
    nonlocal_edge_indices: list[int] = field(default_factory=list)
    method: str = "metis"  # "metis", "spectral", "qec_aware"

    @property
    def n_local_edges(self) -> int:
        return len(self.local_edge_indices)

    @property
    def n_nonlocal_edges(self) -> int:
        return len(self.nonlocal_edge_indices)

    @property
    def nonlocal_fraction(self) -> float:
        total = self.n_local_edges + self.n_nonlocal_edges
        return self.n_nonlocal_edges / total if total > 0 else 0.0

    def partition_sizes(self) -> dict[int, int]:
        """Number of qubits per QPU."""
        sizes: dict[int, int] = {}
        for qpu in self.membership:
            sizes[qpu] = sizes.get(qpu, 0) + 1
        return sizes


@dataclass
class NoiseConfig:
    """Noise model configuration for circuit construction."""

    model: str = "EM3"  # "EM3", "SD6", "phenomenological", "depolarizing"
    p_local: float = 0.001
    p_nonlocal: float | None = None  # None = uniform (all noise at p_local)
    bell_attempts: int = 5  # expected heralding attempts for Bell state generation
    idle_decoherence: bool = True  # add idle noise during Bell generation wait

    @property
    def is_distributed(self) -> bool:
        return self.p_nonlocal is not None


@dataclass
class DecodingResult:
    """Result from a decoding experiment."""

    code_name: str
    noise_config: NoiseConfig
    n_shots: int
    n_errors: int
    n_rounds: int  # number of detector rounds

    # Per-observable error rates (one per logical observable)
    per_observable_errors: list[int] = field(default_factory=list)

    partition_method: str | None = None

    @property
    def logical_error_rate(self) -> float:
        return self.n_errors / self.n_shots if self.n_shots > 0 else 0.0

    @property
    def logical_error_rate_std(self) -> float:
        """Standard deviation assuming binomial distribution."""
        p = self.logical_error_rate
        if self.n_shots == 0:
            return 0.0
        return (p * (1 - p) / self.n_shots) ** 0.5

    @property
    def per_observable_rates(self) -> list[float]:
        if not self.per_observable_errors or self.n_shots == 0:
            return []
        return [e / self.n_shots for e in self.per_observable_errors]
