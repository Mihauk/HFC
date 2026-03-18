"""Module B: Circuit builder for hyperbolic Floquet codes.

Converts a LatticeData instance into a Stim circuit with configurable noise.
Supports uniform noise (EM3 model) and distributed noise with separate
local/non-local error rates for partitioned codes.

The Floquet measurement schedule cycles through three sub-rounds:
  Sub-round 0 (green): measure X|X on green edges
  Sub-round 1 (blue):  measure Y|Y on blue edges
  Sub-round 2 (red):   measure Z|Z on red edges

Each face of the {8,3} tiling uses exactly 2 of the 3 colors for its
boundary edges (alternating pattern). The face's plaquette stabilizer
emerges after both of its colors have been measured. A detector compares
the current stabilizer value against the previous one (from 3 sub-rounds ago).

Face-color classification for {8,3}:
  - green+blue faces: stabilizer = Z^8 on face qubits
  - blue+red faces:   stabilizer = X^8 on face qubits
  - red+green faces:  stabilizer = Y^8 on face qubits

Observable construction uses GF(2) null space analysis:
  1. Build a detectors-only circuit, sample it noiseless
  2. Compute the GF(2) null space of the measurement matrix
  3. Find vectors independent of the detector space
  4. These are the logical observable indicators

Reference: Higgott & Breuckmann, PRX Quantum 5, 040327 (2024).
"""

from __future__ import annotations

import numpy as np
import stim

from hfc.types import (
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_RED,
    LatticeData,
    NoiseConfig,
    PartitionData,
)
from hfc.utils import build_edge_lookup


# Pauli basis for each color sub-round
_COLOR_TO_PAULI = {
    COLOR_GREEN: "X",
    COLOR_BLUE: "Y",
    COLOR_RED: "Z",
}

# Canonical sub-round order within one Floquet round
SUB_ROUND_ORDER = [COLOR_GREEN, COLOR_BLUE, COLOR_RED]

# Which face-color pair produces a detector after which sub-round phase
# After measuring color c (phase p), faces with colors (c_prev, c) fire
# where c_prev is the color measured in the PREVIOUS sub-round
_PHASE_TO_FACE_COLORS = {
    1: (COLOR_GREEN, COLOR_BLUE),   # after blue: green+blue faces
    2: (COLOR_BLUE, COLOR_RED),     # after red: blue+red faces
    0: (COLOR_RED, COLOR_GREEN),    # after green: red+green faces
}


# ---------------------------------------------------------------------------
# Face classification and position helpers
# ---------------------------------------------------------------------------

def _classify_faces(
    lattice: LatticeData,
) -> dict[tuple[int, int], list[int]]:
    """Classify each face by the 2 colors of its boundary edges.

    Returns:
        Dict mapping (color_a, color_b) with a < b to list of face indices.
    """
    edge_lookup = build_edge_lookup(lattice.edges)
    face_groups: dict[tuple[int, int], list[int]] = {}

    for fi, face_verts in enumerate(lattice.faces):
        colors = set()
        for vi in range(len(face_verts)):
            v1, v2 = face_verts[vi], face_verts[(vi + 1) % len(face_verts)]
            key = (min(v1, v2), max(v1, v2))
            if key in edge_lookup:
                colors.add(lattice.edge_colors[edge_lookup[key]])
        color_pair = tuple(sorted(colors))
        face_groups.setdefault(color_pair, []).append(fi)

    return face_groups


def _get_face_edge_positions(
    lattice: LatticeData,
    color_edge_order: dict[int, list[int]],
) -> dict[int, dict[int, list[int]]]:
    """For each face, get the positions of its edges within each color's measurement list.

    Args:
        lattice: Lattice data.
        color_edge_order: Dict mapping color -> ordered list of edge indices
                          (matching the MPP measurement order).

    Returns:
        Dict[face_idx, Dict[color, List[position_in_color_list]]]
    """
    edge_lookup = build_edge_lookup(lattice.edges)

    # Build reverse lookup: edge_idx -> position in its color's list
    edge_to_pos: dict[int, int] = {}
    for color, edge_indices in color_edge_order.items():
        for pos, eidx in enumerate(edge_indices):
            edge_to_pos[eidx] = pos

    result: dict[int, dict[int, list[int]]] = {}
    for fi, face_verts in enumerate(lattice.faces):
        result[fi] = {}
        for vi in range(len(face_verts)):
            v1, v2 = face_verts[vi], face_verts[(vi + 1) % len(face_verts)]
            key = (min(v1, v2), max(v1, v2))
            if key in edge_lookup:
                eidx = edge_lookup[key]
                color = lattice.edge_colors[eidx]
                result[fi].setdefault(color, []).append(edge_to_pos[eidx])

    return result


# ---------------------------------------------------------------------------
# MPP target construction
# ---------------------------------------------------------------------------

def _pauli_targets(pauli: str, i: int, j: int) -> list[stim.GateTarget]:
    """Build MPP targets for P_i P_j (with combiner between them)."""
    make = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}[pauli]
    return [make(i), stim.target_combiner(), make(j)]


def _rec(meas_abs_index: int, current_total: int) -> stim.GateTarget:
    """Convert absolute measurement index to rec[-offset] target."""
    return stim.target_rec(meas_abs_index - current_total)


# ---------------------------------------------------------------------------
# Detector construction
# ---------------------------------------------------------------------------

def _append_detectors(
    circuit: stim.Circuit,
    lattice: LatticeData,
    face_groups: dict[tuple[int, int], list[int]],
    face_edge_pos: dict[int, dict[int, list[int]]],
    sr: int,
    m: int,
    total_sub_rounds: int,
) -> None:
    """Add detectors after a sub-round based on face-color classification.

    Detector schedule:
      - sr=1 (after blue): initial detectors for green+blue faces (8 entries)
      - sr=2 (after red): NO detectors (blue+red not yet deterministic)
      - sr=3 (after green): initial detectors for red+green faces (12 entries)
      - sr>=4: comparison detectors (16 entries), 2 per sub-round
    """
    phase = sr % 3  # 0=green, 1=blue, 2=red
    current_total = (sr + 1) * m

    # Determine which face color pair fires at this phase
    face_color_pair = _PHASE_TO_FACE_COLORS[phase]
    sorted_pair = tuple(sorted(face_color_pair))
    faces = face_groups.get(sorted_pair, [])
    if not faces:
        return

    c_prev, c_curr = face_color_pair  # the two colors forming the stabilizer

    if sr == 0:
        # After first green: no detector (only 1 color measured so far)
        return

    if sr == 1:
        # After first blue: initial detectors for green+blue faces
        for fi in faces:
            rec_targets = []
            for pos in face_edge_pos[fi].get(COLOR_GREEN, []):
                rec_targets.append(_rec(0 * m + pos, current_total))
            for pos in face_edge_pos[fi].get(COLOR_BLUE, []):
                rec_targets.append(_rec(1 * m + pos, current_total))
            if rec_targets:
                circuit.append("DETECTOR", rec_targets)
        return

    if sr == 2:
        # After first red: blue+red faces NOT deterministic from initial state
        return

    if sr == 3:
        # After second green: initial detectors for red+green faces
        # Detector = green[0] XOR red[2] XOR green[3] = 12 entries
        for fi in faces:
            rec_targets = []
            for pos in face_edge_pos[fi].get(COLOR_GREEN, []):
                rec_targets.append(_rec(0 * m + pos, current_total))
            for pos in face_edge_pos[fi].get(COLOR_RED, []):
                rec_targets.append(_rec(2 * m + pos, current_total))
            for pos in face_edge_pos[fi].get(COLOR_GREEN, []):
                rec_targets.append(_rec(3 * m + pos, current_total))
            if rec_targets:
                circuit.append("DETECTOR", rec_targets)
        return

    # sr >= 4: steady-state comparison detectors
    # Compare current stabilizer against previous (3 sub-rounds ago)
    sr_c_prev_current = sr - 1
    sr_c_curr_current = sr
    sr_c_prev_previous = sr - 4
    sr_c_curr_previous = sr - 3

    for fi in faces:
        rec_targets = []
        # Previous stabilizer
        if sr_c_prev_previous >= 0:
            for pos in face_edge_pos[fi].get(c_prev, []):
                rec_targets.append(_rec(sr_c_prev_previous * m + pos, current_total))
        if sr_c_curr_previous >= 0:
            for pos in face_edge_pos[fi].get(c_curr, []):
                rec_targets.append(_rec(sr_c_curr_previous * m + pos, current_total))
        # Current stabilizer
        for pos in face_edge_pos[fi].get(c_prev, []):
            rec_targets.append(_rec(sr_c_prev_current * m + pos, current_total))
        for pos in face_edge_pos[fi].get(c_curr, []):
            rec_targets.append(_rec(sr_c_curr_current * m + pos, current_total))

        if rec_targets:
            circuit.append("DETECTOR", rec_targets)


def _append_terminal_detectors(
    circuit: stim.Circuit,
    lattice: LatticeData,
    face_groups: dict[tuple[int, int], list[int]],
    face_edge_pos: dict[int, dict[int, list[int]]],
    color_edge_pairs: dict[int, list[tuple[int, int]]],
    color_edge_order: dict[int, list[int]],
    total_sub_rounds: int,
    m: int,
    n: int,
) -> None:
    """Add terminal detectors from data qubit measurements.

    Three types of terminal detectors:

    1. Green+blue face detectors (Z^8 stabilizer):
       The Z^8 product on face qubits can be directly measured from
       terminal Z measurements. Compare against the last computed
       green+blue stabilizer. (16 entries per detector)

    2. Edge-qubit consistency detectors:
       For each edge of the last measured color,
       M(i) XOR M(j) = last edge measurement. (3 entries per detector)

    3. Faces using last color where Z^8 commutes with third-color edges:
       Substitute last_color edge measurements with terminal M(i) XOR M(j)
       pairs. Only valid when Z^8 on face qubits commutes with ALL
       third-color edges (no edge has exactly 1 endpoint in face).
    """
    current_total = total_sub_rounds * m + n
    last_sr = total_sub_rounds - 1
    last_phase = last_sr % 3  # which color was last measured
    last_color = SUB_ROUND_ORDER[last_phase]

    # Determine sub-round indices for the last occurrence of each color
    last_sr_by_color = {}
    for c_idx, color in enumerate(SUB_ROUND_ORDER):
        offset = (last_phase - c_idx) % 3
        last_sr_by_color[color] = last_sr - offset

    # --- Type 1: Green+blue face detectors (Z^8 from terminal) ---
    gb_pair = tuple(sorted((COLOR_GREEN, COLOR_BLUE)))
    gb_faces = face_groups.get(gb_pair, [])

    sr_green_last = last_sr_by_color[COLOR_GREEN]
    sr_blue_last = last_sr_by_color[COLOR_BLUE]

    for fi in gb_faces:
        rec_targets = []
        # Last green+blue stabilizer
        for pos in face_edge_pos[fi].get(COLOR_GREEN, []):
            rec_targets.append(_rec(sr_green_last * m + pos, current_total))
        for pos in face_edge_pos[fi].get(COLOR_BLUE, []):
            rec_targets.append(_rec(sr_blue_last * m + pos, current_total))
        # Terminal Z^8: all face qubits
        face_verts = lattice.faces[fi]
        for v in face_verts:
            rec_targets.append(_rec(total_sub_rounds * m + v, current_total))
        if rec_targets:
            circuit.append("DETECTOR", rec_targets)

    # --- Edge-qubit consistency detectors ---
    last_pairs = color_edge_pairs[last_color]
    for pos, (i, j) in enumerate(last_pairs):
        rec_targets = [
            _rec(total_sub_rounds * m + i, current_total),
            _rec(total_sub_rounds * m + j, current_total),
            _rec(last_sr_by_color[last_color] * m + pos, current_total),
        ]
        circuit.append("DETECTOR", rec_targets)

    # --- Type 2: Faces using the last color where Z^8 is valid ---
    for face_type_pair, face_indices in face_groups.items():
        if last_color not in face_type_pair:
            continue  # Skip faces not using the last color
        if face_type_pair == gb_pair and last_color in (COLOR_GREEN, COLOR_BLUE):
            continue  # Already handled as green+blue

        # Identify the third color (not in this face type)
        colors_in_face = set(face_type_pair)
        third_color = ({COLOR_GREEN, COLOR_BLUE, COLOR_RED} - colors_in_face).pop()
        other_color = (colors_in_face - {last_color}).pop()

        # Check if Z^8 commutes with third_color edges for these faces.
        # Z^8 anticommutes with an edge if it has exactly 1 endpoint in the face.
        fi_check = face_indices[0]
        face_verts_set = set(lattice.faces[fi_check])
        third_pairs = color_edge_pairs[third_color]
        has_odd_overlap = False
        for (qi, qj) in third_pairs:
            overlap = (qi in face_verts_set) + (qj in face_verts_set)
            if overlap == 1:
                has_odd_overlap = True
                break

        if has_odd_overlap:
            continue

        # Safe to create terminal face detector
        sr_other_current = last_sr_by_color[other_color]
        sr_other_prev = sr_other_current - 3
        sr_last_prev = last_sr_by_color[last_color] - 3

        for fi in face_indices:
            rec_targets = []

            # Previous stabilizer edges
            if sr_other_prev >= 0:
                for pos in face_edge_pos[fi].get(other_color, []):
                    rec_targets.append(_rec(sr_other_prev * m + pos, current_total))
            if sr_last_prev >= 0:
                for pos in face_edge_pos[fi].get(last_color, []):
                    rec_targets.append(_rec(sr_last_prev * m + pos, current_total))

            # Current stabilizer: other_color edges
            for pos in face_edge_pos[fi].get(other_color, []):
                rec_targets.append(_rec(sr_other_current * m + pos, current_total))

            # Current stabilizer: last_color edges -> substitute with terminal Z pairs
            edge_indices_lc = color_edge_order[last_color]
            for pos in face_edge_pos[fi].get(last_color, []):
                eidx = edge_indices_lc[pos]
                i_q, j_q = lattice.edges[eidx]
                rec_targets.append(_rec(total_sub_rounds * m + i_q, current_total))
                rec_targets.append(_rec(total_sub_rounds * m + j_q, current_total))

            if rec_targets:
                circuit.append("DETECTOR", rec_targets)


# ---------------------------------------------------------------------------
# GF(2) null space observable construction
# ---------------------------------------------------------------------------

def _gf2_rref(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute reduced row echelon form over GF(2).

    Args:
        M: Binary matrix (entries 0 or 1).

    Returns:
        (rref_matrix, pivot_columns) - the RREF and list of pivot column indices.
    """
    M = M.copy() % 2
    nrows, ncols = M.shape
    pivot_row = 0
    pivots = []
    for col in range(ncols):
        found = -1
        for row in range(pivot_row, nrows):
            if M[row, col]:
                found = row
                break
        if found == -1:
            continue
        M[[pivot_row, found]] = M[[found, pivot_row]]
        for row in range(nrows):
            if row != pivot_row and M[row, col]:
                M[row] = (M[row] + M[pivot_row]) % 2
        pivots.append(col)
        pivot_row += 1
    return M[:pivot_row], pivots


def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Compute the null space of a binary matrix over GF(2).

    Args:
        M: Binary matrix (entries 0 or 1).

    Returns:
        Matrix whose rows form a basis for the null space of M over GF(2).
        Shape (null_dim, ncols).
    """
    rref, pivots = _gf2_rref(M)
    ncols = M.shape[1]
    free_cols = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fc in free_cols:
        v = np.zeros(ncols, dtype=np.int8)
        v[fc] = 1
        for i, pc in enumerate(pivots):
            v[pc] = rref[i, fc]
        basis.append(v)
    return np.array(basis, dtype=np.int8) if basis else np.zeros((0, ncols), dtype=np.int8)


def _gf2_rank(M: np.ndarray) -> int:
    """Compute the rank of a binary matrix over GF(2)."""
    _, pivots = _gf2_rref(M)
    return len(pivots)


def _compute_observables_nullspace(
    det_circuit: stim.Circuit,
    k_logical: int,
    n_shots: int = 2000,
) -> list[list[int]]:
    """Compute observable measurement indices using GF(2) null space analysis.

    The approach:
    1. Sample the noiseless detectors-only circuit to get the measurement matrix.
    2. Compute the GF(2) null space of the measurement matrix. These are all
       parity-conserved quantities (linear combos of measurements that are
       always deterministic).
    3. Extract detector vectors from the circuit and compute their rank.
    4. Find null space vectors that are independent of the detector space.
       These are the logical observables.

    Args:
        det_circuit: A stim.Circuit with detectors but NO observables.
        k_logical: Number of logical qubits (expected observables).
        n_shots: Number of noiseless shots for sampling.

    Returns:
        List of k_logical lists, each containing measurement indices
        for one observable.

    Raises:
        RuntimeError: If fewer than k_logical independent observables are found.
    """
    # Sample noiseless to get measurement matrix
    sampler = det_circuit.compile_sampler()
    samples = sampler.sample(n_shots).astype(np.int8)

    # Compute null space of measurement matrix
    null_basis = _gf2_nullspace(samples)
    null_dim = null_basis.shape[0]

    # Extract detector vectors from the circuit by parsing instructions
    n_meas = det_circuit.num_measurements
    n_det = det_circuit.num_detectors
    det_matrix = np.zeros((n_det, n_meas), dtype=np.int8)

    det_idx = 0
    meas_count = 0  # running count of measurements seen so far
    for inst in det_circuit.flattened():
        if inst.name in ("M", "MR", "MX", "MY", "MZ", "MRX", "MRY", "MRZ"):
            meas_count += inst.num_measurements
        elif inst.name == "MPP":
            # Count combiner-separated groups
            n_groups = 1
            for t in inst.targets_copy():
                if t.is_combiner:
                    n_groups += 1
            # Each group of Pauli targets separated by combiners is one MPP
            # But combiner connects within a group, so count groups differently
            targets = inst.targets_copy()
            n_mpp = sum(1 for t in targets if not t.is_combiner and not hasattr(t, '_prev_combiner'))
            # Simpler: count non-combiner targets, divide by pairs
            non_combiner = [t for t in targets if not t.is_combiner]
            # Each MPP product is separated by combiners; products separated by
            # lack of combiner. Actually in stim, combiner connects targets within
            # a single product. So the number of measurements = number of products.
            # Products are groups of targets separated by non-combiner boundaries.
            # Actually: A*B means combiner between A and B. So for MPP X0*X1 Y2*Y3,
            # targets = [X0, combiner, X1, Y2, combiner, Y3], giving 2 products.
            # Count: number of targets that are NOT preceded by a combiner and are
            # not combiners themselves = number of products.
            products = 0
            prev_combiner = False
            for t in targets:
                if t.is_combiner:
                    prev_combiner = True
                else:
                    if not prev_combiner:
                        products += 1
                    prev_combiner = False
            meas_count += products
        elif inst.name == "DETECTOR":
            targets = inst.targets_copy()
            for t in targets:
                if t.is_measurement_record_target:
                    abs_idx = meas_count + t.value  # value is negative
                    det_matrix[det_idx, abs_idx] = (det_matrix[det_idx, abs_idx] + 1) % 2
            det_idx += 1

    det_rank = _gf2_rank(det_matrix)

    # Find null space vectors independent of detector space
    # Stack detector vectors and null space, find which null vectors add rank
    obs_vectors = []
    current_space = det_matrix.copy() if det_rank > 0 else np.zeros((0, n_meas), dtype=np.int8)

    for i in range(null_dim):
        test = np.vstack([current_space, null_basis[i:i+1]])
        new_rank = _gf2_rank(test)
        if new_rank > _gf2_rank(current_space):
            obs_vectors.append(null_basis[i])
            current_space = test
            if len(obs_vectors) >= k_logical:
                break

    if len(obs_vectors) < k_logical:
        raise RuntimeError(
            f"Found only {len(obs_vectors)} independent observables, "
            f"expected {k_logical}. Null space dim={null_dim}, "
            f"detector rank={det_rank}"
        )

    # Convert vectors to measurement index lists
    result = []
    for v in obs_vectors:
        indices = [int(idx) for idx in np.where(v)[0]]
        result.append(indices)

    return result


# ---------------------------------------------------------------------------
# Main circuit builder
# ---------------------------------------------------------------------------

def _build_circuit_core(
    lattice: LatticeData,
    rounds: int,
    color_edge_order: dict[int, list[int]],
    color_edge_pairs: dict[int, list[tuple[int, int]]],
    face_groups: dict[tuple[int, int], list[int]],
    face_edge_pos: dict[int, dict[int, list[int]]],
    noise: NoiseConfig | None = None,
    partition: PartitionData | None = None,
) -> stim.Circuit:
    """Build the core circuit (detectors only, no observables).

    Internal helper used by build_floquet_circuit.
    """
    n = lattice.n_qubits
    m = lattice.n_edges_per_color
    total_sub_rounds = 3 * rounds

    # Track which edges are non-local
    nonlocal_set: set[int] = set()
    if partition is not None and noise is not None and noise.is_distributed:
        for eidx, (i, j) in enumerate(lattice.edges):
            if partition.membership[i] != partition.membership[j]:
                nonlocal_set.add(eidx)

    circuit = stim.Circuit()

    # === RESET ===
    circuit.append("R", list(range(n)))
    if noise is not None and noise.p_local > 0:
        circuit.append("X_ERROR", list(range(n)), noise.p_local / 2)
    circuit.append("TICK")

    # === MEASUREMENT SUB-ROUNDS ===
    for sr in range(total_sub_rounds):
        color = SUB_ROUND_ORDER[sr % 3]
        pauli = _COLOR_TO_PAULI[color]
        pairs = color_edge_pairs[color]
        edge_indices = color_edge_order[color]

        # MPP: measure P|P on each edge of this color
        targets: list[stim.GateTarget] = []
        for i, j in pairs:
            targets.extend(_pauli_targets(pauli, i, j))
        circuit.append("MPP", targets)

        # Noise: DEPOLARIZE2 after each edge measurement
        if noise is not None and noise.p_local > 0:
            for idx, (i, j) in enumerate(pairs):
                eidx = edge_indices[idx]
                if eidx in nonlocal_set:
                    p = noise.p_nonlocal
                else:
                    p = noise.p_local
                circuit.append("DEPOLARIZE2", [i, j], p)

        # Detector annotations
        _append_detectors(circuit, lattice, face_groups, face_edge_pos,
                          sr, m, total_sub_rounds)

        circuit.append("TICK")

    # === TERMINAL: data qubit measurements ===
    circuit.append("M", list(range(n)))

    # Terminal detectors
    _append_terminal_detectors(circuit, lattice, face_groups, face_edge_pos,
                               color_edge_pairs, color_edge_order,
                               total_sub_rounds, m, n)

    return circuit


def _add_observables(circuit: stim.Circuit, obs_meas_indices: list[list[int]]) -> None:
    """Append OBSERVABLE_INCLUDE annotations to a circuit.

    Args:
        circuit: Circuit to modify in-place.
        obs_meas_indices: List of measurement index lists, one per observable.
    """
    current_total = circuit.num_measurements
    for obs_idx, meas_indices in enumerate(obs_meas_indices):
        rec_targets = [
            stim.target_rec(idx - current_total)
            for idx in meas_indices
        ]
        circuit.append("OBSERVABLE_INCLUDE", rec_targets, obs_idx)


def _translate_obs_indices(
    obs_meas_indices: list[list[int]],
    ref_rounds: int,
    target_rounds: int,
    m: int,
    n: int,
) -> list[list[int]]:
    """Translate observable measurement indices from ref_rounds to target_rounds.

    Observable indices reference measurements in the circuit. When changing
    the round count, edge measurement indices shift and terminal measurement
    indices shift. This function converts indices computed at ref_rounds to
    be valid at target_rounds.

    Each observable measurement index falls into one of:
    - Edge measurement: sub_round * m + position, where sub_round < 3*ref_rounds
    - Terminal measurement: 3*ref_rounds * m + qubit_id

    For the target circuit, we translate edge measurement indices by expressing
    them as (sub_round_offset_from_end, position) and then mapping to the
    target circuit's sub-rounds. Terminal indices are similarly remapped.

    Args:
        obs_meas_indices: Observable indices computed at ref_rounds.
        ref_rounds: Round count where observables were computed.
        target_rounds: Desired round count.
        m: Measurements per sub-round (edges per color).
        n: Number of data qubits (terminal measurements).

    Returns:
        Translated observable indices for target_rounds circuit.
    """
    if ref_rounds == target_rounds:
        return obs_meas_indices

    ref_total_sr = 3 * ref_rounds
    target_total_sr = 3 * target_rounds
    ref_edge_meas = ref_total_sr * m
    target_edge_meas = target_total_sr * m

    translated = []
    for indices in obs_meas_indices:
        new_indices = []
        for idx in indices:
            if idx >= ref_edge_meas:
                # Terminal measurement: qubit_id = idx - ref_edge_meas
                qubit_id = idx - ref_edge_meas
                new_indices.append(target_edge_meas + qubit_id)
            else:
                # Edge measurement: sub_round = idx // m, position = idx % m
                sr = idx // m
                pos = idx % m
                # Express as offset from end of sub-rounds
                offset_from_end = ref_total_sr - sr
                target_sr = target_total_sr - offset_from_end
                if target_sr >= 0:
                    new_indices.append(target_sr * m + pos)
                # If target_sr < 0, this sub-round doesn't exist in the
                # target circuit (target has fewer rounds). Skip it.
        translated.append(new_indices)

    return translated


def _validate_observables_on_circuit(
    noisy_circuit: stim.Circuit,
    obs_meas_indices: list[list[int]],
) -> list[list[int]]:
    """Validate observables by checking DEM compilation.

    Incrementally adds each candidate observable and keeps only those
    that don't cause non-determinism errors.

    Args:
        noisy_circuit: Circuit with noise but no observables.
        obs_meas_indices: Candidate observable measurement indices.

    Returns:
        List of valid observable measurement indices.
    """
    import logging
    logger = logging.getLogger(__name__)

    valid_obs: list[list[int]] = []
    current_total = noisy_circuit.num_measurements

    for i, indices in enumerate(obs_meas_indices):
        test_circuit = noisy_circuit.copy()
        # Add all previously validated observables
        for j, prev_indices in enumerate(valid_obs):
            rec_targets = [
                stim.target_rec(idx - current_total)
                for idx in prev_indices
            ]
            test_circuit.append("OBSERVABLE_INCLUDE", rec_targets, j)
        # Add candidate observable
        rec_targets = [
            stim.target_rec(idx - current_total)
            for idx in indices
        ]
        test_circuit.append("OBSERVABLE_INCLUDE", rec_targets, len(valid_obs))

        try:
            test_circuit.detector_error_model(decompose_errors=True)
            valid_obs.append(indices)
        except ValueError:
            logger.debug("Observable L%d is non-deterministic, skipping", i)

    if len(valid_obs) < len(obs_meas_indices):
        logger.warning(
            "Dropped %d/%d non-deterministic observables",
            len(obs_meas_indices) - len(valid_obs),
            len(obs_meas_indices),
        )

    return valid_obs


def build_floquet_circuit(
    lattice: LatticeData,
    rounds: int = 6,
    noise: NoiseConfig | None = None,
    partition: PartitionData | None = None,
) -> stim.Circuit:
    """Build a Stim circuit for a hyperbolic Floquet code.

    Args:
        lattice: Lattice specification from lattice_gen.
        rounds: Number of Floquet rounds (each = 3 sub-rounds).
                Must be >= 2. Total sub-rounds = 3 * rounds.
        noise: Noise model configuration. None = noiseless.
        partition: QPU partition for distributed noise. Only used
                   when noise.is_distributed is True.

    Returns:
        A stim.Circuit ready for sampling/simulation.
    """
    if rounds < 2:
        raise ValueError("Need at least 2 rounds for meaningful detectors")
    if rounds % 2 != 0:
        raise ValueError(
            "Rounds must be even. Odd round counts end mid-cycle and do not "
            "support the full set of logical observables."
        )

    # Build ordered edge lists per color (determines measurement order)
    color_edge_order: dict[int, list[int]] = {}
    color_edge_pairs: dict[int, list[tuple[int, int]]] = {}
    for color in SUB_ROUND_ORDER:
        indices = []
        pairs = []
        for edge_idx, (i, j) in enumerate(lattice.edges):
            if lattice.edge_colors[edge_idx] == color:
                indices.append(edge_idx)
                pairs.append((i, j))
        color_edge_order[color] = indices
        color_edge_pairs[color] = pairs

    # Precompute face structure
    face_groups = _classify_faces(lattice)
    face_edge_pos = _get_face_edge_positions(lattice, color_edge_order)

    m = lattice.n_edges_per_color
    n = lattice.n_qubits

    # Step 1: Build noiseless circuit at target round count for observable
    # computation via GF(2) null space.
    noiseless_circuit = _build_circuit_core(
        lattice, rounds, color_edge_order, color_edge_pairs,
        face_groups, face_edge_pos,
    )

    # Step 2: Compute observable measurement indices via GF(2) null space
    obs_meas_indices = _compute_observables_nullspace(
        noiseless_circuit, lattice.k_logical
    )

    # Step 3: Build the final circuit (with noise if requested)
    if noise is not None:
        circuit = _build_circuit_core(
            lattice, rounds, color_edge_order, color_edge_pairs,
            face_groups, face_edge_pos, noise=noise, partition=partition,
        )
    else:
        circuit = noiseless_circuit

    # Step 4: Validate observables on the noisy circuit and filter
    # out any that are non-deterministic. The GF(2) null space approach
    # can produce "accidental" null vectors (deterministic for the specific
    # initial state but not algebraically deterministic) especially at
    # higher round counts. Validation catches and removes these.
    if noise is not None and noise.p_local > 0:
        valid_obs = _validate_observables_on_circuit(circuit, obs_meas_indices)

        # If we lost too many observables, try computing from a reference
        # circuit (rounds=6) and translating. This gives observables with
        # different structure that may survive validation better.
        _OBS_REFERENCE_ROUNDS = 6
        if len(valid_obs) < lattice.k_logical and rounds > _OBS_REFERENCE_ROUNDS:
            ref_circuit = _build_circuit_core(
                lattice, _OBS_REFERENCE_ROUNDS, color_edge_order,
                color_edge_pairs, face_groups, face_edge_pos,
            )
            ref_obs = _compute_observables_nullspace(
                ref_circuit, lattice.k_logical
            )
            translated_obs = _translate_obs_indices(
                ref_obs, _OBS_REFERENCE_ROUNDS, rounds, m, n
            )
            # Validate the translated candidates, only keep ones
            # independent of what we already have
            extra_valid = _validate_observables_on_circuit(
                circuit, translated_obs
            )
            # Merge: add translated observables not already found
            for obs in extra_valid:
                if len(valid_obs) >= lattice.k_logical:
                    break
                # Check for independence (simple: not identical)
                if obs not in valid_obs:
                    valid_obs.append(obs)

        obs_meas_indices = valid_obs

    # Step 5: Add observable annotations
    _add_observables(circuit, obs_meas_indices)

    return circuit


def build_distributed_circuit(
    lattice: LatticeData,
    partition: PartitionData,
    rounds: int = 6,
    p_local: float = 0.001,
    p_nonlocal: float = 0.01,
) -> stim.Circuit:
    """Build a Stim circuit with distributed (non-uniform) noise.

    Convenience wrapper around build_floquet_circuit.

    Args:
        lattice: Lattice specification.
        partition: QPU partition mapping qubits to QPUs.
        rounds: Number of Floquet rounds (>= 2).
        p_local: Local (intra-QPU) error probability.
        p_nonlocal: Non-local (inter-QPU) error probability.

    Returns:
        A stim.Circuit with non-uniform noise.
    """
    noise = NoiseConfig(
        model="EM3",
        p_local=p_local,
        p_nonlocal=p_nonlocal,
    )
    return build_floquet_circuit(lattice, rounds=rounds, noise=noise,
                                partition=partition)
