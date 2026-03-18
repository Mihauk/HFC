"""Module F: Analysis, threshold estimation, and publication-quality plotting.

Provides tools for:
- 2D pseudo-threshold estimation in (p_local, p_nonlocal) space
- Physical qubit logical error rate (LER) for comparison
- Error suppression exponent (Lambda) fitting
- MegaQuOp resource estimation
- Publication-quality plots reproducing Sutcliffe et al. Figure 4 & 5

The pseudo-threshold is defined as the noise point where the encoded
logical error rate equals the physical qubit error rate. In 2D noise
space, this traces a curve in (p_local, p_nonlocal).

Reference: Sutcliffe et al., arXiv:2501.14029v3, Section IV.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit

from hfc.decoder import build_and_decode
from hfc.types import DecodingResult, LatticeData, NoiseConfig, PartitionData

logger = logging.getLogger(__name__)

# Max valid DEPOLARIZE2 probability in Stim
_MAX_DEPOL2 = 15.0 / 16.0 - 1e-6


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class GridPoint:
    """Result at a single (p_local, p_nonlocal) grid point."""

    p_local: float
    p_nonlocal: float
    encoded_ler: float  # logical error rate for encoded code
    encoded_ler_std: float
    physical_ler: float  # LER for single physical qubit
    n_shots: int
    n_errors: int
    per_observable_rates: list[float] = field(default_factory=list)

    @property
    def log_ratio(self) -> float:
        """| log(p_encoded) - log(p_physical) |, positive means code helps."""
        if self.encoded_ler <= 0 or self.physical_ler <= 0:
            return 0.0
        return abs(np.log10(self.encoded_ler) - np.log10(self.physical_ler))

    @property
    def is_below_threshold(self) -> bool:
        """True if encoded LER < physical LER (code is helping)."""
        return self.encoded_ler < self.physical_ler


@dataclass
class ThresholdResult:
    """Full 2D threshold scan result."""

    code_name: str
    n_rounds: int
    partition_method: str | None
    grid_points: list[GridPoint]
    threshold_curve: list[tuple[float, float]] | None = None  # (p_local, p_nonlocal) pairs
    threshold_errors: list[tuple[float, float]] | None = None  # error bars


@dataclass
class LambdaFit:
    """Error suppression exponent fit result."""

    codes: list[str]
    distances: list[int]
    error_rates: list[float]
    error_rate_stds: list[float]
    lambda_val: float
    lambda_std: float
    C_prefactor: float
    p_local: float
    p_nonlocal: float


# ---------------------------------------------------------------------------
# Physical qubit error rate
# ---------------------------------------------------------------------------


def physical_qubit_ler(p_local: float, n_rounds: int) -> float:
    """Compute logical error rate for a single unencoded physical qubit.

    A single physical qubit experiences a depolarizing channel with
    probability p_local per detector round. The per-round survival is
    (1 - 2*p_local/3) for a Z-type error on one qubit.

    For comparison with the encoded code, we compute the probability
    of at least one error over n_rounds detector rounds:
        p_phys = 1/2 * [1 - (1 - 2*eps)^n_rounds]

    where eps = p_local is the single-qubit depolarizing error rate
    per round (considering X, Y, Z errors from DEPOLARIZE1).

    This follows Eq. (2) from Sutcliffe et al.

    Args:
        p_local: Physical error probability per round.
        n_rounds: Number of detector rounds.

    Returns:
        Physical qubit logical error rate.
    """
    # Each detector round = 2 plaquette-forming rounds = 6 sub-rounds
    # A physical qubit experiencing p_local depolarizing per sub-round
    # has probability of Z error ~ 2*p_local/3 per sub-round
    # Over 6 sub-rounds per detector round: eps ≈ 6 * 2*p_local/3 = 4*p_local
    # But for simplicity, match paper's formula: eps = p_local per detector round
    eps = p_local
    if eps >= 0.5:
        return 0.5
    return 0.5 * (1.0 - (1.0 - 2.0 * eps) ** n_rounds)


# ---------------------------------------------------------------------------
# 2D threshold sweep
# ---------------------------------------------------------------------------


def sweep_2d_threshold(
    lattice: LatticeData,
    partition: PartitionData | None,
    p_local_range: tuple[float, float] = (1e-4, 3e-3),
    p_nonlocal_range: tuple[float, float] = (1e-3, 3e-1),
    n_points_local: int = 16,
    n_points_nonlocal: int = 16,
    n_rounds: int = 12,
    n_shots: int = 20000,
    max_errors: int = 512,
    log_scale: bool = True,
) -> ThresholdResult:
    """Perform a 2D grid sweep over (p_local, p_nonlocal) and decode.

    For each grid point, samples until n_shots or max_errors is reached.
    Computes both encoded LER and physical qubit LER for comparison.

    This implements the methodology from Sutcliffe et al. Section IV.B:
    "The estimation process starts by performing a 512-point grid scan
    of the 2-D region."

    Args:
        lattice: Code lattice.
        partition: QPU partition (None for uniform noise).
        p_local_range: (min, max) for p_local.
        p_nonlocal_range: (min, max) for p_nonlocal.
        n_points_local: Grid points along p_local axis.
        n_points_nonlocal: Grid points along p_nonlocal axis.
        n_rounds: Number of detector rounds (paper uses 12).
        n_shots: Max shots per grid point.
        max_errors: Stop early if this many errors found.
        log_scale: Use log-spaced grid (recommended).

    Returns:
        ThresholdResult with all grid points.
    """
    if log_scale:
        p_locals = np.logspace(
            np.log10(p_local_range[0]),
            np.log10(p_local_range[1]),
            n_points_local,
        )
        p_nonlocals = np.logspace(
            np.log10(p_nonlocal_range[0]),
            np.log10(p_nonlocal_range[1]),
            n_points_nonlocal,
        )
    else:
        p_locals = np.linspace(p_local_range[0], p_local_range[1], n_points_local)
        p_nonlocals = np.linspace(
            p_nonlocal_range[0], p_nonlocal_range[1], n_points_nonlocal
        )

    # Convert Floquet rounds to even number (circuit_builder requires even)
    # n_rounds detector rounds = n_rounds plaquette-forming rounds
    # Each plaquette-forming round = 2 Floquet colour rounds (the paper says
    # "a detector round comprises 2 plaquette-forming rounds (6 sub-rounds)")
    # So detector rounds map to Floquet rounds as: floquet_rounds = n_rounds
    # But circuit_builder uses rounds = number of Floquet rounds (each = 3 sub-rounds)
    # Paper: 12 detector rounds = 72 colour rounds = 24 Floquet rounds
    # Actually: 72 colour rounds / 3 sub-rounds per round = 24 Floquet rounds
    floquet_rounds = 2 * n_rounds  # each detector round = 2 Floquet rounds
    if floquet_rounds % 2 != 0:
        floquet_rounds += 1

    grid_points: list[GridPoint] = []
    total = n_points_local * n_points_nonlocal
    done = 0

    for p_nl in p_nonlocals:
        for p_l in p_locals:
            done += 1
            # Clamp to Stim limits
            p_l_clamped = min(float(p_l), _MAX_DEPOL2)
            p_nl_clamped = min(float(p_nl), _MAX_DEPOL2)

            noise = NoiseConfig(
                p_local=p_l_clamped,
                p_nonlocal=p_nl_clamped if partition is not None else None,
            )

            try:
                result = build_and_decode(
                    lattice,
                    floquet_rounds,
                    noise,
                    partition=partition,
                    n_shots=n_shots,
                )

                phys_ler = physical_qubit_ler(p_l_clamped, n_rounds)

                # Use worst-case observable (highest error rate)
                worst_obs_rate = result.logical_error_rate
                if result.per_observable_rates:
                    worst_obs_rate = max(result.per_observable_rates)

                gp = GridPoint(
                    p_local=float(p_l),
                    p_nonlocal=float(p_nl),
                    encoded_ler=worst_obs_rate,
                    encoded_ler_std=result.logical_error_rate_std,
                    physical_ler=phys_ler,
                    n_shots=result.n_shots,
                    n_errors=result.n_errors,
                    per_observable_rates=result.per_observable_rates,
                )
                grid_points.append(gp)

                if done % 10 == 0 or done == total:
                    logger.info(
                        "Grid %d/%d: p_l=%.2e, p_nl=%.2e -> LER=%.4e (phys=%.4e)",
                        done, total, p_l, p_nl,
                        worst_obs_rate, phys_ler,
                    )
            except Exception as e:
                logger.warning(
                    "Failed at p_l=%.2e, p_nl=%.2e: %s", p_l, p_nl, e
                )

    return ThresholdResult(
        code_name=lattice.name,
        n_rounds=n_rounds,
        partition_method=partition.method if partition else "uniform",
        grid_points=grid_points,
    )


def sweep_1d_threshold(
    lattice: LatticeData,
    partition: PartitionData | None,
    p_values: np.ndarray | list[float],
    p_nonlocal_ratio: float = 10.0,
    n_rounds: int = 12,
    n_shots: int = 20000,
) -> ThresholdResult:
    """1D threshold sweep along p_local with fixed p_nonlocal/p_local ratio.

    Useful for quick threshold estimation without full 2D scan.

    Args:
        lattice: Code lattice.
        partition: QPU partition (None for uniform noise).
        p_values: Physical error rates to sweep.
        p_nonlocal_ratio: p_nonlocal = p_local * ratio.
        n_rounds: Number of detector rounds.
        n_shots: Shots per point.

    Returns:
        ThresholdResult with 1D grid points.
    """
    floquet_rounds = 2 * n_rounds
    if floquet_rounds % 2 != 0:
        floquet_rounds += 1

    grid_points: list[GridPoint] = []

    for p_l in p_values:
        p_nl = float(p_l) * p_nonlocal_ratio
        p_l_clamped = min(float(p_l), _MAX_DEPOL2)
        p_nl_clamped = min(float(p_nl), _MAX_DEPOL2)

        noise = NoiseConfig(
            p_local=p_l_clamped,
            p_nonlocal=p_nl_clamped if partition is not None else None,
        )

        try:
            result = build_and_decode(
                lattice, floquet_rounds, noise,
                partition=partition, n_shots=n_shots,
            )
            phys_ler = physical_qubit_ler(p_l_clamped, n_rounds)

            worst_obs_rate = result.logical_error_rate
            if result.per_observable_rates:
                worst_obs_rate = max(result.per_observable_rates)

            gp = GridPoint(
                p_local=float(p_l),
                p_nonlocal=float(p_nl),
                encoded_ler=worst_obs_rate,
                encoded_ler_std=result.logical_error_rate_std,
                physical_ler=phys_ler,
                n_shots=result.n_shots,
                n_errors=result.n_errors,
                per_observable_rates=result.per_observable_rates,
            )
            grid_points.append(gp)
        except Exception as e:
            logger.warning("Failed at p_l=%.2e: %s", p_l, e)

    return ThresholdResult(
        code_name=lattice.name,
        n_rounds=n_rounds,
        partition_method=partition.method if partition else "uniform",
        grid_points=grid_points,
    )


# ---------------------------------------------------------------------------
# Threshold curve extraction
# ---------------------------------------------------------------------------


def extract_threshold_curve(
    result: ThresholdResult,
    grid_resolution: int = 200,
    sigma: float = 1.5,
) -> ThresholdResult:
    """Extract the pseudo-threshold curve from a 2D grid scan.

    Interpolates the log-ratio landscape onto a fine grid, smooths it,
    and finds the zero contour (where encoded LER = physical LER).

    This implements the methodology from Sutcliffe et al.:
    "The 2-D logical error rate landscape was interpolated onto an
    800x800 point regular grid ... and smoothed using a Gaussian kernel."

    Args:
        result: ThresholdResult from sweep_2d_threshold.
        grid_resolution: Resolution of interpolation grid.
        sigma: Gaussian smoothing kernel size.

    Returns:
        Updated ThresholdResult with threshold_curve populated.
    """
    if not result.grid_points:
        return result

    # Extract data
    p_locals = np.array([gp.p_local for gp in result.grid_points])
    p_nonlocals = np.array([gp.p_nonlocal for gp in result.grid_points])

    # Compute signed log ratio: positive means code is better
    log_ratios = []
    for gp in result.grid_points:
        if gp.encoded_ler > 0 and gp.physical_ler > 0:
            ratio = np.log10(gp.physical_ler) - np.log10(gp.encoded_ler)
        else:
            ratio = 10.0 if gp.encoded_ler == 0 else -10.0
        log_ratios.append(ratio)
    log_ratios = np.array(log_ratios)

    # Work in log space for interpolation
    log_pl = np.log10(p_locals)
    log_pnl = np.log10(p_nonlocals)

    # Create fine grid
    pl_fine = np.linspace(log_pl.min(), log_pl.max(), grid_resolution)
    pnl_fine = np.linspace(log_pnl.min(), log_pnl.max(), grid_resolution)
    PL, PNL = np.meshgrid(pl_fine, pnl_fine)

    # Interpolate
    Z = griddata(
        np.column_stack([log_pl, log_pnl]),
        log_ratios,
        (PL, PNL),
        method="cubic",
        fill_value=0.0,
    )

    # Smooth
    Z_smooth = gaussian_filter(Z, sigma=sigma)

    # Find zero contour (threshold curve)
    try:
        fig_temp, ax_temp = plt.subplots()
        cs = ax_temp.contour(PL, PNL, Z_smooth, levels=[0.0])
        plt.close(fig_temp)

        threshold_curve = []
        if cs.allsegs and cs.allsegs[0]:
            for seg in cs.allsegs[0]:
                for point in seg:
                    threshold_curve.append(
                        (10 ** point[0], 10 ** point[1])
                    )
    except Exception:
        threshold_curve = []

    result.threshold_curve = threshold_curve
    return result


# ---------------------------------------------------------------------------
# Error suppression Lambda fitting
# ---------------------------------------------------------------------------


def _lambda_model(d: np.ndarray, C: float, lam: float) -> np.ndarray:
    """Error rate model: epsilon_L = C * Lambda^{-(d+1)/2}."""
    return C * lam ** (-(d + 1.0) / 2.0)


def fit_error_suppression(
    distances: list[int],
    error_rates: list[float],
    error_rate_stds: list[float] | None = None,
) -> tuple[float, float, float, float]:
    """Fit the error suppression exponent Lambda.

    From Eq. (1) of Sutcliffe et al.:
        epsilon_L = C * Lambda^{-(d+1)/2}

    Args:
        distances: Code distances.
        error_rates: Logical error rates at each distance.
        error_rate_stds: Standard deviations (for weighting).

    Returns:
        (Lambda, Lambda_std, C, C_std) - fit parameters and uncertainties.
    """
    d_arr = np.array(distances, dtype=float)
    eps_arr = np.array(error_rates, dtype=float)

    # Filter out zero error rates
    mask = eps_arr > 0
    d_arr = d_arr[mask]
    eps_arr = eps_arr[mask]

    if len(d_arr) < 2:
        raise ValueError("Need at least 2 data points for Lambda fit")

    sigma = None
    if error_rate_stds is not None:
        sigma = np.array(error_rate_stds, dtype=float)[mask]
        sigma = np.maximum(sigma, 1e-10)

    try:
        popt, pcov = curve_fit(
            _lambda_model,
            d_arr,
            eps_arr,
            p0=[0.1, 5.0],
            sigma=sigma,
            absolute_sigma=True if sigma is not None else False,
            bounds=([1e-10, 1.01], [1e3, 100.0]),
            maxfev=10000,
        )
        perr = np.sqrt(np.diag(pcov))
        return popt[1], perr[1], popt[0], perr[0]
    except (RuntimeError, ValueError) as e:
        logger.warning("Lambda fit failed: %s", e)
        # Fallback: linear fit in log space
        log_eps = np.log(eps_arr)
        d_half = (d_arr + 1.0) / 2.0
        coeffs = np.polyfit(d_half, log_eps, 1)
        lam = np.exp(-coeffs[0])
        C = np.exp(coeffs[1])
        return lam, 0.0, C, 0.0


# ---------------------------------------------------------------------------
# MegaQuOp resource estimation
# ---------------------------------------------------------------------------


def megaquop_resources(
    n_logical: int,
    target_success: float = 0.5,
    n_ops: int = 1_000_000,
    per_round_failure: float = 3.5e-5,
) -> dict[str, float]:
    """Estimate MegaQuOp resource requirements.

    A MegaQuOp = 10^6 logical operations, each requiring one detector
    round. The system must have cumulative any-observable 50% chance
    of success.

    Args:
        n_logical: Number of logical qubits in the code.
        target_success: Target cumulative success probability.
        n_ops: Number of logical operations (10^6 for MegaQuOp).
        per_round_failure: Required per-detector-round failure rate.

    Returns:
        Dict with resource estimates.
    """
    # Total detector rounds needed
    n_rounds_total = n_ops / n_logical

    # Required per-observable success rate
    obs_success = np.exp(np.log(target_success) / n_logical)

    # Required per-round failure rate
    required_pfr = 1.0 - obs_success ** (1.0 / n_rounds_total)

    return {
        "n_logical": n_logical,
        "n_ops": n_ops,
        "n_rounds_total": n_rounds_total,
        "required_per_round_failure": required_pfr,
        "target_success": target_success,
    }


# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------


def compare_partition_strategies(
    lattice: LatticeData,
    partitions: dict[str, PartitionData],
    p_local: float = 3e-4,
    p_nonlocal: float = 1e-2,
    n_rounds: int = 12,
    n_shots: int = 20000,
) -> dict[str, GridPoint]:
    """Compare multiple partition strategies at a single noise point.

    Args:
        lattice: Code lattice.
        partitions: Dict mapping strategy name to PartitionData.
        p_local: Local error rate.
        p_nonlocal: Non-local error rate.
        n_rounds: Number of detector rounds.
        n_shots: Shots per strategy.

    Returns:
        Dict mapping strategy name to GridPoint result.
    """
    floquet_rounds = 2 * n_rounds
    if floquet_rounds % 2 != 0:
        floquet_rounds += 1

    results: dict[str, GridPoint] = {}

    for name, part in partitions.items():
        noise = NoiseConfig(
            p_local=min(p_local, _MAX_DEPOL2),
            p_nonlocal=min(p_nonlocal, _MAX_DEPOL2),
        )
        try:
            dr = build_and_decode(
                lattice, floquet_rounds, noise,
                partition=part, n_shots=n_shots,
            )
            phys = physical_qubit_ler(p_local, n_rounds)
            worst_obs = dr.logical_error_rate
            if dr.per_observable_rates:
                worst_obs = max(dr.per_observable_rates)

            results[name] = GridPoint(
                p_local=p_local,
                p_nonlocal=p_nonlocal,
                encoded_ler=worst_obs,
                encoded_ler_std=dr.logical_error_rate_std,
                physical_ler=phys,
                n_shots=dr.n_shots,
                n_errors=dr.n_errors,
                per_observable_rates=dr.per_observable_rates,
            )
        except Exception as e:
            logger.warning("Failed for %s: %s", name, e)

    return results


# ---------------------------------------------------------------------------
# Plotting functions (publication-quality, matching Sutcliffe et al. style)
# ---------------------------------------------------------------------------


def plot_pseudothreshold_2d(
    result: ThresholdResult,
    ax_scatter: plt.Axes | None = None,
    ax_heatmap: plt.Axes | None = None,
    grid_resolution: int = 200,
    sigma: float = 1.5,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot 2D pseudo-threshold (Figure 4 style from Sutcliffe et al.).

    Creates two panels:
    - Left: Scatter of (p_local, p_nonlocal) with threshold curve overlay
    - Right: 2D color map of |log(p_encoded/p_physical)|

    Args:
        result: ThresholdResult from sweep_2d_threshold (with or without
                threshold_curve already extracted).
        ax_scatter: Optional axes for threshold curve plot.
        ax_heatmap: Optional axes for color map.
        grid_resolution: Interpolation grid resolution.
        sigma: Gaussian smoothing sigma.
        title: Figure title.
        save_path: If set, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    if not result.grid_points:
        raise ValueError("No grid points to plot")

    # Extract threshold curve if not already done
    if result.threshold_curve is None:
        extract_threshold_curve(result, grid_resolution, sigma)

    # Data arrays
    p_locals = np.array([gp.p_local for gp in result.grid_points])
    p_nonlocals = np.array([gp.p_nonlocal for gp in result.grid_points])
    encoded_lers = np.array([gp.encoded_ler for gp in result.grid_points])
    physical_lers = np.array([gp.physical_ler for gp in result.grid_points])

    # Log ratio for color map (positive = code better)
    log_ratios = []
    for gp in result.grid_points:
        if gp.encoded_ler > 0 and gp.physical_ler > 0:
            ratio = abs(np.log10(gp.encoded_ler) - np.log10(gp.physical_ler))
        else:
            ratio = 0.0
        log_ratios.append(ratio)
    log_ratios = np.array(log_ratios)

    # Create figure if axes not provided
    if ax_scatter is None or ax_heatmap is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax_scatter = ax1
        ax_heatmap = ax2
    else:
        fig = ax_scatter.figure

    # --- Left panel: Threshold curve ---
    # Color points by whether code helps
    below = np.array([gp.is_below_threshold for gp in result.grid_points])
    ax_scatter.scatter(
        p_locals[below], p_nonlocals[below],
        c="steelblue", s=15, alpha=0.5, label="Below threshold",
    )
    ax_scatter.scatter(
        p_locals[~below], p_nonlocals[~below],
        c="salmon", s=15, alpha=0.5, label="Above threshold",
    )

    # Plot threshold curve
    if result.threshold_curve:
        tc = np.array(result.threshold_curve)
        # Sort by p_local for smooth line
        order = np.argsort(tc[:, 0])
        ax_scatter.plot(
            tc[order, 0], tc[order, 1],
            "r--", linewidth=2, label="Pseudo-threshold",
        )
        ax_scatter.scatter(
            tc[order, 0], tc[order, 1],
            c="red", s=30, zorder=5,
        )

    ax_scatter.set_xscale("log")
    ax_scatter.set_yscale("log")
    ax_scatter.set_xlabel(r"$p_{\mathrm{local}}$", fontsize=13)
    ax_scatter.set_ylabel(r"$p_{\mathrm{non\text{-}local}}$", fontsize=13)
    ax_scatter.legend(fontsize=10)
    ax_scatter.grid(True, alpha=0.3)

    # --- Right panel: Color map ---
    log_pl = np.log10(p_locals)
    log_pnl = np.log10(p_nonlocals)

    pl_fine = np.linspace(log_pl.min(), log_pl.max(), grid_resolution)
    pnl_fine = np.linspace(log_pnl.min(), log_pnl.max(), grid_resolution)
    PL, PNL = np.meshgrid(pl_fine, pnl_fine)

    Z = griddata(
        np.column_stack([log_pl, log_pnl]),
        log_ratios,
        (PL, PNL),
        method="cubic",
        fill_value=0.0,
    )
    Z_smooth = gaussian_filter(np.maximum(Z, 1e-6), sigma=sigma)

    im = ax_heatmap.pcolormesh(
        10**PL, 10**PNL, Z_smooth,
        norm=LogNorm(vmin=max(Z_smooth[Z_smooth > 0].min(), 1e-4), vmax=Z_smooth.max()),
        cmap="RdYlBu_r",
        shading="auto",
    )
    cbar = fig.colorbar(im, ax=ax_heatmap, label=r"$|\log(p_{\mathrm{enc}}/p_{\mathrm{phys}})|$")

    # Overlay threshold curve on heatmap too
    if result.threshold_curve:
        tc = np.array(result.threshold_curve)
        order = np.argsort(tc[:, 0])
        ax_heatmap.plot(
            tc[order, 0], tc[order, 1],
            "r--", linewidth=2,
        )

    ax_heatmap.set_xscale("log")
    ax_heatmap.set_yscale("log")
    ax_heatmap.set_xlabel(r"$p_{\mathrm{local}}$", fontsize=13)
    ax_heatmap.set_ylabel(r"$p_{\mathrm{non\text{-}local}}$", fontsize=13)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    else:
        fig.suptitle(
            f"Pseudo-threshold: {result.code_name} "
            f"({result.partition_method or 'uniform'}, "
            f"{result.n_rounds} det. rounds)",
            fontsize=14,
        )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved figure to %s", save_path)

    return fig


def plot_threshold_comparison(
    results: dict[str, ThresholdResult],
    save_path: str | None = None,
) -> plt.Figure:
    """Compare pseudo-threshold curves from different partition strategies.

    Args:
        results: Dict mapping strategy name to ThresholdResult.
        save_path: If set, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))

    for (name, result), color in zip(results.items(), colors):
        if result.threshold_curve is None:
            extract_threshold_curve(result)
        if result.threshold_curve:
            tc = np.array(result.threshold_curve)
            order = np.argsort(tc[:, 0])
            ax.plot(
                tc[order, 0], tc[order, 1],
                "-o", color=color, linewidth=2, markersize=4,
                label=name,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$p_{\mathrm{local}}$", fontsize=13)
    ax.set_ylabel(r"$p_{\mathrm{non\text{-}local}}$", fontsize=13)
    ax.set_title("Pseudo-threshold Comparison", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_error_vs_rounds(
    results: dict[str, list[DecodingResult]],
    save_path: str | None = None,
) -> plt.Figure:
    """Plot logical error rate vs detector rounds (Figure 5 left style).

    Args:
        results: Dict mapping code name to list of DecodingResult
                 (one per round count).
        save_path: If set, save figure to this path.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for (name, decoding_results), color in zip(results.items(), colors):
        rounds = [r.n_rounds for r in decoding_results]
        lers = [r.logical_error_rate for r in decoding_results]
        stds = [r.logical_error_rate_std for r in decoding_results]

        ax.errorbar(
            rounds, lers, yerr=stds,
            fmt="-o", color=color, linewidth=1.5,
            capsize=3, markersize=5, label=name,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Detector Rounds", fontsize=13)
    ax.set_ylabel("Logical Error Rate", fontsize=13)
    ax.set_title("Logical Error Rate vs. Detector Rounds", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_lambda_scaling(
    distances: list[int],
    error_rates: list[float],
    error_rate_stds: list[float] | None = None,
    lambda_val: float | None = None,
    lambda_std: float | None = None,
    label: str = "",
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot error suppression scaling (Figure 5 right style).

    Shows log(epsilon_L) vs approximate distance with Lambda fit overlay.

    Args:
        distances: Code distances.
        error_rates: Logical error rates.
        error_rate_stds: Standard deviations.
        lambda_val: Pre-computed Lambda value.
        lambda_std: Lambda uncertainty.
        label: Plot label.
        ax: Optional axes.
        save_path: If set, save figure.

    Returns:
        matplotlib Figure.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    d_arr = np.array(distances, dtype=float)
    eps_arr = np.array(error_rates, dtype=float)

    ax.semilogy(d_arr, eps_arr, "o", markersize=8, label=label or "Data")

    if error_rate_stds is not None:
        ax.errorbar(
            d_arr, eps_arr, yerr=error_rate_stds,
            fmt="none", capsize=4, color="gray",
        )

    # Fit and overlay
    if lambda_val is None:
        try:
            lambda_val, lambda_std, C, _ = fit_error_suppression(
                distances, error_rates, error_rate_stds
            )
        except ValueError:
            lambda_val = None

    if lambda_val is not None:
        try:
            _, _, C, _ = fit_error_suppression(
                distances, error_rates, error_rate_stds
            )
        except ValueError:
            C = 0.1

        d_fit = np.linspace(d_arr.min() - 1, d_arr.max() + 2, 100)
        eps_fit = _lambda_model(d_fit, C, lambda_val)
        lbl = rf"$\Lambda = {lambda_val:.2f} \pm {lambda_std:.2f}$" if lambda_std else rf"$\Lambda = {lambda_val:.2f}$"
        ax.semilogy(d_fit, eps_fit, "--", linewidth=1.5, label=lbl)

    ax.set_xlabel("Approximate Distance", fontsize=13)
    ax.set_ylabel(r"Logical Error Rate $\epsilon_L$", fontsize=13)
    ax.set_title("Sub-threshold Error Suppression", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_partition_comparison_bar(
    partition_results: dict[str, GridPoint],
    metric: str = "encoded_ler",
    save_path: str | None = None,
) -> plt.Figure:
    """Bar chart comparing partition strategies at a fixed noise point.

    Args:
        partition_results: Dict from compare_partition_strategies.
        metric: Which metric to plot ("encoded_ler", "log_ratio").
        save_path: If set, save figure.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(partition_results.keys())
    values = []
    errors = []

    for name in names:
        gp = partition_results[name]
        if metric == "encoded_ler":
            values.append(gp.encoded_ler)
            errors.append(gp.encoded_ler_std)
        elif metric == "log_ratio":
            values.append(gp.log_ratio)
            errors.append(0)
        else:
            values.append(getattr(gp, metric, 0))
            errors.append(0)

    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
    bars = ax.bar(names, values, yerr=errors, color=colors, capsize=5, edgecolor="gray")

    if metric == "encoded_ler":
        ax.set_ylabel("Logical Error Rate", fontsize=13)
        ax.set_yscale("log")
        # Add physical qubit reference line
        phys = partition_results[names[0]].physical_ler
        ax.axhline(phys, color="red", linestyle="--", linewidth=1.5, label="Physical qubit")
        ax.legend()
    elif metric == "log_ratio":
        ax.set_ylabel(r"$|\log(p_{\mathrm{enc}}/p_{\mathrm{phys}})|$", fontsize=13)

    ax.set_title("Partition Strategy Comparison", fontsize=14)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
