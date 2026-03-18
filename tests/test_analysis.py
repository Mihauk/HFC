"""Tests for Module F: analysis.py."""

from __future__ import annotations

import numpy as np
import pytest

from hfc.analysis import (
    GridPoint,
    LambdaFit,
    ThresholdResult,
    compare_partition_strategies,
    extract_threshold_curve,
    fit_error_suppression,
    megaquop_resources,
    physical_qubit_ler,
    plot_error_vs_rounds,
    plot_lambda_scaling,
    plot_partition_comparison_bar,
    plot_pseudothreshold_2d,
    plot_threshold_comparison,
    sweep_1d_threshold,
    sweep_2d_threshold,
)
from hfc.lattice_gen import load_fahimniya_lattice
from hfc.partitioner_baseline import partition_metis, partition_spectral_bisection
from hfc.types import DecodingResult, NoiseConfig


# ---------------------------------------------------------------------------
# GridPoint tests
# ---------------------------------------------------------------------------


class TestGridPoint:
    def test_log_ratio(self):
        gp = GridPoint(
            p_local=1e-3, p_nonlocal=1e-2,
            encoded_ler=1e-4, encoded_ler_std=1e-5,
            physical_ler=1e-2, n_shots=10000, n_errors=1,
        )
        assert gp.log_ratio == pytest.approx(2.0, abs=0.01)

    def test_log_ratio_zero(self):
        gp = GridPoint(
            p_local=1e-3, p_nonlocal=1e-2,
            encoded_ler=0.0, encoded_ler_std=0.0,
            physical_ler=1e-2, n_shots=10000, n_errors=0,
        )
        assert gp.log_ratio == 0.0

    def test_is_below_threshold(self):
        gp = GridPoint(
            p_local=1e-3, p_nonlocal=1e-2,
            encoded_ler=1e-4, encoded_ler_std=1e-5,
            physical_ler=1e-2, n_shots=10000, n_errors=1,
        )
        assert gp.is_below_threshold is True

    def test_is_above_threshold(self):
        gp = GridPoint(
            p_local=1e-3, p_nonlocal=1e-2,
            encoded_ler=0.5, encoded_ler_std=0.01,
            physical_ler=1e-2, n_shots=10000, n_errors=5000,
        )
        assert gp.is_below_threshold is False


# ---------------------------------------------------------------------------
# Physical qubit LER tests
# ---------------------------------------------------------------------------


class TestPhysicalQubitLER:
    def test_zero_noise(self):
        assert physical_qubit_ler(0.0, 12) == 0.0

    def test_small_noise(self):
        ler = physical_qubit_ler(1e-4, 12)
        assert 0 < ler < 0.01
        # Should scale roughly linearly with n_rounds for small p
        ler2 = physical_qubit_ler(1e-4, 24)
        assert ler2 > ler

    def test_high_noise(self):
        ler = physical_qubit_ler(0.5, 12)
        assert ler == 0.5

    def test_monotonic_in_p(self):
        lers = [physical_qubit_ler(p, 12) for p in [1e-4, 1e-3, 1e-2, 1e-1]]
        for i in range(len(lers) - 1):
            assert lers[i] < lers[i + 1]

    def test_monotonic_in_rounds(self):
        lers = [physical_qubit_ler(1e-3, r) for r in [4, 8, 12, 24]]
        for i in range(len(lers) - 1):
            assert lers[i] < lers[i + 1]


# ---------------------------------------------------------------------------
# Lambda fitting tests
# ---------------------------------------------------------------------------


class TestFitErrorSuppression:
    def test_synthetic_data(self):
        """Fit known Lambda from synthetic data."""
        C_true = 0.1
        lam_true = 5.0
        distances = [2, 4, 6, 8, 10]
        error_rates = [C_true * lam_true ** (-(d + 1) / 2) for d in distances]

        lam, lam_std, C, C_std = fit_error_suppression(distances, error_rates)
        assert lam == pytest.approx(lam_true, rel=0.1)
        assert C == pytest.approx(C_true, rel=0.2)

    def test_noisy_data(self):
        """Fit Lambda from noisy synthetic data."""
        rng = np.random.RandomState(42)
        C_true = 0.15
        lam_true = 4.0
        distances = [2, 4, 6, 8]
        error_rates = [
            C_true * lam_true ** (-(d + 1) / 2) * (1 + 0.1 * rng.randn())
            for d in distances
        ]

        lam, lam_std, C, C_std = fit_error_suppression(distances, error_rates)
        assert 2.0 < lam < 8.0  # Broad range for noisy data

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="Need at least 2"):
            fit_error_suppression([4], [0.01])


# ---------------------------------------------------------------------------
# MegaQuOp tests
# ---------------------------------------------------------------------------


class TestMegaquopResources:
    def test_basic(self):
        res = megaquop_resources(n_logical=52, target_success=0.5)
        assert res["n_logical"] == 52
        assert res["n_ops"] == 1_000_000
        assert res["required_per_round_failure"] > 0
        assert res["required_per_round_failure"] < 1

    def test_more_logicals_needs_more_rounds(self):
        res1 = megaquop_resources(n_logical=10)
        res2 = megaquop_resources(n_logical=100)
        # More logicals -> fewer rounds per logical
        assert res2["n_rounds_total"] < res1["n_rounds_total"]


# ---------------------------------------------------------------------------
# Integration tests with actual lattice (H16 for speed)
# ---------------------------------------------------------------------------


@pytest.fixture
def h16_lattice():
    return load_fahimniya_lattice("H16")


class TestSweep1D:
    def test_sweep_1d_runs(self, h16_lattice):
        """Verify 1D threshold sweep runs without error."""
        p_values = np.logspace(-3, -1.5, 3)
        result = sweep_1d_threshold(
            h16_lattice,
            partition=None,
            p_values=p_values,
            p_nonlocal_ratio=10.0,
            n_rounds=2,
            n_shots=100,
        )
        assert len(result.grid_points) == 3
        for gp in result.grid_points:
            assert gp.physical_ler > 0
            assert gp.n_shots > 0


class TestSweep2D:
    def test_sweep_2d_small(self, h16_lattice):
        """Verify 2D sweep on minimal grid."""
        result = sweep_2d_threshold(
            h16_lattice,
            partition=None,
            p_local_range=(1e-3, 1e-2),
            p_nonlocal_range=(1e-2, 1e-1),
            n_points_local=2,
            n_points_nonlocal=2,
            n_rounds=2,
            n_shots=100,
        )
        assert len(result.grid_points) == 4
        assert result.code_name == "H16"


class TestExtractThresholdCurve:
    def test_with_synthetic_grid(self):
        """Test threshold extraction with synthetic data."""
        grid_points = []
        for p_l in np.logspace(-4, -2, 10):
            for p_nl in np.logspace(-3, -1, 10):
                # Synthetic: code helps when noise is low
                enc_ler = p_l * 10 + p_nl * 0.5
                phys_ler = physical_qubit_ler(p_l, 12)
                grid_points.append(GridPoint(
                    p_local=p_l, p_nonlocal=p_nl,
                    encoded_ler=enc_ler, encoded_ler_std=enc_ler * 0.1,
                    physical_ler=phys_ler, n_shots=10000, n_errors=100,
                ))

        result = ThresholdResult(
            code_name="test", n_rounds=12,
            partition_method="test", grid_points=grid_points,
        )
        extract_threshold_curve(result)
        # Just verify it doesn't crash and returns something
        assert result.threshold_curve is not None


# ---------------------------------------------------------------------------
# Plot tests (just verify they don't crash)
# ---------------------------------------------------------------------------


class TestPlots:
    def _make_result(self):
        grid_points = []
        for p_l in np.logspace(-4, -2, 8):
            for p_nl in np.logspace(-3, -1, 8):
                enc_ler = p_l * 5 + p_nl * 0.3
                phys_ler = physical_qubit_ler(p_l, 12)
                grid_points.append(GridPoint(
                    p_local=p_l, p_nonlocal=p_nl,
                    encoded_ler=max(enc_ler, 1e-8),
                    encoded_ler_std=enc_ler * 0.1,
                    physical_ler=max(phys_ler, 1e-8),
                    n_shots=10000, n_errors=100,
                ))
        return ThresholdResult(
            code_name="test", n_rounds=12,
            partition_method="spectral", grid_points=grid_points,
        )

    def test_plot_pseudothreshold_2d(self):
        result = self._make_result()
        fig = plot_pseudothreshold_2d(result)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_plot_threshold_comparison(self):
        r1 = self._make_result()
        r1.partition_method = "spectral"
        r2 = self._make_result()
        r2.partition_method = "qec_aware"
        fig = plot_threshold_comparison({"Baseline": r1, "QEC-Aware": r2})
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_plot_error_vs_rounds(self):
        results = {
            "H64": [
                DecodingResult("H64", NoiseConfig(), 1000, 50, 4),
                DecodingResult("H64", NoiseConfig(), 1000, 30, 8),
                DecodingResult("H64", NoiseConfig(), 1000, 20, 12),
            ]
        }
        fig = plot_error_vs_rounds(results)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_plot_lambda_scaling(self):
        distances = [2, 4, 6, 8]
        error_rates = [0.1, 0.01, 0.001, 0.0001]
        fig = plot_lambda_scaling(distances, error_rates)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_plot_partition_comparison_bar(self):
        results = {
            "Spectral": GridPoint(1e-3, 1e-2, 0.01, 0.001, 0.05, 10000, 100),
            "QEC-Aware": GridPoint(1e-3, 1e-2, 0.005, 0.0005, 0.05, 10000, 50),
        }
        fig = plot_partition_comparison_bar(results)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)
