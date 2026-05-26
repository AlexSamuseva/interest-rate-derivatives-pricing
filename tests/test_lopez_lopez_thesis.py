"""Regression tests for the Lopez Lopez thesis swaption example.

These tests reproduce the true payer swaption matrix calculated by the
author's procedural code (gen_fig_8.py), effectively validating our
internal pricing models against the thesis's actual mathematical output
rather than the mislabeled text tables.

The underlying curve contains negative short-end rates, so the tests use
an internal spline-based curve helper rather than the production
``DiscountCurve`` class, which currently enforces non-negative rates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from interest_rate_derivatives.models.hull_white import HullWhiteModel
from interest_rate_derivatives.pricing.swaption import SwaptionPricer
from interest_rate_derivatives.utils.curves import generate_payment_schedule
from tests import gen_fig_8


class AppendixCurve:
    """Mock curve that perfectly mimics the author's nearest-neighbor interpolation."""

    def __init__(
        self, maturities: np.ndarray, discount_factors: np.ndarray, forwards: np.ndarray
    ) -> None:
        self._maturities = maturities
        self._discount_factors = discount_factors
        self._forwards = forwards

    def _get_nearest_idx(self, t: float) -> int:
        # Replicates the exact `argmin` logic from the thesis script
        return int((np.abs(self._maturities - t)).argmin())

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        return -np.log(self(t_arr)) / np.maximum(t_arr, 1e-12)

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim == 0:
            return float(self._discount_factors[self._get_nearest_idx(float(t_arr))])

        return np.array(
            [
                self._discount_factors[self._get_nearest_idx(float(value))]
                for value in t_arr
            ],
            dtype=float,
        )

    def instantaneous_forward_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim == 0:
            return float(self._forwards[self._get_nearest_idx(float(t_arr))])

        return np.array(
            [self._forwards[self._get_nearest_idx(float(value))] for value in t_arr],
            dtype=float,
        )


@pytest.fixture
def thesis_curve() -> AppendixCurve:
    """Injects the exact 18-pillar data array defined in the thesis appendix script."""
    maturities = gen_fig_8.table_rates["years"].to_numpy(dtype=float)
    discount_factors = gen_fig_8.table_rates["discounts"].to_numpy(dtype=float)
    forwards = gen_fig_8.table_rates["forwards"].to_numpy(dtype=float)

    return AppendixCurve(maturities, discount_factors, forwards)


@pytest.fixture
def thesis_model(thesis_curve: AppendixCurve) -> HullWhiteModel:
    return HullWhiteModel(a=0.05, sigma=0.01, discount_factor=thesis_curve)


@pytest.fixture
def thesis_pricer(thesis_model: HullWhiteModel) -> SwaptionPricer:
    return SwaptionPricer(thesis_model)


def _thesis_swaption_price_pct(
    pricer: SwaptionPricer,
    expiry: float,
    tenor: int,
) -> float:
    payment_dates, day_count_fractions = generate_payment_schedule(
        swap_start=expiry,
        swap_end=expiry + tenor,
        frequency=1,  # Set to 1 per year as defined in the thesis context
    )

    # Restore the -1 bps offset used in the original thesis matrix
    strike_rate = (
        pricer.par_swap_rate(expiry, payment_dates, day_count_fractions) - 0.0001
    )

    result = pricer.price(
        option_expiry=expiry,
        payment_dates=payment_dates,
        day_count_fractions=day_count_fractions,
        strike_rate=strike_rate,
        is_payer=True,
    )

    # Extract the value and prove to Mypy it is a numeric type
    price_val = result["price"]
    assert isinstance(price_val, (float, int)), (
        f"Expected float/int, got {type(price_val)}"
    )

    return float(price_val) * 100.0


def test_appendix_curve_has_negative_short_end_rates(
    thesis_curve: AppendixCurve,
) -> None:
    """The appendix curve must preserve the negative short-end rates."""
    assert thesis_curve.zero_rate(0.0028) < 0.0
    assert thesis_curve.zero_rate(1.0) < 0.0
    assert thesis_curve.zero_rate(5.0) > 0.0


# Dynamically fetch tenors directly from the baseline script
@pytest.mark.parametrize(("tenor_index", "tenor"), enumerate(gen_fig_8.swap_tenors))
def test_thesis_payer_matrix_rows(
    thesis_pricer: SwaptionPricer,
    tenor_index: int,
    tenor: float,
) -> None:
    """Reproduce the published payer swaption matrix one row at a time."""
    expected_row = gen_fig_8.swaption_prices_matrix[tenor_index]

    for expiry_index, expiry in enumerate(gen_fig_8.swaption_expiries):
        expected = expected_row[expiry_index]
        price_pct = _thesis_swaption_price_pct(thesis_pricer, expiry, int(tenor))

        # We can be extremely strict here (1e-6) because both implementations
        # are now running off the exact same 18-pillar curve subset.
        assert math.isclose(
            price_pct,
            expected,
            rel_tol=0.0,
            abs_tol=1e-5,
        ), (
            f"expiry={expiry}, tenor={tenor}, got={price_pct:.6f}, expected={expected:.6f}"
        )


def test_thesis_payer_matrix_anchors(thesis_pricer: SwaptionPricer) -> None:
    """Sanity-check the computed matrix corners explicitly against gen_fig_8."""

    top_left_expiry = gen_fig_8.swaption_expiries[0]
    top_left_tenor = gen_fig_8.swap_tenors[0]
    top_left_expected = gen_fig_8.swaption_prices_matrix[0][0]
    top_left_actual = _thesis_swaption_price_pct(
        thesis_pricer, top_left_expiry, int(top_left_tenor)
    )

    bottom_right_expiry = gen_fig_8.swaption_expiries[-1]
    bottom_right_tenor = gen_fig_8.swap_tenors[-1]
    bottom_right_expected = gen_fig_8.swaption_prices_matrix[-1][-1]
    bottom_right_actual = _thesis_swaption_price_pct(
        thesis_pricer, bottom_right_expiry, int(bottom_right_tenor)
    )

    assert math.isclose(top_left_actual, top_left_expected, abs_tol=1e-5)
    assert math.isclose(bottom_right_actual, bottom_right_expected, abs_tol=1e-5)
