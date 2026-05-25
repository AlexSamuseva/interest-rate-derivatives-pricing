"""
Tests for the Hull-White model, swaption pricer, and Monte Carlo validator.

All tests use a flat discount curve (FlatCurve) so that expected values
can be computed analytically by hand or from closed-form formulas.
This isolates model math from curve construction.

References
----------
Hull, J., & White, A. (1990). Pricing interest-rate derivative securities.
    The Review of Financial Studies, 3(4), 573-592.
Brigo, D., & Mercurio, F. (2006). Interest Rate Models — Theory and
    Practice (2nd ed.). Springer Finance. Chapter 3.
Jamshidian, F. (1989). An exact bond option formula.
    The Journal of Finance, 44(1), 205-209.
"""

from __future__ import annotations

import math

import pytest

from interest_rate_derivatives.models.hull_white import HullWhiteModel
from interest_rate_derivatives.pricing.calibration_basket import build_atm_basket
from interest_rate_derivatives.pricing.monte_carlo import MonteCarloPricer
from interest_rate_derivatives.pricing.swaption import SwaptionPricer
from interest_rate_derivatives.utils.curves import (
    FlatCurve,
    generate_payment_schedule,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

FLAT_RATE = 0.05  # 5% flat curve used throughout
A = 0.1  # Hull-White mean reversion speed
SIGMA = 0.01  # Hull-White volatility


@pytest.fixture
def flat_curve():
    return FlatCurve(FLAT_RATE)


@pytest.fixture
def hw_model(flat_curve):
    return HullWhiteModel(a=A, sigma=SIGMA, discount_factor=flat_curve)


@pytest.fixture
def pricer(hw_model):
    return SwaptionPricer(hw_model)


@pytest.fixture
def schedule():
    """1Y expiry into 5Y swap, semi-annual payments."""
    dates, dcfs = generate_payment_schedule(1.0, 6.0, frequency=2)
    return dates, dcfs


# ---------------------------------------------------------------------------
# 1. FlatCurve — basic properties
# ---------------------------------------------------------------------------


class TestFlatCurve:
    def test_discount_factor_at_zero(self, flat_curve):
        """P(0, 0) must equal 1."""
        assert abs(flat_curve(0.0) - 1.0) < 1e-12

    def test_discount_factor_formula(self, flat_curve):
        """P(0, T) = exp(-r * T) for several maturities."""
        for T in [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]:
            expected = math.exp(-FLAT_RATE * T)
            assert abs(flat_curve(T) - expected) < 1e-12, f"Failed at T={T}"

    def test_forward_rate_is_flat(self, flat_curve):
        """Instantaneous forward rate equals the flat rate everywhere."""
        for T in [0.01, 1.0, 5.0, 10.0]:
            assert abs(flat_curve.instantaneous_forward_rate(T) - FLAT_RATE) < 1e-12

    def test_zero_rate_is_flat(self, flat_curve):
        """Zero rate equals the flat rate everywhere."""
        for T in [0.01, 1.0, 5.0, 10.0]:
            assert abs(flat_curve.zero_rate(T) - FLAT_RATE) < 1e-12

    def test_negative_rate_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            FlatCurve(-0.01)


# ---------------------------------------------------------------------------
# 2. HullWhiteModel — B(t, T)
# ---------------------------------------------------------------------------


class TestHullWhiteB:
    def test_B_formula(self, hw_model):
        """B(t, T) = (1 - exp(-a*(T-t))) / a."""
        for tau in [0.5, 1.0, 2.0, 5.0, 10.0]:
            expected = (1.0 - math.exp(-A * tau)) / A
            assert abs(hw_model.B(0.0, tau) - expected) < 1e-12, f"Failed at tau={tau}"

    def test_B_zero_when_t_equals_T(self, hw_model):
        """B(t, t) = 0 for any t."""
        for t in [0.0, 1.0, 5.0]:
            assert abs(hw_model.B(t, t)) < 1e-12

    def test_B_positive(self, hw_model):
        """B(t, T) > 0 when T > t."""
        assert hw_model.B(0.0, 5.0) > 0

    def test_B_capped_by_mean_reversion(self, hw_model):
        """B(t, T) <= 1/a for all T — mean reversion limits duration."""
        for tau in [1.0, 5.0, 10.0, 100.0]:
            assert hw_model.B(0.0, tau) <= 1.0 / A + 1e-12

    def test_invalid_params_raise(self):
        curve = FlatCurve(0.05)
        with pytest.raises(ValueError, match="Mean reversion speed"):
            HullWhiteModel(a=0.0, sigma=0.01, discount_factor=curve)
        with pytest.raises(ValueError, match="Volatility"):
            HullWhiteModel(a=0.1, sigma=0.0, discount_factor=curve)


# ---------------------------------------------------------------------------
# 3. HullWhiteModel — ZCB price fits the initial curve exactly
# ---------------------------------------------------------------------------


class TestZCBPrice:
    def test_zcb_fits_initial_curve_at_t0(self, hw_model, flat_curve):
        """
        P(0, T; r0) must equal the market curve P(0, T) exactly.

        At t=0 the convexity correction is zero (it has a factor of
        1 - exp(-2a*0) = 0). With r0 = f(0,0) = flat_rate, the
        affine formula collapses to exp(-flat_rate * T).

        This is the fundamental test that the model is calibrated to
        the initial term structure.
        """
        r0 = FLAT_RATE  # f(0,0) = flat rate under a flat curve
        for T in [1.0, 2.0, 5.0, 10.0, 30.0]:
            model_price = hw_model.zcb_price(0.0, T, r0)
            market_price = flat_curve(T)
            assert abs(model_price - market_price) < 1e-8, (
                f"ZCB fit failed at T={T}: model={model_price:.8f}, "
                f"market={market_price:.8f}"
            )

    def test_zcb_between_zero_and_one(self, hw_model):
        """ZCB price must be in (0, 1) for positive rates."""
        for T in [1.0, 5.0, 10.0]:
            p = hw_model.zcb_price(0.0, T, FLAT_RATE)
            assert 0.0 < p < 1.0

    def test_zcb_decreasing_in_maturity(self, hw_model):
        """Longer-maturity ZCBs are cheaper (higher rates = more discounting)."""
        prices = [hw_model.zcb_price(0.0, T, FLAT_RATE) for T in [1.0, 2.0, 5.0, 10.0]]
        assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    def test_zcb_decreasing_in_short_rate(self, hw_model):
        """Higher short rate → lower ZCB price."""
        p_low = hw_model.zcb_price(0.0, 5.0, r_t=0.02)
        p_high = hw_model.zcb_price(0.0, 5.0, r_t=0.08)
        assert p_low > p_high


# ---------------------------------------------------------------------------
# 4. HullWhiteModel — ZCB option put-call parity
# ---------------------------------------------------------------------------


class TestZCBOption:
    def test_call_put_parity(self, hw_model, flat_curve):
        """
        Put-call parity for ZCB options:
            call - put = P(0, T_mat) - K * P(0, T_exp)

        This is an exact relationship that must hold to machine precision.
        """
        T_exp = 1.0
        T_mat = 5.0
        K = 0.80

        call = hw_model.zcb_option_price(T_exp, T_mat, K, is_call=True)
        put = hw_model.zcb_option_price(T_exp, T_mat, K, is_call=False)
        expected = flat_curve(T_mat) - K * flat_curve(T_exp)

        assert abs((call - put) - expected) < 1e-8

    def test_call_price_positive(self, hw_model):
        """Option prices must be non-negative."""
        call = hw_model.zcb_option_price(1.0, 5.0, 0.80, is_call=True)
        put = hw_model.zcb_option_price(1.0, 5.0, 0.80, is_call=False)
        assert call >= 0.0
        assert put >= 0.0

    def test_deep_itm_call_approaches_intrinsic(self, hw_model, flat_curve):
        """
        A deep in-the-money call (very low strike) approaches intrinsic:
            P(0, T_mat) - K * P(0, T_exp)
        """
        T_exp, T_mat, K = 1.0, 5.0, 0.01  # very low strike
        call = hw_model.zcb_option_price(T_exp, T_mat, K, is_call=True)
        intrinsic = flat_curve(T_mat) - K * flat_curve(T_exp)
        assert abs(call - intrinsic) < 1e-4

    def test_option_increases_with_sigma(self, flat_curve):
        """Higher volatility → more expensive options."""
        model_low = HullWhiteModel(a=A, sigma=0.005, discount_factor=flat_curve)
        model_high = HullWhiteModel(a=A, sigma=0.030, discount_factor=flat_curve)
        price_low = model_low.zcb_option_price(1.0, 5.0, 0.80, is_call=False)
        price_high = model_high.zcb_option_price(1.0, 5.0, 0.80, is_call=False)
        assert price_high > price_low


# ---------------------------------------------------------------------------
# 5. generate_payment_schedule
# ---------------------------------------------------------------------------


class TestPaymentSchedule:
    def test_semi_annual_count(self):
        """1Y into 5Y semi-annual → 10 payment dates."""
        dates, dcfs = generate_payment_schedule(1.0, 6.0, frequency=2)
        assert len(dates) == 10
        assert len(dcfs) == 10

    def test_annual_count(self):
        """0Y into 5Y annual → 5 payment dates."""
        dates, _dcfs = generate_payment_schedule(0.0, 5.0, frequency=1)
        assert len(dates) == 5

    def test_quarterly_count(self):
        """1Y into 3Y quarterly → 8 payment dates."""
        dates, _dcfs = generate_payment_schedule(1.0, 3.0, frequency=4)
        assert len(dates) == 8

    def test_dcf_sum_equals_tenor(self):
        """Sum of day count fractions equals swap tenor."""
        start, end = 1.0, 6.0
        _, dcfs = generate_payment_schedule(start, end, frequency=2)
        assert abs(sum(dcfs) - (end - start)) < 1e-10

    def test_first_date_correct(self):
        """First payment date = swap_start + 1/frequency."""
        dates, _ = generate_payment_schedule(1.0, 6.0, frequency=2)
        assert abs(dates[0] - 1.5) < 1e-10

    def test_last_date_equals_swap_end(self):
        """Last payment date equals swap end."""
        dates, _ = generate_payment_schedule(1.0, 6.0, frequency=2)
        assert abs(dates[-1] - 6.0) < 1e-10

    def test_invalid_dates_raise(self):
        with pytest.raises(ValueError, match="swap_end must be greater"):
            generate_payment_schedule(5.0, 1.0, frequency=2)


# ---------------------------------------------------------------------------
# 6. SwaptionPricer — par swap rate
# ---------------------------------------------------------------------------


class TestParSwapRate:
    def test_par_rate_close_to_flat_rate(self, pricer, schedule):
        """
        Under a flat 5% curve the par swap rate must be close to 5%.

        The par rate is exact for a continuous swap and approaches the
        flat rate as payment frequency increases.
        """
        dates, dcfs = schedule
        par = pricer.par_swap_rate(1.0, dates, dcfs)
        assert abs(par - FLAT_RATE) < 0.005  # within 50bps

    def test_par_rate_positive(self, pricer, schedule):
        dates, dcfs = schedule
        assert pricer.par_swap_rate(1.0, dates, dcfs) > 0

    def test_par_rate_rises_with_flat_rate(self):
        """Higher flat rate → higher par swap rate."""
        dates, dcfs = generate_payment_schedule(1.0, 6.0, frequency=2)
        rates = []
        for r in [0.02, 0.05, 0.08]:
            model = HullWhiteModel(a=A, sigma=SIGMA, discount_factor=FlatCurve(r))
            p = SwaptionPricer(model)
            rates.append(p.par_swap_rate(1.0, dates, dcfs))
        assert rates[0] < rates[1] < rates[2]


# ---------------------------------------------------------------------------
# 7. SwaptionPricer — ATM parity and basic sanity
# ---------------------------------------------------------------------------


class TestSwaptionPricer:
    def test_atm_payer_price_positive(self, pricer, schedule):
        """ATM payer swaption price must be strictly positive."""
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        result = pricer.price(1.0, dates, dcfs, k, is_payer=True)
        assert result["price"] > 0.0

    def test_atm_receiver_price_positive(self, pricer, schedule):
        """ATM receiver swaption price must be strictly positive."""
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        result = pricer.price(1.0, dates, dcfs, k, is_payer=False)
        assert result["price"] > 0.0

    def test_atm_payer_equals_receiver(self, pricer, schedule):
        """
        ATM payer price = ATM receiver price.

        By put-call parity, payer - receiver = P(T0) - P(Tn) - K * annuity.
        At ATM K = S (par rate), the RHS is zero by definition.
        """
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        payer = pricer.price(1.0, dates, dcfs, k, is_payer=True)["price"]
        receiver = pricer.price(1.0, dates, dcfs, k, is_payer=False)["price"]
        assert abs(payer - receiver) < 1e-8

    def test_payer_receiver_parity_off_atm(self, pricer, schedule):
        """
        General put-call parity:
            payer - receiver = P(T0) - P(Tn) - K * annuity
        """
        dates, dcfs = schedule
        K = 0.04  # off-market strike
        T0 = 1.0

        payer = pricer.price(T0, dates, dcfs, K, is_payer=True)["price"]
        receiver = pricer.price(T0, dates, dcfs, K, is_payer=False)["price"]

        disc = pricer.model.discount_factor
        swap_value = (
            float(disc(T0))
            - float(disc(dates[-1]))
            - K * pricer.annuity_factor(dates, dcfs)
        )

        assert abs((payer - receiver) - swap_value) < 1e-8

    def test_notional_scales_price(self, pricer, schedule):
        """Price scales linearly with notional."""
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        p1 = pricer.price(1.0, dates, dcfs, k, notional=1.0)["price"]
        p1m = pricer.price(1.0, dates, dcfs, k, notional=1_000_000.0)["price"]
        assert abs(p1m - 1_000_000.0 * p1) < 1e-6

    def test_price_increases_with_sigma(self, flat_curve, schedule):
        """Higher volatility → more expensive swaption."""
        dates, dcfs = schedule
        prices = []
        for sig in [0.005, 0.01, 0.02]:
            model = HullWhiteModel(a=A, sigma=sig, discount_factor=flat_curve)
            p = SwaptionPricer(model)
            k = p.par_swap_rate(1.0, dates, dcfs)
            prices.append(p.price(1.0, dates, dcfs, k)["price"])
        assert prices[0] < prices[1] < prices[2]

    def test_result_keys(self, pricer, schedule):
        """price() result dict contains all expected keys."""
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        result = pricer.price(1.0, dates, dcfs, k)
        expected_keys = {
            "price",
            "par_swap_rate",
            "critical_rate",
            "zcb_strikes",
            "coupons",
            "component_prices",
            "option_type",
            "notional",
            "strike_rate",
            "option_expiry",
            "annuity",
        }
        assert expected_keys.issubset(result.keys())


# ---------------------------------------------------------------------------
# 8. MonteCarloPricer — convergence to analytical price
# ---------------------------------------------------------------------------


class TestMonteCarloPricer:
    def test_mc_converges_to_analytical(self, hw_model, pricer, schedule):
        """
        MC price must lie within 3 standard errors of the analytical price.

        This is the core numerical validation: the Monte Carlo simulation
        under the T0-forward measure should reproduce Jamshidian's formula.
        Uses 50,000 paths and seed=42 for reproducibility.
        """
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)

        analytical = pricer.price(1.0, dates, dcfs, k)["price"]

        mc = MonteCarloPricer(hw_model, n_paths=50_000, seed=42)
        mc_result = mc.price(1.0, dates, dcfs, k, r0=FLAT_RATE)

        mc_price = mc_result["price"]
        std_error = mc_result["std_error"]

        assert abs(mc_price - analytical) < 3.0 * std_error, (
            f"MC price {mc_price:.6f} is more than 3 std errors from "
            f"analytical {analytical:.6f} (std_error={std_error:.6f})"
        )

    def test_mc_price_positive(self, hw_model, pricer, schedule):
        """MC price must be positive for an ATM swaption."""
        dates, dcfs = schedule
        k = pricer.par_swap_rate(1.0, dates, dcfs)
        mc = MonteCarloPricer(hw_model, n_paths=10_000, seed=42)
        result = mc.price(1.0, dates, dcfs, k, r0=FLAT_RATE)
        assert result["price"] > 0.0

    def test_mc_result_keys(self, hw_model, schedule):
        """price() result dict contains all expected keys."""
        dates, dcfs = schedule
        mc = MonteCarloPricer(hw_model, n_paths=1_000, seed=42)
        result = mc.price(1.0, dates, dcfs, 0.05, r0=FLAT_RATE)
        assert {"price", "std_error", "confidence_interval", "n_paths"}.issubset(
            result.keys()
        )

    def test_mc_ci_contains_price(self, hw_model, schedule):
        """95% confidence interval must contain the MC price estimate."""
        dates, dcfs = schedule
        mc = MonteCarloPricer(hw_model, n_paths=10_000, seed=42)
        result = mc.price(1.0, dates, dcfs, 0.05, r0=FLAT_RATE)
        lo, hi = result["confidence_interval"]
        assert lo < result["price"] < hi

    def test_mc_reproducible_with_seed(self, hw_model, schedule):
        """Same seed must produce identical prices."""
        dates, dcfs = schedule
        mc1 = MonteCarloPricer(hw_model, n_paths=5_000, seed=99)
        mc2 = MonteCarloPricer(hw_model, n_paths=5_000, seed=99)
        r1 = mc1.price(1.0, dates, dcfs, 0.05, r0=FLAT_RATE)["price"]
        r2 = mc2.price(1.0, dates, dcfs, 0.05, r0=FLAT_RATE)["price"]
        assert r1 == r2


# ---------------------------------------------------------------------------
# 9. Calibration basket
# ---------------------------------------------------------------------------


class TestCalibrationBasket:
    def test_default_basket_size(self, flat_curve):
        """Default ATM basket should have 14 instruments."""
        basket = build_atm_basket(flat_curve)
        assert len(basket) == 14

    def test_basket_labels_format(self, flat_curve):
        """Each instrument label should follow the 'ExYxTy' format."""
        basket = build_atm_basket(flat_curve)
        for inst in basket:
            assert "Yx" in inst.label, f"Unexpected label format: {inst.label}"

    def test_basket_prices_positive(self, flat_curve):
        """All market prices in the basket must be positive."""
        basket = build_atm_basket(flat_curve)
        for inst in basket:
            assert inst.market_price > 0.0, (
                f"Non-positive price for {inst.label}: {inst.market_price}"
            )

    def test_basket_strike_rates_positive(self, flat_curve):
        """All ATM strike rates (par rates) must be positive."""
        basket = build_atm_basket(flat_curve)
        for inst in basket:
            assert inst.strike_rate > 0.0

    def test_basket_frequency(self, flat_curve):
        """Custom frequency is passed through correctly."""
        basket_semi = build_atm_basket(flat_curve, frequency=2)
        basket_annual = build_atm_basket(flat_curve, frequency=1)
        assert len(basket_semi) == len(basket_annual)
