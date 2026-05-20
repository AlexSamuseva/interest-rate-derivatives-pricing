"""
Standard ATM Swaption Calibration Basket (Brigo-Mercurio approach).

Builds a calibration basket following Brigo & Mercurio (2006), Chapter 10:
a grid of at-the-money swaptions whose market prices are derived from
normal (Bachelier) implied volatilities.

Black's Normal (Bachelier) Formula
-----------------------------------
Under the normal model the swap rate F follows arithmetic Brownian motion:

    dF = sigma_N dW

The ATM payer swaption price (F = K) simplifies to:

    V = A * sigma_N * sqrt(T) / sqrt(2 * pi)

where:
    A       : annuity = sum_i  dcf_i * P(0, t_i)
    sigma_N : normal vol in decimal (e.g. 0.0100 for 100 bps)
    T       : option expiry in years

Volatility Surface
------------------
Default normal vols (bps) are representative of USD ATM swaption markets
in 2024-2026, consistent with levels reported in rates research.
They can be overridden by passing a custom ``vol_surface`` dict.

References
----------
Brigo, D., & Mercurio, F. (2006). Interest Rate Models - Theory and
    Practice (2nd ed.). Springer Finance. Chapter 10.
Hull, J., & White, A. (1990). Pricing interest-rate derivative securities.
    The Review of Financial Studies, 3(4), 573-592.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from interest_rate_derivatives.pricing.calibration import CalibrationInstrument
from interest_rate_derivatives.utils.curves import generate_payment_schedule

if TYPE_CHECKING:
    from collections.abc import Callable


# ---------------------------------------------------------------------------
# Black's normal (Bachelier) ATM swaption formula
# ---------------------------------------------------------------------------


def black_normal_atm_price(
    annuity: float,
    par_rate: float,  # noqa: ARG001 — unused at ATM (F=K cancels)  # pylint: disable=unused-argument
    option_expiry: float,
    normal_vol: float,
) -> float:
    """Price an ATM payer swaption under the normal (Bachelier) model.

    Parameters
    ----------
    annuity : float
        Swap annuity A = sum_i dcf_i * P(0, t_i).
    par_rate : float
        Par swap rate (decimal). Used as the ATM strike.
    option_expiry : float
        Swaption expiry in years.
    normal_vol : float
        Normal (Bachelier) implied volatility in decimal.
        Example: pass 0.0100 for 100 bps.

    Returns
    -------
    float
        Swaption price per unit notional.

    Examples
    --------
    >>> round(black_normal_atm_price(4.0, 0.05, 1.0, 0.010), 6)
    0.015958
    """
    if option_expiry <= 0 or normal_vol <= 0 or annuity <= 0:
        return 0.0
    return annuity * normal_vol * math.sqrt(option_expiry) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Default vol surface: normal (Bachelier) vols in basis points
# Rows = option expiry, columns = swap tenor
# Illustrative values chosen to produce economically plausible ATM swaption
# prices. The exact levels do not affect the validity of the calibration
# methodology — they determine only the magnitude of the target prices.
# ---------------------------------------------------------------------------

_DEFAULT_VOLS_BPS: dict[tuple[float, float], float] = {
    # (expiry, tenor): normal vol in bps
    (1.0, 1.0): 95.0,
    (1.0, 2.0): 90.0,
    (1.0, 5.0): 85.0,
    (1.0, 10.0): 80.0,
    (2.0, 1.0): 90.0,
    (2.0, 2.0): 87.0,
    (2.0, 5.0): 82.0,
    (2.0, 10.0): 76.0,
    (5.0, 1.0): 85.0,
    (5.0, 2.0): 82.0,
    (5.0, 5.0): 76.0,
    (5.0, 10.0): 70.0,
    (10.0, 5.0): 68.0,
    (10.0, 10.0): 62.0,
}


def build_atm_basket(
    discount_curve: Callable[[float], float],
    vol_surface: dict[tuple[float, float], float] | None = None,
    frequency: int = 2,
) -> list[CalibrationInstrument]:
    """Build a standard ATM swaption calibration basket.

    Computes par swap rates from the discount curve, prices ATM swaptions
    using Black's normal formula, and returns a list of CalibrationInstrument
    instances ready for use with HullWhiteCalibrator.

    Parameters
    ----------
    discount_curve : callable
        Market discount curve P(0, T).
    vol_surface : dict, optional
        Custom normal vol surface as ``{(expiry, tenor): vol_in_bps}``.
        If None, the default USD surface is used.
    frequency : int
        Fixed leg payment frequency. Default 2 (semi-annual).

    Returns
    -------
    list[CalibrationInstrument]
        ATM calibration instruments with market prices derived from
        Black's normal formula.

    Examples
    --------
    >>> from interest_rate_derivatives.utils.curves import FlatCurve
    >>> basket = build_atm_basket(FlatCurve(0.05))
    >>> len(basket)
    14
    >>> basket[0].label
    '1.0Yx1.0Y'
    """
    vols = vol_surface if vol_surface is not None else _DEFAULT_VOLS_BPS
    instruments: list[CalibrationInstrument] = []

    for (expiry, tenor), vol_bps in vols.items():
        try:
            payment_dates, dcfs = generate_payment_schedule(
                swap_start=expiry,
                swap_end=expiry + tenor,
                frequency=frequency,
            )
            p_start = discount_curve(expiry)
            p_end = discount_curve(payment_dates[-1])
            annuity = sum(
                dcf * discount_curve(t)
                for t, dcf in zip(payment_dates, dcfs, strict=False)
            )
            par_rate = (p_start - p_end) / annuity

            market_price = black_normal_atm_price(
                annuity=annuity,
                par_rate=par_rate,
                option_expiry=expiry,
                normal_vol=vol_bps / 10_000.0,
            )

            instruments.append(
                CalibrationInstrument(
                    option_expiry=expiry,
                    swap_tenor=tenor,
                    swap_start=expiry,
                    strike_rate=par_rate,
                    market_price=market_price,
                    frequency=frequency,
                    weight=1.0,
                    label=f"{expiry:.1f}Yx{tenor:.1f}Y",
                )
            )
        except Exception:  # noqa: BLE001, PERF203  # pylint: disable=broad-exception-caught
            continue

    return instruments
