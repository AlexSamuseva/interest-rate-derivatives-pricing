"""
Standard ATM Swaption Calibration Basket.

Builds a calibration basket following the approach of Brigo & Mercurio (2006),
Chapter 10: a grid of at-the-money swaptions whose market prices are derived
from normal (Bachelier) implied volatilities.

The basket uses:
    - A user-supplied discount curve P(0, T) for par rate and annuity computation
    - Representative USD ATM normal volatilities (documented below)
    - Black's normal formula to convert vols to swaption prices

This is the standard academic approach when a live vol surface is unavailable.

Volatility surface
------------------
Default normal vols (bps) are representative of USD ATM swaption markets
in 2024-2026, consistent with levels reported in rates research.  They can
be overridden by passing a custom ``vol_surface`` dict.

References
----------
Brigo, D., & Mercurio, F. (2006). Interest Rate Models - Theory and
    Practice (2nd ed.). Springer Finance. Chapter 10.
Hull, J., & White, A. (1990). Pricing interest-rate derivative securities.
    The Review of Financial Studies, 3(4), 573-592.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from interest_rate_derivatives.pricing.black_swaption import black_normal_atm_price
from interest_rate_derivatives.pricing.calibration import CalibrationInstrument
from interest_rate_derivatives.utils.curves import generate_payment_schedule

if TYPE_CHECKING:
    from collections.abc import Callable


# ---------------------------------------------------------------------------
# Default vol surface: normal (Bachelier) vols in basis points
# Rows = option expiry, columns = swap tenor
# Representative of USD ATM swaption markets 2024-2026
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
        Market discount curve P(0, T).  Accepts a float (maturity in years)
        and returns the discount factor.
    vol_surface : dict, optional
        Custom normal vol surface as ``{(expiry, tenor): vol_in_bps}``.
        If None, the default USD surface is used.
    frequency : int
        Fixed leg payment frequency.  Default 2 (semi-annual).

    Returns
    -------
    list[CalibrationInstrument]
        ATM calibration instruments with market prices derived from
        the provided vol surface.

    Examples
    --------
    >>> from interest_rate_derivatives.utils.curves import FlatCurve
    >>> curve = FlatCurve(0.05)
    >>> basket = build_atm_basket(curve)
    >>> len(basket)
    14
    >>> basket[0].label
    '1.0Yx1.0Y'
    """
    vols = vol_surface if vol_surface is not None else _DEFAULT_VOLS_BPS
    instruments: list[CalibrationInstrument] = []

    for (expiry, tenor), vol_bps in vols.items():
        try:
            swap_end = expiry + tenor
            payment_dates, dcfs = generate_payment_schedule(
                swap_start=expiry,
                swap_end=swap_end,
                frequency=frequency,
            )

            # Par swap rate from discount curve
            p_start = discount_curve(expiry)
            p_end = discount_curve(payment_dates[-1])
            annuity = sum(
                dcf * discount_curve(t)
                for t, dcf in zip(payment_dates, dcfs)
            )
            par_rate = (p_start - p_end) / annuity

            # ATM price from Black's normal formula
            normal_vol = vol_bps / 10_000.0
            market_price = black_normal_atm_price(
                annuity=annuity,
                par_rate=par_rate,
                option_expiry=expiry,
                normal_vol=normal_vol,
            )

            label = f"{expiry:.1f}Yx{tenor:.1f}Y"
            instruments.append(
                CalibrationInstrument(
                    option_expiry=expiry,
                    swap_tenor=tenor,
                    swap_start=expiry,
                    strike_rate=par_rate,
                    market_price=market_price,
                    frequency=frequency,
                    weight=1.0,
                    label=label,
                )
            )

        except Exception:  # noqa: BLE001
            continue

    return instruments
