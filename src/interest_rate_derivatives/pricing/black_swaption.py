"""
Black's (Bachelier) ATM Swaption Pricing Formula.

Converts market-quoted normal (basis-point) implied volatilities into
swaption prices per unit notional.  This is the market-standard model
for USD ATM swaptions post-LIBOR transition.

Normal (Bachelier) model
------------------------
Under the normal model the swap rate F follows arithmetic Brownian motion:

    dF = sigma_N dW

The ATM payer swaption price (F = K) simplifies to:

    V = A * sigma_N * sqrt(T) / sqrt(2 * pi)

where:
    A       : annuity = sum_i  dcf_i * P(0, t_i)
    sigma_N : normal vol in decimal (e.g. 0.0100 for 100 bps)
    T       : option expiry in years

This is exact for ATM and an excellent approximation within ±50 bps.

References
----------
Brigo, D., & Mercurio, F. (2006). Interest Rate Models - Theory and
    Practice (2nd ed.). Springer Finance. Chapter 10.
"""

from __future__ import annotations

import math


def black_normal_atm_price(
    annuity: float,
    par_rate: float,
    option_expiry: float,
    normal_vol: float,
) -> float:
    """Price an ATM payer swaption under the normal (Bachelier) model.

    Parameters
    ----------
    annuity : float
        Swap annuity A = sum_i dcf_i * P(0, t_i), computed from the
        discount curve over the swap's payment schedule.
    par_rate : float
        Par swap rate (decimal).  Used as the ATM strike.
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
