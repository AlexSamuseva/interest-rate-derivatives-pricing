import math

import numpy as np
import pandas as pd
import scipy.optimize as sp

# ==============================================================================
# 1. Data Ingestion (Modeled after Figure 24: Bootstrapping data)
# ==============================================================================
# In practice, you would load this directly from your Excel file:
# df_rates = pd.read_excel("../Black and Bootstrap.xlsm", sheet_name=1)
# For the sake of a reproducible script, here is a mocked subset of the data
# structure matching the columns in Figure 24.
data = {
    "Years": [
        0.0028,
        0.0056,
        0.0194,
        0.0833,
        0.1667,
        0.2500,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        7.0,
        10.0,
        12.0,
        15.0,
        20.0,
        30.0,
    ],
    "DF": [
        1.00000775,
        1.00001550,
        1.00008356,
        1.00031782,
        1.00056348,
        1.00072646,
        1.00391612,
        1.00545996,
        1.00521030,
        0.99857622,
        0.98630326,
        0.96943207,
        0.92617557,
        0.85477549,
        0.80855179,
        0.74263938,
        0.64695970,
        0.50524361,
    ],
    "Forward Rate": [
        -0.2828761,
        -0.27900108,
        -0.35001191,
        -0.33726244,
        -0.29465855,
        -0.19545629,
        -1.68473147,
        -0.28476947,
        0.28656318,
        0.88002047,
        1.51944714,
        1.69706180,
        2.37725052,
        2.70000717,
        2.74162785,
        2.79309318,
        2.71925320,
        2.34999707,
    ],
}
table_rates = pd.DataFrame(data)

# Normalize forward rates (divide by 100 as per original script)
table_rates["forwards"] = table_rates["Forward Rate"] / 100.0
table_rates["years"] = table_rates["Years"]
table_rates["discounts"] = table_rates["DF"]

# ==============================================================================
# 2. Hull-White Parameters & Matrix Setup
# ==============================================================================
# Inputs from the text
r_initial = 0.0001  # 0.01% as stated in the text (original code had 0.001)
sigma = 0.01  # 1%
a = 0.05

# Tenors and Expiries (matching Figure 8 columns and rows)
swap_tenors = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0])
swaption_expiries = np.array(
    [1 / 12, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0]
)

n_tenors = len(swap_tenors)
n_expiries = len(swaption_expiries)

# Output Matrices
swaption_prices_matrix = np.zeros((n_tenors, n_expiries))


# Interpolation helper to fetch discount factors and forward rates safely
def get_rate_data(target_year, df, col):
    # Simplistic exact match or nearest interpolation
    idx = (np.abs(df["years"] - target_year)).argmin()
    return df.iloc[idx][col]


# ==============================================================================
# 3. Jamshidian Decomposition & Pricing
# ==============================================================================

for i, tenor in enumerate(swap_tenors):
    for j, expiry in enumerate(swaption_expiries):
        swap_maturity = expiry + tenor

        # 1. Fetch relevant Zero-Coupon Bonds (Discount Factors) and Forward Rates
        p_t = get_rate_data(0, table_rates, "discounts")
        p_expiry = get_rate_data(expiry, table_rates, "discounts")
        p_maturity = get_rate_data(swap_maturity, table_rates, "discounts")
        fwd_rate_expiry = get_rate_data(expiry, table_rates, "forwards")

        # 2. Calculate Hull-White Analytical Zero Bond price B(t,T) and A(t,T) at Expiry
        funcB = (1.0 - math.exp(-a * (swap_maturity - expiry))) / a
        bond_matrix_div = p_maturity / p_expiry

        funcA = bond_matrix_div * math.exp(
            funcB * fwd_rate_expiry
            - (math.pow(sigma, 2) / (4 * a))
            * math.pow(funcB, 2)
            * (1.0 - math.exp(-2 * a * expiry))
        )

        # 3. Calculate Forward Swap Rate S
        # Annuity (sum of discounted cash flows for the fixed leg)
        annuity = 0.0
        # Assume annual payment frequency to simplify (as stated in the text)
        for k in range(1, int(tenor) + 1):
            p_k = get_rate_data(expiry + k, table_rates, "discounts")
            annuity += p_k

        forward_swap_rate = (p_expiry - p_maturity) / annuity if annuity != 0 else 0

        # Set Strike Rate 1 bp below forward swap rate (as per text: -0.0001)
        strike_rate = forward_swap_rate - 0.0001

        # 4. Define Cash Flows for Jamshidian (Fixed leg + Notional at maturity)
        def swap_value_at_r(
            r_star,
            tenor=tenor,
            expiry=expiry,
            p_expiry=p_expiry,
            fwd_rate_expiry=fwd_rate_expiry,
            strike_rate=strike_rate,
        ):
            cash_flow_sum = 0.0
            for k in range(1, int(tenor) + 1):
                t_k = expiry + k
                B_k = (1.0 - math.exp(-a * (t_k - expiry))) / a
                A_k = (
                    get_rate_data(t_k, table_rates, "discounts") / p_expiry
                ) * math.exp(
                    B_k * fwd_rate_expiry
                    - (math.pow(sigma, 2) / (4 * a))
                    * math.pow(B_k, 2)
                    * (1.0 - math.exp(-2 * a * expiry))
                )
                P_r = A_k * math.exp(-r_star * B_k)
                cash_flow_sum += strike_rate * P_r

                # Add notional repayment at maturity
                if k == int(tenor):
                    cash_flow_sum += 1.0 * P_r

            # We want the portfolio of bonds to equal 1 (Par)
            return cash_flow_sum - 1.0

        # 5. Solve for r* using Newton-Raphson
        try:
            r_star = sp.newton(swap_value_at_r, x0=forward_swap_rate, maxiter=1000)
        except RuntimeError:
            r_star = forward_swap_rate  # Fallback if convergence fails

        # 6. Calculate Option Prices on Zero Coupon Bonds summing to the Swaption Price
        swaption_price = 0.0
        for k in range(1, int(tenor) + 1):
            t_k = expiry + k

            # Strike for the individual zero-coupon bond option (K_i = P(expiry, t_k; r_star))
            B_k = (1.0 - math.exp(-a * (t_k - expiry))) / a
            A_k = (get_rate_data(t_k, table_rates, "discounts") / p_expiry) * math.exp(
                B_k * fwd_rate_expiry
                - (math.pow(sigma, 2) / (4 * a))
                * math.pow(B_k, 2)
                * (1.0 - math.exp(-2 * a * expiry))
            )
            K_i = A_k * math.exp(-r_star * B_k)

            # Black-like analytical formula for ZCB option under Hull-White
            sigma_p = (
                (sigma / a)
                * (1.0 - math.exp(-a * (t_k - expiry)))
                * math.sqrt((1.0 - math.exp(-2 * a * expiry)) / (2 * a))
            )

            # Since payer swaption -> Put options on zero coupon bonds
            import scipy.stats as si

            d1 = (
                math.log(
                    get_rate_data(t_k, table_rates, "discounts") / (p_expiry * K_i)
                )
                + 0.5 * sigma_p**2
            ) / sigma_p
            d2 = d1 - sigma_p

            put_price = K_i * p_expiry * si.norm.cdf(-d2) - get_rate_data(
                t_k, table_rates, "discounts"
            ) * si.norm.cdf(-d1)

            cash_flow = strike_rate if k < int(tenor) else (1.0 + strike_rate)
            swaption_price += cash_flow * put_price

        # Store as percentage to match Figure 8
        swaption_prices_matrix[i, j] = swaption_price * 100.0

# Print results styled like the target matrix (Figure 8)
output_df = pd.DataFrame(
    swaption_prices_matrix, index=swap_tenors, columns=np.round(swaption_expiries, 4)
)
print("Swaption Payer Matrix (%):")
print(output_df)
