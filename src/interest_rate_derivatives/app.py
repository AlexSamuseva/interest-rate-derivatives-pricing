"""Streamlit dashboard for displaying interest rate yield curves from FRED."""

import datetime
import io
from typing import cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from interest_rate_derivatives.market_data import MarketDataClient
from interest_rate_derivatives.models.hull_white import HullWhiteModel
from interest_rate_derivatives.pricing.calibration import HullWhiteCalibrator
from interest_rate_derivatives.pricing.calibration_basket import build_atm_basket
from interest_rate_derivatives.pricing.monte_carlo import MonteCarloPricer
from interest_rate_derivatives.pricing.swaption import SwaptionPricer
from interest_rate_derivatives.utils.curves import (
    DiscountCurve,
    NSSCurve,
    bootstrap_zero_rates,
    generate_payment_schedule,
)

# Page configuration
st.set_page_config(
    page_title="Interest Rate Yield Curve",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Title and description
st.title("📈 Interest Rate Yield Curve Dashboard")
st.markdown(
    "Real-time treasury yield curve data fetched from **FRED** (Federal Reserve Economic Data)"
)

# Sidebar controls
st.sidebar.header("Configuration")

_provider = st.sidebar.selectbox(
    "Data Provider",
    options=["fred"],
    help="Select the data provider for interest rate data",
)

# API Key input
st.sidebar.subheader("FRED API Key")
api_key_input = st.sidebar.text_input(
    "Enter your FRED API Key (optional)",
    type="password",
    help="Get a free API key at https://fred.stlouisfed.org/user/register. Leave blank to use .env file or placeholder data.",
)

date_input = st.sidebar.date_input(
    "Select Date",
    value=datetime.datetime.now(tz=datetime.timezone.utc).date(),
    help="Choose the date for which to fetch the yield curve",
)

# Fetch data button
if st.sidebar.button("🔄 Fetch Data", use_container_width=True):
    st.session_state.fetch_requested = True

# Display API key status
if api_key_input:
    st.sidebar.success("✓ API key configured (via UI)")
else:
    st.sidebar.info("i️ Using .env file or placeholder data")


# Fetch data
@st.cache_data(ttl=3600)
def get_yield_curve(
    provider: str, date: str, api_key: str | None = None
) -> dict[str, object]:
    """Fetch yield curve data with caching.

    Args:
        provider: Data provider name (e.g., "fred")
        date: Date string in ISO format
        api_key: Optional API key for the provider

    Returns:
        Dictionary with yield curve data
    """
    client = MarketDataClient(provider=provider, api_key=api_key)
    date_param = (
        date
        if date != datetime.datetime.now(tz=datetime.timezone.utc).date().isoformat()
        else None
    )
    return client.get_term_structure(date=date_param)


# Helper cached builders
@st.cache_data(ttl=3600)
def build_discount_curve_from_fred(
    provider: str, date: str, api_key: str | None = None
):
    curve_df = cast("pd.DataFrame", get_yield_curve(provider, date, api_key=api_key))
    mats = cast("list[float]", curve_df["Maturity"].tolist())
    par_yields = cast("list[float]", curve_df["Rate"].tolist())
    boot_zero_rates = bootstrap_zero_rates(mats, par_yields)
    discount_curve = DiscountCurve(mats, boot_zero_rates)
    nss_curve = NSSCurve(mats, boot_zero_rates)
    return {
        "pillars": curve_df,
        "zero_rates": boot_zero_rates,
        "discount_curve": discount_curve,
        "nss_curve": nss_curve,
    }


def estimate_initial_short_rate(
    discount_curve: DiscountCurve, dt: float = 1e-4
) -> float:
    """Estimate r(0) from the local slope of the discount curve near 0."""
    p0 = float(discount_curve(0.0))
    p_dt = float(discount_curve(dt))
    if p0 <= 0.0 or p_dt <= 0.0:
        msg = "Discount factors must be positive to estimate initial short rate."
        raise ValueError(msg)
    return float(-np.log(p_dt / p0) / dt)


# Multi-tab content: viewer, construction, pricer, calibration, monte-carlo
tabs = st.tabs(
    [
        "Curve Viewer",
        "Curve Construction",
        "Swaption Pricer",
        "Calibration",
        "Monte Carlo",
    ]
)

# Shared inputs
date_str = date_input.isoformat()
api_key_param = api_key_input or None

# Tab 1 — Curve Viewer (quick refresh)
with tabs[0]:
    if st.button("Refresh Curve"):
        with st.spinner("Fetching data from FRED..."):
            try:
                curve_data = cast(
                    "pd.DataFrame",
                    get_yield_curve(_provider, date_str, api_key=api_key_param),
                )
                col1, col2 = st.columns([3, 1])
                with col1:
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=curve_data["Maturity"],
                            y=curve_data["Rate"] * 100,
                            mode="lines+markers",
                            name="Yield Curve",
                        )
                    )
                    fig.update_layout(
                        title=f"Treasury Yield Curve - {date_input.strftime('%B %d, %Y')}"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.subheader("Curve Statistics")
                    st.metric(
                        "Shortest Maturity Yield",
                        f"{curve_data['Rate'].min() * 100:.3f}%",
                    )
                    st.metric(
                        "Longest Maturity Yield",
                        f"{curve_data['Rate'].max() * 100:.3f}%",
                    )
                    rate_diff = (
                        curve_data["Rate"].max() - curve_data["Rate"].min()
                    ) * 100
                    st.metric("Curve Slope (30Y - 3M)", f"{rate_diff:.3f}%")

                st.subheader("Detailed Data")
                display_df = curve_data.copy()
                display_df["Rate"] = (display_df["Rate"] * 100).round(3).astype(
                    str
                ) + "%"
                display_df["Maturity"] = (
                    display_df["Maturity"].round(2).astype(str) + " years"
                )
                st.dataframe(display_df, use_container_width=True)

            except (AttributeError, KeyError, TypeError, ValueError) as e:
                st.error(f"❌ Error fetching data: {e!s}")

# Tab 2 — Curve Construction
with tabs[1]:
    st.header("Curve Construction & Diagnostics")
    if st.button("Build Curves"):
        with st.spinner("Building discount and NSS curves..."):
            try:
                built = build_discount_curve_from_fred(
                    _provider, date_str, api_key_param
                )
                pillars = cast("pd.DataFrame", built["pillars"])
                zero_rates = cast("list[float]", built["zero_rates"])
                disc = cast("DiscountCurve", built["discount_curve"])
                nss = cast("NSSCurve", built["nss_curve"])

                # Plot par yields and bootstrapped zero rates
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=pillars["Maturity"],
                        y=pillars["Rate"] * 100,
                        mode="markers",
                        name="Par Yields",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=pillars["Maturity"],
                        y=np.array(zero_rates) * 100,
                        mode="markers+lines",
                        name="Bootstrapped Zero Rates",
                    )
                )
                st.plotly_chart(fig, use_container_width=True)

                # Discount & NSS
                t_plot = np.linspace(0.01, 30.0, 200)
                df_plot = pd.DataFrame(
                    {
                        "T": t_plot,
                        "Discount": disc(t_plot),
                        "NSS_Discount": nss(t_plot),
                        "NSS_ZeroRate": nss.zero_rate(t_plot),
                        "Forward": nss.instantaneous_forward_rate(t_plot),
                    }
                )
                fig2 = go.Figure()
                fig2.add_trace(
                    go.Scatter(
                        x=df_plot["T"], y=df_plot["Discount"], name="Discount (spline)"
                    )
                )
                fig2.add_trace(
                    go.Scatter(
                        x=df_plot["T"], y=df_plot["NSS_Discount"], name="Discount (NSS)"
                    )
                )
                st.plotly_chart(fig2, use_container_width=True)

                st.subheader("NSS Summary")
                st.json(nss.summary())

                # Export CSV
                csv_buf = io.StringIO()
                pd.DataFrame(
                    {
                        "T": pillars["Maturity"],
                        "ParYield": pillars["Rate"],
                        "ZeroRate": zero_rates,
                    }
                ).to_csv(csv_buf, index=False)
                st.download_button(
                    "Download Pillars CSV", csv_buf.getvalue(), file_name="pillars.csv"
                )

            except (AttributeError, KeyError, TypeError, ValueError) as e:
                st.error(f"Error building curves: {e!s}")

# Tab 3 — Swaption Pricer
with tabs[2]:
    st.header("Swaption Pricer")
    col_a, col_b = st.columns(2)
    with col_a:
        option_expiry = st.number_input(
            "Option expiry (years)", min_value=0.01, value=1.0
        )
        swap_tenor = st.number_input("Swap tenor (years)", min_value=0.25, value=5.0)
        frequency = st.selectbox("Frequency", options=[1, 2, 4, 12], index=1)
        strike_mode = st.radio("Strike", options=["ATM", "Custom"], index=0)
        strike_rate = (
            st.number_input("Strike rate (decimal)", value=0.05)
            if strike_mode == "Custom"
            else None
        )
        is_payer = st.checkbox("Payer swaption (pay fixed)", value=True)
    with col_b:
        a_param = st.number_input("Hull-White a", min_value=1e-4, value=0.1)
        sigma_param = st.number_input("Hull-White sigma", min_value=1e-4, value=0.01)
        notional = st.number_input("Notional", value=1_000_000.0)

    if st.button("Price Swaption"):
        try:
            built = build_discount_curve_from_fred(_provider, date_str, api_key_param)
            disc = cast("DiscountCurve", built["discount_curve"])
            payment_dates, dcfs = generate_payment_schedule(
                option_expiry, option_expiry + swap_tenor, frequency=frequency
            )
            model = HullWhiteModel(a=a_param, sigma=sigma_param, discount_factor=disc)
            pricer = SwaptionPricer(model)
            if strike_mode == "ATM":
                k = pricer.par_swap_rate(option_expiry, payment_dates, dcfs)
            else:
                assert strike_rate is not None
                k = float(strike_rate)
            res = pricer.price(
                option_expiry,
                payment_dates,
                dcfs,
                k,
                notional=notional,
                is_payer=is_payer,
            )
            st.metric("Price", f"{res['price']:.6f}")
            st.write("Par swap rate:", res["par_swap_rate"])
            st.write("Critical rate:", res["critical_rate"])
            st.dataframe(
                pd.DataFrame(
                    {
                        "Coupon": res["coupons"],
                        "Component": res["component_prices"],
                        "Strike": res["zcb_strikes"],
                    }
                )
            )
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            st.error(f"Pricing error: {e!s}")

# Tab 4 — Calibration
with tabs[3]:
    st.header("Hull-White Calibration")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write("Calibration basket: standard ATM surface")
        freq = st.selectbox("Calibration frequency", options=[1, 2, 4, 12], index=1)
        if st.button("Build & Calibrate"):
            try:
                built = build_discount_curve_from_fred(
                    _provider, date_str, api_key_param
                )
                disc = cast("DiscountCurve", built["discount_curve"])
                basket = build_atm_basket(lambda t: float(disc(t)), frequency=freq)
                st.write(f"Built basket with {len(basket)} instruments")
                a0 = st.number_input("Initial a", value=0.1)
                s0 = st.number_input("Initial sigma", value=0.01)
                calibrator = HullWhiteCalibrator(disc, basket)
                with st.spinner("Running calibration..."):
                    result = calibrator.calibrate(
                        a_init=float(a0), sigma_init=float(s0)
                    )
                st.write(result.summary())
                df = pd.DataFrame(
                    {
                        "label": result.labels,
                        "market": result.market_prices,
                        "model": result.model_prices,
                        "error_bps": result.errors_bps,
                    }
                )
                st.dataframe(df)
            except (AttributeError, KeyError, TypeError, ValueError) as e:
                st.error(f"Calibration error: {e!s}")

# Tab 5 — Monte Carlo validation
with tabs[4]:
    st.header("Monte Carlo Validation")
    col1, col2 = st.columns(2)
    with col1:
        opt_exp = st.number_input(
            "Option expiry (years)", min_value=0.01, value=1.0, key="mc_exp"
        )
        tenor = st.number_input(
            "Swap tenor (years)", min_value=0.25, value=5.0, key="mc_tenor"
        )
        freq_mc = st.selectbox(
            "Frequency", options=[1, 2, 4, 12], index=1, key="mc_freq"
        )
        is_payer_mc = st.checkbox("Payer", value=True, key="mc_payer")
    with col2:
        a_mc = st.number_input("a", value=0.1, key="mc_a")
        sigma_mc = st.number_input("sigma", value=0.01, key="mc_sigma")
        n_paths = st.number_input(
            "n_paths", min_value=1000, value=10000, step=1000, key="mc_paths"
        )
        seed = st.number_input("seed (0 for random)", value=42, key="mc_seed")

    if st.button("Run Monte Carlo"):
        try:
            built = build_discount_curve_from_fred(_provider, date_str, api_key_param)
            disc = cast("DiscountCurve", built["discount_curve"])
            payment_dates, dcfs = generate_payment_schedule(
                opt_exp, opt_exp + tenor, frequency=freq_mc
            )
            model = HullWhiteModel(
                a=float(a_mc), sigma=float(sigma_mc), discount_factor=disc
            )
            pricer = SwaptionPricer(model)
            k = pricer.par_swap_rate(opt_exp, payment_dates, dcfs)
            analytical = float(
                cast(
                    "float",
                    pricer.price(
                        opt_exp,
                        payment_dates,
                        dcfs,
                        k,
                        notional=1.0,
                        is_payer=is_payer_mc,
                    )["price"],
                )
            )
            mc = MonteCarloPricer(
                model, n_paths=int(n_paths), seed=None if seed == 0 else int(seed)
            )
            with st.spinner("Simulating..."):
                try:
                    mc_res = mc.price(
                        opt_exp,
                        payment_dates,
                        dcfs,
                        k,
                        r0=estimate_initial_short_rate(disc),
                        is_payer=is_payer_mc,
                    )
                except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                    mc_res = mc.price(
                        opt_exp,
                        payment_dates,
                        dcfs,
                        k,
                        r0=0.05,
                        is_payer=is_payer_mc,
                    )
            mc_price = float(cast("float", mc_res["price"]))
            mc_std_error = float(cast("float", mc_res["std_error"]))
            st.metric("Analytical price", f"{analytical:.8f}")
            st.metric("MC price", f"{mc_price:.8f}")
            st.write("MC std error", mc_std_error)
            z = abs(analytical - mc_price) / max(mc_std_error, 1e-12)
            st.write(f"Z-score of difference: {z:.2f}")
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            st.error(f"Monte Carlo error: {e!s}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 0.85em;'>
    Data source: <a href='https://fred.stlouisfed.org/'>FRED - Federal Reserve Economic Data</a>
    </div>
    """,
    unsafe_allow_html=True,
)
