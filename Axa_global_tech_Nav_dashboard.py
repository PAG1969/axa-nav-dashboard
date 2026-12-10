import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.optimize import minimize
import streamlit as st
import yfinance as yf

st.title("AXA Global Technology D-Class Unit NAV Predictor")
st.write("Streamlit Dashboard Active 🚀 (Multi-Hard Stop Architecture)")


def get_top_10_holdings(target_date=None, dec_cutoff_date="2026-12-01"):
    if target_date is not None:
        target_date = pd.to_datetime(target_date)

    cutoff_aug = pd.to_datetime("2026-08-01")
    cutoff_sep = pd.to_datetime("2026-09-01")
    cutoff_oct = pd.to_datetime("2026-10-01")
    cutoff_nov = pd.to_datetime("2026-11-01")
    cutoff_dec = pd.to_datetime(dec_cutoff_date)

    # Hard Stop 1: Prior to August (July Baseline)
    if target_date is not None and target_date < cutoff_aug:
        return pd.DataFrame({
            "Name": [
                "SK Hynix",
                "NVIDIA",
                "TSMC",
                "Alphabet Class C",
                "Micron",
                "Lam Research",
                "Broadcom",
                "Microsoft",
                "Apple",
                "AMD",
            ],
            "Ticker": [
                "000660.KS",
                "NVDA",
                "2330.TW",
                "GOOG",
                "MU",
                "LRCX",
                "AVGO",
                "MSFT",
                "AAPL",
                "AMD",
            ],
            "Weight": [
                0.0750,
                0.0700,
                0.0600,
                0.0550,
                0.0480,
                0.0400,
                0.0390,
                0.0350,
                0.0300,
                0.0280,
            ],
            "Currency": [
                "KRW",
                "USD",
                "TWD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })
    # Hard Stop 2: August to September (August Turnover)
    elif target_date is not None and target_date < cutoff_sep:
        return pd.DataFrame({
            "Name": [
                "SK Hynix",
                "NVIDIA",
                "TSMC",
                "Alphabet Class C",
                "Micron",
                "Lam Research",
                "Broadcom",
                "Astera Labs",
                "Jfrog",
                "AMD",
            ],
            "Ticker": [
                "000660.KS",
                "NVDA",
                "2330.TW",
                "GOOG",
                "MU",
                "LRCX",
                "AVGO",
                "ALAB",
                "FROG",
                "AMD",
            ],
            "Weight": [
                0.0696,
                0.0658,
                0.0587,
                0.0537,
                0.0454,
                0.0396,
                0.0386,
                0.0344,
                0.0304,
                0.0280,
            ],
            "Currency": [
                "KRW",
                "USD",
                "TWD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })
    # Hard Stop 3: September Holdings (Sept 1 - Sept 30)
    elif target_date is not None and target_date < cutoff_oct:
        return pd.DataFrame({
            "Name": [
                "SK Hynix",
                "NVIDIA",
                "TSMC",
                "Alphabet Class C",
                "Micron",
                "Lam Research",
                "Broadcom",
                "Astera Labs",
                "Jfrog",
                "AMD",
            ],
            "Ticker": [
                "000660.KS",
                "NVDA",
                "2330.TW",
                "GOOG",
                "MU",
                "LRCX",
                "AVGO",
                "ALAB",
                "FROG",
                "AMD",
            ],
            "Weight": [
                0.0696,
                0.0658,
                0.0587,
                0.0537,
                0.0454,
                0.0396,
                0.0386,
                0.0344,
                0.0304,
                0.0280,
            ],
            "Currency": [
                "KRW",
                "USD",
                "TWD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })
    # Hard Stop 4: October Holdings (Oct 1 - Oct 31)
    elif target_date is not None and target_date < cutoff_nov:
        return pd.DataFrame({
            "Name": [
                "NVIDIA",
                "TSMC",
                "Microsoft",
                "Alphabet Class C",
                "SK Hynix",
                "Micron",
                "Jfrog",
                "Broadcom",
                "Cloudflare",
                "Lam Research",
            ],
            "Ticker": [
                "NVDA",
                "2330.TW",
                "MSFT",
                "GOOG",
                "000660.KS",
                "MU",
                "FROG",
                "AVGO",
                "NET",
                "LRCX",
            ],
            "Weight": [
                0.0796,
                0.0615,
                0.0539,
                0.0520,
                0.0507,
                0.0381,
                0.0364,
                0.0359,
                0.0343,
                0.0318,
            ],
            "Currency": [
                "USD",
                "TWD",
                "USD",
                "USD",
                "KRW",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })
    # Hard Stop 5: November Holdings (Pre-December Cutoff)
    elif target_date is not None and target_date < cutoff_dec:
        return pd.DataFrame({
            "Name": [
                "NVIDIA Corporation",
                "SK hynix Inc",
                "Microsoft Corporation",
                "Taiwan Semiconductor",
                "Alphabet Inc Class C",
                "Micron Technology",
                "Cloudflare, Inc.",
                "Meta Platforms, Inc.",
                "Broadcom Inc",
                "Advanced Micro Devices",
            ],
            "Ticker": [
                "NVDA",
                "000660.KS",
                "MSFT",
                "2330.TW",
                "GOOG",
                "MU",
                "NET",
                "META",
                "AVGO",
                "AMD",
            ],
            "Weight": [
                0.0781,
                0.0544,
                0.0534,
                0.0506,
                0.0479,
                0.0430,
                0.0385,
                0.0348,
                0.0338,
                0.0321,
            ],
            "Currency": [
                "USD",
                "KRW",
                "USD",
                "TWD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })
    # Current: December 2026 Tearsheet Snapshot (46.65% Top 10 / 53.35% Tail)
    else:
        return pd.DataFrame({
            "Name": [
                "NVIDIA Corporation",
                "Microsoft Corporation",
                "Taiwan Semiconductor Manufacturing",
                "SK hynix Inc",
                "Alphabet Inc Class C",
                "Micron Technology, Inc.",
                "Broadcom Inc",
                "JFrog Ltd.",
                "Cloudflare, Inc.",
                "Advanced Micro Devices, Inc.",
            ],
            "Ticker": [
                "NVDA",
                "MSFT",
                "2330.TW",
                "000660.KS",
                "GOOG",
                "MU",
                "AVGO",
                "FROG",
                "NET",
                "AMD",
            ],
            "Weight": [
                0.0808,
                0.0612,
                0.0532,
                0.0497,
                0.0441,
                0.0379,
                0.0361,
                0.0354,
                0.0352,
                0.0329,
            ],
            "Currency": [
                "USD",
                "USD",
                "TWD",
                "KRW",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
                "USD",
            ],
        })


def simulate_nav_series(
    weights,
    dates_list,
    actual_nav_dict,
    returns_df,
    soxx_ret,
    igv_ret,
    cien_ret,
    core_residual_ret,
    dec_cutoff_setting,
    daily_fee_drag,
    use_uplift,
    uplift_cutoff,
    uplift_factor,
    uplift_mode,
):
    w_soxx, w_igv, w_cien, w_core = weights
    current_nav = actual_nav_dict[dates_list[0]]
    rows = []

    for i, d_str in enumerate(dates_list):
        actual_val = actual_nav_dict[d_str]
        if i == 0:
            modeled_val = actual_val
            te_pct = 0.0
        else:
            idx_date = pd.to_datetime(d_str)
            if idx_date in returns_df.index:
                prev_idx = returns_df.index.get_loc(idx_date)
                lagged_date = (
                    returns_df.index[prev_idx - 1]
                    if prev_idx > 0
                    else idx_date
                )
            else:
                lagged_date = idx_date

            day_top_10 = get_top_10_holdings(idx_date, dec_cutoff_setting)
            t1_w = day_top_10["Weight"].sum()
            t2_w = 1.0 - t1_w

            t1_ret_val = sum(
                (row["Weight"] / t1_w) * returns_df[row["Ticker"]].loc[lagged_date]
                for _, row in day_top_10.iterrows()
            )
            t2_ret_val = (
                (w_soxx * soxx_ret.loc[lagged_date])
                + (w_igv * igv_ret.loc[lagged_date])
                + (w_cien * cien_ret.loc[lagged_date])
                + (w_core * core_residual_ret.loc[lagged_date])
            )

            gross_return = (
                (t1_w * t1_ret_val) + (t2_w * t2_ret_val) - daily_fee_drag
            )

            current_nav = current_nav * (1.0 + gross_return)

            if use_uplift and idx_date >= uplift_cutoff:
                if uplift_mode == "One-Step at Cutoff":
                    prev_date = pd.to_datetime(dates_list[i - 1])
                    if prev_date < uplift_cutoff:
                        current_nav *= uplift_factor
                    modeled_val = current_nav
                else:
                    modeled_val = current_nav * uplift_factor
            else:
                modeled_val = current_nav

            te_pct = abs((modeled_val - actual_val) / actual_val) * 100

        rows.append({
            "Date": d_str,
            "Actual NAV": actual_val,
            "Modeled NAV": round(modeled_val, 4),
            "Error (%)": round(te_pct, 2),
        })

    return pd.DataFrame(rows)


def run_portfolio_system():
    st.subheader("Model Execution & Performance Engine")

    start_date = "2026-07-01"
    uk_now = datetime.datetime.now(ZoneInfo("Europe/London"))
    end_date = (uk_now.date() + timedelta(days=1)).strftime("%Y-%m-%d")

    actual_dates = [
        "2026-07-13", "2026-07-14", "2026-07-15", "2026-07-16", "2026-07-17",
        "2026-07-20", "2026-07-21", "2026-07-22", "2026-07-23", "2026-07-24",
        "2026-07-27", "2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31",
        "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07",
        "2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13", "2026-08-14",
        "2026-08-17", "2026-08-18", "2026-08-19", "2026-08-20", "2026-08-21",
        "2026-08-24", "2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28",
        "2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04", "2026-09-07",
        "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14",
        "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18", "2026-09-21",
        "2026-09-22", "2026-09-23", "2026-09-24", "2026-09-25", "2026-09-28",
        "2026-09-29", "2026-09-30", "2026-10-01", "2026-10-02", "2026-10-05",
        "2026-10-06", "2026-10-07", "2026-10-08", "2026-10-09", "2026-10-12",
        "2026-10-13", "2026-10-14", "2026-10-15", "2026-10-16", "2026-10-19",
        "2026-10-20", "2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26",
        "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30", "2026-11-02",
        "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09",
        "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16",
        "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23",
        "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30",
        "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07",
        "2026-12-08", "2026-12-09",
    ]

    actual_nav_path = [
        4.26, 4.17, 4.24, 4.14, 3.96, 3.96, 4.06, 4.11, 4.09, 4.02,
        3.99, 3.89, 3.77, 3.68, 3.93, 3.90, 3.99, 4.17, 4.10, 4.12,
        4.20, 4.16, 4.16, 4.24, 4.286, 4.269, 4.235, 4.117, 4.062, 4.057,
        4.076, 4.001, 4.050, 4.140, 4.179, 4.101, 4.029, 4.020, 4.080, 4.130,
        4.130, 4.160, 4.160, 4.100, 4.060, 4.040, 4.030, 4.110, 4.190, 4.250,
        4.380, 4.440, 4.420, 4.430, 4.420, 4.390, 4.400, 4.450, 4.510, 4.570,
        4.600, 4.630, 4.590, 4.490, 4.540, 4.410, 4.400, 4.140, 4.150, 4.020,
        4.030, 4.010, 4.000, 3.880, 3.920, 4.000, 4.100, 4.090, 3.910, 3.820,
        3.680, 3.760, 3.680, 3.430, 3.520, 3.700, 3.790, 3.840, 3.840, 3.720,
        3.620, 3.610, 3.710, 3.500, 3.400, 3.540, 3.360, 3.420, 3.490, 3.600,
        3.690, 3.780, 3.770, 3.760, 3.700, 3.604, 3.620,
    ]

    # --- SIDEBAR WIDGETS FOR DYNAMIC CONTROL ---
    st.sidebar.header("Control Panel")
    override_noon_nav = st.sidebar.number_input(
        "Anchor Noon NAV (£)",
        value=float(actual_nav_path[-1]),
        format="%.4f",
        step=0.001,
    )
    use_dec_uplift = st.sidebar.checkbox(
        "Apply Uplift",
        value=True,
    )
    dec_uplift_pct = st.sidebar.number_input(
        "Uplift (%)",
        value=5.0,
        min_value=-25.0,
        max_value=25.0,
        step=0.5,
        format="%.1f",
    )
    dec_uplift_mode = st.sidebar.selectbox(
        "Uplift Mode",
        options=["One-Step at Cutoff", "Level Multiplier (Cutoff+)"],
    )
    uplift_start_date = st.sidebar.date_input(
        "Uplift / Dec Cutoff Start Date",
        value=datetime.date(2026, 11, 26),
    )
    dec_cutoff_setting = st.sidebar.selectbox(
        "December Holdings Cutoff (`cutoff_dec`)",
        options=["2026-12-01", "2026-11-24"],
        index=0,
    )
    mask_nov_25 = st.sidebar.checkbox(
        "Mask Nov 25 (`2026-11-25`) in Optimizer",
        value=False,
    )
    run_oos_check = st.sidebar.checkbox(
        "Run Train-to-Nov-30 / Test-on-Dec Check",
        value=True,
    )

    masked_dates = {"2026-07-30"}
    if mask_nov_25:
        masked_dates.add("2026-11-25")

    past_holdings = get_top_10_holdings(
        pd.to_datetime("2026-07-15"), dec_cutoff_setting
    )
    aug_holdings = get_top_10_holdings(
        pd.to_datetime("2026-08-15"), dec_cutoff_setting
    )
    sep_holdings = get_top_10_holdings(
        pd.to_datetime("2026-09-15"), dec_cutoff_setting
    )
    oct_holdings = get_top_10_holdings(
        pd.to_datetime("2026-10-15"), dec_cutoff_setting
    )
    nov_holdings = get_top_10_holdings(
        pd.to_datetime("2026-11-15"), dec_cutoff_setting
    )
    current_holdings = get_top_10_holdings(
        pd.to_datetime(uk_now.date()), dec_cutoff_setting
    )

    extended_tickers = [
        "SOXX",
        "QQQ",
        "IGV",
        "XNTK",
        "CIEN",
        "META",
        "AMZN",
        "TSLA",
        "KRW=X",
        "TWD=X",
    ]

    tickers_list = list(
        set(
            past_holdings["Ticker"].tolist()
            + aug_holdings["Ticker"].tolist()
            + sep_holdings["Ticker"].tolist()
            + oct_holdings["Ticker"].tolist()
            + nov_holdings["Ticker"].tolist()
            + current_holdings["Ticker"].tolist()
            + extended_tickers
        )
    )

    data = yf.download(
        tickers_list, start=start_date, end=end_date, progress=False
    )["Close"]

    # Clean equity-aligned close table (forward-fill FX across equity trading days)
    equity_cols = [c for c in data.columns if c not in {"KRW=X", "TWD=X"}]
    equity_closes = data[equity_cols].dropna(how="all")
    fx_closes = data[["KRW=X", "TWD=X"]].reindex(equity_closes.index).ffill()

    returns_df = equity_closes.pct_change().dropna(how="all")
    fx_returns = fx_closes.pct_change().reindex(returns_df.index).fillna(0.0)

    # Convert KRW and TWD local returns to USD using lagged FX change
    if "000660.KS" in returns_df.columns and "KRW=X" in fx_returns.columns:
        krw_ret = fx_returns["KRW=X"].shift(1).fillna(0.0)
        returns_df["000660.KS"] = (
            (1.0 + returns_df["000660.KS"]) / (1.0 + krw_ret)
        ) - 1.0

    if "2330.TW" in returns_df.columns and "TWD=X" in fx_returns.columns:
        twd_ret = fx_returns["TWD=X"].shift(1).fillna(0.0)
        returns_df["2330.TW"] = (
            (1.0 + returns_df["2330.TW"]) / (1.0 + twd_ret)
        ) - 1.0

    # Shift Asian equity returns by 1 trading day to align with UK/US valuation window
    for t in ["000660.KS", "2330.TW"]:
        if t in returns_df.columns:
            returns_df[t] = returns_df[t].shift(1)

    returns_df = returns_df.fillna(0.0)

    available_dates = [
        d
        for d in actual_dates
        if d in returns_df.index.strftime("%Y-%m-%d").tolist()
    ]
    actual_nav_dict = dict(zip(actual_dates, actual_nav_path))
    matched_dates = [d for d in available_dates if d in actual_nav_dict]

    soxx_ret = returns_df["SOXX"].fillna(0.0)
    igv_ret = returns_df["IGV"].fillna(0.0)
    cien_ret = returns_df["CIEN"].fillna(0.0)

    # Core residual including META, AMZN, TSLA
    core_residual_ret = (
        returns_df["META"].fillna(0.0)
        + returns_df["AMZN"].fillna(0.0)
        + returns_df["TSLA"].fillna(0.0)
    ) / 3.0

    daily_fee_drag = 0.0068 / 365.0
    uplift_cutoff = pd.to_datetime(uplift_start_date)
    uplift_factor = 1.0 + (dec_uplift_pct / 100.0)

    def fit_weights(eval_dates_list):
        def objective(weights):
            sim_df = simulate_nav_series(
                weights=weights,
                dates_list=eval_dates_list,
                actual_nav_dict=actual_nav_dict,
                returns_df=returns_df,
                soxx_ret=soxx_ret,
                igv_ret=igv_ret,
                cien_ret=cien_ret,
                core_residual_ret=core_residual_ret,
                dec_cutoff_setting=dec_cutoff_setting,
                daily_fee_drag=daily_fee_drag,
                use_uplift=use_dec_uplift,
                uplift_cutoff=uplift_cutoff,
                uplift_factor=uplift_factor,
                uplift_mode=dec_uplift_mode,
            )
            valid = sim_df[
                (pd.to_datetime(sim_df["Date"]) >= pd.to_datetime("2026-08-01"))
                & (~sim_df["Date"].isin(masked_dates))
            ]
            return float(valid["Error (%)"].mean()) if not valid.empty else 0.0

        init_w = [0.25, 0.25, 0.25, 0.25]
        res = minimize(
            objective,
            init_w,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 4,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        return res.x

    opt_soxx, opt_igv, opt_cien, opt_core = fit_weights(matched_dates)

    backtest_df = simulate_nav_series(
        weights=[opt_soxx, opt_igv, opt_cien, opt_core],
        dates_list=matched_dates,
        actual_nav_dict=actual_nav_dict,
        returns_df=returns_df,
        soxx_ret=soxx_ret,
        igv_ret=igv_ret,
        cien_ret=cien_ret,
        core_residual_ret=core_residual_ret,
        dec_cutoff_setting=dec_cutoff_setting,
        daily_fee_drag=daily_fee_drag,
        use_uplift=use_dec_uplift,
        uplift_cutoff=uplift_cutoff,
        uplift_factor=uplift_factor,
        uplift_mode=dec_uplift_mode,
    )
    st.dataframe(backtest_df)

    # --- Train-through-Nov-30 / Out-of-Sample Test-on-Dec Check ---
    if run_oos_check:
        train_dates = [d for d in matched_dates if d <= "2026-11-30"]
        dec_dates = [d for d in matched_dates if d >= "2026-12-01"]

        if len(train_dates) > 5 and dec_dates:
            oos_soxx, oos_igv, oos_cien, oos_core = fit_weights(train_dates)

            # Run full sequence using train-only weights so Dec 1+ continues from Nov 30 cleanly
            oos_full_df = simulate_nav_series(
                weights=[oos_soxx, oos_igv, oos_cien, oos_core],
                dates_list=matched_dates,
                actual_nav_dict=actual_nav_dict,
                returns_df=returns_df,
                soxx_ret=soxx_ret,
                igv_ret=igv_ret,
                cien_ret=cien_ret,
                core_residual_ret=core_residual_ret,
                dec_cutoff_setting=dec_cutoff_setting,
                daily_fee_drag=daily_fee_drag,
                use_uplift=use_dec_uplift,
                uplift_cutoff=uplift_cutoff,
                uplift_factor=uplift_factor,
                uplift_mode=dec_uplift_mode,
            )
            oos_dec_df = oos_full_df[oos_full_df["Date"] >= "2026-12-01"].copy()
            full_dec_df = backtest_df[backtest_df["Date"] >= "2026-12-01"].copy()

            st.subheader("Out-of-Sample Check (Fit ≤ Nov 30 → Test Dec 1+)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("SOXX (Full / OOS)", f"{opt_soxx:.2f} / {oos_soxx:.2f}")
            m2.metric("IGV (Full / OOS)", f"{opt_igv:.2f} / {oos_igv:.2f}")
            m3.metric("CIEN (Full / OOS)", f"{opt_cien:.2f} / {oos_cien:.2f}")
            m4.metric("CORE (Full / OOS)", f"{opt_core:.2f} / {oos_core:.2f}")

            c1, c2 = st.columns(2)
            c1.metric(
                "Dec Mean Abs Error (Full-Fit Weights)",
                f"{full_dec_df['Error (%)'].mean():.2f}%",
            )
            c2.metric(
                "Dec Mean Abs Error (Nov-30-Fit Weights)",
                f"{oos_dec_df['Error (%)'].mean():.2f}%",
            )

            st.dataframe(oos_dec_df)

    # Plotly Chart
    st.subheader("Modeled NAV vs. Actual NAV Over Time")
    fig = px.line(
        backtest_df,
        x="Date",
        y=["Actual NAV", "Modeled NAV"],
        labels={"value": "NAV (£)", "variable": "Series"},
        color_discrete_map={"Actual NAV": "#00f6d4", "Modeled NAV": "#ff2585"},
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Separate Cash Value Chart with Total Portfolio Line ---
    st.subheader("Portfolio Cash Value Tracking (£)")

    gia_units = 8970.39
    isa_units = 4581.90

    backtest_df["GIA_Cash"] = backtest_df["Actual NAV"] * gia_units
    backtest_df["ISA_Cash"] = backtest_df["Actual NAV"] * isa_units
    backtest_df["Total_Portfolio_Cash"] = (
        backtest_df["GIA_Cash"] + backtest_df["ISA_Cash"]
    )

    cash_fig = px.line(
        backtest_df,
        x="Date",
        y=["GIA_Cash", "ISA_Cash", "Total_Portfolio_Cash"],
        labels={"value": "Cash Value (£)", "variable": "Wrapper"},
        color_discrete_map={
            "GIA_Cash": "#2ca02c",
            "ISA_Cash": "#1f77b4",
            "Total_Portfolio_Cash": "#ff7f0e",
        },
    )

    cash_fig.data[0].name = "GIA Cash Value"
    cash_fig.data[1].name = "ISA Cash Value"
    cash_fig.data[2].name = "Total Portfolio Value"

    cash_fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=30, b=30),
    )

    st.plotly_chart(cash_fig, use_container_width=True)

    st.subheader("Live Pre-Market Prediction (11:00 AM Decision Engine)")
    live_top_10 = get_top_10_holdings(
        pd.to_datetime(uk_now.date()), dec_cutoff_setting
    )
    tier1_weight = live_top_10["Weight"].sum()
    tier2_weight = 1.0 - tier1_weight

    live_tickers = list(set(live_top_10["Ticker"].tolist() + extended_tickers))

    raw_live_data = yf.download(
        live_tickers, period="5d", interval="1d", progress=False
    )["Close"]
    live_data = raw_live_data.ffill().dropna(how="all")

    total_units = gia_units + isa_units

    if not live_data.empty and len(live_data) >= 2:
        prev_close = live_data.iloc[-2]
        latest_settled_close = live_data.iloc[-1]
        asset_returns = (latest_settled_close - prev_close) / prev_close

        fx_data = live_data[["KRW=X", "TWD=X"]].pct_change().dropna()
        fx_returns = (
            fx_data.iloc[-1]
            if not fx_data.empty
            else pd.Series(0.0, index=["KRW=X", "TWD=X"])
        )

        if "000660.KS" in asset_returns.index and "KRW=X" in fx_returns.index:
            asset_returns["000660.KS"] = (
                (1.0 + asset_returns["000660.KS"]) / (1.0 + fx_returns["KRW=X"])
            ) - 1.0
        if "2330.TW" in asset_returns.index and "TWD=X" in fx_returns.index:
            asset_returns["2330.TW"] = (
                (1.0 + asset_returns["2330.TW"]) / (1.0 + fx_returns["TWD=X"])
            ) - 1.0

        t1_return = 0.0
        for _, row in live_top_10.iterrows():
            t1_return += (row["Weight"] / tier1_weight) * asset_returns.get(
                row["Ticker"], 0.0
            )

        live_core_residual = (
            asset_returns.get("META", 0.0)
            + asset_returns.get("AMZN", 0.0)
            + asset_returns.get("TSLA", 0.0)
        ) / 3.0

        t2_return = (
            (opt_soxx * asset_returns.get("SOXX", 0.0))
            + (opt_igv * asset_returns.get("IGV", 0.0))
            + (opt_cien * asset_returns.get("CIEN", 0.0))
            + (opt_core * live_core_residual)
        )

        official_noon_nav = override_noon_nav

        gross_return = (
            (tier1_weight * t1_return) + (tier2_weight * t2_return) - daily_fee_drag
        )
        predicted_nav = official_noon_nav * (1.0 + gross_return)

        st.metric(
            label="Estimated Settled NAV (for 11:00 AM Decision)",
            value=f"£{predicted_nav:.4f}",
            delta=f"{gross_return*100:+.2f}%",
        )

        gia_val = gia_units * predicted_nav
        isa_val = isa_units * predicted_nav
        total_predicted_val = total_units * predicted_nav

        gia_prev = gia_units * official_noon_nav
        isa_prev = isa_units * official_noon_nav
        total_prev_val = total_units * official_noon_nav

        val_change = total_predicted_val - total_prev_val
        formatted_val_change = f"£{val_change:+,.2f} ({gross_return*100:+.2f}%)"
        delta_col = "normal" if val_change >= 0 else "inverse"

        st.metric(
            label="Total Portfolio Value",
            value=f"£{total_predicted_val:,.2f}",
            delta=formatted_val_change,
            delta_color=delta_col,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.write(
                f"**GIA ({gia_units:,.2f} units):** £{gia_prev:,.2f} ->"
                f" £{gia_val:,.2f}"
            )
        with col2:
            st.write(
                f"**ISA ({isa_units:,.2f} units):** £{isa_prev:,.2f} ->"
                f" £{isa_val:,.2f}"
            )

        st.divider()

        st.subheader("Morning Trade Decision Engine")
        if predicted_nav > official_noon_nav:
            st.success(
                f"DECISION: PROCEED\n\nREASON: Settled overnight model NAV"
                f" (£{predicted_nav:.4f}) is ABOVE Anchor Noon NAV"
                f" (£{official_noon_nav:.4f})"
            )
        else:
            st.warning(
                f"DECISION: HOLD / CANCEL\n\nREASON: Settled overnight model NAV"
                f" (£{predicted_nav:.4f}) is BELOW Anchor Noon NAV"
                f" (£{official_noon_nav:.4f})"
            )

        driver_rows = []
        for _, row in live_top_10.iterrows():
            ticker = row["Ticker"]
            name = row["Name"]
            ret = asset_returns.get(ticker, 0.0) * 100
            driver_rows.append({
                "Asset / Driver": f"{name} ({ticker})",
                "Category": "Tier-1 Direct",
                "Settled Return (%)": round(ret, 2),
            })

        drivers_df = pd.DataFrame(driver_rows)
        st.dataframe(drivers_df)
    else:
        st.error(
            "Error: Insufficient settled market data fetched for prediction."
        )


if __name__ == "__main__":
    run_portfolio_system()
