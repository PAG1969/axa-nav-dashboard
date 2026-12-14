import yfinance as yf


def score_tail_movers(
    tail_df: pd.DataFrame,
    target_date: str,
    proxy_t2_return: float,
    tail_bucket_weight: float = 0.5335,
) -> tuple[pd.DataFrame, dict[str, float]]:
    valid = tail_df.dropna(subset=["ticker", "weight_pct"]).copy()
    tickers = valid["ticker"].unique().tolist()

    px = yf.download(tickers, period="10d", auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(name=tickers[0])

    rets = px.pct_change().dropna(how="all")
    row_date = rets.index[-1] if target_date not in rets.index.strftime("%Y-%m-%d") else pd.to_datetime(target_date)
    day_rets = rets.loc[row_date]

    # Normalize rank 11-20 weights if needed, or use reported % weights directly
    w_sum = valid["weight_pct"].sum()
    valid["rel_weight_in_11_20"] = valid["weight_pct"] / w_sum if w_sum > 0 else 0.0
    valid["day_return"] = valid["ticker"].map(day_rets).fillna(0.0)

    # Contribution in NAV return units (e.g., +0.0012 = +12 bps to fund return)
    valid["nav_contrib_if_raw_wt"] = (valid["weight_pct"] / 100.0) * valid["day_return"]
    valid["tail_sleeve_contrib"] = (
        tail_bucket_weight * valid["rel_weight_in_11_20"] * valid["day_return"]
    )
    valid = valid.sort_values("nav_contrib_if_raw_wt", ascending=False)

    est_tail_ret = valid["tail_sleeve_contrib"].sum()
    summary = {
        "as_of_date": str(pd.to_datetime(row_date).date()),
        "est_tail_11_20_contrib": float(est_tail_ret),
        "current_t2_proxy_ret": float(proxy_t2_return),
        "proxy_vs_tail_gap": float(proxy_t2_return - est_tail_ret),
    }
    return valid, summary
