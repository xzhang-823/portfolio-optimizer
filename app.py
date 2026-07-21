
"""
Portfolio Optimization & Risk Analytics Dashboard
==================================================
Interactive Streamlit app for mean-variance portfolio optimization,
Monte Carlo simulation, and risk analytics using S&P 500 data.

Author: Xinyu Zhang
"""

import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize
from datetime import datetime, timedelta

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
)

# ── Constants ────────────────────────────────────────────────────
RISK_FREE_RATE = 0.04  # 4% annual risk-free rate (approximate 10Y Treasury)
TRADING_DAYS = 252
NUM_PORTFOLIOS_MC = 10000

# Pre-selected S&P 500 tickers across sectors for good diversification
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",  # Tech
    "JPM", "BAC", "GS",                         # Financials
    "JNJ", "UNH", "PFE",                        # Healthcare
    "XOM", "CVX",                                # Energy
    "PG", "KO", "WMT",                           # Consumer Staples
    "HD", "NKE",                                 # Consumer Discretionary
    "SPY",                                       # S&P 500 ETF (benchmark)
]


# ── Data Functions ───────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_stock_data(tickers, period="3y"):
    """Download adjusted close prices for a list of tickers."""
    data = yf.download(tickers, period=period, progress=False, auto_adjust=True)
    if data.empty:
        return None
    # Handle single ticker
    if len(tickers) == 1:
        closes = data["Close"]
        closes = pd.DataFrame({tickers[0]: closes})
    elif "Close" in data.columns:
        closes = data["Close"]
        if isinstance(closes, pd.Series):
            closes = pd.DataFrame({closes.name if closes.name else tickers[0]: closes})
    else:
        return None

    closes = closes.dropna(axis=1, how="all")
    return closes


def compute_returns(prices):
    """Compute daily log returns from price data."""
    return np.log(prices / prices.shift(1)).dropna()


# ── Portfolio Metrics ────────────────────────────────────────────
def portfolio_performance(weights, mean_returns, cov_matrix):
    """Calculate annualized return, volatility, and Sharpe ratio."""
    ret = np.sum(mean_returns * weights) * TRADING_DAYS
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(TRADING_DAYS)
    sharpe = (ret - RISK_FREE_RATE) / vol if vol > 0 else 0
    return ret, vol, sharpe


def negative_sharpe(weights, mean_returns, cov_matrix):
    """Objective function: negative Sharpe (for minimization)."""
    return -portfolio_performance(weights, mean_returns, cov_matrix)[2]


def max_drawdown(cumulative_returns):
    """Calculate maximum drawdown from cumulative return series."""
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - running_max) / running_max
    return np.min(drawdown)


def compute_var(returns, confidence=0.95):
    """Historical VaR at given confidence level."""
    return np.percentile(returns, 100 * (1 - confidence))


def compute_cvar(returns, confidence=0.95):
    """Historical CVaR (Expected Shortfall)."""
    var = compute_var(returns, confidence)
    return returns[returns <= var].mean()


# ── Optimization ─────────────────────────────────────────────────
def optimize_efficient_frontier(mean_returns, cov_matrix, num_points=50):
    """Compute efficient frontier by varying target returns."""
    n = len(mean_returns)
    bounds = tuple((0, 1) for _ in range(n))
    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1}

    # Find minimum variance portfolio first
    min_vol_result = minimize(
        lambda w: portfolio_performance(w, mean_returns, cov_matrix)[1],
        n * [1.0 / n],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    min_vol_ret = portfolio_performance(min_vol_result.x, mean_returns, cov_matrix)[0]

    # Find maximum return portfolio
    max_ret = np.max(mean_returns) * TRADING_DAYS

    results = []
    for target in np.linspace(min_vol_ret, max_ret, num_points):
        constraints = [
            {"type": "eq", "fun": lambda x: np.sum(x) - 1},
            {
                "type": "eq",
                "fun": lambda x, t=target / TRADING_DAYS: portfolio_performance(x, mean_returns, cov_matrix)[
                    0
                ]
                / TRADING_DAYS
                - t,
            },
        ]
        result = minimize(
            lambda w: portfolio_performance(w, mean_returns, cov_matrix)[1],
            n * [1.0 / n],
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        if result.success:
            ret, vol, sharpe = portfolio_performance(result.x, mean_returns, cov_matrix)
            results.append(
                {
                    "return": ret,
                    "volatility": vol,
                    "sharpe": sharpe,
                    "weights": result.x,
                }
            )

    return results


def optimize_max_sharpe(mean_returns, cov_matrix):
    """Find the tangency portfolio (max Sharpe ratio)."""
    n = len(mean_returns)
    bounds = tuple((0, 1) for _ in range(n))
    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1}

    result = minimize(
        negative_sharpe,
        n * [1.0 / n],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        args=(mean_returns, cov_matrix),
    )
    return result.x if result.success else None


def optimize_min_volatility(mean_returns, cov_matrix):
    """Find the minimum variance portfolio."""
    n = len(mean_returns)
    bounds = tuple((0, 1) for _ in range(n))
    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1}

    result = minimize(
        lambda w: portfolio_performance(w, mean_returns, cov_matrix)[1],
        n * [1.0 / n],
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return result.x if result.success else None


def run_monte_carlo(mean_returns, cov_matrix, tickers):
    """Run Monte Carlo simulation for random portfolio weights."""
    n = len(tickers)
    results = np.zeros((3, NUM_PORTFOLIOS_MC))
    weights_record = np.zeros((NUM_PORTFOLIOS_MC, n))

    for i in range(NUM_PORTFOLIOS_MC):
        w = np.random.random(n)
        w /= np.sum(w)
        weights_record[i] = w
        ret, vol, sharpe = portfolio_performance(w, mean_returns, cov_matrix)
        results[0, i] = ret
        results[1, i] = vol
        results[2, i] = sharpe

    return results, weights_record


# ── Streamlit UI ─────────────────────────────────────────────────
st.title("📊 Portfolio Optimization & Risk Analytics")
st.markdown(
    "Markowitz Mean-Variance Optimization · Monte Carlo Simulation · "
    "Value-at-Risk · Maximum Drawdown · Sharpe Ratio"
)

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    # Ticker input
    st.subheader("Stock Selection")
    ticker_input = st.text_area(
        "Enter tickers (one per line or comma-separated)",
        value="\n".join(DEFAULT_TICKERS),
        height=200,
    )
    tickers = [t.strip().upper() for t in ticker_input.replace(",", "\n").split("\n") if t.strip()]

    # Remove duplicates while preserving order
    tickers = list(dict.fromkeys(tickers))

    # Time period
    st.subheader("Time Period")
    period = st.selectbox("Lookback period", ["1y", "2y", "3y", "5y", "10y"], index=2)

    # Risk-free rate
    st.subheader("Risk Parameters")
    rf_rate = st.slider(
        "Risk-free rate (%)", min_value=0.0, max_value=8.0, value=4.0, step=0.25
    )
    RISK_FREE_RATE = rf_rate / 100

    st.divider()
    st.caption("Built with Python · yfinance · scipy · Plotly")
    st.caption("Data source: Yahoo Finance")

# ── Main content ─────────────────────────────────────────────────
if len(tickers) < 2:
    st.warning("⚠️ Please select at least 2 stocks.")
    st.stop()

# Fetch data
with st.spinner(f"Fetching data for {len(tickers)} stocks..."):
    prices = fetch_stock_data(tickers, period)

if prices is None or prices.empty:
    st.error("Failed to fetch data. Check your tickers and try again.")
    st.stop()

# Filter to tickers that returned data
valid_tickers = list(prices.columns)
if len(valid_tickers) < 2:
    st.error("Need at least 2 valid tickers with data.")
    st.stop()

if set(valid_tickers) != set(tickers):
    missing = set(tickers) - set(valid_tickers)
    st.warning(f"⚠️ No data found for: {', '.join(missing)}. Using {len(valid_tickers)} valid tickers.")
    tickers = valid_tickers

# Compute returns
returns = compute_returns(prices)
mean_returns = returns.mean()
cov_matrix = returns.cov()

# ── Run optimization ─────────────────────────────────────────────
max_sharpe_weights = optimize_max_sharpe(mean_returns, cov_matrix)
min_vol_weights = optimize_min_volatility(mean_returns, cov_matrix)
ef_results = optimize_efficient_frontier(mean_returns, cov_matrix)
mc_results, mc_weights = run_monte_carlo(mean_returns, cov_matrix, tickers)

# Extract MC data
mc_ret, mc_vol, mc_sharpe = mc_results

# Max Sharpe portfolio metrics
if max_sharpe_weights is not None:
    ms_ret, ms_vol, ms_sharpe = portfolio_performance(max_sharpe_weights, mean_returns, cov_matrix)

# Min volatility portfolio metrics
if min_vol_weights is not None:
    mv_ret, mv_vol, mv_sharpe = portfolio_performance(min_vol_weights, mean_returns, cov_matrix)

# Compute additional risk metrics for max Sharpe portfolio
daily_portfolio_returns = (returns * max_sharpe_weights).sum(axis=1)
cumulative_returns = (1 + returns).cumprod()
portfolio_cum_returns = (cumulative_returns * max_sharpe_weights).sum(axis=1)

var_95 = compute_var(daily_portfolio_returns)
cvar_95 = compute_cvar(daily_portfolio_returns)
mdd = max_drawdown(portfolio_cum_returns)

# ── Benchmark (SPY) comparison ───────────────────────────────────
benchmark_data = None
if "SPY" in tickers:
    bench_idx = tickers.index("SPY")
    bench_weights = np.zeros(len(tickers))
    bench_weights[bench_idx] = 1.0
    bench_ret, bench_vol, bench_sharpe = portfolio_performance(bench_weights, mean_returns, cov_matrix)
    bench_daily = returns.iloc[:, bench_idx]
    benchmark_data = {
        "return": bench_ret,
        "volatility": bench_vol,
        "sharpe": bench_sharpe,
        "var_95": compute_var(bench_daily),
        "cvar_95": compute_cvar(bench_daily),
        "max_drawdown": max_drawdown((1 + returns.iloc[:, bench_idx]).cumprod()),
    }

# ── Layout: Tabs ─────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📈 Efficient Frontier", "📋 Portfolio Details", "📊 Risk Analytics"])

# ── Tab 1: Efficient Frontier ────────────────────────────────────
with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Efficient Frontier & Monte Carlo Simulation")

        fig = go.Figure()

        # Monte Carlo scatter
        fig.add_trace(
            go.Scatter(
                x=mc_vol,
                y=mc_ret,
                mode="markers",
                name="Random Portfolios",
                marker=dict(
                    size=3,
                    color=mc_sharpe,
                    colorscale="Viridis",
                    colorbar=dict(title="Sharpe Ratio"),
                    opacity=0.5,
                ),
                hovertemplate="Return: %{y:.1%}<br>Volatility: %{x:.1%}<extra></extra>",
            )
        )

        # Efficient frontier line
        ef_returns = [r["return"] for r in ef_results]
        ef_vols = [r["volatility"] for r in ef_results]
        fig.add_trace(
            go.Scatter(
                x=ef_vols,
                y=ef_returns,
                mode="lines",
                name="Efficient Frontier",
                line=dict(color="red", width=2.5),
            )
        )

        # Max Sharpe portfolio
        fig.add_trace(
            go.Scatter(
                x=[ms_vol],
                y=[ms_ret],
                mode="markers+text",
                name="Max Sharpe",
                marker=dict(color="gold", size=16, symbol="star", line=dict(color="black", width=1)),
                text=["★ Max Sharpe"],
                textposition="top center",
                textfont=dict(size=11, color="black"),
            )
        )

        # Min volatility portfolio
        fig.add_trace(
            go.Scatter(
                x=[mv_vol],
                y=[mv_ret],
                mode="markers+text",
                name="Min Volatility",
                marker=dict(color="blue", size=12, symbol="diamond", line=dict(color="black", width=1)),
                text=["Min Vol"],
                textposition="bottom center",
                textfont=dict(size=10, color="darkblue"),
            )
        )

        # SPY benchmark
        if benchmark_data:
            fig.add_trace(
                go.Scatter(
                    x=[benchmark_data["volatility"]],
                    y=[benchmark_data["return"]],
                    mode="markers+text",
                    name="SPY (Benchmark)",
                    marker=dict(color="gray", size=12, symbol="circle", line=dict(color="black", width=1)),
                    text=["SPY"],
                    textposition="middle right",
                    textfont=dict(size=10, color="gray"),
                )
            )

        fig.update_layout(
            xaxis_title="Annualized Volatility",
            yaxis_title="Annualized Return",
            xaxis_tickformat=".0%",
            yaxis_tickformat=".0%",
            hovermode="closest",
            height=550,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            margin=dict(l=20, r=20, t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Max Sharpe Allocation")

        if max_sharpe_weights is not None:
            # Filter out zero-weight stocks for cleaner display
            alloc_df = pd.DataFrame(
                {"Ticker": tickers, "Weight": max_sharpe_weights * 100}
            ).sort_values("Weight", ascending=True)
            alloc_df = alloc_df[alloc_df["Weight"] > 0.1]  # Show only meaningful allocations

            fig_pie = go.Figure(
                go.Pie(
                    labels=alloc_df["Ticker"],
                    values=alloc_df["Weight"],
                    hole=0.4,
                    textinfo="label+percent",
                    textfont=dict(size=11),
                    marker=dict(colors=px.colors.qualitative.Set2),
                )
            )
            fig_pie.update_layout(
                height=350,
                showlegend=False,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.metric("Expected Annual Return", f"{ms_ret:.2%}")
            st.metric("Annual Volatility", f"{ms_vol:.2%}")
            st.metric("Sharpe Ratio", f"{ms_sharpe:.2f}")
        else:
            st.warning("Optimization failed. Try different tickers.")

    # Individual stock risk-return
    st.subheader("Individual Stock Risk-Return Profile")
    stock_metrics = []
    for i, ticker in enumerate(tickers):
        ret = mean_returns.iloc[i] * TRADING_DAYS
        vol = np.sqrt(cov_matrix.iloc[i, i]) * np.sqrt(TRADING_DAYS)
        sharpe = (ret - RISK_FREE_RATE) / vol
        stock_metrics.append({"Ticker": ticker, "Return": ret, "Volatility": vol, "Sharpe": sharpe})

    stock_df = pd.DataFrame(stock_metrics)

    fig_stocks = go.Figure()
    fig_stocks.add_trace(
        go.Scatter(
            x=stock_df["Volatility"],
            y=stock_df["Return"],
            mode="markers+text",
            text=stock_df["Ticker"],
            textposition="top center",
            marker=dict(
                size=10,
                color=stock_df["Sharpe"],
                colorscale="RdYlGn",
                colorbar=dict(title="Sharpe"),
                line=dict(color="black", width=0.5),
            ),
            hovertemplate="<b>%{text}</b><br>Return: %{y:.1%}<br>Risk: %{x:.1%}<br>Sharpe: %{marker.color:.2f}<extra></extra>",
        )
    )
    fig_stocks.update_layout(
        xaxis_title="Annualized Volatility",
        yaxis_title="Annualized Return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=400,
        margin=dict(l=20, r=20, t=10, b=10),
    )
    st.plotly_chart(fig_stocks, use_container_width=True)

# ── Tab 2: Portfolio Details ─────────────────────────────────────
with tab2:
    st.subheader("Portfolio Comparison")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("##### 🏆 Max Sharpe Portfolio")
        if max_sharpe_weights is not None:
            alloc = pd.DataFrame({"Ticker": tickers, "Weight": max_sharpe_weights})
            alloc = alloc.sort_values("Weight", ascending=False)
            alloc["Weight"] = alloc["Weight"].apply(lambda x: f"{x:.2%}")
            st.dataframe(alloc[alloc["Weight"] != "0.00%"], use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("##### 🛡️ Min Volatility Portfolio")
        if min_vol_weights is not None:
            alloc = pd.DataFrame({"Ticker": tickers, "Weight": min_vol_weights})
            alloc = alloc.sort_values("Weight", ascending=False)
            alloc["Weight"] = alloc["Weight"].apply(lambda x: f"{x:.2%}")
            st.dataframe(alloc[alloc["Weight"] != "0.00%"], use_container_width=True, hide_index=True)

    with col_c:
        st.markdown("##### 🎲 Equal Weight")
        alloc = pd.DataFrame({"Ticker": tickers, "Weight": [1 / len(tickers)] * len(tickers)})
        alloc["Weight"] = alloc["Weight"].apply(lambda x: f"{x:.2%}")
        st.dataframe(alloc, use_container_width=True, hide_index=True)

    # Cumulative returns comparison
    st.subheader("Cumulative Returns Comparison")

    # Reindex to daily frequency and fill forward
    daily_prices = prices.resample("D").ffill()
    daily_returns = np.log(daily_prices / daily_prices.shift(1)).dropna()

    # Max Sharpe cumulative
    ms_daily = (daily_returns * max_sharpe_weights).sum(axis=1)
    ms_cum = (1 + ms_daily).cumprod()

    # Min Vol cumulative
    mv_daily = (daily_returns * min_vol_weights).sum(axis=1)
    mv_cum = (1 + mv_daily).cumprod()

    # Equal weight cumulative
    eq_daily = daily_returns.mean(axis=1)
    eq_cum = (1 + eq_daily).cumprod()

    fig_cum = go.Figure()
    fig_cum.add_trace(
        go.Scatter(
            x=ms_cum.index,
            y=ms_cum.values,
            mode="lines",
            name="Max Sharpe",
            line=dict(color="gold", width=2),
        )
    )
    fig_cum.add_trace(
        go.Scatter(
            x=mv_cum.index,
            y=mv_cum.values,
            mode="lines",
            name="Min Volatility",
            line=dict(color="blue", width=2),
        )
    )
    fig_cum.add_trace(
        go.Scatter(
            x=eq_cum.index,
            y=eq_cum.values,
            mode="lines",
            name="Equal Weight",
            line=dict(color="gray", width=1.5, dash="dash"),
        )
    )
    if benchmark_data and "SPY" in tickers:
        spy_idx = tickers.index("SPY")
        spy_cum = (1 + daily_returns.iloc[:, spy_idx]).cumprod()
        fig_cum.add_trace(
            go.Scatter(
                x=spy_cum.index,
                y=spy_cum.values,
                mode="lines",
                name="SPY (Benchmark)",
                line=dict(color="black", width=2, dash="dot"),
            )
        )

    fig_cum.update_layout(
        xaxis_title="Date",
        yaxis_title="Cumulative Return (Base=1)",
        height=400,
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=20, r=20, t=10, b=10),
    )
    st.plotly_chart(fig_cum, use_container_width=True)

    # Correlation heatmap
    st.subheader("Correlation Matrix")
    corr_matrix = returns.corr()

    fig_corr = go.Figure(
        go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale="RdBu_r",
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            colorbar=dict(title="Correlation"),
        )
    )
    fig_corr.update_layout(height=450, margin=dict(l=20, r=20, t=10, b=10))
    st.plotly_chart(fig_corr, use_container_width=True)

# ── Tab 3: Risk Analytics ────────────────────────────────────────
with tab3:
    st.subheader("Risk Metrics — Max Sharpe Portfolio")

    col_risk_1, col_risk_2, col_risk_3, col_risk_4 = st.columns(4)

    with col_risk_1:
        st.metric("Value-at-Risk (95%)", f"{var_95:.2%}", help="Maximum expected loss on a normal trading day at 95% confidence")
        st.metric("Max Drawdown", f"{mdd:.2%}", help="Largest peak-to-trough decline in cumulative returns")

    with col_risk_2:
        st.metric("CVaR / Expected Shortfall (95%)", f"{cvar_95:.2%}", help="Average loss in the worst 5% of days")
        st.metric("Annualized Return", f"{ms_ret:.2%}")

    with col_risk_3:
        st.metric("Sharpe Ratio", f"{ms_sharpe:.2f}")
        st.metric("Annualized Volatility", f"{ms_vol:.2%}")

    with col_risk_4:
        if benchmark_data:
            st.metric(
                "vs. SPY Sharpe",
                f"{ms_sharpe - benchmark_data['sharpe']:+.2f}",
                delta=f"{ms_sharpe - benchmark_data['sharpe']:+.2f}",
            )
            st.metric("SPY Sharpe Ratio", f"{benchmark_data['sharpe']:.2f}")

    # Benchmark comparison table
    if benchmark_data:
        st.subheader("Portfolio vs. Benchmark (SPY)")
        comp_data = {
            "Metric": [
                "Annual Return",
                "Annual Volatility",
                "Sharpe Ratio",
                "VaR (95%)",
                "CVaR (95%)",
                "Max Drawdown",
            ],
            "Max Sharpe Portfolio": [
                f"{ms_ret:.2%}",
                f"{ms_vol:.2%}",
                f"{ms_sharpe:.2f}",
                f"{var_95:.2%}",
                f"{cvar_95:.2%}",
                f"{mdd:.2%}",
            ],
            "SPY Benchmark": [
                f"{benchmark_data['return']:.2%}",
                f"{benchmark_data['volatility']:.2%}",
                f"{benchmark_data['sharpe']:.2f}",
                f"{benchmark_data['var_95']:.2%}",
                f"{benchmark_data['cvar_95']:.2%}",
                f"{benchmark_data['max_drawdown']:.2%}",
            ],
        }
        comp_df = pd.DataFrame(comp_data)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Return distribution histogram
    st.subheader("Daily Return Distribution — Max Sharpe Portfolio")
    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Histogram(
            x=daily_portfolio_returns,
            nbinsx=60,
            name="Daily Returns",
            marker=dict(color="steelblue", opacity=0.7),
            hovertemplate="Return: %{x:.2%}<br>Count: %{y}<extra></extra>",
        )
    )
    # Add VaR line
    fig_dist.add_vline(
        x=var_95,
        line_dash="dash",
        line_color="red",
        annotation_text=f"VaR 95%: {var_95:.2%}",
        annotation_position="top left",
    )
    fig_dist.add_vline(
        x=0,
        line_dash="solid",
        line_color="gray",
        line_width=0.5,
    )
    fig_dist.update_layout(
        xaxis_title="Daily Return",
        yaxis_title="Frequency",
        xaxis_tickformat=".1%",
        height=350,
        margin=dict(l=20, r=20, t=10, b=10),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Rolling volatility
    st.subheader("30-Day Rolling Volatility")
    rolling_vol = daily_portfolio_returns.rolling(30).std() * np.sqrt(TRADING_DAYS)

    fig_roll = go.Figure()
    fig_roll.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol.values,
            mode="lines",
            fill="tozeroy",
            name="Rolling Volatility (30D)",
            line=dict(color="steelblue", width=1.5),
        )
    )
    if benchmark_data and "SPY" in tickers:
        spy_roll = bench_daily.rolling(30).std() * np.sqrt(TRADING_DAYS)
        fig_roll.add_trace(
            go.Scatter(
                x=spy_roll.index,
                y=spy_roll.values,
                mode="lines",
                name="SPY Rolling Vol (30D)",
                line=dict(color="gray", width=1, dash="dash"),
            )
        )

    fig_roll.update_layout(
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        yaxis_tickformat=".0%",
        height=350,
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=20, r=20, t=10, b=10),
    )
    st.plotly_chart(fig_roll, use_container_width=True)


# ── Footer ───────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ Disclaimer: This tool is for educational and demonstration purposes only. "
    "Past performance does not guarantee future results. Not financial advice."
)
