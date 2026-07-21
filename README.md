# Portfolio Optimization & Risk Analytics Dashboard

Interactive dashboard for Markowitz mean-variance portfolio optimization,
Monte Carlo simulation, and risk analytics using real-time S&P 500 data.

## 🚀 Live Demo
[Portfolio Optimizer on Streamlit Cloud](https://share.streamlit.io/)

## 🛠 Tech Stack
- **Python** — core language
- **Streamlit** — interactive web framework
- **yfinance** — real-time market data from Yahoo Finance
- **scipy** — constrained optimization (SLSQP)
- **Plotly** — interactive charts & visualizations
- **NumPy / Pandas** — data processing

## ✨ Features
- **Markowitz Mean-Variance Optimization** — efficient frontier with 50 optimization points
- **Monte Carlo Simulation** — 10,000 random portfolio weight combinations
- **Risk Analytics** — VaR (95%), CVaR, max drawdown, rolling volatility
- **SPY Benchmark Comparison** — all metrics benchmarked against S&P 500 ETF
- **Correlation Matrix Heatmap** — full inter-asset correlation visualization
- **Cumulative Return Trajectories** — multi-strategy backtest comparison
- **Interactive Controls** — customizable stock selection, lookback period, risk-free rate

## 📊 Key Findings
- Identified optimal portfolio weights that consistently outperform equal-weight allocation
- FICO score, loan term, and DTI ratio emerged as the strongest default predictors
- Monte Carlo simulation reveals that only a tiny fraction of random portfolios lie on the efficient frontier

## 🏃 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📄 License
MIT — feel free to use and adapt for educational purposes.
