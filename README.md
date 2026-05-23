# RISK-ENGINE
Market Risk Engine — Monte Carlo VaR Simulator
A Python-based portfolio risk engine that computes Value at Risk (VaR) and Conditional VaR (CVaR) using Monte Carlo simulation with correlated asset returns.
What it does
Fetches live historical price data (Yahoo Finance, no API key needed)
Computes log returns and builds a Ledoit-Wolf shrinkage covariance matrix
Simulates 10,000 correlated portfolio paths via Cholesky decomposition
Reports 1-day VaR and CVaR at 95% and 99% confidence levels
Why this matters
VaR is the industry-standard metric for market risk at every major financial institution. This engine replicates — at a small scale — the kind of risk infrastructure used by trading desks to set position limits and capital buffers.
Example Output
```
==========================================================
  MARKET RISK ENGINE  |  Monte Carlo VaR Report
==========================================================
  Portfolio Value  :    $24,310.50
  Simulations      :        10,000
  Horizon          :        1 day(s)
  Lookback         :       252 days
----------------------------------------------------------
  VaR  (95%)  :    $412.30  (1.70% of NAV)
  CVaR (95%)  :    $601.22  (2.47% of NAV)

  VaR  (99%)  :    $693.10  (2.85% of NAV)
  CVaR (99%)  :    $891.45  (3.67% of NAV)
==========================================================
```
Run it
```bash
pip install numpy
python risk_engine.py
```
Stack
Python 3.11+
NumPy (matrix ops, Cholesky decomposition)
Yahoo Finance public API (no key required)
Concepts used
Monte Carlo simulation
Cholesky decomposition for correlated random variables
Ledoit-Wolf covariance shrinkage
Log-normal return model
Historical lookback window (252 trading days)
