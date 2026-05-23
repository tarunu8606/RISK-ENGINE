"""
Market Risk Engine - Monte Carlo Value at Risk (VaR) Simulator
Author: U. Tarun

Fetches historical price data for a portfolio of stocks,
computes daily log returns, simulates future price paths using
Monte Carlo, and estimates portfolio VaR and CVaR at given confidence levels.
"""

import numpy as np
import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta


# ── CONFIG ─────────────────────────────────────────────────────────────────────
PORTFOLIO = {
    "AAPL": 10,   # shares
    "MSFT": 8,
    "GOOGL": 5,
    "JPM":  12,
    "GS":   6,
}
CONFIDENCE_LEVELS = [0.95, 0.99]
N_SIMULATIONS     = 10_000
HORIZON_DAYS      = 1
LOOKBACK_DAYS     = 252


# ── DATA FETCH ─────────────────────────────────────────────────────────────────
def fetch_prices(ticker: str, days: int) -> list[float]:
    """Fetch closing prices via Yahoo Finance public API."""
    end   = int(datetime.now().timestamp())
    start = int((datetime.now() - timedelta(days=days + 60)).timestamp())

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Referer": "https://finance.yahoo.com/",
    }

    for interval in ["1d"]:
        url = (
            f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
            f"?period1={start}&period2={end}&interval={interval}"
        )
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data   = json.loads(r.read())
                closes = data["chart"]["result"][0]["indicators"]["quote"][0]["close"]
                return [p for p in closes if p is not None][-days:]
        except Exception:
            continue
    raise ConnectionError(f"Could not fetch data for {ticker}")


def synthetic_prices(ticker: str, days: int, seed: int) -> list[float]:
    """
    Fallback: generate realistic synthetic prices using geometric Brownian motion.
    Uses known approximate parameters for each ticker.
    """
    params = {
        "AAPL":  (182.0,  0.28),
        "MSFT":  (415.0,  0.25),
        "GOOGL": (175.0,  0.27),
        "JPM":   (198.0,  0.22),
        "GS":    (480.0,  0.24),
    }
    S0, sigma = params.get(ticker, (100.0, 0.25))
    mu = 0.10   # ~10% annual drift
    dt = 1/252

    rng = np.random.default_rng(seed)
    returns = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), days)
    prices  = S0 * np.exp(np.cumsum(returns))
    return prices.tolist()


# ── RETURNS & COVARIANCE ────────────────────────────────────────────────────────
def log_returns(prices: list[float]) -> np.ndarray:
    p = np.array(prices)
    return np.log(p[1:] / p[:-1])


def build_covariance(returns_matrix: np.ndarray) -> np.ndarray:
    """Annualised covariance matrix with Ledoit-Wolf shrinkage."""
    cov = np.cov(returns_matrix)
    n   = cov.shape[0]
    mu  = np.trace(cov) / n
    # Oracle approximating shrinkage
    alpha = 0.1
    shrunk = (1 - alpha) * cov + alpha * mu * np.eye(n)
    return shrunk * 252


# ── MONTE CARLO ─────────────────────────────────────────────────────────────────
def simulate(
    current_prices: dict,
    shares:         dict,
    mean_returns:   np.ndarray,
    cov_matrix:     np.ndarray,
    n_sim:          int,
    horizon:        int,
) -> np.ndarray:
    tickers   = list(shares.keys())
    exposures = np.array([shares[t] * current_prices[t] for t in tickers], dtype=float)
    port_val  = exposures.sum()
    w         = exposures / port_val

    daily_mean = mean_returns / 252
    daily_cov  = cov_matrix  / 252

    # Ensure positive definite
    daily_cov += np.eye(len(tickers)) * 1e-8
    L = np.linalg.cholesky(daily_cov)

    pnl = np.zeros(n_sim)
    for _ in range(horizon):
        z     = np.random.standard_normal((len(tickers), n_sim))
        r     = daily_mean[:, None] + L @ z
        pnl  += w @ r

    return pnl * port_val


# ── RISK METRICS ────────────────────────────────────────────────────────────────
def var(pnl: np.ndarray, conf: float) -> float:
    return float(-np.percentile(pnl, (1 - conf) * 100))

def cvar(pnl: np.ndarray, conf: float) -> float:
    threshold = np.percentile(pnl, (1 - conf) * 100)
    tail = pnl[pnl <= threshold]
    return float(-tail.mean()) if len(tail) else 0.0


# ── REPORT ──────────────────────────────────────────────────────────────────────
def print_report(portfolio_value, current_prices, shares, pnl, data_source):
    print("\n" + "=" * 60)
    print("  MARKET RISK ENGINE  |  Monte Carlo VaR Report")
    print("=" * 60)
    print(f"  Data Source      : {data_source}")
    print(f"  Portfolio Value  : ${portfolio_value:>12,.2f}")
    print(f"  Simulations      : {N_SIMULATIONS:>12,}")
    print(f"  Horizon          : {HORIZON_DAYS:>11} day(s)")
    print(f"  Lookback         : {LOOKBACK_DAYS:>10} trading days")
    print("-" * 60)
    print(f"  {'Ticker':<8} {'Shares':>6}  {'Price':>10}  {'Exposure':>14}")
    print("-" * 60)
    for t, s in shares.items():
        exp = s * current_prices[t]
        pct = exp / portfolio_value * 100
        print(f"  {t:<8} {s:>6}  ${current_prices[t]:>9,.2f}  ${exp:>10,.2f}  ({pct:.1f}%)")
    print("-" * 60)
    for c in CONFIDENCE_LEVELS:
        v  = var(pnl, c)
        cv = cvar(pnl, c)
        print(f"  VaR  ({int(c*100)}%)  : ${v:>10,.2f}  ({v/portfolio_value*100:.3f}% of NAV)")
        print(f"  CVaR ({int(c*100)}%)  : ${cv:>10,.2f}  ({cv/portfolio_value*100:.3f}% of NAV)")
        print()
    print("=" * 60)


# ── MAIN ────────────────────────────────────────────────────────────────────────
def main():
    print("Fetching market data...")
    tickers       = list(PORTFOLIO.keys())
    price_series  = {}
    current_prices = {}
    data_source   = "Yahoo Finance (live)"

    for i, ticker in enumerate(tickers):
        try:
            prices = fetch_prices(ticker, LOOKBACK_DAYS)
            price_series[ticker]    = prices
            current_prices[ticker]  = prices[-1]
            print(f"  {ticker}: ${prices[-1]:.2f}  ({len(prices)} days) [live]")
        except Exception:
            prices = synthetic_prices(ticker, LOOKBACK_DAYS, seed=i * 42)
            price_series[ticker]    = prices
            current_prices[ticker]  = prices[-1]
            data_source             = "Synthetic GBM (offline mode)"
            print(f"  {ticker}: ${prices[-1]:.2f}  ({len(prices)} days) [synthetic]")

    returns_matrix = np.array([log_returns(price_series[t]) for t in tickers])
    mean_returns   = returns_matrix.mean(axis=1) * 252
    cov_matrix     = build_covariance(returns_matrix)

    portfolio_value = sum(PORTFOLIO[t] * current_prices[t] for t in tickers)

    print(f"\nRunning {N_SIMULATIONS:,} Monte Carlo simulations...")
    np.random.seed(42)
    pnl = simulate(
        current_prices, PORTFOLIO,
        mean_returns, cov_matrix,
        N_SIMULATIONS, HORIZON_DAYS,
    )

    print_report(portfolio_value, current_prices, PORTFOLIO, pnl, data_source)


if __name__ == "__main__":
    main()
