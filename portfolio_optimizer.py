"""
Portfolio Optimization Project
-------------------------------
Builds the Markowitz efficient frontier for a 10-asset universe, finds the
max-Sharpe and min-volatility portfolios via constrained optimization, and
backtests a rolling-rebalanced max-Sharpe strategy against equal-weight and
buy-and-hold SPY baselines.
"""

import os
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
TICKERS = ['AAPL', 'MSFT', 'JPM', 'XOM', 'JNJ', 'PG', 'SPY', 'TLT', 'GLD', 'NVDA']
START_DATE = '2019-01-01'
END_DATE = '2024-01-01'
TRADING_DAYS = 252

RISK_FREE_RATE = 0.02          # rough approximation, ~10yr treasury
NUM_MC_PORTFOLIOS = 10_000     # Monte Carlo sample size
N_FRONTIER_POINTS = 100        # resolution of the exact efficient frontier

LOOKBACK_DAYS = 504            # ~2 years, used to fit rolling weights
REBALANCE_FREQ = 63            # ~1 quarter, in trading days

OUTPUT_DIR = 'outputs'

N = len(TICKERS)
BOUNDS = tuple((0, 1) for _ in range(N))               # no shorting, no leverage
SUM_TO_ONE = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

np.random.seed(42)  # reproducible Monte Carlo + optimizer starting point


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_data(tickers, start, end):
    """Download adjusted daily close prices and derive returns/mean/cov."""
    prices = yf.download(tickers, start=start, end=end)['Close']
    daily_returns = prices.pct_change().dropna()
    mean_returns = daily_returns.mean() * TRADING_DAYS
    cov_matrix = daily_returns.cov() * TRADING_DAYS
    return prices, daily_returns, mean_returns, cov_matrix


# ----------------------------------------------------------------------
# Core portfolio math
# ----------------------------------------------------------------------
def portfolio_performance(weights, mean_returns, cov_matrix):
    """Return (expected annual return, annual volatility) for given weights."""
    weights = np.array(weights)
    port_return = np.dot(weights, mean_returns)
    port_variance = weights.T @ cov_matrix @ weights   # quadratic form w'Σw
    port_volatility = np.sqrt(port_variance)
    return port_return, port_volatility


def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    """Negative Sharpe ratio (scipy minimizes, so we flip the sign to maximize)."""
    p_ret, p_vol = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(p_ret - risk_free_rate) / p_vol


def portfolio_volatility(weights, mean_returns, cov_matrix):
    """Just the volatility component, used as the objective for min-vol solves."""
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def optimize_portfolio(objective, mean_returns, cov_matrix, extra_args=(),
                        extra_constraints=()):
    """Shared SLSQP solve: minimizes `objective` subject to weights summing to 1,
    each weight in [0, 1], plus any extra constraints (e.g. a target return)."""
    initial_guess = np.array([1 / N] * N)
    constraints = (SUM_TO_ONE, *extra_constraints)
    result = minimize(
        objective, initial_guess,
        args=(mean_returns, cov_matrix, *extra_args),
        method='SLSQP', bounds=BOUNDS, constraints=constraints
    )
    return result


# ----------------------------------------------------------------------
# Monte Carlo cloud
# ----------------------------------------------------------------------
def simulate_random_portfolios(mean_returns, cov_matrix, num_portfolios, risk_free_rate):
    """Randomly sample valid weight vectors and score each on return/vol/Sharpe."""
    results = np.zeros((3, num_portfolios))  # rows: return, volatility, sharpe
    for i in range(num_portfolios):
        weights = np.random.random(N)
        weights /= weights.sum()
        port_return, port_vol = portfolio_performance(weights, mean_returns, cov_matrix)
        results[0, i] = port_return
        results[1, i] = port_vol
        results[2, i] = (port_return - risk_free_rate) / port_vol
    return results


# ----------------------------------------------------------------------
# Exact efficient frontier
# ----------------------------------------------------------------------
def compute_efficient_frontier(mean_returns, cov_matrix, n_points):
    """For a range of target returns, find the minimum achievable volatility."""
    target_returns = np.linspace(mean_returns.min(), mean_returns.max(), n_points)
    frontier_volatility = []
    for target in target_returns:
        target_constraint = {
            'type': 'eq',
            'fun': lambda w, t=target: portfolio_performance(w, mean_returns, cov_matrix)[0] - t
        }
        result = optimize_portfolio(
            lambda w, mr, cm: portfolio_volatility(w, mr, cm),
            mean_returns, cov_matrix,
            extra_constraints=(target_constraint,)
        )
        frontier_volatility.append(result.fun)
    return target_returns, frontier_volatility


# ----------------------------------------------------------------------
# Rolling backtest
# ----------------------------------------------------------------------
def run_rolling_backtest(returns, risk_free_rate, lookback_days, rebalance_freq):
    """Quarterly-rebalanced max-Sharpe strategy vs. a quarterly-rebalanced
    equal-weight strategy, using only trailing data at each rebalance (no lookahead)."""
    dates = returns.index
    rebalance_dates = dates[lookback_days::rebalance_freq]
    equal_weights = np.array([1 / N] * N)

    opt_returns, eq_returns = [], []

    for i, reb_date in enumerate(rebalance_dates):
        reb_idx = dates.get_loc(reb_date)
        next_idx = dates.get_loc(rebalance_dates[i + 1]) if i < len(rebalance_dates) - 1 else len(dates)

        # Fit weights using only the trailing lookback window
        hist_returns = returns.iloc[reb_idx - lookback_days: reb_idx]
        hist_mean = hist_returns.mean() * TRADING_DAYS
        hist_cov = hist_returns.cov() * TRADING_DAYS

        opt_result = optimize_portfolio(neg_sharpe_ratio, hist_mean, hist_cov,
                                         extra_args=(risk_free_rate,))
        opt_weights = opt_result.x

        # Apply those fixed weights over the actual (future) holding period
        holding_returns = returns.iloc[reb_idx:next_idx]
        opt_returns.append(holding_returns.dot(opt_weights))
        eq_returns.append(holding_returns.dot(equal_weights))

    return pd.concat(opt_returns), pd.concat(eq_returns)


# ----------------------------------------------------------------------
# Performance stats
# ----------------------------------------------------------------------
def compute_stats(daily_returns, risk_free_rate):
    """Annualized return, volatility, Sharpe, max drawdown, and Calmar ratio
    for a series of daily returns."""
    cumulative = (1 + daily_returns).cumprod()

    n_days = len(daily_returns)
    total_return = cumulative.iloc[-1] - 1
    annual_return = (1 + total_return) ** (TRADING_DAYS / n_days) - 1

    annual_vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (annual_return - risk_free_rate) / annual_vol

    # Max drawdown: largest observed loss from a running peak
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()  # most negative value

    calmar = annual_return / abs(max_drawdown)

    return {
        'Annual Return': annual_return,
        'Annual Volatility': annual_vol,
        'Sharpe Ratio': sharpe,
        'Max Drawdown': max_drawdown,
        'Calmar Ratio': calmar,
    }


def print_stats_table(portfolio_returns, equal_weight_returns, spy_returns, risk_free_rate):
    stats = {
        'Optimized': compute_stats(portfolio_returns, risk_free_rate),
        'Equal Weight': compute_stats(equal_weight_returns, risk_free_rate),
        'SPY': compute_stats(spy_returns, risk_free_rate),
    }
    df = pd.DataFrame(stats).T
    display_df = df.copy()
    display_df['Annual Return'] = display_df['Annual Return'].map('{:.2%}'.format)
    display_df['Annual Volatility'] = display_df['Annual Volatility'].map('{:.2%}'.format)
    display_df['Sharpe Ratio'] = display_df['Sharpe Ratio'].map('{:.2f}'.format)
    display_df['Max Drawdown'] = display_df['Max Drawdown'].map('{:.2%}'.format)
    display_df['Calmar Ratio'] = display_df['Calmar Ratio'].map('{:.2f}'.format)
    print("\n" + display_df.to_string())
    return df  # unformatted, for saving to CSV


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def plot_frontier(mc_results, frontier_returns, frontier_vol,
                   max_sharpe_point, min_vol_point, equal_weight_point):
    plt.figure(figsize=(10, 7))
    plt.scatter(mc_results[1], mc_results[0], c=mc_results[2], cmap='viridis',
                marker='o', s=8, alpha=0.4)
    plt.colorbar(label='Sharpe Ratio')
    plt.plot(frontier_vol, frontier_returns, 'r--', linewidth=2, label='Efficient Frontier')
    plt.scatter(*max_sharpe_point[::-1], c='red', marker='*', s=400, label='Max Sharpe')
    plt.scatter(*min_vol_point[::-1], c='blue', marker='*', s=400, label='Min Volatility')
    plt.scatter(*equal_weight_point[::-1], c='black', marker='X', s=200, label='Equal Weight')
    plt.xlabel('Volatility (Risk)')
    plt.ylabel('Expected Return')
    plt.title('Efficient Frontier with Key Portfolios')
    plt.legend()
    plt.tight_layout()


def plot_backtest(cum_optimized, cum_equal, cum_spy):
    plt.figure(figsize=(12, 7))
    plt.plot(cum_optimized, label='Optimized (Rolling Max Sharpe)', linewidth=2)
    plt.plot(cum_equal, label='Equal Weight', linewidth=2)
    plt.plot(cum_spy, label='Buy & Hold SPY', linewidth=2, linestyle='--')
    plt.xlabel('Date')
    plt.ylabel('Growth of $1')
    plt.title('Backtest: Rolling Max Sharpe vs. Baselines')
    plt.legend()
    plt.tight_layout()


def print_weights(label, weights, mean_returns, cov_matrix, risk_free_rate):
    ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)
    print(f"\n{label}")
    for ticker, w in zip(TICKERS, weights):
        if w > 0.001:  # skip zero-weight clutter
            print(f"  {ticker}: {w:.2%}")
    print(f"  Return: {ret:.2%}, Volatility: {vol:.2%}, Sharpe: {(ret - risk_free_rate) / vol:.2f}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Saving outputs to:", os.path.abspath(OUTPUT_DIR))

    prices, returns, mean_returns, cov_matrix = load_data(TICKERS, START_DATE, END_DATE)

    equal_weights = np.array([1 / N] * N)
    eq_ret, eq_vol = portfolio_performance(equal_weights, mean_returns, cov_matrix)
    print(f"Equal-weight portfolio -> Return: {eq_ret:.2%}, Volatility: {eq_vol:.2%}")

    # Monte Carlo cloud
    mc_results = simulate_random_portfolios(mean_returns, cov_matrix, NUM_MC_PORTFOLIOS, RISK_FREE_RATE)

    # Max Sharpe / Min Volatility portfolios
    max_sharpe_weights = optimize_portfolio(
        neg_sharpe_ratio, mean_returns, cov_matrix, extra_args=(RISK_FREE_RATE,)
    ).x
    min_vol_weights = optimize_portfolio(
        lambda w, mr, cm: portfolio_volatility(w, mr, cm), mean_returns, cov_matrix
    ).x

    print_weights("Max Sharpe weights:", max_sharpe_weights, mean_returns, cov_matrix, RISK_FREE_RATE)
    print_weights("Min Volatility weights:", min_vol_weights, mean_returns, cov_matrix, RISK_FREE_RATE)

    # Exact efficient frontier curve
    frontier_returns, frontier_vol = compute_efficient_frontier(mean_returns, cov_matrix, N_FRONTIER_POINTS)

    plot_frontier(
        mc_results, frontier_returns, frontier_vol,
        max_sharpe_point=portfolio_performance(max_sharpe_weights, mean_returns, cov_matrix),
        min_vol_point=portfolio_performance(min_vol_weights, mean_returns, cov_matrix),
        equal_weight_point=(eq_ret, eq_vol),
    )
    plt.savefig(os.path.join(OUTPUT_DIR, 'efficient_frontier.png'), dpi=150, bbox_inches='tight')

    # Rolling backtest
    portfolio_returns, equal_weight_returns = run_rolling_backtest(
        returns, RISK_FREE_RATE, LOOKBACK_DAYS, REBALANCE_FREQ
    )
    spy_returns = returns['SPY'].loc[portfolio_returns.index]

    cum_optimized = (1 + portfolio_returns).cumprod()
    cum_equal = (1 + equal_weight_returns).cumprod()
    cum_spy = (1 + spy_returns).cumprod()

    plot_backtest(cum_optimized, cum_equal, cum_spy)
    plt.savefig(os.path.join(OUTPUT_DIR, 'backtest.png'), dpi=150, bbox_inches='tight')

    print(f"\nFinal value — Optimized:   ${cum_optimized.iloc[-1]:.2f}")
    print(f"Final value — Equal Weight: ${cum_equal.iloc[-1]:.2f}")
    print(f"Final value — SPY:          ${cum_spy.iloc[-1]:.2f}")

    stats_df = print_stats_table(portfolio_returns, equal_weight_returns, spy_returns, RISK_FREE_RATE)
    stats_df.to_csv(os.path.join(OUTPUT_DIR, 'stats_table.csv'))

    plt.show()  # renders both figures at once


if __name__ == '__main__':
    main()