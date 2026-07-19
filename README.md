# Portfolio Optimization

I'm a math student at the University of Vienna. I wanted to actually use the
math I'm learning (linear algebra, probability, optimization) on something
real, so I built this: a tool that figures out the best way to split money
across 10 assets, and then tests whether that "best" way actually holds up
over time.

## What it does

1. Builds the efficient frontier for a 10-asset portfolio (the curve of
   best-possible return for each level of risk)
2. Finds the exact max-Sharpe and min-volatility portfolios using
   `scipy.optimize`
3. Backtests a rolling version of this (re-optimizing every quarter, using
   only past data) against just holding everything equally, and against
   buying SPY and doing nothing

## Assets used

AAPL, MSFT, NVDA (tech), JPM (financials), XOM (energy), JNJ, PG
(healthcare/consumer staples), SPY (S&P 500), TLT (bonds), GLD (gold).
Picked on purpose to be spread across sectors, not just tech stocks.

## The math (short version)

For weights `w`:
- Expected return: `w^T μ`
- Risk (variance): `w^T Σ w`, where `Σ` is the covariance matrix

That second formula is why diversification works — if two assets move
opposite each other, combining them can reduce risk more than you'd expect
just by averaging.

## Results

### Efficient frontier

![Efficient Frontier](outputs/efficient_frontier.png)

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| Max Sharpe | 31.87% | 21.56% | 1.39 |
| Min Volatility | 7.53% | 9.91% | 0.56 |
| Equal Weight | 22.37% | 18.00% | — |

### Backtest (2021–2024)

![Backtest](outputs/backtest.png)

| Strategy | Return | Volatility | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Optimized (rolling) | 5.49% | 20.59% | 0.17 | -26.42% |
| Equal Weight | 16.53% | 15.08% | 0.96 | -21.01% |
| SPY | 9.99% | 17.60% | 0.45 | -24.50% |

## What actually happened

Optimized portfolio was expected to win, but it didn't — equal weight beat it on every metric. At first I assumed I'd messed something up, but the in-sample math checks out fine. The issue is that the optimizer relies on past average returns to guess future ones, and that guess is pretty unreliable — so every quarter it tends to bet big on whatever did well recently, right before that tends to cool off. Just splitting money evenly avoids that trap entirely.

Turns out this is a result that was already found in finance (there's a 2009 paper by DeMiguel, Garlappi and Uppal about it — the "1/N puzzle").

## Running it

```bash
pip install -r requirements.txt
python portfolio_optimizer.py
```

## Stack

Python, pandas, NumPy, SciPy, Matplotlib, yfinance
