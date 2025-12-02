# Quantitative Trading System

A sophisticated algorithmic trading system that analyzes FAANG stocks + Microsoft + Uber using real market data from Yahoo Finance.

## Key Results

### Best Performing Strategy: RSI Strategy
- **Total Return**: 39.56% ($39,556.41 profit)
- **Initial Capital**: $100,000
- **Final Capital**: $139,556.41
- **Sharpe Ratio**: 0.75
- **Total Trades**: 279
- **Average Win Rate**: 93.75%

### All Strategy Results (Ranked by Performance)

| Rank | Strategy | Return | Profit/Loss | Sharpe Ratio | Trades |
|------|----------|--------|-------------|--------------|--------|
| 1 | RSI Strategy | 39.56% | $39,556.41 | 0.75 | 279 |
| 2 | Multi-Strategy Ensemble | 31.01% | $31,009.33 | 0.71 | 548 |
| 3 | Bollinger Bands Strategy | 25.62% | $25,623.84 | 0.61 | 436 |
| 4 | MACD Strategy | 20.73% | $20,726.82 | 0.45 | 277 |
| 5 | Moving Average Crossover | 10.96% | $10,964.98 | 0.25 | 30 |
| 6 | Momentum Strategy | -4.29% | -$4,291.72 | -0.07 | 1210 |

### Best Individual Stock Performance (RSI Strategy)

| Stock | Return | Final Value | Win Rate |
|-------|--------|-------------|----------|
| GOOGL | 114.96% | $30,707.96 | 100.00% |
| NFLX | 71.15% | $24,449.92 | 100.00% |
| AAPL | 45.21% | $20,744.67 | 89.47% |
| AMZN | 28.33% | $18,333.36 | 92.86% |
| META | 21.53% | $17,361.50 | 87.50% |
| UBER | 0.85% | $14,407.05 | 92.31% |
| MSFT | -5.14% | $13,551.95 | 94.12% |

## Technologies Used

- **Data Source**: Yahoo Finance (yfinance) - Real, accurate market data
- **Programming**: Python 3.9+
- **Libraries**: pandas, numpy, matplotlib, ta (Technical Analysis)
- **Backtesting Period**: December 2023 - December 2025 (2 years)

## Implemented Trading Strategies

1. **Moving Average Crossover** - Buys when fast MA crosses above slow MA
2. **RSI Strategy** - Uses Relative Strength Index for oversold/overbought signals
3. **MACD Strategy** - Moving Average Convergence Divergence signals
4. **Bollinger Bands** - Mean reversion strategy using statistical bands
5. **Momentum Strategy** - Trades based on price momentum and acceleration
6. **Multi-Strategy Ensemble** - Combines multiple strategies with voting

## How to Run

```bash
# Activate virtual environment
source .venv/bin/activate

# Run the trading system
python main.py
```

## Project Structure

```
AlgoTradingProject/
├── data_fetcher.py          # Fetches real market data from Yahoo Finance
├── trading_strategies.py    # All trading algorithms
├── backtester.py           # Backtesting engine with performance metrics
├── main.py                 # Main execution script
├── portfolio_performance.png    # Visualization of all strategies
└── best_strategy_signals.png    # Buy/sell signals for best strategy
```

## Data Safety and Accuracy

- Uses Yahoo Finance official API (yfinance)
- Real-time and historical data
- Validated against current market prices
- No synthetic or simulated data
- Includes trading commissions (0.1% per trade)

## Performance Metrics Calculated

- Total Return %
- Annualized Return
- Sharpe Ratio (risk-adjusted returns)
- Maximum Drawdown
- Win Rate
- Number of Trades
- Profit/Loss in USD

## Key Insights

- Google (GOOGL) performed best with the RSI strategy (114.96% return)
- Netflix (NFLX) also showed strong performance (71.15% return)
- RSI Strategy was the most profitable overall
- Multi-Strategy Ensemble provided good diversification (31% return)
- Momentum Strategy underperformed in this period (-4.29%)

## What This System Does

1. Fetches 2 years of real market data for FAANG + MSFT + UBER
2. Applies 6 different quantitative trading algorithms
3. Simulates actual trading with realistic commissions
4. Calculates comprehensive performance metrics
5. Generates visual reports and charts
6. Shows exactly how much money each strategy would have made

## Current Stock Prices (as of Dec 2, 2025)

- META: $640.87
- AAPL: $283.10
- AMZN: $233.88
- NFLX: $109.13
- GOOGL: $314.89
- MSFT: $486.74
- UBER: $86.57

---

Disclaimer: This is a backtesting system for educational purposes. Past performance does not guarantee future results. Always do your own research before making investment decisions.

just for fun (not real)
