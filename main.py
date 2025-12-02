"""
Main Trading System
This is the entry point that runs everything - fetches data, tests strategies,
and generates all the reports and charts.
"""
import warnings
warnings.filterwarnings('ignore')  # Hide some noisy warnings from libraries

from data_fetcher import DataFetcher
from trading_strategies import (
    MovingAverageCrossover,
    RSIStrategy,
    MACDStrategy,
    BollingerBandsStrategy,
    MomentumStrategy,
    MultiStrategyEnsemble
)
from backtester import Backtester
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime


def plot_portfolio_performance(results_dict, save_path='portfolio_performance.png'):
    """Create charts showing how each strategy performed over time"""
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # First chart: how portfolio value changed over time
    ax1 = axes[0]
    
    for strategy_name, results in results_dict.items():
        # Pull portfolio data to visualize
        first_ticker = list(results['individual_results'].keys())[0]
        portfolio_data = results['individual_results'][first_ticker]['portfolio_data']
        
        ax1.plot(portfolio_data.index, portfolio_data['Total'], 
                label=f"{strategy_name}: {results['portfolio_return']:.1f}%", 
                linewidth=2)
    
    ax1.set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Portfolio Value in Dollars', fontsize=12)
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(style='plain', axis='y')
    
    # Second chart: bar chart comparing final returns
    ax2 = axes[1]
    
    strategies = list(results_dict.keys())
    returns = [results_dict[s]['portfolio_return'] for s in strategies]
    
    colors = ['green' if r > 0 else 'red' for r in returns]
    bars = ax2.barh(strategies, returns, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, returns)):
        ax2.text(value + (1 if value > 0 else -1), i, f'{value:.1f}%', 
                va='center', ha='left' if value > 0 else 'right', fontsize=10)
    
    ax2.set_title('Strategy Returns Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Return (%)', fontsize=12)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nChart saved to: {save_path}")
    
    return fig


def plot_individual_stocks(data_dict, results, strategy_name, save_path='stock_signals.png'):
    """Show where the strategy bought and sold for each individual stock"""
    
    n_stocks = len(data_dict)
    fig, axes = plt.subplots(n_stocks, 1, figsize=(14, 4*n_stocks))
    
    if n_stocks == 1:
        axes = [axes]
    
    for idx, (ticker, data) in enumerate(data_dict.items()):
        ax = axes[idx]
        
        result = results['individual_results'][ticker]
        signals = result['portfolio_data']
        
        # Draw the price line
        ax.plot(signals.index, signals['Close'], label='Close Price', linewidth=2, color='blue')
        
        # Mark where we bought with green triangles
        buy_signals = signals[signals['Position'] > 0]
        ax.scatter(buy_signals.index, buy_signals['Close'], 
                  color='green', marker='^', s=100, label='Buy', zorder=5)
        
        # Mark where we sold with red triangles
        sell_signals = signals[signals['Position'] < 0]
        ax.scatter(sell_signals.index, sell_signals['Close'], 
                  color='red', marker='v', s=100, label='Sell', zorder=5)
        
        ax.set_title(f"{ticker} - {strategy_name} | Return: {result['total_return']:.2f}%", 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Price ($)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to: {save_path}")
    
    return fig


def generate_summary_report(all_results, data_dict, initial_capital):
    """Put together a final summary of everything we tested"""
    
    print("\n" + "="*100)
    print("QUANTITATIVE TRADING SYSTEM - FINAL REPORT")
    print("="*100)
    
    print(f"\nReport Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Initial Capital: ${initial_capital:,.2f}")
    print(f"Stocks Traded: {', '.join(data_dict.keys())}")
    print(f"Number of Strategies: {len(all_results)}")
    
    # Show what time period we tested
    first_ticker = list(data_dict.keys())[0]
    date_range = f"{data_dict[first_ticker].index[0].strftime('%Y-%m-%d')} to {data_dict[first_ticker].index[-1].strftime('%Y-%m-%d')}"
    print(f"Backtest Period: {date_range}")
    
    print("\n" + "="*100)
    print("STRATEGY RANKINGS")
    print("="*100)
    
    # Sort strategies from best to worst
    sorted_strategies = sorted(
        all_results.items(),
        key=lambda x: x[1]['portfolio_return'],
        reverse=True
    )
    
    print(f"\n{'Rank':<6} {'Strategy':<35} {'Return':<12} {'Profit/Loss':<18} {'Sharpe':<10} {'Trades':<10}")
    print("-"*100)
    
    for rank, (strategy_name, result) in enumerate(sorted_strategies, 1):
        rank_label = "#1" if rank == 1 else "#2" if rank == 2 else "#3" if rank == 3 else f"#{rank}"
        print(f"{rank_label:<6} {strategy_name:<35} "
              f"{result['portfolio_return']:>10.2f}% "
              f"${result['profit_loss']:>15,.2f} "
              f"{result['avg_sharpe_ratio']:>9.2f} "
              f"{result['total_trades']:>10}")
    
    print("\n" + "="*100)
    
    # Highlight the winner and loser
    best_strategy = sorted_strategies[0]
    worst_strategy = sorted_strategies[-1]
    
    print("\nBEST PERFORMING STRATEGY")
    print("-"*100)
    print(f"Strategy:           {best_strategy[0]}")
    print(f"Total Return:       {best_strategy[1]['portfolio_return']:.2f}%")
    print(f"Final Capital:      ${best_strategy[1]['final_capital']:,.2f}")
    print(f"Profit:             ${best_strategy[1]['profit_loss']:,.2f}")
    print(f"Avg Sharpe Ratio:   {best_strategy[1]['avg_sharpe_ratio']:.2f}")
    print(f"Total Trades:       {best_strategy[1]['total_trades']}")
    
    print("\nWORST PERFORMING STRATEGY")
    print("-"*100)
    print(f"Strategy:           {worst_strategy[0]}")
    print(f"Total Return:       {worst_strategy[1]['portfolio_return']:.2f}%")
    print(f"Final Capital:      ${worst_strategy[1]['final_capital']:,.2f}")
    print(f"Loss:               ${worst_strategy[1]['profit_loss']:,.2f}")
    
    # Break down how each individual stock did
    print("\n" + "="*100)
    print("INDIVIDUAL STOCK PERFORMANCE (Best Strategy)")
    print("="*100)
    
    best_results = best_strategy[1]['individual_results']
    
    print(f"\n{'Ticker':<10} {'Return':<12} {'Final Value':<18} {'Trades':<10} {'Win Rate':<12} {'Sharpe':<10}")
    print("-"*100)
    
    for ticker, result in best_results.items():
        print(f"{ticker:<10} {result['total_return']:>10.2f}% "
              f"${result['final_capital']:>15,.2f} "
              f"{result['total_trades']:>9} "
              f"{result['win_rate']:>10.2f}% "
              f"{result['sharpe_ratio']:>9.2f}")
    
    print("\n" + "="*100)
    print("END OF REPORT")
    print("="*100 + "\n")


def main():
    """This is where everything starts"""
    
    print("\n" + "="*80)
    print("QUANTITATIVE TRADING SYSTEM")
    print("Testing strategies on FAANG + Microsoft + Uber")
    print("="*80 + "\n")
    
    # Starting parameters
    INITIAL_CAPITAL = 100000  # We're starting with $100,000
    
    # Step 1: Get the real stock data
    print("Step 1: Fetching real market data from Yahoo Finance...")
    print("-"*100)
    
    fetcher = DataFetcher()
    data_dict = fetcher.fetch_data()
    
    if not data_dict:
        print("ERROR: Couldn't fetch data. Check your internet connection.")
        return
    
    # Show what stocks are trading at right now
    print("\nCurrent Stock Prices:")
    print("-"*100)
    current_prices = fetcher.get_current_prices()
    for ticker, price in current_prices.items():
        if ticker in data_dict:
            print(f"  {ticker}: ${price:.2f}")
    
    # Step 2: Set up all our trading strategies
    print("\n\nStep 2: Setting up trading strategies...")
    print("-"*100)
    
    strategies = [
        MovingAverageCrossover(fast_period=50, slow_period=200),
        RSIStrategy(period=14, oversold=30, overbought=70),
        MACDStrategy(),
        BollingerBandsStrategy(period=20, std_dev=2),
        MomentumStrategy(lookback_period=20)
    ]
    
    # Also test a combined strategy that uses multiple approaches
    ensemble = MultiStrategyEnsemble(strategies[:4])
    strategies.append(ensemble)
    
    for i, strategy in enumerate(strategies, 1):
        print(f"  {i}. {strategy.name}")
    
    # Step 3: Test each strategy on historical data
    print("\n\nStep 3: Running backtests on historical data...")
    print("-"*100)
    
    backtester = Backtester(initial_capital=INITIAL_CAPITAL, commission=0.001)
    all_results = {}
    
    for strategy in strategies:
        results = backtester.run_multi_stock_backtest(data_dict, strategy)
        backtester.print_results(results)
        all_results[strategy.name] = results
    
    # Step 4: See which strategy performed best
    print("\n\nStep 4: Comparing all strategies...")
    print("-"*100)
    backtester.compare_strategies()
    
    # Step 5: Create some charts
    print("\n\nStep 5: Creating visualization charts...")
    print("-"*100)
    
    try:
        plot_portfolio_performance(all_results, 'portfolio_performance.png')
        
        # Make detailed charts for the winning strategy
        best_strategy_name = max(all_results.keys(), 
                                key=lambda k: all_results[k]['portfolio_return'])
        best_results = all_results[best_strategy_name]
        
        plot_individual_stocks(data_dict, best_results, best_strategy_name, 
                             'best_strategy_signals.png')
        
        print("Charts generated successfully!")
        
    except Exception as e:
        print(f"Warning: Couldn't generate charts: {str(e)}")
    
    # Step 6: Print final summary
    generate_summary_report(all_results, data_dict, INITIAL_CAPITAL)
    
    print("\nAnalysis Complete!")
    print("\nKey Points:")
    print("   - All strategies used real market data from Yahoo Finance")
    print("   - Backtests include realistic trading commissions")
    print("   - Results show actual profit/loss for each strategy")
    print("   - Charts saved as PNG files in this directory\n")


if __name__ == "__main__":
    main()
