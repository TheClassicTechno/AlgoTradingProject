"""
Backtesting Engine
This simulates how well our trading strategies would have performed using real historical data.
It tracks our portfolio value, executes trades, and calculates performance metrics.
"""
import pandas as pd
import numpy as np
from datetime import datetime


class Backtester:
    """Main backtesting system that simulates trading"""
    
    def __init__(self, initial_capital=100000, commission=0.001):
        """
        Set up the backtester with starting capital and trading costs.
        
        Args:
            initial_capital: How much money we're starting with (default is $100,000)
            commission: Trading fee as a percentage (default is 0.1% per trade)
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.results = {}
    
    def run_backtest(self, ticker, data, signals, position_size=1.0):
        """
        Simulate trading a single stock with the given strategy.
        
        Args:
            ticker: Which stock we're trading
            data: Historical price data
            signals: Buy and sell signals from our strategy
            position_size: What fraction of our money to use per trade (1.0 means all of it)
            
        Returns:
            Dictionary with all the results - profit, win rate, trades, etc.
        """
        df = signals.copy()
        
        # Initialize portfolio
        df['Holdings'] = 0.0
        df['Cash'] = float(self.initial_capital)
        df['Total'] = float(self.initial_capital)
        df['Returns'] = 0.0
        
        position = 0  # How many shares we currently own
        cash = float(self.initial_capital)
        
        for i in range(1, len(df)):
            # Check what the strategy is telling us to do
            signal = df['Position'].iloc[i]
            price = df['Close'].iloc[i]
            
            # Execute trades when we get signals
            if signal > 0 and position == 0:  # Buy signal
                # Figure out how many shares we can afford
                shares_to_buy = int((cash * position_size) / (price * (1 + self.commission)))
                
                if shares_to_buy > 0:
                    cost = shares_to_buy * price * (1 + self.commission)
                    if cost <= cash:
                        position = shares_to_buy
                        cash -= cost
            
            elif signal < 0 and position > 0:  # Sell signal
                # Time to sell everything we have
                proceeds = position * price * (1 - self.commission)
                cash += proceeds
                position = 0
            
            # Keep track of how our portfolio is doing
            df.loc[df.index[i], 'Holdings'] = position * price
            df.loc[df.index[i], 'Cash'] = cash
            df.loc[df.index[i], 'Total'] = cash + (position * price)
            
            # Calculate returns
            if i > 0 and df['Total'].iloc[i-1] != 0:
                df.loc[df.index[i], 'Returns'] = (
                    (df['Total'].iloc[i] - df['Total'].iloc[i-1]) / df['Total'].iloc[i-1]
                )
        
        # Now let's calculate how well we did
        total_return = ((df['Total'].iloc[-1] - self.initial_capital) / self.initial_capital) * 100
        
        # Convert to annual return for easier comparison
        days = (df.index[-1] - df.index[0]).days
        years = days / 365.25
        annualized_return = ((df['Total'].iloc[-1] / self.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
        
        # Sharpe ratio tells us if we got good returns for the risk we took
        returns = df['Returns'].dropna()
        if len(returns) > 0 and returns.std() != 0:
            sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Max drawdown shows the worst peak-to-trough decline
        cumulative = (1 + df['Returns']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Count how many trades we made
        buy_signals = (df['Position'] > 0).sum()
        sell_signals = (df['Position'] < 0).sum()
        total_trades = buy_signals + sell_signals
        
        # Figure out what percentage of trades were profitable
        trade_returns = []
        entry_price = None
        
        for i in range(len(df)):
            if df['Position'].iloc[i] > 0:  # Buy
                entry_price = df['Close'].iloc[i]
            elif df['Position'].iloc[i] < 0 and entry_price is not None:  # Sell
                exit_price = df['Close'].iloc[i]
                trade_return = (exit_price - entry_price) / entry_price
                trade_returns.append(trade_return)
                entry_price = None
        
        winning_trades = sum(1 for r in trade_returns if r > 0)
        win_rate = (winning_trades / len(trade_returns) * 100) if trade_returns else 0
        
        results = {
            'ticker': ticker,
            'initial_capital': self.initial_capital,
            'final_capital': df['Total'].iloc[-1],
            'total_return': total_return,
            'annualized_return': annualized_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'win_rate': win_rate,
            'winning_trades': winning_trades,
            'total_trade_count': len(trade_returns),
            'portfolio_data': df
        }
        
        return results
    
    def run_multi_stock_backtest(self, data_dict, strategy, equal_weight=True):
        """
        Test a strategy across multiple stocks at once.
        
        Args:
            data_dict: All our stock data organized by ticker
            strategy: Which trading strategy to test
            equal_weight: Whether to split our money evenly across all stocks
            
        Returns:
            Combined results showing overall portfolio performance
        """
        all_results = {}
        
        capital_per_stock = self.initial_capital / len(data_dict) if equal_weight else self.initial_capital
        
        print(f"\n{'='*80}")
        print(f"Running Backtest: {strategy.name}")
        print(f"{'='*80}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Capital per Stock: ${capital_per_stock:,.2f}")
        print(f"Number of Stocks: {len(data_dict)}")
        print(f"{'='*80}\n")
        
        for ticker, data in data_dict.items():
            print(f"Backtesting {ticker}...", end=" ")
            
            # Get the buy/sell signals from our strategy
            signals = strategy.generate_signals(data)
            
            # Run the backtest with our allocated money
            original_capital = self.initial_capital
            self.initial_capital = capital_per_stock
            
            results = self.run_backtest(ticker, data, signals)
            
            self.initial_capital = original_capital
            
            all_results[ticker] = results
            
            print(f"DONE - Return: {results['total_return']:.2f}%")
        
        # Add up results across all stocks
        total_final_capital = sum(r['final_capital'] for r in all_results.values())
        portfolio_return = ((total_final_capital - self.initial_capital) / self.initial_capital) * 100
        
        avg_sharpe = np.mean([r['sharpe_ratio'] for r in all_results.values()])
        avg_max_drawdown = np.mean([r['max_drawdown'] for r in all_results.values()])
        total_trades = sum(r['total_trades'] for r in all_results.values())
        avg_win_rate = np.mean([r['win_rate'] for r in all_results.values()])
        
        portfolio_results = {
            'strategy': strategy.name,
            'initial_capital': self.initial_capital,
            'final_capital': total_final_capital,
            'portfolio_return': portfolio_return,
            'profit_loss': total_final_capital - self.initial_capital,
            'avg_sharpe_ratio': avg_sharpe,
            'avg_max_drawdown': avg_max_drawdown,
            'total_trades': total_trades,
            'avg_win_rate': avg_win_rate,
            'individual_results': all_results
        }
        
        self.results[strategy.name] = portfolio_results
        
        return portfolio_results
    
    def print_results(self, results):
        """Display the backtest results in a nice readable format"""
        
        print(f"\n{'='*80}")
        print(f"PORTFOLIO RESULTS: {results['strategy']}")
        print(f"{'='*80}")
        print(f"Initial Capital:        ${results['initial_capital']:>15,.2f}")
        print(f"Final Capital:          ${results['final_capital']:>15,.2f}")
        print(f"Profit/Loss:            ${results['profit_loss']:>15,.2f}")
        print(f"Portfolio Return:       {results['portfolio_return']:>15.2f}%")
        print(f"Avg Sharpe Ratio:       {results['avg_sharpe_ratio']:>15.2f}")
        print(f"Avg Max Drawdown:       {results['avg_max_drawdown']:>15.2f}%")
        print(f"Total Trades:           {results['total_trades']:>15}")
        print(f"Avg Win Rate:           {results['avg_win_rate']:>15.2f}%")
        print(f"{'='*80}")
        
        print(f"\nIndividual Stock Performance:")
        print(f"{'-'*80}")
        print(f"{'Ticker':<10} {'Return %':>12} {'Trades':>10} {'Win Rate':>12} {'Sharpe':>12}")
        print(f"{'-'*80}")
        
        for ticker, result in results['individual_results'].items():
            print(f"{ticker:<10} {result['total_return']:>11.2f}% "
                  f"{result['total_trades']:>10} "
                  f"{result['win_rate']:>11.2f}% "
                  f"{result['sharpe_ratio']:>12.2f}")
        
        print(f"{'-'*80}\n")
    
    def compare_strategies(self):
        """Show how all the different strategies stack up against each other"""
        
        if not self.results:
            print("No backtest results available.")
            return
        
        print(f"\n{'='*80}")
        print("STRATEGY COMPARISON")
        print(f"{'='*80}")
        print(f"{'Strategy':<35} {'Return %':>12} {'Profit/Loss':>15} {'Sharpe':>10}")
        print(f"{'-'*80}")
        
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1]['portfolio_return'],
            reverse=True
        )
        
        for strategy_name, result in sorted_results:
            print(f"{strategy_name:<35} {result['portfolio_return']:>11.2f}% "
                  f"${result['profit_loss']:>13,.2f} "
                  f"{result['avg_sharpe_ratio']:>10.2f}")
        
        print(f"{'='*80}\n")
        
        # Show which strategy won
        best_strategy = sorted_results[0]
        print(f"WINNER: {best_strategy[0]}")
        print(f"   Return: {best_strategy[1]['portfolio_return']:.2f}%")
        print(f"   Profit: ${best_strategy[1]['profit_loss']:,.2f}\n")
