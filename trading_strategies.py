"""
Trading Strategies Module
Contains different algorithmic trading strategies that we can test.
Each strategy has its own way of deciding when to buy and sell.
"""
import pandas as pd
import numpy as np
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands


class TradingStrategy:
    """Base class that all trading strategies inherit from"""
    
    def __init__(self, name):
        self.name = name
        self.signals = None
    
    def generate_signals(self, data):
        """Each strategy needs to implement this to generate buy/sell signals"""
        raise NotImplementedError
    
    def get_signals(self):
        """Get the signals that were generated"""
        return self.signals


class MovingAverageCrossover(TradingStrategy):
    """
    Moving Average Crossover Strategy
    This is a classic strategy - we buy when the short-term average crosses above
    the long-term average, and sell when it crosses below.
    """
    
    def __init__(self, fast_period=50, slow_period=200):
        super().__init__("Moving Average Crossover")
        self.fast_period = fast_period
        self.slow_period = slow_period
    
    def generate_signals(self, data):
        """
        Figure out when to buy and sell based on moving averages.
        
        Args:
            data: Stock price history with open, high, low, close, volume
            
        Returns:
            DataFrame with signals where 1 means buy, -1 means sell, 0 means hold
        """
        df = data.copy()
        
        # Calculate moving averages
        df['Fast_MA'] = df['Close'].rolling(window=self.fast_period).mean()
        df['Slow_MA'] = df['Close'].rolling(window=self.slow_period).mean()
        
        # Generate signals
        df['Signal'] = 0
        df['Signal'][self.fast_period:] = np.where(
            df['Fast_MA'][self.fast_period:] > df['Slow_MA'][self.fast_period:], 1, -1
        )
        
        # Generate trading orders (only when signal changes)
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


class RSIStrategy(TradingStrategy):
    """
    RSI (Relative Strength Index) Strategy
    The RSI tells us if a stock is oversold or overbought. We buy when it's too low
    (oversold, usually below 30) and sell when it's too high (overbought, usually above 70).
    """
    
    def __init__(self, period=14, oversold=30, overbought=70):
        super().__init__("RSI Strategy")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def generate_signals(self, data):
        """
        Create buy and sell signals using RSI.
        
        Args:
            data: Stock price history
            
        Returns:
            DataFrame with buy/sell signals added
        """
        df = data.copy()
        
        # Calculate the RSI indicator
        rsi_indicator = RSIIndicator(close=df['Close'], window=self.period)
        df['RSI'] = rsi_indicator.rsi()
        
        # Create our signals based on RSI thresholds
        df['Signal'] = 0
        df.loc[df['RSI'] < self.oversold, 'Signal'] = 1  # Buy when oversold
        df.loc[df['RSI'] > self.overbought, 'Signal'] = -1  # Sell when overbought
        
        # Generate trading orders
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


class MACDStrategy(TradingStrategy):
    """
    MACD Strategy
    MACD measures momentum by looking at the relationship between two moving averages.
    We buy when the MACD line crosses above the signal line, and sell when it crosses below.
    """
    
    def __init__(self, fast_period=12, slow_period=26, signal_period=9):
        super().__init__("MACD Strategy")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
    
    def generate_signals(self, data):
        """
        Generate trading signals based on MACD
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with signals
        """
        df = data.copy()
        
        # Calculate MACD
        macd_indicator = MACD(
            close=df['Close'],
            window_fast=self.fast_period,
            window_slow=self.slow_period,
            window_sign=self.signal_period
        )
        
        df['MACD'] = macd_indicator.macd()
        df['MACD_Signal'] = macd_indicator.macd_signal()
        df['MACD_Diff'] = macd_indicator.macd_diff()
        
        # Generate signals
        df['Signal'] = 0
        df['Signal'] = np.where(df['MACD'] > df['MACD_Signal'], 1, -1)
        
        # Generate trading orders
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


class BollingerBandsStrategy(TradingStrategy):
    """
    Bollinger Bands Strategy
    This strategy assumes prices tend to return to their average. The bands show us
    when a stock is unusually far from its average price - we buy at the lower band
    and sell at the upper band.
    """
    
    def __init__(self, period=20, std_dev=2):
        super().__init__("Bollinger Bands Strategy")
        self.period = period
        self.std_dev = std_dev
    
    def generate_signals(self, data):
        """
        Generate trading signals based on Bollinger Bands
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with signals
        """
        df = data.copy()
        
        # Calculate Bollinger Bands
        bb_indicator = BollingerBands(
            close=df['Close'],
            window=self.period,
            window_dev=self.std_dev
        )
        
        df['BB_Upper'] = bb_indicator.bollinger_hband()
        df['BB_Middle'] = bb_indicator.bollinger_mavg()
        df['BB_Lower'] = bb_indicator.bollinger_lband()
        
        # Generate signals
        df['Signal'] = 0
        df.loc[df['Close'] <= df['BB_Lower'], 'Signal'] = 1  # Buy at lower band
        df.loc[df['Close'] >= df['BB_Upper'], 'Signal'] = -1  # Sell at upper band
        
        # Generate trading orders
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


class MomentumStrategy(TradingStrategy):
    """
    Momentum Strategy
    This strategy rides trends. We buy when the stock has strong upward momentum that's
    getting stronger, and sell when momentum weakens or turns negative.
    """
    
    def __init__(self, lookback_period=20, threshold=0):
        super().__init__("Momentum Strategy")
        self.lookback_period = lookback_period
        self.threshold = threshold
    
    def generate_signals(self, data):
        """
        Generate trading signals based on momentum
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with signals
        """
        df = data.copy()
        
        # Calculate momentum (rate of change)
        df['Momentum'] = df['Close'].pct_change(periods=self.lookback_period) * 100
        
        # Calculate acceleration (change in momentum)
        df['Momentum_Accel'] = df['Momentum'].diff()
        
        # Generate signals
        df['Signal'] = 0
        df.loc[(df['Momentum'] > self.threshold) & (df['Momentum_Accel'] > 0), 'Signal'] = 1
        df.loc[(df['Momentum'] < self.threshold) | (df['Momentum_Accel'] < 0), 'Signal'] = -1
        
        # Generate trading orders
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


class MultiStrategyEnsemble(TradingStrategy):
    """
    Ensemble Strategy
    This combines multiple strategies together. Instead of relying on one strategy,
    we let several strategies "vote" and make decisions based on the majority opinion.
    """
    
    def __init__(self, strategies):
        super().__init__("Multi-Strategy Ensemble")
        self.strategies = strategies
    
    def generate_signals(self, data):
        """
        Generate ensemble trading signals
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with ensemble signals
        """
        df = data.copy()
        
        # Collect signals from all strategies
        all_signals = []
        
        for strategy in self.strategies:
            strategy_df = strategy.generate_signals(data)
            all_signals.append(strategy_df['Signal'])
        
        # Create DataFrame of all signals
        signals_df = pd.concat(all_signals, axis=1)
        
        # Majority voting (sum of signals / number of strategies)
        df['Ensemble_Score'] = signals_df.mean(axis=1)
        
        # Generate final signal based on ensemble score
        df['Signal'] = 0
        df.loc[df['Ensemble_Score'] > 0.3, 'Signal'] = 1  # Buy if majority positive
        df.loc[df['Ensemble_Score'] < -0.3, 'Signal'] = -1  # Sell if majority negative
        
        # Generate trading orders
        df['Position'] = df['Signal'].diff()
        
        self.signals = df
        return df


def get_all_strategies():
    """Get a list of all the strategies we've implemented"""
    return [
        MovingAverageCrossover(fast_period=50, slow_period=200),
        RSIStrategy(period=14, oversold=30, overbought=70),
        MACDStrategy(),
        BollingerBandsStrategy(period=20, std_dev=2),
        MomentumStrategy(lookback_period=20)
    ]
