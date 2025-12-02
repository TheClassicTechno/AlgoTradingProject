"""
Data Fetcher Module
Pulls real market data from Yahoo Finance API.
This module handles all the stock data downloading and processing.
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


class DataFetcher:
    """Handles fetching stock data from Yahoo Finance"""
    
    # Default tickers: FAANG stocks plus Microsoft and Uber
    TICKERS = ['META', 'AAPL', 'AMZN', 'NFLX', 'GOOGL', 'MSFT', 'UBER']
    
    def __init__(self, start_date=None, end_date=None):
        """
        Set up the data fetcher with date ranges.
        
        Args:
            start_date: When to start pulling historical data (defaults to 2 years ago)
            end_date: When to stop pulling data (defaults to today)
        """
        if end_date is None:
            self.end_date = datetime.now()
        else:
            self.end_date = pd.to_datetime(end_date)
            
        if start_date is None:
            self.start_date = self.end_date - timedelta(days=730)  # 2 years of data
        else:
            self.start_date = pd.to_datetime(start_date)
    
    def fetch_data(self, tickers=None):
        """
        Download historical stock data from Yahoo Finance.
        
        Args:
            tickers: Which stocks to download (defaults to our standard list)
            
        Returns:
            Dictionary where each ticker maps to its price history DataFrame
        """
        if tickers is None:
            tickers = self.TICKERS
            
        data = {}
        
        print(f"Fetching data from {self.start_date.date()} to {self.end_date.date()}")
        print("-" * 60)
        
        for ticker in tickers:
            try:
                print(f"Downloading {ticker}...", end=" ")
                stock = yf.Ticker(ticker)
                df = stock.history(start=self.start_date, end=self.end_date)
                
                if df.empty:
                    print(f"FAILED - No data found")
                    continue
                    
                # Calculate some extra metrics while we're at it
                df['Returns'] = df['Close'].pct_change()
                df['Volatility'] = df['Returns'].rolling(window=20).std()
                
                data[ticker] = df
                print(f"SUCCESS - {len(df)} days of data")
                
            except Exception as e:
                print(f"ERROR: {str(e)}")
                continue
        
        print("-" * 60)
        print(f"Successfully fetched data for {len(data)} stocks\n")
        
        return data
    
    def get_current_prices(self, tickers=None):
        """
        Grab the latest stock prices for our tickers.
        
        Args:
            tickers: Which stocks to check prices for
            
        Returns:
            Dictionary mapping each ticker to its current price
        """
        if tickers is None:
            tickers = self.TICKERS
            
        prices = {}
        
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                info = stock.info
                prices[ticker] = info.get('currentPrice', info.get('regularMarketPrice', 'N/A'))
            except:
                prices[ticker] = 'N/A'
        
        return prices
    
    def get_stock_info(self, ticker):
        """
        Pull detailed information about a specific stock.
        
        Args:
            ticker: The stock symbol to look up
            
        Returns:
            Dictionary with company name, sector, market cap, etc.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            return {
                'name': info.get('longName', ticker),
                'sector': info.get('sector', 'N/A'),
                'marketCap': info.get('marketCap', 'N/A'),
                'currentPrice': info.get('currentPrice', info.get('regularMarketPrice', 'N/A'))
            }
        except Exception as e:
            return {'error': str(e)}


if __name__ == "__main__":
    # Quick test to make sure the data fetcher works
    fetcher = DataFetcher()
    data = fetcher.fetch_data()
    
    print("\nCurrent Prices:")
    print("-" * 60)
    prices = fetcher.get_current_prices()
    for ticker, price in prices.items():
        print(f"{ticker}: ${price}")
