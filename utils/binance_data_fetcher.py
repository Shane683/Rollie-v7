#!/usr/bin/env python3
"""
Binance API Data Fetcher
Fetches OHLCV data from Binance public API (no authentication required)
"""

import requests
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json

logger = logging.getLogger(__name__)

class BinanceDataFetcher:
    """Fetches and processes OHLCV data from Binance public API"""
    
    def __init__(self):
        self.base_url = 'https://api.binance.com/api/v3'
        
        # Token mapping for Binance API - specified tokens
        self.token_mapping = {
            'ETH': 'ETHUSDT',
            'BTC': 'BTCUSDT', 
            'SOL': 'SOLUSDT',
            'ARB': 'ARBUSDT',
            'MATIC': 'MATICUSDT',
            'UNI': 'UNIUSDT',
            'LINK': 'LINKUSDT'
        }
        
        # Cache for data
        self.data_cache = {}
        self.cache_duration = 3600  # 1 hour cache
        
        logger.info("BinanceDataFetcher initialized")
    
    def fetch_ohlcv_data(self, symbols: List[str], days: int = 90) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for multiple tokens from Binance
        
        Args:
            symbols: List of token symbols (ETH, BTC, SOL, etc.)
            days: Number of days of data to fetch
            
        Returns:
            Dict mapping symbol to DataFrame with OHLCV data
        """
        try:
            logger.info(f"Fetching OHLCV data for {len(symbols)} tokens over {days} days from Binance API")
            
            all_data = {}
            
            for symbol in symbols:
                if symbol not in self.token_mapping:
                    logger.warning(f"Token {symbol} not in mapping, skipping")
                    continue
                
                binance_symbol = self.token_mapping[symbol]
                logger.info(f"Fetching data for {symbol} ({binance_symbol})...")
                
                # Fetch historical data from Binance
                hist_data = self._fetch_binance_historical_data(binance_symbol, days)
                
                if hist_data is not None and not hist_data.empty:
                    all_data[symbol] = hist_data
                    logger.info(f"Successfully fetched {len(hist_data)} OHLCV points for {symbol} from Binance API")
                else:
                    # No fallback to synthetic data - stop training
                    logger.error(f"Failed to fetch real data for {symbol}")
                    raise ValueError(f"Unable to fetch real market data for {symbol} from Binance. Training stopped.")
            
            # Normalize all data to same time range
            all_data = self._normalize_data_timestamps(all_data)
            
            logger.info(f"Successfully fetched data for {len(all_data)} tokens from Binance API")
            return all_data
            
        except Exception as e:
            logger.error(f"Error fetching OHLCV data from Binance: {e}")
            raise
    
    def _fetch_binance_historical_data(self, symbol: str, days: int) -> Optional[pd.DataFrame]:
        """Fetch historical data from Binance API"""
        try:
            # Calculate limit (90 days * 24 hours = 2160 data points)
            limit = min(days * 24, 5000)  # Increased limit to 5000 for more data
            
            # Binance API endpoint for klines (OHLCV data)
            url = f"{self.base_url}/klines"
            params = {
                'symbol': symbol,
                'interval': '1h',  # 1-hour intervals
                'limit': limit
            }
            
            logger.info(f"Requesting {limit} data points for {symbol} from Binance API")
            
            response = requests.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                if data and len(data) > 0:
                    # Convert to DataFrame
                    df_data = []
                    for kline in data:
                        # Binance klines format: [open_time, open, high, low, close, volume, close_time, ...]
                        df_data.append({
                            'timestamp': pd.to_datetime(int(kline[0]), unit='ms'),
                            'open': float(kline[1]),
                            'high': float(kline[2]),
                            'low': float(kline[3]),
                            'close': float(kline[4]),
                            'volume': float(kline[5])
                        })
                    
                    df = pd.DataFrame(df_data)
                    df = df.sort_values('timestamp').reset_index(drop=True)
                    
                    logger.info(f"Successfully fetched {len(df)} OHLCV points for {symbol} from Binance API")
                    return df
                else:
                    logger.error(f"No data returned from Binance API for {symbol}")
                    return None
            else:
                logger.error(f"Binance API error for {symbol}: {response.status_code} - {response.text}")
                raise ValueError(f"Binance API request failed for {symbol}: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error fetching Binance data for {symbol}: {e}")
            raise
    
    def _normalize_data_timestamps(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Normalize all data to same timestamp range"""
        try:
            if not data_dict:
                return data_dict
            
            # Find common time range
            all_timestamps = []
            for df in data_dict.values():
                if not df.empty and 'timestamp' in df.columns:
                    all_timestamps.extend(df['timestamp'].tolist())
            
            if not all_timestamps:
                return data_dict
            
            min_time = min(all_timestamps)
            max_time = max(all_timestamps)
            
            # Create common hourly index
            common_index = pd.date_range(start=min_time, end=max_time, freq='1h')
            
            # Normalize each dataset
            normalized_data = {}
            for symbol, df in data_dict.items():
                if df.empty or 'timestamp' not in df.columns:
                    continue
                
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.set_index('timestamp')
                
                # Reindex to common time range
                df_normalized = df.reindex(common_index, method='ffill')
                df_normalized = df_normalized.dropna()
                
                if not df_normalized.empty:
                    normalized_data[symbol] = df_normalized.reset_index()
            
            logger.info(f"Normalized data for {len(normalized_data)} tokens")
            return normalized_data
            
        except Exception as e:
            logger.error(f"Error normalizing timestamps: {e}")
            return data_dict
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators for OHLCV data"""
        try:
            if df.empty or len(df) < 20:
                return df
            
            # Ensure we have the required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_cols):
                logger.warning("Missing required columns for technical indicators")
                return df
            
            # Copy dataframe to avoid modifying original
            df_indicators = df.copy()
            
            # SMA (Simple Moving Average)
            df_indicators['sma_20'] = df_indicators['close'].rolling(window=20).mean()
            
            # RSI (Relative Strength Index)
            delta = df_indicators['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df_indicators['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD (Moving Average Convergence Divergence)
            ema_12 = df_indicators['close'].ewm(span=12).mean()
            ema_26 = df_indicators['close'].ewm(span=26).mean()
            df_indicators['macd'] = ema_12 - ema_26
            df_indicators['macd_signal'] = df_indicators['macd'].ewm(span=9).mean()
            df_indicators['macd_histogram'] = df_indicators['macd'] - df_indicators['macd_signal']
            
            # Bollinger Bands
            df_indicators['bb_middle'] = df_indicators['close'].rolling(window=20).mean()
            bb_std = df_indicators['close'].rolling(window=20).std()
            df_indicators['bb_upper'] = df_indicators['bb_middle'] + (bb_std * 2)
            df_indicators['bb_lower'] = df_indicators['bb_middle'] - (bb_std * 2)
            df_indicators['bb_position'] = (df_indicators['close'] - df_indicators['bb_lower']) / (df_indicators['bb_upper'] - df_indicators['bb_lower'])
            
            # Volume indicators
            df_indicators['volume_sma'] = df_indicators['volume'].rolling(window=20).mean()
            df_indicators['volume_ratio'] = df_indicators['volume'] / df_indicators['volume_sma']
            
            # Price momentum
            df_indicators['price_change_1h'] = df_indicators['close'].pct_change(1)
            df_indicators['price_change_24h'] = df_indicators['close'].pct_change(24)
            
            # Volatility
            df_indicators['volatility'] = df_indicators['close'].rolling(window=24).std()
            
            # Fill NaN values
            df_indicators = df_indicators.ffill().fillna(0)
            
            logger.info(f"Calculated technical indicators for {len(df_indicators)} data points")
            return df_indicators
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return df
    
    def normalize_data(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Normalize price and volume data for training"""
        try:
            normalized_data = {}
            
            for symbol, df in data_dict.items():
                if df.empty:
                    continue
                
                df_norm = df.copy()
                
                # Normalize prices (use close price as reference)
                if 'close' in df_norm.columns:
                    close_prices = df_norm['close'].values
                    if len(close_prices) > 0:
                        # Normalize to [0, 1] range
                        min_price = np.min(close_prices)
                        max_price = np.max(close_prices)
                        
                        if max_price > min_price:
                            df_norm['close_norm'] = (close_prices - min_price) / (max_price - min_price)
                            df_norm['open_norm'] = (df_norm['open'] - min_price) / (max_price - min_price)
                            df_norm['high_norm'] = (df_norm['high'] - min_price) / (max_price - min_price)
                            df_norm['low_norm'] = (df_norm['low'] - min_price) / (max_price - min_price)
                        else:
                            df_norm['close_norm'] = 0.5
                            df_norm['open_norm'] = 0.5
                            df_norm['high_norm'] = 0.5
                            df_norm['low_norm'] = 0.5
                
                # Normalize volume
                if 'volume' in df_norm.columns:
                    volume = df_norm['volume'].values
                    if len(volume) > 0 and np.max(volume) > 0:
                        df_norm['volume_norm'] = volume / np.max(volume)
                    else:
                        df_norm['volume_norm'] = 0
                
                # Normalize technical indicators
                indicator_cols = ['rsi', 'macd', 'macd_signal', 'macd_histogram', 'bb_position', 'volume_ratio']
                for col in indicator_cols:
                    if col in df_norm.columns:
                        values = df_norm[col].values
                        if len(values) > 0:
                            # Handle RSI (0-100 range)
                            if col == 'rsi':
                                df_norm[f'{col}_norm'] = values / 100.0
                            else:
                                # Normalize other indicators to [-1, 1] range
                                max_val = np.max(np.abs(values))
                                if max_val > 0:
                                    df_norm[f'{col}_norm'] = values / max_val
                                else:
                                    df_norm[f'{col}_norm'] = 0
                
                normalized_data[symbol] = df_norm
                logger.info(f"Normalized data for {symbol}")
            
            return normalized_data
            
        except Exception as e:
            logger.error(f"Error normalizing data: {e}")
            return data_dict
    
    def save_data(self, data_dict: Dict[str, pd.DataFrame], filename: str = "binance_data.json"):
        """Save processed data to file"""
        try:
            # Convert DataFrames to JSON-serializable format
            serializable_data = {}
            for symbol, df in data_dict.items():
                serializable_data[symbol] = {
                    'data': df.to_dict('records'),
                    'columns': df.columns.tolist(),
                    'shape': df.shape
                }
            
            with open(filename, 'w') as f:
                json.dump(serializable_data, f, indent=2, default=str)
            
            logger.info(f"Data saved to {filename}")
            
        except Exception as e:
            logger.error(f"Error saving data: {e}")
    
    def load_data(self, filename: str = "binance_data.json") -> Dict[str, pd.DataFrame]:
        """Load processed data from file"""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
            
            data_dict = {}
            for symbol, symbol_data in data.items():
                df = pd.DataFrame(symbol_data['data'])
                data_dict[symbol] = df
            
            logger.info(f"Data loaded from {filename}")
            return data_dict
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return {}


# Global instance
binance_fetcher = BinanceDataFetcher()

def fetch_binance_data(symbols: List[str], days: int = 90) -> Dict[str, pd.DataFrame]:
    """Convenience function to fetch Binance data"""
    return binance_fetcher.fetch_ohlcv_data(symbols, days)

def calculate_indicators_for_all(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Convenience function to calculate indicators for all tokens"""
    result = {}
    for symbol, df in data_dict.items():
        result[symbol] = binance_fetcher.calculate_technical_indicators(df)
    return result

if __name__ == "__main__":
    # Test the Binance data fetcher
    logging.basicConfig(level=logging.INFO)
    
    # Test with specified tokens
    symbols = ['ETH', 'BTC', 'SOL', 'ARB', 'MATIC', 'UNI', 'LINK']
    
    print("Testing Binance Data Fetcher...")
    
    # Fetch data
    data = fetch_binance_data(symbols, days=90)
    
    print(f"Fetched data for {len(data)} tokens")
    
    # Calculate indicators
    data_with_indicators = calculate_indicators_for_all(data)
    
    # Normalize data
    normalized_data = binance_fetcher.normalize_data(data_with_indicators)
    
    print("Data processing completed successfully!")
    
    # Show sample data
    for symbol, df in normalized_data.items():
        print(f"\n{symbol} data shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        if not df.empty:
            print(f"Sample data:\n{df.head()}")
