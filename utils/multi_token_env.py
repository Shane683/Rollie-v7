#!/usr/bin/env python3
"""
Multi-Token Trading Environment
Environment for training PPO agent on multiple tokens with technical indicators
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn

from utils.binance_data_fetcher import BinanceDataFetcher
from utils.database import get_database

logger = logging.getLogger(__name__)

class MultiTokenRewardFunction:
    """Enhanced reward function for multi-token trading"""
    
    def __init__(self, 
                 transaction_cost: float = 0.001,  # 0.1% transaction cost
                 volatility_penalty: float = 0.001,  # 0.1% volatility penalty
                 drawdown_penalty: float = 0.005,   # 0.5% drawdown penalty
                 win_bonus: float = 0.1,            # 10% win bonus (increased)
                 loss_penalty: float = 0.1,         # 10% loss penalty (increased)
                 idle_penalty: float = 0.001):      # 0.1% idle penalty for holding too long
        
        self.transaction_cost = transaction_cost
        self.volatility_penalty = volatility_penalty
        self.drawdown_penalty = drawdown_penalty
        self.win_bonus = win_bonus
        self.loss_penalty = loss_penalty
        self.idle_penalty = idle_penalty
        
        # Track performance metrics
        self.peak_portfolio_value = 10000.0
        self.current_portfolio_value = 10000.0
        self.max_drawdown = 0.0
        self.trade_count = 0
        self.winning_trades = 0
        self.losing_trades = 0
        
        # Track consecutive holds for idle penalty
        self.consecutive_holds = 0
        self.max_consecutive_holds = 10
        
        logger.info("MultiTokenRewardFunction initialized")
    
    def calculate_reward(self, 
                        action: int, 
                        portfolio_value: float,
                        previous_portfolio_value: float,
                        trade_executed: bool = False,
                        trade_profitable: bool = False,
                        volatility: float = 0.0,
                        drawdown: float = 0.0) -> float:
        """
        Calculate reward using the enhanced formula:
        reward = ΔPortfolioValue – 0.001*volatility – 0.005*drawdown
        +0.1 win_bonus if trade is profitable
        -0.1 loss_penalty if trade is losing
        -0.001 idle_penalty if HOLD > 10 consecutive steps
        """
        try:
            # Base reward: portfolio value change
            if previous_portfolio_value > 0:
                portfolio_change = (portfolio_value - previous_portfolio_value) / previous_portfolio_value
            else:
                portfolio_change = 0.0
            
            # Start with portfolio change
            reward = portfolio_change
            
            # Apply volatility penalty
            reward -= self.volatility_penalty * volatility
            
            # Apply drawdown penalty
            reward -= self.drawdown_penalty * drawdown
            
            # Track consecutive holds and apply idle penalty
            if action == 2:  # HOLD action
                self.consecutive_holds += 1
                if self.consecutive_holds > self.max_consecutive_holds:
                    reward -= self.idle_penalty
            else:  # BUY or SELL action
                self.consecutive_holds = 0
            
            # Apply transaction cost if trade was executed
            if trade_executed:
                reward -= self.transaction_cost
                self.trade_count += 1
                
                # Apply win/loss bonuses/penalties
                if trade_profitable:
                    reward += self.win_bonus
                    self.winning_trades += 1
                else:
                    reward -= self.loss_penalty
                    self.losing_trades += 1
            
            # Update tracking metrics
            self.current_portfolio_value = portfolio_value
            if portfolio_value > self.peak_portfolio_value:
                self.peak_portfolio_value = portfolio_value
                self.max_drawdown = 0.0
            else:
                current_drawdown = (self.peak_portfolio_value - portfolio_value) / self.peak_portfolio_value
                self.max_drawdown = max(self.max_drawdown, current_drawdown)
            
            # Ensure reward is finite
            if not np.isfinite(reward):
                reward = 0.0
            
            return float(reward)
            
        except Exception as e:
            logger.error(f"Error calculating reward: {e}")
            return 0.0
    
    def reset_metrics(self):
        """Reset performance metrics"""
        self.peak_portfolio_value = 10000.0
        self.current_portfolio_value = 10000.0
        self.max_drawdown = 0.0
        self.trade_count = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.consecutive_holds = 0


class MultiTokenTradingEnv(gym.Env):
    """Multi-token trading environment with technical indicators"""
    
    def __init__(self, 
                 symbols: List[str] = None,
                 initial_balance: float = 10000.0,
                 max_position_size: float = 0.1,  # 10% of balance per token
                 transaction_cost: float = 0.001,
                 lookback_hours: int = 24 * 7):  # 7 days of hourly data
        
        super(MultiTokenTradingEnv, self).__init__()
        
        self.symbols = symbols or ['ETH', 'BTC', 'SOL', 'ARB', 'MATIC', 'UNI', 'LINK']
        self.initial_balance = initial_balance
        self.max_position_size = max_position_size
        self.transaction_cost = transaction_cost
        self.lookback_hours = lookback_hours
        
        # Action space: 0=buy, 1=sell, 2=hold for each token
        # For simplicity, we'll use a single action that applies to all tokens
        # In a more complex setup, this could be expanded to per-token actions
        self.action_space = spaces.Discrete(3)  # 0=buy, 1=sell, 2=hold
        
        # State space: normalized price + volume + technical indicators + portfolio composition
        # Features per token: 15 (price, volume, 13 technical indicators)
        # Portfolio features: 7 (USDC + 6 token holdings)
        # Total: 15 * 7 + 7 = 112 features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(112,), dtype=np.float32
        )
        
        # Initialize data fetcher
        self.data_fetcher = BinanceDataFetcher()
        
        # Trading state
        self.current_step = 0
        self.balance = initial_balance
        self.positions = {symbol: 0.0 for symbol in self.symbols}
        self.entry_prices = {symbol: 0.0 for symbol in self.symbols}
        self.peak_portfolio_value = initial_balance
        
        # Data
        self.market_data = {}
        self.data_index = 0
        self.max_data_index = 0
        
        # Reward function
        self.reward_function = MultiTokenRewardFunction(transaction_cost=transaction_cost)
        
        # Database
        self.db = get_database()
        
        logger.info(f"MultiTokenTradingEnv initialized for {len(self.symbols)} symbols")
    
    def _load_market_data(self):
        """Load and process market data for all tokens"""
        try:
            logger.info("Loading market data for multi-token environment...")
            
            # Fetch OHLCV data
            raw_data = self.data_fetcher.fetch_ohlcv_data(self.symbols, days=90)
            
            if not raw_data:
                raise ValueError("No market data available")
            
            # Calculate technical indicators
            data_with_indicators = {}
            for symbol, df in raw_data.items():
                data_with_indicators[symbol] = self.data_fetcher.calculate_technical_indicators(df)
            
            # Normalize data
            self.market_data = self.data_fetcher.normalize_data(data_with_indicators)
            
            # Find minimum data length
            if self.market_data:
                min_length = min(len(df) for df in self.market_data.values())
                self.max_data_index = min_length - 1
                
                logger.info(f"Loaded market data. Max steps: {self.max_data_index}")
            else:
                raise ValueError("No processed market data available")
                
        except Exception as e:
            logger.error(f"Error loading market data: {e}")
            logger.error("Training stopped - real market data is required")
            raise ValueError("Unable to load real market data. Training stopped.")
    
    def _generate_synthetic_data(self):
        """Generate synthetic data as fallback"""
        try:
            logger.info("Generating synthetic market data...")
            
            # Generate 90 days of hourly data
            hours = 90 * 24
            timestamps = pd.date_range(end=datetime.now(), periods=hours, freq='1H')
            
            for symbol in self.symbols:
                # Generate realistic price data
                base_price = 1000 if symbol == 'BTC' else 500 if symbol == 'ETH' else 100
                
                prices = []
                current_price = base_price
                
                for _ in range(hours):
                    change = np.random.normal(0.0001, 0.01)  # 0.01% hourly volatility
                    current_price *= (1 + change)
                    prices.append(current_price)
                
                # Create OHLCV data
                df = pd.DataFrame({
                    'timestamp': timestamps,
                    'open': prices,
                    'high': [p * (1 + abs(np.random.normal(0, 0.005))) for p in prices],
                    'low': [p * (1 - abs(np.random.normal(0, 0.005))) for p in prices],
                    'close': prices,
                    'volume': np.random.uniform(1000000, 10000000, hours)
                })
                
                # Calculate technical indicators
                df_with_indicators = self.data_fetcher.calculate_technical_indicators(df)
                
                # Normalize data
                df_normalized = self.data_fetcher.normalize_data({symbol: df_with_indicators})[symbol]
                
                self.market_data[symbol] = df_normalized
            
            self.max_data_index = hours - 1
            logger.info(f"Generated synthetic data for {len(self.symbols)} tokens")
            
        except Exception as e:
            logger.error(f"Error generating synthetic data: {e}")
            raise
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation vector"""
        try:
            obs = np.zeros(112, dtype=np.float32)
            
            # Get current market data for all tokens
            current_data = {}
            for symbol in self.symbols:
                if symbol in self.market_data and self.data_index < len(self.market_data[symbol]):
                    current_data[symbol] = self.market_data[symbol].iloc[self.data_index]
                else:
                    # Fallback data
                    current_data[symbol] = pd.Series({
                        'close_norm': 0.5,
                        'volume_norm': 0.5,
                        'sma_20': 0.5,
                        'rsi_norm': 0.5,
                        'macd_norm': 0.0,
                        'macd_signal_norm': 0.0,
                        'macd_histogram_norm': 0.0,
                        'bb_position_norm': 0.5,
                        'bb_upper': 0.5,
                        'bb_middle': 0.5,
                        'bb_lower': 0.5,
                        'volume_ratio_norm': 1.0,
                        'price_change_1h': 0.0,
                        'volatility': 0.0
                    })
            
            # Features per token (15 features)
            feature_idx = 0
            for symbol in self.symbols:
                data = current_data[symbol]
                
                # Price and volume features (2)
                obs[feature_idx] = float(data.get('close_norm', 0.5))
                obs[feature_idx + 1] = float(data.get('volume_norm', 0.5))
                feature_idx += 2
                
                # Technical indicators (13)
                tech_features = [
                    'sma_20', 'rsi_norm', 'macd_norm', 'macd_signal_norm', 
                    'macd_histogram_norm', 'bb_position_norm', 'bb_upper', 
                    'bb_middle', 'bb_lower', 'volume_ratio_norm', 
                    'price_change_1h', 'volatility'
                ]
                
                for i, feature in enumerate(tech_features):
                    if i < 12:  # Only 12 more features to fill 15 total
                        obs[feature_idx + i] = float(data.get(feature, 0.0))
                
                feature_idx += 12
            
            # Portfolio composition features (7 features: USDC + 6 tokens)
            total_value = self.balance
            for symbol, position in self.positions.items():
                if position > 0 and symbol in current_data:
                    # Get actual price for value calculation
                    if symbol in self.market_data and self.data_index < len(self.market_data[symbol]):
                        actual_price = self.market_data[symbol].iloc[self.data_index]['close']
                        total_value += position * actual_price
            
            # USDC balance ratio
            obs[105] = float(self.balance / self.initial_balance)
            
            # Token position ratios
            for i, symbol in enumerate(self.symbols):
                if i < 6:  # Only 6 tokens
                    position_value = 0.0
                    if (self.positions[symbol] > 0 and symbol in current_data and 
                        symbol in self.market_data and self.data_index < len(self.market_data[symbol])):
                        actual_price = self.market_data[symbol].iloc[self.data_index]['close']
                        position_value = (self.positions[symbol] * actual_price) / self.initial_balance
                    
                    obs[106 + i] = float(position_value)
            
            # Ensure all values are finite
            obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
            
            return obs.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Error getting observation: {e}")
            return np.zeros(112, dtype=np.float32)
    
    def _execute_action(self, action: int) -> Dict[str, Any]:
        """Execute trading action"""
        trade_info = {
            'action_taken': 'Hold',
            'trades_executed': [],
            'trade_executed': False,
            'total_trade_value': 0.0
        }
        
        try:
            if action == 0:  # Buy
                # Buy equal amounts of all tokens
                available_balance = self.balance * 0.9  # Use 90% of balance
                tokens_to_buy = [s for s in self.symbols if s in self.market_data]
                
                if available_balance > 100 and tokens_to_buy:  # Minimum trade amount
                    trade_amount_per_token = available_balance / len(tokens_to_buy)
                    
                    for symbol in tokens_to_buy:
                        if (self.data_index < len(self.market_data[symbol]) and 
                            trade_amount_per_token > 10):  # Minimum per token
                            
                            current_price = self.market_data[symbol].iloc[self.data_index]['close']
                            position_size = trade_amount_per_token / current_price
                            
                            # Limit position size
                            max_position = self.initial_balance * self.max_position_size / current_price
                            position_size = min(position_size, max_position)
                            
                            if position_size > 0:
                                self.positions[symbol] += position_size
                                self.entry_prices[symbol] = current_price
                                self.balance -= position_size * current_price
                                
                                trade_info['trades_executed'].append({
                                    'symbol': symbol,
                                    'action': 'buy',
                                    'amount': position_size,
                                    'price': current_price,
                                    'value': position_size * current_price
                                })
                                
                                trade_info['total_trade_value'] += position_size * current_price
                    
                    if trade_info['trades_executed']:
                        trade_info['action_taken'] = 'Buy'
                        trade_info['trade_executed'] = True
            
            elif action == 1:  # Sell
                # Sell all positions
                for symbol, position in self.positions.items():
                    if (position > 0 and symbol in self.market_data and 
                        self.data_index < len(self.market_data[symbol])):
                        
                        current_price = self.market_data[symbol].iloc[self.data_index]['close']
                        sell_value = position * current_price
                        
                        self.balance += sell_value
                        
                        trade_info['trades_executed'].append({
                            'symbol': symbol,
                            'action': 'sell',
                            'amount': position,
                            'price': current_price,
                            'value': sell_value
                        })
                        
                        trade_info['total_trade_value'] += sell_value
                        
                        self.positions[symbol] = 0.0
                        self.entry_prices[symbol] = 0.0
                
                if trade_info['trades_executed']:
                    trade_info['action_taken'] = 'Sell'
                    trade_info['trade_executed'] = True
            
            else:  # Hold (action == 2)
                trade_info['action_taken'] = 'Hold'
            
            return trade_info
            
        except Exception as e:
            logger.error(f"Error executing action: {e}")
            return trade_info
    
    def _calculate_portfolio_value(self) -> float:
        """Calculate current portfolio value"""
        try:
            total_value = self.balance
            
            for symbol, position in self.positions.items():
                if (position > 0 and symbol in self.market_data and 
                    self.data_index < len(self.market_data[symbol])):
                    current_price = self.market_data[symbol].iloc[self.data_index]['close']
                    total_value += position * current_price
            
            return total_value
            
        except Exception as e:
            logger.error(f"Error calculating portfolio value: {e}")
            return self.balance
    
    def _calculate_volatility(self) -> float:
        """Calculate portfolio volatility"""
        try:
            if self.data_index < 24:  # Need at least 24 hours of data
                return 0.0
            
            # Calculate returns for each token over last 24 hours
            returns = []
            for symbol in self.symbols:
                if (symbol in self.market_data and 
                    self.data_index >= 24 and 
                    self.data_index < len(self.market_data[symbol])):
                    
                    current_price = self.market_data[symbol].iloc[self.data_index]['close']
                    past_price = self.market_data[symbol].iloc[self.data_index - 24]['close']
                    
                    if past_price > 0:
                        returns.append((current_price - past_price) / past_price)
            
            if returns:
                return np.std(returns)
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"Error calculating volatility: {e}")
            return 0.0
    
    def _calculate_drawdown(self) -> float:
        """Calculate current drawdown"""
        try:
            current_value = self._calculate_portfolio_value()
            
            if current_value > self.peak_portfolio_value:
                self.peak_portfolio_value = current_value
                return 0.0
            else:
                return (self.peak_portfolio_value - current_value) / self.peak_portfolio_value
                
        except Exception as e:
            logger.error(f"Error calculating drawdown: {e}")
            return 0.0
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        # Load market data if not already loaded
        if not self.market_data:
            self._load_market_data()
        
        # Reset state
        self.current_step = 0
        self.balance = self.initial_balance
        self.positions = {symbol: 0.0 for symbol in self.symbols}
        self.entry_prices = {symbol: 0.0 for symbol in self.symbols}
        self.peak_portfolio_value = self.initial_balance
        self.data_index = 0
        
        # Reset reward function
        self.reward_function.reset_metrics()
        
        return self._get_observation(), {}
    
    def step(self, action):
        """Execute one step in the environment"""
        try:
            # Store previous portfolio value
            previous_portfolio_value = self._calculate_portfolio_value()
            
            # Execute action
            trade_info = self._execute_action(action)
            
            # Calculate new portfolio value
            current_portfolio_value = self._calculate_portfolio_value()
            
            # Calculate metrics
            volatility = self._calculate_volatility()
            drawdown = self._calculate_drawdown()
            
            # Determine if trades were profitable
            trade_profitable = False
            if trade_info['trade_executed'] and previous_portfolio_value > 0:
                portfolio_change = (current_portfolio_value - previous_portfolio_value) / previous_portfolio_value
                trade_profitable = portfolio_change > 0
            
            # Calculate reward
            reward = self.reward_function.calculate_reward(
                action=action,
                portfolio_value=current_portfolio_value,
                previous_portfolio_value=previous_portfolio_value,
                trade_executed=trade_info['trade_executed'],
                trade_profitable=trade_profitable,
                volatility=volatility,
                drawdown=drawdown
            )
            
            # Move to next data point
            self.data_index += 1
            self.current_step += 1
            
            # Check if episode is done
            done = (self.data_index >= self.max_data_index or 
                   current_portfolio_value <= self.initial_balance * 0.1)  # Stop if 90% loss
            
            # Get next observation
            observation = self._get_observation()
            
            # Info dictionary
            info = {
                'balance': self.balance,
                'positions': self.positions.copy(),
                'portfolio_value': current_portfolio_value,
                'step': self.current_step,
                'trade_info': trade_info,
                'volatility': volatility,
                'drawdown': drawdown,
                'trade_count': self.reward_function.trade_count,
                'win_rate': (self.reward_function.winning_trades / 
                           max(1, self.reward_function.trade_count))
            }
            
            return observation, reward, done, False, info
            
        except Exception as e:
            logger.error(f"Error in step: {e}")
            return self._get_observation(), 0.0, True, False, {}


# Global environment instance
def create_multi_token_env(symbols: List[str] = None) -> MultiTokenTradingEnv:
    """Create multi-token trading environment"""
    return MultiTokenTradingEnv(symbols=symbols)

if __name__ == "__main__":
    # Test the multi-token environment
    logging.basicConfig(level=logging.INFO)
    
    # Create environment
    env = create_multi_token_env(['ETH', 'BTC', 'SOL'])
    
    # Test reset
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Test a few steps
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"Step {i}: Action={action}, Reward={reward:.4f}, Portfolio=${info['portfolio_value']:.2f}")
        
        if done:
            break
    
    print("Multi-token environment test completed")
