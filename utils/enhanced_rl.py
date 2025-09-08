#!/usr/bin/env python3
"""
Enhanced Reinforcement Learning System
Improved reward function, training, and model architecture for trading
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import torch
import torch.nn as nn

from utils.database import get_database
from utils.market_data import get_market_data

logger = logging.getLogger(__name__)

class TradingRewardFunction:
    """Enhanced reward function that captures market complexity"""
    
    def __init__(self, 
                 transaction_cost: float = 0.001,  # 0.1% transaction cost
                 slippage_cost: float = 0.0005,    # 0.05% slippage
                 risk_penalty: float = 0.1,        # Risk penalty factor
                 momentum_bonus: float = 0.05,     # Momentum bonus factor
                 drawdown_penalty: float = 0.2):   # Drawdown penalty factor
        
        self.transaction_cost = transaction_cost
        self.slippage_cost = slippage_cost
        self.risk_penalty = risk_penalty
        self.momentum_bonus = momentum_bonus
        self.drawdown_penalty = drawdown_penalty
        
        # Track performance metrics
        self.peak_balance = 10000.0  # Starting balance
        self.current_balance = 10000.0
        self.max_drawdown = 0.0
        self.trade_count = 0
        self.winning_trades = 0
        
        logger.info("Enhanced reward function initialized")
    
    def calculate_reward(self, 
                        action: int, 
                        current_price: float, 
                        previous_price: float,
                        position: float,
                        balance: float,
                        market_volatility: float,
                        technical_indicators: Dict[str, float],
                        trade_executed: bool = False) -> float:
        """
        Calculate comprehensive reward for trading action
        
        Args:
            action: 0=buy, 1=sell, 2=hold
            current_price: Current market price
            previous_price: Previous market price
            position: Current position size (positive=long, negative=short, 0=neutral)
            balance: Current account balance
            market_volatility: Current market volatility
            technical_indicators: Technical analysis indicators
            trade_executed: Whether a trade was actually executed
            
        Returns:
            Reward value
        """
        try:
            # Base reward components
            reward = 0.0
            
            # 1. Price movement reward
            price_change = (current_price - previous_price) / previous_price if previous_price > 0 else 0
            
            if action == 0:  # Buy
                reward += price_change * 100  # Reward for correct buy timing
            elif action == 1:  # Sell
                reward -= price_change * 100  # Reward for correct sell timing
            # Hold action gets no price movement reward
            
            # 2. Transaction cost penalty
            if trade_executed:
                transaction_penalty = self.transaction_cost + self.slippage_cost
                reward -= transaction_penalty * 1000  # Scale penalty
                self.trade_count += 1
            
            # 3. Risk-adjusted reward
            risk_adjustment = 1.0 - (market_volatility * self.risk_penalty)
            reward *= risk_adjustment
            
            # 4. Technical indicator alignment bonus
            technical_bonus = self._calculate_technical_bonus(action, technical_indicators)
            reward += technical_bonus
            
            # 5. Position sizing reward
            position_reward = self._calculate_position_reward(action, position, balance)
            reward += position_reward
            
            # 6. Drawdown penalty
            self.current_balance = balance
            if balance > self.peak_balance:
                self.peak_balance = balance
                self.max_drawdown = 0.0
            else:
                current_drawdown = (self.peak_balance - balance) / self.peak_balance
                self.max_drawdown = max(self.max_drawdown, current_drawdown)
                if current_drawdown > 0.05:  # 5% drawdown threshold
                    reward -= self.drawdown_penalty * current_drawdown * 1000
            
            # 7. Momentum bonus
            momentum_bonus = self._calculate_momentum_bonus(action, technical_indicators)
            reward += momentum_bonus
            
            # 8. Win rate tracking
            if trade_executed and reward > 0:
                self.winning_trades += 1
            
            # 9. Exploration bonus (encourage trying different actions)
            exploration_bonus = 0.01 if action != 2 else 0.0  # Small bonus for trading vs holding
            reward += exploration_bonus
            
            # 10. Sharpe ratio consideration
            if self.trade_count > 10:
                win_rate = self.winning_trades / self.trade_count
                sharpe_bonus = (win_rate - 0.5) * 0.1  # Bonus for >50% win rate
                reward += sharpe_bonus
            
            return reward
            
        except Exception as e:
            logger.error(f"Error calculating reward: {e}")
            return 0.0
    
    def _calculate_technical_bonus(self, action: int, indicators: Dict[str, float]) -> float:
        """Calculate bonus based on technical indicator alignment"""
        try:
            bonus = 0.0
            
            # RSI alignment
            rsi = indicators.get('rsi', 50)
            if action == 0 and rsi < 30:  # Buy when oversold
                bonus += 0.1
            elif action == 1 and rsi > 70:  # Sell when overbought
                bonus += 0.1
            elif action == 2 and 30 <= rsi <= 70:  # Hold when neutral
                bonus += 0.05
            
            # MACD alignment
            macd = indicators.get('macd', 0)
            macd_signal = indicators.get('macd_signal', 0)
            if action == 0 and macd > macd_signal:  # Buy on MACD bullish
                bonus += 0.05
            elif action == 1 and macd < macd_signal:  # Sell on MACD bearish
                bonus += 0.05
            
            # Bollinger Bands alignment
            bb_position = indicators.get('bb_position', 0.5)
            if action == 0 and bb_position < 0.2:  # Buy near lower band
                bonus += 0.05
            elif action == 1 and bb_position > 0.8:  # Sell near upper band
                bonus += 0.05
            
            return bonus
            
        except Exception as e:
            logger.error(f"Error calculating technical bonus: {e}")
            return 0.0
    
    def _calculate_position_reward(self, action: int, position: float, balance: float) -> float:
        """Calculate reward based on position sizing"""
        try:
            # Optimal position size (5% of balance)
            optimal_position = balance * 0.05
            current_position_size = abs(position)
            
            # Reward for appropriate position sizing
            if current_position_size <= optimal_position * 1.5:  # Within 150% of optimal
                return 0.02
            else:
                return -0.01  # Penalty for oversized positions
                
        except Exception as e:
            logger.error(f"Error calculating position reward: {e}")
            return 0.0
    
    def _calculate_momentum_bonus(self, action: int, indicators: Dict[str, float]) -> float:
        """Calculate momentum-based bonus"""
        try:
            # Price momentum
            price_change_1d = indicators.get('price_change_1d', 0)
            price_change_5d = indicators.get('price_change_5d', 0)
            
            momentum = (price_change_1d + price_change_5d) / 2
            
            if action == 0 and momentum > 0.02:  # Buy on positive momentum
                return self.momentum_bonus
            elif action == 1 and momentum < -0.02:  # Sell on negative momentum
                return self.momentum_bonus
            else:
                return 0.0
                
        except Exception as e:
            logger.error(f"Error calculating momentum bonus: {e}")
            return 0.0
    
    def reset_metrics(self):
        """Reset performance metrics"""
        self.peak_balance = 10000.0
        self.current_balance = 10000.0
        self.max_drawdown = 0.0
        self.trade_count = 0
        self.winning_trades = 0


class EnhancedTradingEnv(gym.Env):
    """Enhanced trading environment with realistic market simulation"""
    
    def __init__(self, 
                 symbols: List[str] = None,
                 initial_balance: float = 10000.0,
                 max_position_size: float = 0.1,  # 10% of balance
                 transaction_cost: float = 0.001,
                 lookback_days: int = 30):
        
        super(EnhancedTradingEnv, self).__init__()
        
        self.symbols = symbols or ['BTC', 'ETH', 'SOL']
        self.initial_balance = initial_balance
        self.max_position_size = max_position_size
        self.transaction_cost = transaction_cost
        self.lookback_days = lookback_days
        
        # Action space: 0=buy, 1=sell, 2=hold for each symbol
        self.action_space = spaces.Discrete(3)
        
        # Observation space: technical indicators + position info
        # 30 technical features + 3 position features + 3 balance features = 36
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(36,), dtype=np.float32
        )
        
        # Initialize state
        self.current_step = 0
        self.balance = initial_balance
        self.positions = {symbol: 0.0 for symbol in self.symbols}
        self.entry_prices = {symbol: 0.0 for symbol in self.symbols}
        self.price_history = {symbol: [] for symbol in self.symbols}
        
        # Reward function
        self.reward_function = TradingRewardFunction(transaction_cost=transaction_cost)
        
        # Market data provider
        self.market_data = get_market_data()
        
        # Database
        self.db = get_database()
        
        logger.info(f"Enhanced Trading Environment initialized for {len(self.symbols)} symbols")
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.positions = {symbol: 0.0 for symbol in self.symbols}
        self.entry_prices = {symbol: 0.0 for symbol in self.symbols}
        self.price_history = {symbol: [] for symbol in self.symbols}
        
        # Reset reward function metrics
        self.reward_function.reset_metrics()
        
        # Get initial observation
        observation = self._get_observation()
        
        return observation, {}
    
    def step(self, action):
        """Execute one step in the environment"""
        try:
            # Get current market data
            current_prices = self.market_data.get_live_prices(self.symbols)
            
            if not current_prices:
                # Fallback to mock data if real data unavailable
                current_prices = {symbol: 1000.0 for symbol in self.symbols}
            
            # Update price history
            for symbol in self.symbols:
                self.price_history[symbol].append(current_prices.get(symbol, 1000.0))
                if len(self.price_history[symbol]) > self.lookback_days:
                    self.price_history[symbol].pop(0)
            
            # Execute action
            reward = self._execute_action(action, current_prices)
            
            # Calculate next observation
            observation = self._get_observation()
            
            # Check if episode is done
            done = self.balance <= self.initial_balance * 0.5  # Stop if 50% loss
            
            # Info dictionary
            info = {
                'balance': self.balance,
                'positions': self.positions.copy(),
                'current_prices': current_prices,
                'step': self.current_step
            }
            
            self.current_step += 1
            
            return observation, reward, done, False, info
            
        except Exception as e:
            logger.error(f"Error in environment step: {e}")
            return self._get_observation(), 0.0, True, False, {}
    
    def _execute_action(self, action: int, current_prices: Dict[str, float]) -> float:
        """Execute trading action and return reward"""
        try:
            # For simplicity, we'll trade the first symbol
            symbol = self.symbols[0]
            current_price = current_prices.get(symbol, 1000.0)
            previous_price = self.price_history[symbol][-2] if len(self.price_history[symbol]) > 1 else current_price
            
            trade_executed = False
            reward = 0.0
            
            if action == 0:  # Buy
                if self.positions[symbol] <= 0:  # Not already long
                    position_size = min(self.balance * self.max_position_size, self.balance * 0.1)
                    if position_size > 0:
                        self.positions[symbol] = position_size / current_price
                        self.entry_prices[symbol] = current_price
                        self.balance -= position_size
                        trade_executed = True
                        
                        # Log trade to database
                        self.db.add_trade(
                            transaction_id=f"rl_{symbol}_{self.current_step}",
                            symbol=symbol,
                            side="buy",
                            amount=self.positions[symbol],
                            price=current_price,
                            usdc_value=position_size,
                            fees=position_size * self.transaction_cost
                        )
            
            elif action == 1:  # Sell
                if self.positions[symbol] > 0:  # Has long position
                    sell_value = self.positions[symbol] * current_price
                    self.balance += sell_value
                    
                    # Calculate PnL
                    pnl = sell_value - (self.positions[symbol] * self.entry_prices[symbol])
                    
                    # Log trade to database
                    self.db.add_trade(
                        transaction_id=f"rl_{symbol}_{self.current_step}",
                        symbol=symbol,
                        side="sell",
                        amount=self.positions[symbol],
                        price=current_price,
                        usdc_value=sell_value,
                        fees=sell_value * self.transaction_cost
                    )
                    
                    self.positions[symbol] = 0.0
                    self.entry_prices[symbol] = 0.0
                    trade_executed = True
            
            # Calculate reward
            if trade_executed or action == 2:  # Include hold action
                # Get technical indicators
                indicators = self.market_data.calculate_technical_indicators_real(symbol, self.lookback_days)
                
                # Calculate market volatility
                if len(self.price_history[symbol]) > 1:
                    returns = np.diff(self.price_history[symbol])
                    volatility = np.std(returns) if len(returns) > 0 else 0.0
                else:
                    volatility = 0.0
                
                reward = self.reward_function.calculate_reward(
                    action=action,
                    current_price=current_price,
                    previous_price=previous_price,
                    position=self.positions[symbol],
                    balance=self.balance,
                    market_volatility=volatility,
                    technical_indicators=indicators,
                    trade_executed=trade_executed
                )
            
            return reward
            
        except Exception as e:
            logger.error(f"Error executing action: {e}")
            return 0.0
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation vector"""
        try:
            # Get current prices
            current_prices = self.market_data.get_live_prices(self.symbols)
            
            # Get technical indicators for first symbol
            symbol = self.symbols[0]
            indicators = self.market_data.calculate_technical_indicators_real(symbol, self.lookback_days)
            
            # Create observation vector
            obs = []
            
            # Technical indicators (30 features)
            tech_features = [
                indicators.get('rsi', 50) / 100,  # Normalize RSI
                indicators.get('macd', 0),
                indicators.get('macd_signal', 0),
                indicators.get('macd_histogram', 0),
                indicators.get('bb_position', 0.5),
                indicators.get('bb_upper', 0),
                indicators.get('bb_middle', 0),
                indicators.get('bb_lower', 0),
                indicators.get('sma_5', 0),
                indicators.get('sma_20', 0),
                indicators.get('ema_5', 0),
                indicators.get('ema_20', 0),
                indicators.get('current_price', 0),
                indicators.get('volume', 0),
                # Add more features as needed
            ]
            
            # Pad to 30 features
            while len(tech_features) < 30:
                tech_features.append(0.0)
            tech_features = tech_features[:30]
            
            obs.extend(tech_features)
            
            # Position information (3 features)
            position_ratio = self.positions[symbol] / (self.balance / current_prices.get(symbol, 1000.0)) if current_prices.get(symbol, 1000.0) > 0 else 0
            balance_ratio = self.balance / self.initial_balance
            unrealized_pnl = 0.0
            if self.positions[symbol] > 0:
                current_price = current_prices.get(symbol, 1000.0)
                unrealized_pnl = (current_price - self.entry_prices[symbol]) * self.positions[symbol]
            
            obs.extend([position_ratio, balance_ratio, unrealized_pnl])
            
            # Balance information (3 features)
            obs.extend([
                self.balance / self.initial_balance,  # Balance ratio
                len([p for p in self.positions.values() if p > 0]),  # Number of positions
                self.current_step / 1000.0  # Time step normalized
            ])
            
            return np.array(obs, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Error getting observation: {e}")
            return np.zeros(36, dtype=np.float32)


class TrainingCallback(BaseCallback):
    """Custom callback for training monitoring"""
    
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
    
    def _on_step(self) -> bool:
        # Log episode statistics
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            if 'episode' in info:
                episode_reward = info['episode']['r']
                episode_length = info['episode']['l']
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                
                if len(self.episode_rewards) % 100 == 0:
                    avg_reward = np.mean(self.episode_rewards[-100:])
                    avg_length = np.mean(self.episode_lengths[-100:])
                    logger.info(f"Episode {len(self.episode_rewards)}: Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.2f}")
        
        return True


class EnhancedRLTrainer:
    """Enhanced RL training system with improved models and training"""
    
    def __init__(self, 
                 symbols: List[str] = None,
                 model_type: str = 'PPO',
                 total_timesteps: int = 100000):
        
        self.symbols = symbols or ['BTC', 'ETH', 'SOL']
        self.model_type = model_type
        self.total_timesteps = total_timesteps
        
        # Create environment
        self.env = EnhancedTradingEnv(symbols=self.symbols)
        self.vec_env = DummyVecEnv([lambda: Monitor(self.env)])
        
        # Initialize model
        self.model = self._create_model()
        
        logger.info(f"Enhanced RL Trainer initialized with {model_type}")
    
    def _create_model(self):
        """Create and configure the RL model"""
        try:
            if self.model_type == 'PPO':
                return PPO(
                    "MlpPolicy",
                    self.vec_env,
                    verbose=1,
                    learning_rate=3e-4,
                    n_steps=2048,  # Increased for better learning
                    batch_size=64,
                    n_epochs=10,  # More epochs for better learning
                    gamma=0.99,
                    gae_lambda=0.95,
                    clip_range=0.2,
                    ent_coef=0.01,
                    vf_coef=0.5,
                    max_grad_norm=0.5,
                    tensorboard_log="./tensorboard_logs/",
                    device='auto'
                )
            elif self.model_type == 'SAC':
                return SAC(
                    "MlpPolicy",
                    self.vec_env,
                    verbose=1,
                    learning_rate=3e-4,
                    buffer_size=100000,
                    learning_starts=1000,
                    batch_size=256,
                    tau=0.005,
                    gamma=0.99,
                    train_freq=1,
                    gradient_steps=1,
                    ent_coef='auto',
                    target_update_interval=1,
                    target_entropy='auto',
                    tensorboard_log="./tensorboard_logs/",
                    device='auto'
                )
            elif self.model_type == 'A2C':
                return A2C(
                    "MlpPolicy",
                    self.vec_env,
                    verbose=1,
                    learning_rate=7e-4,
                    n_steps=5,
                    gamma=0.99,
                    gae_lambda=1.0,
                    ent_coef=0.0,
                    vf_coef=0.25,
                    max_grad_norm=0.5,
                    tensorboard_log="./tensorboard_logs/",
                    device='auto'
                )
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
                
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            raise
    
    def train(self, save_path: str = None) -> str:
        """Train the RL model"""
        try:
            logger.info(f"Starting training for {self.total_timesteps} timesteps...")
            
            # Create callback
            callback = TrainingCallback()
            
            # Train the model
            self.model.learn(
                total_timesteps=self.total_timesteps,
                callback=callback,
                progress_bar=True
            )
            
            # Save model
            if save_path is None:
                save_path = f"models/enhanced_{self.model_type.lower()}_model"
            
            self.model.save(save_path)
            logger.info(f"Model saved to {save_path}")
            
            return save_path
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise
    
    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the trained model"""
        try:
            episode_rewards = []
            episode_lengths = []
            
            for episode in range(n_episodes):
                obs = self.vec_env.reset()
                episode_reward = 0
                episode_length = 0
                done = False
                
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, info = self.vec_env.step(action)
                    episode_reward += reward[0]
                    episode_length += 1
                
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                
                logger.info(f"Episode {episode + 1}: Reward: {episode_reward:.2f}, Length: {episode_length}")
            
            # Calculate statistics
            stats = {
                'mean_reward': np.mean(episode_rewards),
                'std_reward': np.std(episode_rewards),
                'mean_length': np.mean(episode_lengths),
                'std_length': np.std(episode_lengths),
                'min_reward': np.min(episode_rewards),
                'max_reward': np.max(episode_rewards)
            }
            
            logger.info(f"Evaluation completed: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            return {}
    
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, np.ndarray]:
        """Make prediction with the trained model"""
        try:
            return self.model.predict(obs, deterministic=deterministic)
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return 2, np.array([0.0])  # Default to hold action


# Global trainer instance
def get_enhanced_trainer(symbols: List[str] = None, model_type: str = 'PPO') -> EnhancedRLTrainer:
    """Get enhanced RL trainer instance"""
    return EnhancedRLTrainer(symbols=symbols, model_type=model_type)

if __name__ == "__main__":
    # Test the enhanced RL system
    logging.basicConfig(level=logging.INFO)
    
    # Create trainer
    trainer = EnhancedRLTrainer(symbols=['BTC', 'ETH'], model_type='PPO')
    
    # Train model
    model_path = trainer.train()
    print(f"Model trained and saved to: {model_path}")
    
    # Evaluate model
    stats = trainer.evaluate(n_episodes=5)
    print(f"Evaluation stats: {stats}")
    
    print("Enhanced RL system test completed")
