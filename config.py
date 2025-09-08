#!/usr/bin/env python3
"""
Configuration file for Enhanced Trading Agent
Centralized configuration for all components
"""

import os
from typing import Dict, List, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Centralized configuration class"""
    
    # API Configuration
    CMC_API_KEY = os.getenv('CMC_API_KEY', '')
    RECALL_API_KEY = os.getenv('RECALL_API_KEY', '')
    RECALL_API_URL = os.getenv('RECALL_API_URL', 'https://api.sandbox.competitions.recall.network')
    
    # Trading Configuration
    SYMBOLS = ['BTC', 'ETH', 'SOL', 'UNI', 'LINK', 'WLFI', 'TRUMP']
    MIN_TRADE_AMOUNT = float(os.getenv('MIN_TRADE_AMOUNT', '75.0'))
    MAX_TRADE_AMOUNT = float(os.getenv('MAX_TRADE_AMOUNT', '500.0'))
    CYCLE_INTERVAL = int(os.getenv('CYCLE_INTERVAL', '300'))  # 5 minutes
    MIN_DAILY_TRADES = int(os.getenv('MIN_DAILY_TRADES', '3'))
    MAX_DAILY_TRADES = int(os.getenv('MAX_DAILY_TRADES', '100'))
    
    # Risk Management
    MAX_PORTFOLIO_RISK = float(os.getenv('MAX_PORTFOLIO_RISK', '0.2'))  # 20%
    MAX_DRAWDOWN_LIMIT = float(os.getenv('MAX_DRAWDOWN_LIMIT', '0.15'))  # 15%
    CORRELATION_THRESHOLD = float(os.getenv('CORRELATION_THRESHOLD', '0.7'))
    
    # Transaction Costs
    TRANSACTION_COST = float(os.getenv('TRANSACTION_COST', '0.001'))  # 0.1%
    SLIPPAGE = float(os.getenv('SLIPPAGE', '0.0005'))  # 0.05%
    
    # RL Configuration
    ENABLE_RL = os.getenv('ENABLE_RL', 'true').lower() == 'true'
    RL_MODEL_TYPE = os.getenv('RL_MODEL_TYPE', 'PPO')  # PPO, SAC, A2C
    RL_TRAINING_TIMESTEPS = int(os.getenv('RL_TRAINING_TIMESTEPS', '100000'))
    RL_MODEL_PATH = os.getenv('RL_MODEL_PATH', 'models/enhanced_ppo_model')
    
    # Technical Analysis
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '0.3'))
    RISK_TOLERANCE = float(os.getenv('RISK_TOLERANCE', '0.8'))
    LOOKBACK_DAYS = int(os.getenv('LOOKBACK_DAYS', '30'))
    
    # Database Configuration
    DATABASE_PATH = os.getenv('DATABASE_PATH', 'trading_data.db')
    CACHE_DURATION = int(os.getenv('CACHE_DURATION', '300'))  # 5 minutes
    
    # Logging Configuration
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'enhanced_agent.log')
    ENABLE_TENSORBOARD = os.getenv('ENABLE_TENSORBOARD', 'true').lower() == 'true'
    TENSORBOARD_LOG_DIR = os.getenv('TENSORBOARD_LOG_DIR', './tensorboard_logs/')
    
    # Backtesting Configuration
    ENABLE_BACKTESTING = os.getenv('ENABLE_BACKTESTING', 'true').lower() == 'true'
    BACKTEST_START_DATE = os.getenv('BACKTEST_START_DATE', '2024-01-01')
    BACKTEST_END_DATE = os.getenv('BACKTEST_END_DATE', '2024-12-31')
    BACKTEST_REBALANCE_FREQ = os.getenv('BACKTEST_REBALANCE_FREQ', '1D')
    
    # Market Data Configuration
    MARKET_DATA_CACHE_DURATION = int(os.getenv('MARKET_DATA_CACHE_DURATION', '60'))  # 1 minute
    ENABLE_MOCK_DATA = os.getenv('ENABLE_MOCK_DATA', 'false').lower() == 'true'
    
    # Performance Monitoring
    ENABLE_PERFORMANCE_MONITORING = os.getenv('ENABLE_PERFORMANCE_MONITORING', 'true').lower() == 'true'
    PERFORMANCE_UPDATE_INTERVAL = int(os.getenv('PERFORMANCE_UPDATE_INTERVAL', '3600'))  # 1 hour
    
    # Feature Flags
    FEATURES = {
        'real_market_data': not ENABLE_MOCK_DATA and bool(CMC_API_KEY),
        'enhanced_rl': ENABLE_RL,
        'persistent_storage': True,
        'backtesting': ENABLE_BACKTESTING,
        'risk_management': True,
        'transaction_cost_modeling': True,
        'market_regime_detection': True,
        'portfolio_optimization': True,
        'real_time_execution': True,
        'performance_monitoring': ENABLE_PERFORMANCE_MONITORING
    }
    
    @classmethod
    def get_trading_pairs(cls) -> List[Dict[str, str]]:
        """Get trading pairs configuration"""
        return [
            {"base": "USDC", "quote": symbol, "symbol": f"USDC-{symbol}", "chain": "ethereum" if symbol in ['BTC', 'ETH', 'WLFI'] else "solana"}
            for symbol in cls.SYMBOLS
        ]
    
    @classmethod
    def get_rl_parameters(cls) -> Dict[str, Any]:
        """Get RL model parameters"""
        if cls.RL_MODEL_TYPE == 'PPO':
            return {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
                'vf_coef': 0.5,
                'max_grad_norm': 0.5
            }
        elif cls.RL_MODEL_TYPE == 'SAC':
            return {
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'learning_starts': 1000,
                'batch_size': 256,
                'tau': 0.005,
                'gamma': 0.99,
                'train_freq': 1,
                'gradient_steps': 1,
                'ent_coef': 'auto',
                'target_update_interval': 1,
                'target_entropy': 'auto'
            }
        elif cls.RL_MODEL_TYPE == 'A2C':
            return {
                'learning_rate': 7e-4,
                'n_steps': 5,
                'gamma': 0.99,
                'gae_lambda': 1.0,
                'ent_coef': 0.0,
                'vf_coef': 0.25,
                'max_grad_norm': 0.5
            }
        else:
            return {}
    
    @classmethod
    def get_technical_indicators_config(cls) -> Dict[str, Any]:
        """Get technical indicators configuration"""
        return {
            'sma_short': 5,
            'sma_long': 20,
            'rsi_window': 14,
            'macd_fast': 12,
            'macd_slow': 26,
            'macd_signal': 9,
            'bb_window': 20,
            'bb_std': 2,
            'stoch_k_window': 14,
            'stoch_d_window': 3
        }
    
    @classmethod
    def get_risk_parameters(cls) -> Dict[str, float]:
        """Get risk management parameters"""
        return {
            'max_portfolio_risk': cls.MAX_PORTFOLIO_RISK,
            'max_drawdown_limit': cls.MAX_DRAWDOWN_LIMIT,
            'correlation_threshold': cls.CORRELATION_THRESHOLD,
            'transaction_cost': cls.TRANSACTION_COST,
            'slippage': cls.SLIPPAGE,
            'confidence_threshold': cls.CONFIDENCE_THRESHOLD,
            'risk_tolerance': cls.RISK_TOLERANCE
        }
    
    @classmethod
    def validate_config(cls) -> List[str]:
        """Validate configuration and return any issues"""
        issues = []
        
        # Check required API keys
        if not cls.CMC_API_KEY and not cls.ENABLE_MOCK_DATA:
            issues.append("CMC_API_KEY is required for real market data")
        
        if not cls.RECALL_API_KEY:
            issues.append("RECALL_API_KEY is required for trading")
        
        # Check trading parameters
        if cls.MIN_TRADE_AMOUNT >= cls.MAX_TRADE_AMOUNT:
            issues.append("MIN_TRADE_AMOUNT must be less than MAX_TRADE_AMOUNT")
        
        if cls.MIN_DAILY_TRADES > cls.MAX_DAILY_TRADES:
            issues.append("MIN_DAILY_TRADES must be less than or equal to MAX_DAILY_TRADES")
        
        # Check risk parameters
        if cls.MAX_PORTFOLIO_RISK <= 0 or cls.MAX_PORTFOLIO_RISK > 1:
            issues.append("MAX_PORTFOLIO_RISK must be between 0 and 1")
        
        if cls.MAX_DRAWDOWN_LIMIT <= 0 or cls.MAX_DRAWDOWN_LIMIT > 1:
            issues.append("MAX_DRAWDOWN_LIMIT must be between 0 and 1")
        
        # Check RL parameters
        if cls.ENABLE_RL and cls.RL_MODEL_TYPE not in ['PPO', 'SAC', 'A2C']:
            issues.append("RL_MODEL_TYPE must be one of: PPO, SAC, A2C")
        
        return issues
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("=" * 60)
        print("ENHANCED TRADING AGENT CONFIGURATION")
        print("=" * 60)
        print(f"Symbols: {', '.join(cls.SYMBOLS)}")
        print(f"Trade limits: {cls.MIN_TRADE_AMOUNT}-{cls.MAX_TRADE_AMOUNT} USDC")
        print(f"Cycle interval: {cls.CYCLE_INTERVAL} seconds")
        print(f"Daily trade limits: {cls.MIN_DAILY_TRADES}-{cls.MAX_DAILY_TRADES}")
        print(f"Max portfolio risk: {cls.MAX_PORTFOLIO_RISK:.1%}")
        print(f"Max drawdown limit: {cls.MAX_DRAWDOWN_LIMIT:.1%}")
        print(f"Transaction cost: {cls.TRANSACTION_COST:.3%}")
        print(f"RL enabled: {cls.ENABLE_RL}")
        print(f"RL model type: {cls.RL_MODEL_TYPE}")
        print(f"Backtesting enabled: {cls.ENABLE_BACKTESTING}")
        print(f"Real market data: {cls.FEATURES['real_market_data']}")
        print("=" * 60)
        
        # Print feature status
        print("FEATURE STATUS:")
        for feature, enabled in cls.FEATURES.items():
            status = "✅ ENABLED" if enabled else "❌ DISABLED"
            print(f"  {feature.replace('_', ' ').title()}: {status}")
        
        print("=" * 60)
        
        # Print validation issues
        issues = cls.validate_config()
        if issues:
            print("CONFIGURATION ISSUES:")
            for issue in issues:
                print(f"  ⚠️ {issue}")
            print("=" * 60)
        else:
            print("✅ Configuration is valid")
            print("=" * 60)


# Global config instance
config = Config()

if __name__ == "__main__":
    # Print configuration
    config.print_config()
    
    # Validate configuration
    issues = config.validate_config()
    if issues:
        print(f"\nFound {len(issues)} configuration issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n✅ Configuration is valid and ready to use")
