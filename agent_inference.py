#!/usr/bin/env python3
"""
Competition-Ready Trading Agent for Recall
Fully compliant with Recall rules, multi-chain, multi-token support
"""

import os
import sys
import time
import json
import random
import logging
import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import signal
import torch
from stable_baselines3 import PPO

# Load environment variables
load_dotenv()

# Token symbol mapping for Binance pairs
TOKEN_SYMBOL_MAP = {
    "ETH": "ETHUSDT",
    "WETH": "ETHUSDT",   # map WETH sang ETH
    "BTC": "BTCUSDT",
    "WBTC": "BTCUSDT",   # map WBTC sang BTC
    "SOL": "SOLUSDT",
    "ARB": "ARBUSDT",
    "MATIC": "MATICUSDT",
    "UNI": "UNIUSDT",
    "LINK": "LINKUSDT",
    "USDC": "USDCUSDT",   # hỗ trợ balances USDC
    "USDBC": "USDCUSDT",
}

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils.trading_api import RecallTradingAPI
from utils.binance_data_fetcher import BinanceDataFetcher

# Configure logging
def setup_logging():
    """Setup comprehensive logging for competition"""
    os.makedirs('logs', exist_ok=True)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler for detailed logs
    file_handler = logging.FileHandler('logs/agent_inference_competition.log')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(detailed_formatter)
    
    # Console handler for important messages
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(detailed_formatter)
    
    # Setup logger
    logger = logging.getLogger('competition_agent')
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging()

@dataclass
class TokenInfo:
    """Token information from CMC API"""
    symbol: str
    name: str
    address: str
    chain: str
    price: float
    volume_24h: float
    market_cap: float
    fdv: float
    liquidity_score: float

@dataclass
class ChainBalance:
    """Balance information for a specific chain"""
    chain: str
    usdc_balance: float
    token_balances: Dict[str, float]

class CompetitionAgent:
    """Competition-ready trading agent with full Recall compliance (competition mode only)"""
    
    def __init__(self):
        self.config = Config()
        self.trading_api = RecallTradingAPI()
        self.data_fetcher = BinanceDataFetcher()
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.symbols: List[str] = ['ETH', 'BTC', 'SOL', 'ARB', 'MATIC', 'UNI', 'LINK']
        
        # Rate limiting
        self.last_trade_time = 0
        self.last_price_time = 0
        self.trade_count_minute = 0
        self.price_count_minute = 0
        self.minute_start = time.time()
        
        # Risk control
        self.daily_pnl = 0.0
        self.daily_start_value = 0.0
        self.risk_control_active = False
        self.risk_reduction_factor = 1.0
        
        # Trading state
        self.chain_balances: Dict[str, ChainBalance] = {}
        self.valid_tokens: List[TokenInfo] = []
        self.trading_pairs: List[Dict] = []
        # Track entry prices for TP/SL
        self.entry_prices: Dict[Tuple[str, str], float] = {}
        
        # PPO Model (load if available)
        self.ppo_model = None
        self.load_ppo_model()
        
        logger.info("Competition Agent initialized in competition mode")
        # Register safe-exit signal handlers
        try:
            signal.signal(signal.SIGINT, self._handle_safe_exit)
            signal.signal(signal.SIGTERM, self._handle_safe_exit)
        except Exception:
            pass

    def _load_market_data(self):
        try:
            # Get unique binance symbols from trading pairs
            binance_symbols = []
            if hasattr(self, 'trading_pairs') and self.trading_pairs:
                binance_symbols = list(set(pair.get('binance_symbol', '') for pair in self.trading_pairs))
                binance_symbols = [s for s in binance_symbols if s]  # Remove empty strings
            else:
                # Fallback to default symbols if no trading pairs yet
                binance_symbols = list(TOKEN_SYMBOL_MAP.values())
            
            logger.info("Fetching OHLCV from Binance for symbols: " + ", ".join(binance_symbols))
            
            # Convert binance symbols back to base symbols for the fetcher
            base_symbols = []
            for binance_sym in binance_symbols:
                # Find the base symbol from the mapping
                for base_sym, binance_pair in TOKEN_SYMBOL_MAP.items():
                    if binance_pair == binance_sym:
                        base_symbols.append(base_sym)
                        break
            
            raw = self.data_fetcher.fetch_ohlcv_data(base_symbols, days=90)
            data_with_ind = {}
            for sym, df in raw.items():
                data_with_ind[sym] = self.data_fetcher.calculate_technical_indicators(df)
            self.market_data = self.data_fetcher.normalize_data(data_with_ind)
        except Exception as e:
            logger.error(f"Error loading Binance data: {e}")
            self.market_data = {}

    def _build_observation(self) -> np.ndarray:
        """Build 112-d observation identical to training env"""
        obs = np.zeros(112, dtype=np.float32)
        current_data: Dict[str, pd.Series] = {}
        for symbol in self.symbols:
            if symbol in self.market_data and len(self.market_data[symbol]) > 0:
                current_data[symbol] = self.market_data[symbol].iloc[-1]
            else:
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

        feature_idx = 0
        for symbol in symbols_to_use:
            data = current_data[symbol]
            # price, volume
            obs[feature_idx] = float(data.get('close_norm', 0.5))
            obs[feature_idx + 1] = float(data.get('volume_norm', 0.5))
            feature_idx += 2
            # 12 tech features
            tech_features = [
                'sma_20', 'rsi_norm', 'macd_norm', 'macd_signal_norm',
                'macd_histogram_norm', 'bb_position_norm', 'bb_upper',
                'bb_middle', 'bb_lower', 'volume_ratio_norm', 'price_change_1h', 'volatility'
            ]
            for i, feat in enumerate(tech_features):
                if i < 12:
                    obs[feature_idx + i] = float(data.get(feat, 0.0))
            feature_idx += 12

        # Portfolio composition
        obs[105] = 1.0  # USDC ratio placeholder
        for i, symbol in enumerate(self.symbols):
            if i >= 6:
                break
            position_value_ratio = 0.0
            pair = next((p for p in self.trading_pairs if p['quote'] == symbol), None)
            if pair and symbol in self.market_data and len(self.market_data[symbol]) > 0:
                # update last known price
                last_close = self.market_data[symbol].iloc[-1]
                last_price = float(last_close['close']) if 'close' in self.market_data[symbol].columns else 0.0
                pair['price'] = last_price
                position_value_ratio = 0.0  # keep zero without full portfolio calc
            obs[106 + i] = float(position_value_ratio)

        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return obs
    
    def load_ppo_model(self):
        """Load the trained PPO model"""
        try:
            model_path = "enhanced_ppo_model_binance_tpsl_safeexit_100k.zip"
            if not os.path.exists(model_path):
                logger.error("PPO model not found at enhanced_ppo_model_binance_tpsl_safeexit_100k.zip. Exiting.")
                sys.exit(1)
                self.ppo_model = PPO.load(model_path)
            logger.info("PPO model loaded successfully from enhanced_ppo_model_binance_tpsl_safeexit_100k.zip")
        except Exception as e:
            logger.error(f"Failed to load PPO model: {e}")
            logger.error("PPO model not found at enhanced_ppo_model_binance_tpsl_safeexit_100k.zip. Exiting.")
            sys.exit(1)
    
    def get_competition_balance(self) -> Dict[str, ChainBalance]:
        """Get balance from Recall API (competition mode only)"""
        try:
            chain_balances = {}
            logger.info("Competition mode — fetching live balances from Recall API")
            response = self.get_competition_balances_raw()
            if response:
                chain_balances = self.parse_competition_portfolio(response)
                if chain_balances:
                    # Log each chain balance and all tokens
                    for chain_name, cb in chain_balances.items():
                        logger.info(f"[BALANCES] Chain={chain_name} | Balance={cb.usdc_balance} USDC")
                        # Log all tokens in this chain
                        for token_symbol, token_amount in cb.token_balances.items():
                            logger.info(f"[BALANCES] Chain={chain_name} | Token={token_symbol} | Amount={token_amount}")
                    
                    # Calculate total value and log final summary
                    total_value = sum(cb.usdc_balance for cb in chain_balances.values())
                    agent_id = response.get("agentId", "n/a")
                    logger.info(f"[BALANCES] Total Value: {total_value} USDC (agent={agent_id})")
                else:
                    logger.error("Competition balances parsed empty. Exiting.")
                    sys.exit(1)
            else:
                logger.error("Competition balances API error. Exiting.")
                sys.exit(1)
            
            self.chain_balances = chain_balances
            logger.info(f"Retrieved balances for {len(chain_balances)} chains")
            return chain_balances
            
        except Exception as e:
            logger.error(f"Error getting balance: {e}")
            return {}
    
    # Sandbox removed
    
    def get_competition_balances_raw(self) -> Optional[Dict]:
        """Get competition balances from /api/agent/balances endpoint"""
        try:
            url = "https://api.competitions.recall.network/api/agent/balances"
            headers = {
                'Authorization': f'Bearer {self.trading_api.api_key}',
                'Accept': 'application/json'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Competition balance fetch failed: {response.status_code} {response.text}")
                sys.exit(1)
        except requests.exceptions.RequestException as e:
            logger.error(f"Competition portfolio API error: {e.response.status_code if hasattr(e, 'response') else 'Unknown'} - {e}")
            sys.exit(1)
    
    # Sandbox parsing removed
    
    def parse_competition_portfolio(self, response: Dict) -> Dict[str, ChainBalance]:
        """Parse competition portfolio response into per-chain USDC and token balances."""
        try:
            chain_to_usdc: Dict[str, float] = {}
            chain_to_tokens: Dict[str, Dict[str, float]] = {}

            # Parse according to Recall docs: data.get("balances", [])
            balances = response.get("balances", [])
            agent_id = response.get("agentId", "n/a")

            for balance_item in balances:
                if not isinstance(balance_item, dict):
                    continue
                symbol = str(balance_item.get('symbol', '')).upper()
                amount = float(balance_item.get('amount', 0) or 0)
                chain = str(balance_item.get('chain', 'ethereum')).lower()

                if chain not in chain_to_usdc:
                    chain_to_usdc[chain] = 0.0
                if chain not in chain_to_tokens:
                    chain_to_tokens[chain] = {}

                if symbol == 'USDC':
                    chain_to_usdc[chain] += amount
                else:
                    chain_to_tokens[chain][symbol] = amount

            chain_balances: Dict[str, ChainBalance] = {}
            for chain, usdc in chain_to_usdc.items():
                chain_balances[chain] = ChainBalance(
                    chain=chain,
                    usdc_balance=usdc,
                    token_balances=chain_to_tokens.get(chain, {})
                )

            # If no explicit USDC found but tokens exist, still create entries with 0 USDC to reflect chains present
            if not chain_balances and chain_to_tokens:
                for chain, token_bal in chain_to_tokens.items():
                    chain_balances[chain] = ChainBalance(
                        chain=chain,
                        usdc_balance=0.0,
                        token_balances=token_bal
                    )
            
            return chain_balances
        except Exception as e:
            logger.error(f"Error parsing competition portfolio: {e}")
            return {}
    
    # CMC removed
    
    def get_token_chain(self, symbol: str) -> Optional[str]:
        """Determine the appropriate chain for a token"""
        # Map symbols to chains based on common patterns
        if symbol in ['BTC', 'WBTC', 'ETH', 'WETH', 'USDC', 'USDT', 'DAI']:
            return 'ethereum'
        elif symbol in ['SOL', 'RAY', 'SRM', 'ORCA']:
            return 'solana'
        elif symbol in ['MATIC', 'POL']:
            return 'polygon'
        else:
            # Default to ethereum for unknown tokens
            return 'ethereum'
    
    def create_trading_pairs(self) -> List[Dict]:
        """Create trading pairs based on tokens in balances using TOKEN_SYMBOL_MAP"""
        trading_pairs = []
        
        # Process all chains and their tokens
        for chain_name, chain_balance in self.chain_balances.items():
            # Add USDC pairs for tokens that are in our mapping
            for token_symbol, token_amount in chain_balance.token_balances.items():
                if token_symbol in TOKEN_SYMBOL_MAP:
                    binance_symbol = TOKEN_SYMBOL_MAP[token_symbol]
                    pair = {
                        'base': 'USDC',
                        'quote': token_symbol,
                        'symbol': f"USDC-{token_symbol}",
                        'binance_symbol': binance_symbol,
                        'chain': chain_name,
                        'base_balance': chain_balance.usdc_balance,
                        'quote_balance': token_amount,
                        'entry_price': 0.0,
                        'price': 0.0
                    }
                    trading_pairs.append(pair)
                    logger.info(f"Created trading pair: USDC-{token_symbol} on {chain_name} (Binance: {binance_symbol})")
                else:
                    logger.warning(f"Skipping token {token_symbol} - not in TOKEN_SYMBOL_MAP")
        
        # Ensure we have at least ETHUSDT pair if no tokens found
        if not trading_pairs:
            logger.warning("No trading pairs created from balances, adding default ETHUSDT pair")
            default_chain = list(self.chain_balances.keys())[0] if self.chain_balances else 'ethereum'
            default_balance = self.chain_balances.get(default_chain, ChainBalance(chain=default_chain, usdc_balance=10000.0, token_balances={}))
            
            pair = {
                'base': 'USDC',
                'quote': 'ETH',
                'symbol': 'USDC-ETH',
                'binance_symbol': 'ETHUSDT',
                'chain': default_chain,
                'base_balance': default_balance.usdc_balance,
                'quote_balance': 0.0,
                'entry_price': 0.0,
                'price': 0.0
            }
            trading_pairs.append(pair)
            logger.info(f"Created default trading pair: USDC-ETH on {default_chain} (Binance: ETHUSDT)")
        
        logger.info(f"Created {len(trading_pairs)} trading pairs")
        return trading_pairs
    
    def calculate_slippage(self, trade_amount_usd: float) -> float:
        """Calculate dynamic slippage based on trade size"""
        base_slippage = (trade_amount_usd / 10000) * 0.0005  # 0.05% base
        random_factor = 0.9 + random.random() * 0.2  # 0.9 to 1.1
        return base_slippage * random_factor
    
    def apply_technical_filters(self, action: int, token_info: TokenInfo) -> int:
        """Apply technical analysis filters to trading decisions"""
        try:
            # Get current price
            current_price = token_info.price
            
            # Simple technical indicators (in production, use more sophisticated TA)
            # For now, use basic momentum and volatility filters
            
            # Random technical filter simulation
            # In production, this would use real technical analysis
            momentum_score = random.random()  # 0 to 1
            volatility_score = random.random()  # 0 to 1
            
            # Buy filter: require positive momentum and low volatility
            if action == 1:  # Buy
                if momentum_score > 0.6 and volatility_score < 0.7:
                    return 1  # Allow buy
                else:
                    return 0  # Convert to hold
            
            # Sell filter: require negative momentum or high volatility
            elif action == 2:  # Sell
                if momentum_score < 0.4 or volatility_score > 0.8:
                    return 2  # Allow sell
                else:
                    return 0  # Convert to hold
            
            return action  # Hold remains hold
            
        except Exception as e:
            logger.error(f"Error applying technical filters: {e}")
            return 0  # Default to hold on error
    
    def get_ppo_action(self, observation: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """Get action and confidence from PPO model"""
        try:
            if self.ppo_model is None:
                return 0, 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float32)

            # Ensure batch dimension
            obs = observation.astype(np.float32).reshape(1, -1)
            action, _ = self.ppo_model.predict(obs, deterministic=False)

            # Derive action probabilities from policy distribution
            obs_tensor, _ = self.ppo_model.policy.obs_to_tensor(obs)
            dist = self.ppo_model.policy.get_distribution(obs_tensor)
            probs: Optional[np.ndarray] = None
            if hasattr(dist, 'distribution') and hasattr(dist.distribution, 'probs'):
                probs = dist.distribution.probs.detach().cpu().numpy()[0]
            elif hasattr(dist, 'distribution') and hasattr(dist.distribution, 'logits'):
                logits = dist.distribution.logits.detach().cpu().numpy()[0]
                # softmax
                e_x = np.exp(logits - np.max(logits))
                probs = e_x / np.sum(e_x)
            else:
                # Fallback: one-hot on predicted action
                probs = np.zeros(3, dtype=np.float32)
                probs[int(action)] = 1.0

            confidence = float(np.max(probs))
            return int(action), confidence, probs
                
        except Exception as e:
            logger.error(f"Error getting PPO action: {e}")
            return 0, 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float32)
    
    def calculate_trade_amount(self, pair: Dict, action: int) -> float:
        """Calculate trade amount based on risk control and available balance"""
        try:
            if action == 0:  # Hold
                return 0.0
            
            # Base trade size
            if action == 1:  # Buy
                available_balance = pair['base_balance']  # USDC
                base_amount = min(available_balance * 0.1, 1000.0)  # 10% or $1000 max
            else:  # Sell
                available_balance = pair['quote_balance']  # Token amount
                base_amount = available_balance * 0.1  # 10% of holdings
            
            # Apply risk control
            risk_adjusted_amount = base_amount * self.risk_reduction_factor
            
            # Apply trading constraints
            min_amount = 0.000001  # Min trade amount
            max_amount = pair['base_balance'] * 0.25  # Max 25% of portfolio
            
            final_amount = max(min_amount, min(risk_adjusted_amount, max_amount))
            
            return final_amount
            
        except Exception as e:
            logger.error(f"Error calculating trade amount: {e}")
            return 0.0
    
    def execute_trade(self, pair: Dict, action: int, amount: float) -> bool:
        """Execute a trade through the Recall API"""
        try:
            if amount <= 0:
                return False
    
            # Rate limiting
            if not self.check_rate_limits():
                logger.warning("Rate limit exceeded, skipping trade")
                return False
            
            # Calculate slippage
            price = float(pair.get('price', 0.0))
            trade_amount_usd = amount if action == 1 else amount * price
            slippage = self.calculate_slippage(trade_amount_usd)
            
            # Execute trade
            if action == 1:  # Buy
                result = self.trading_api.place_trade(
                    base='USDC',
                    quote=pair['quote'],
                    side='buy',
                    amount=amount,
                    slippage=slippage,
                    reason="Competition Trading Signal"
                )
            else:  # Sell
                result = self.trading_api.place_trade(
                    base=pair['quote'],
                    quote='USDC',
                    side='sell',
                amount=amount,
                    slippage=slippage,
                    reason="Competition Trading Signal"
            )
            
            if result and result.get('success', False):
                # Update local balances
                if action == 1:  # Buy
                    pair['base_balance'] -= amount
                    if price > 0:
                        pair['quote_balance'] += amount / price
                        pair['entry_price'] = price
                else:  # Sell
                    pair['base_balance'] += amount * price
                    pair['quote_balance'] -= amount
                    pair['entry_price'] = 0.0
                
                # Log trade
                self.log_trade(pair, action, amount, slippage)
                return True
            else:
                logger.warning(f"Trade failed: {result}")
                return False
                
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return False
    
    def check_rate_limits(self) -> bool:
        """Check and enforce rate limits"""
        current_time = time.time()
        
        # Reset counters every minute
        if current_time - self.minute_start >= 60:
            self.trade_count_minute = 0
            self.price_count_minute = 0
            self.minute_start = current_time
        
        # Check trade rate limit (100 trades/minute)
        if self.trade_count_minute >= 100:
            return False
        
        # Check price query rate limit (300 queries/minute)
        if self.price_count_minute >= 300:
            return False
        
        return True
    
    def update_risk_control(self):
        """Update adaptive risk control based on daily PnL"""
        try:
            # Calculate daily PnL
            current_portfolio_value = sum(
                balance.usdc_balance + 
                sum(token_balance * 1000 for token_balance in balance.token_balances.values())
                for balance in self.chain_balances.values()
            )
            
            if self.daily_start_value == 0:
                self.daily_start_value = current_portfolio_value
            
            self.daily_pnl = (current_portfolio_value - self.daily_start_value) / self.daily_start_value
            
            # Risk control logic
            if self.daily_pnl < -0.05:  # -5% loss
                if not self.risk_control_active:
                    logger.warning("Risk Control Activated: Daily loss > -5%")
                    self.risk_control_active = True
                self.risk_reduction_factor = 0.5  # Reduce to 50%
            
            elif self.daily_pnl > 0.10:  # +10% profit
                if not self.risk_control_active:
                    logger.warning("Risk Control Activated: Daily profit > +10%")
                    self.risk_control_active = True
                self.risk_reduction_factor = 0.1  # Reduce to 10%
            else:
                if self.risk_control_active:
                    logger.info("Risk Control Deactivated: Normal trading resumed")
                    self.risk_control_active = False
                self.risk_reduction_factor = 1.0  # Normal trading
            
        except Exception as e:
            logger.error(f"Error updating risk control: {e}")
    
    def log_trade(self, pair: Dict, action: int, amount: float, slippage: float):
        """Log trade details"""
        try:
            action_str = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}[action]
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            trade_log = {
                'timestamp': timestamp,
                'chain': pair['chain'],
                'token': pair['quote'],
                'action': action_str,
                'amount': amount,
                'price': float(pair.get('price', 0.0)),
                'slippage': slippage,
                'portfolio_value': sum(balance.usdc_balance for balance in self.chain_balances.values()),
                'daily_pnl': self.daily_pnl,
                'risk_control': self.risk_control_active
            }
            
            logger.info(f"TRADE: {action_str} {amount:.6f} {pair['quote']} @ ${float(pair.get('price', 0.0)):.2f} "
                       f"(Slippage: {slippage:.4f}, PnL: {self.daily_pnl:.2%})")
        except Exception as e:
            logger.error(f"Error logging trade: {e}")
    
    def close_all_positions(self):
        """Close all positions by selling all tokens to USDC"""
        try:
            logger.info("Closing all positions...")
            
            for chain, balance in self.chain_balances.items():
                for token_symbol, token_amount in balance.token_balances.items():
                    if token_amount > 0.000001:  # Min trade amount
                        # Find corresponding pair
                        pair = next(
                            (p for p in self.trading_pairs 
                             if p['quote'] == token_symbol and p['chain'] == chain), 
                            None
                        )
                        
                        if pair:
                            success = self.execute_trade(pair, 2, token_amount)  # Sell
                            if success:
                                logger.info(f"Sold {token_amount:.6f} {token_symbol}")
                            else:
                                logger.warning(f"Failed to sell {token_amount:.6f} {token_symbol}")
            
            logger.info("All positions closed")
            
        except Exception as e:
            logger.error(f"Error closing positions: {e}")

    def _handle_safe_exit(self, signum, frame):
        try:
            logger.info(f"[SAFE EXIT] Signal {signum} received. Closing all positions...")
            self.close_all_positions()
            # Log final USDC balance
            final_balance = sum(balance.usdc_balance for balance in self.chain_balances.values())
            logger.info(f"[SAFE EXIT] Closed all positions to USDC. Final Balance: {final_balance:.2f} USDC")
            os._exit(0)
        except Exception:
            os._exit(1)
    
    def run_competition_cycle(self):
        """Run one competition cycle"""
        try:
            # Update risk control
            self.update_risk_control()
            
            # Refresh latest market data
            self._load_market_data()
            observation = self._build_observation()
            
            # Process each trading pair
            for pair in self.trading_pairs:
                try:
                    # TP/SL check
                    # Update current price from latest data
                    if pair['quote'] in self.market_data and len(self.market_data[pair['quote']]) > 0:
                        pair['price'] = float(self.market_data[pair['quote']].iloc[-1].get('close', pair.get('price', 0.0)))
                    current_price = pair.get('price', 0.0)
                    position_size = pair.get('quote_balance', 0.0)
                    entry_price = pair.get('entry_price', 0.0)
                    forced_action = None
                    forced_amount = 0.0
                    if position_size > 0.0 and entry_price > 0.0:
                        if current_price >= entry_price * 1.015 or current_price <= entry_price * 0.9925:
                            forced_action = 2  # SELL
                            forced_amount = position_size
                    
                    # Get PPO action (or forced sell)
                    if forced_action is None:
                        action, confidence, probs = self.get_ppo_action(observation)
                    else:
                        action, confidence, probs = forced_action, 1.0, np.array([0.0, 1.0, 0.0])
                    
                    # Apply technical filters
                    filtered_action = action if forced_action is None else forced_action
                    
                    # Dynamic trade sizing (USDC) based on confidence
                    amount = 0.0
                    if forced_action is not None:
                        amount = forced_amount
                    elif filtered_action in (1, 2):  # BUY or SELL
                        if confidence < 0.5:
                            amount = 0.0
                        elif confidence < 0.7:
                            amount = 100.0
                        elif confidence < 0.85:
                            amount = 200.0
                        elif confidence < 0.95:
                            amount = 300.0
                        else:
                            amount = 400.0
                    
                    if filtered_action in (1, 2):
                        logger.info(f"Action={'BUY' if filtered_action==1 else 'SELL'} | Confidence={confidence:.2f} | Trade={amount:.0f} USDC")
                    
                    # Execute trade if amount > 0
                    if amount > 0:
                        success = self.execute_trade(pair, filtered_action, amount)
                        if success:
                            self.trade_count_minute += 1
                    
                    # Small delay to prevent overwhelming the API
                    time.sleep(0.1)
                    
                except Exception as e:
                    logger.error(f"Error processing pair {pair['symbol']}: {e}")
                    continue
            
            # Log cycle summary
            logger.info(f"Cycle completed - Daily PnL: {self.daily_pnl:.2%}, "
                       f"Risk Control: {'Active' if self.risk_control_active else 'Inactive'}")
            
        except Exception as e:
            logger.error(f"Error in competition cycle: {e}")
    
    def run(self, close_all: bool = False):
        """Main competition loop"""
        try:
            logger.info("Starting Competition Agent...")
            
            # Initialize
            logger.info("Fetching balances...")
            self.get_competition_balance()
            logger.info("Fetching OHLCV from Binance...")
            self._load_market_data()
            logger.info("Creating trading pairs...")
            self.trading_pairs = self.create_trading_pairs()
            
            if close_all:
                logger.info("Closing all positions...")
                self.close_all_positions()
            return
        
            logger.info("Initialization complete. Starting trading loop...")
            logger.info(f"Trading {len(self.trading_pairs)} pairs across {len(self.chain_balances)} chains")
            
            # Main trading loop
            cycle_count = 0
            while True:
                try:
                    cycle_count += 1
                    logger.info(f"Starting cycle {cycle_count}")
                    
                    self.run_competition_cycle()
                    
                    # Wait for next cycle
                    time.sleep(self.config.CYCLE_INTERVAL)
                
                except KeyboardInterrupt:
                    logger.info("[SAFE EXIT] KeyboardInterrupt. Closing positions...")
                    self.close_all_positions()
                    final_balance = sum(balance.usdc_balance for balance in self.chain_balances.values())
                    logger.info(f"[SAFE EXIT] Closed all positions to USDC. Final Balance: {final_balance:.2f} USDC")
                    break
                except Exception as e:
                    logger.error(f"Error in main loop: {e}")
                    time.sleep(60)  # Wait before retrying
            
            logger.info("Competition Agent stopped")
            
        except Exception as e:
            logger.error(f"Fatal error in competition agent: {e}")

def main():
    """Main entry point (competition mode only)"""
    parser = argparse.ArgumentParser(description='Competition-Ready Trading Agent (competition mode only)')
    parser.add_argument('--close-all', action='store_true', help='Close all positions and exit')
    args = parser.parse_args()
    agent = CompetitionAgent()
    agent.run(close_all=args.close_all)

if __name__ == "__main__":
    main()