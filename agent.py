#!/usr/bin/env python3
"""
Recall Competition AI Agent
Main agent file that orchestrates trading decisions using FinRL-based strategy
"""

import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Any
import pandas as pd
import numpy as np

from strategy import FinRLTradingStrategy
from utils.trading_api import place_trade
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class RecallTradingAgent:
    """
    Main trading agent that uses FinRL-based strategy for Recall competition
    """
    
    def __init__(self):
        self.strategy = FinRLTradingStrategy()
        # EVM Chain tokens (ETH, BTC, WLFI) - USDC pairs only
        self.evm_tokens = [
            {"base": "USDC", "quote": "ETH", "symbol": "USDC-ETH", "chain": "EVM"},
            {"base": "USDC", "quote": "BTC", "symbol": "USDC-BTC", "chain": "EVM"},
            {"base": "USDC", "quote": "WLFI", "symbol": "USDC-WLFI", "chain": "EVM"}
        ]
        
        # SOL Chain tokens (UNI, SOL, LINK, TRUMP) - USDC pairs only
        self.sol_tokens = [
            {"base": "USDC", "quote": "UNI", "symbol": "USDC-UNI", "chain": "SOL"},
            {"base": "USDC", "quote": "SOL", "symbol": "USDC-SOL", "chain": "SOL"},
            {"base": "USDC", "quote": "LINK", "symbol": "USDC-LINK", "chain": "SOL"},
            {"base": "USDC", "quote": "TRUMP", "symbol": "USDC-TRUMP", "chain": "SOL"}
        ]
        
        # Combine all trading pairs
        self.trading_pairs = self.evm_tokens + self.sol_tokens
        self.last_trade_time = {}
        self.min_trade_interval = 5 * 60  # 5 minutes minimum between trades
        self.daily_trade_count = 0
        self.last_reset_date = datetime.now().date()
        
        # TP/SL settings
        self.take_profit_pct = 0.02  # 2% take profit
        self.stop_loss_pct = 0.01    # 1% stop loss
        self.positions = {}  # Track open positions: {symbol: {'side': 'buy/sell', 'price': float, 'amount': float, 'time': timestamp}}
        
        # Trade amount settings
        self.min_trade_amount = 100   # Minimum 100 USDC per trade
        self.max_trade_amount = 1000  # Maximum 1000 USDC per trade
        
        logger.info("Recall Trading Agent initialized")
    
    def reset_daily_counter(self):
        """Reset daily trade counter if new day"""
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.daily_trade_count = 0
            self.last_reset_date = current_date
            logger.info("Daily trade counter reset")
    
    def can_trade(self, symbol: str) -> bool:
        """Check if we can trade this symbol based on time constraints"""
        current_time = time.time()
        last_trade = self.last_trade_time.get(symbol, 0)
        
        # Check minimum interval
        if current_time - last_trade < self.min_trade_interval:
            return False
        
        # Check daily limit (maximum 1000 trades per day)
        if self.daily_trade_count >= 1000:
            return False
            
        return True
    
    def get_current_price(self, symbol: str) -> float:
        """Get current price for a symbol (mock implementation)"""
        # In production, this would fetch real market data
        import random
        
        # Base prices for different tokens
        if "ETH" in symbol:
            base_price = 2000
        elif "BTC" in symbol:
            base_price = 50000
        elif "WLFI" in symbol:
            base_price = 0.1
        elif "SOL" in symbol:
            base_price = 100
        elif "UNI" in symbol:
            base_price = 10
        elif "LINK" in symbol:
            base_price = 15
        elif "TRUMP" in symbol:
            base_price = 0.5
        else:
            base_price = 1
        
        # Add some random variation for simulation
        variation = random.uniform(0.95, 1.05)
        return base_price * variation
    
    def check_tp_sl(self, symbol: str) -> str:
        """
        Check if any open positions should be closed due to TP/SL
        Returns: 'close_tp', 'close_sl', or 'hold'
        """
        if symbol not in self.positions:
            return 'hold'
        
        position = self.positions[symbol]
        current_price = self.get_current_price(symbol)
        entry_price = position['price']
        side = position['side']
        
        if side == 'buy':
            # For buy positions, check if price went up (TP) or down (SL)
            price_change = (current_price - entry_price) / entry_price
            if price_change >= self.take_profit_pct:
                return 'close_tp'
            elif price_change <= -self.stop_loss_pct:
                return 'close_sl'
        else:  # sell position
            # For sell positions, check if price went down (TP) or up (SL)
            price_change = (entry_price - current_price) / entry_price
            if price_change >= self.take_profit_pct:
                return 'close_tp'
            elif price_change <= -self.stop_loss_pct:
                return 'close_sl'
        
        return 'hold'
    
    def close_position(self, symbol: str, reason: str) -> bool:
        """Close an open position"""
        if symbol not in self.positions:
            return False
        
        position = self.positions[symbol]
        current_price = self.get_current_price(symbol)
        
        # Determine opposite action
        opposite_action = 'sell' if position['side'] == 'buy' else 'buy'
        
        logger.info(f"CLOSE: Closing {symbol} position due to {reason} (entry: {position['price']:.2f}, current: {current_price:.2f})")
        
        # Execute closing trade
        success = self.execute_trade(symbol, opposite_action, 0.8)  # High confidence for closing
        
        if success:
            # Remove position from tracking
            del self.positions[symbol]
            logger.info(f"SUCCESS: Position closed for {symbol}")
            return True
        else:
            logger.warning(f"FAILED: Could not close position for {symbol}")
            return False
    
    def get_mock_price_data(self, symbol: str, lookback_days: int = 30) -> pd.DataFrame:
        """
        Generate mock price data for strategy testing
        In production, this would fetch real market data
        """
        dates = pd.date_range(end=datetime.now(), periods=lookback_days, freq='D')
        
        # Generate realistic price movements
        np.random.seed(hash(symbol) % 2**32)  # Consistent seed per symbol
        base_price = 1000 if "WETH" in symbol else 50000 if "WBTC" in symbol else 1
        
        prices = []
        current_price = base_price
        
        for _ in range(lookback_days):
            # Random walk with slight upward bias (reduced volatility)
            change = np.random.normal(0.001, 0.01)  # 0.1% mean return, 1% volatility
            current_price *= (1 + change)
            prices.append(current_price)
        
        df = pd.DataFrame({
            'date': dates,
            'open': prices,
            'high': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'close': prices,
            'volume': np.random.uniform(1000, 10000, lookback_days)
        })
        
        return df
    
    def execute_trade(self, symbol: str, action: str, confidence: float) -> bool:
        """
        Execute a trade based on strategy decision
        """
        try:
            # Determine trade parameters based on action and confidence
            if action == "buy":
                side = "buy"
                # Calculate amount based on confidence (100-1000 USDC)
                amount = self.min_trade_amount + (confidence * (self.max_trade_amount - self.min_trade_amount))
                amount = max(self.min_trade_amount, min(self.max_trade_amount, amount))
            elif action == "sell":
                side = "sell"
                # Calculate amount based on confidence (100-1000 USDC)
                amount = self.min_trade_amount + (confidence * (self.max_trade_amount - self.min_trade_amount))
                amount = max(self.min_trade_amount, min(self.max_trade_amount, amount))
            else:
                return False  # Hold action
            
            # Extract base and quote from symbol
            base, quote = symbol.split('-')
            
            # Place the trade
            result = place_trade(
                base=base,
                quote=quote,
                side=side,
                amount=amount,
                slippage=0.005
            )
            
            if result and result.get('success', False):
                self.last_trade_time[symbol] = time.time()
                self.daily_trade_count += 1
                
                # Track position for TP/SL
                current_price = self.get_current_price(symbol)
                self.positions[symbol] = {
                    'side': side,
                    'price': current_price,
                    'amount': amount,
                    'time': time.time()
                }
                
                logger.info(f"SUCCESS: Trade executed: {side} {amount} {base} for {quote}")
                logger.info(f"POSITION: Opened {side} position at {current_price:.2f}")
                logger.info(f"Trade details: {result}")
                return True
            else:
                logger.error(f"ERROR: Trade failed: {result}")
                return False
                
        except Exception as e:
            logger.error(f"ERROR: Error executing trade: {str(e)}")
            return False
    
    def run_trading_cycle(self):
        """
        Run one complete trading cycle for all pairs
        """
        logger.info("CYCLE: Starting trading cycle")
        
        # Track if we need to force trades to meet minimum requirement
        min_trades_required = 3
        trades_executed_this_cycle = 0
        
        # First, check TP/SL for existing positions
        logger.info("TP/SL: Checking existing positions for take profit/stop loss")
        for symbol in list(self.positions.keys()):
            tp_sl_action = self.check_tp_sl(symbol)
            if tp_sl_action == 'close_tp':
                if self.close_position(symbol, 'take profit'):
                    trades_executed_this_cycle += 1
            elif tp_sl_action == 'close_sl':
                if self.close_position(symbol, 'stop loss'):
                    trades_executed_this_cycle += 1
        
        for pair in self.trading_pairs:
            symbol = pair["symbol"]
            chain = pair["chain"]
            
            if not self.can_trade(symbol):
                logger.info(f"SKIP: Skipping {symbol} ({chain}) - cooldown period or daily limit")
                continue
            
            try:
                # Get mock price data (replace with real data in production)
                price_data = self.get_mock_price_data(symbol)
                
                # Get trading decision from strategy
                action, confidence, reasoning = self.strategy.get_trading_signal(
                    price_data, symbol
                )
                
                # Force trade if we haven't met minimum daily requirement
                if self.daily_trade_count < min_trades_required:
                    if action == "hold":
                        # Force a buy action if we're below minimum trades
                        action = "buy"
                        confidence = 0.6  # Set reasonable confidence for forced trade
                        reasoning = f"Forced buy to meet minimum {min_trades_required} trades per day"
                        logger.info(f"FORCE: Forcing trade for {symbol} to meet daily minimum")
                
                logger.info(f"TRADE: {symbol} ({chain}): {action} (confidence: {confidence:.2f})")
                logger.info(f"REASON: {reasoning}")
                
                # Execute trade if not hold
                if action != "hold":
                    success = self.execute_trade(symbol, action, confidence)
                    if success:
                        trades_executed_this_cycle += 1
                        logger.info(f"SUCCESS: Successfully executed {action} for {symbol}")
                    else:
                        logger.warning(f"FAILED: Failed to execute {action} for {symbol}")
                else:
                    logger.info(f"HOLD: Holding position for {symbol}")
                    
            except Exception as e:
                logger.error(f"ERROR: Error processing {symbol}: {str(e)}")
        
        # If we still haven't met minimum trades, try to force more trades
        if self.daily_trade_count < min_trades_required:
            logger.warning(f"WARNING: Only {self.daily_trade_count} trades executed today, need {min_trades_required} minimum")
            # Try to execute additional trades on any available pair
            for pair in self.trading_pairs:
                if self.daily_trade_count >= min_trades_required:
                    break
                    
                symbol = pair["symbol"]
                if self.can_trade(symbol):
                    try:
                        logger.info(f"FORCE: Executing additional trade for {symbol} to meet minimum")
                        success = self.execute_trade(symbol, "buy", 0.5)  # Force buy with moderate confidence
                        if success:
                            logger.info(f"SUCCESS: Additional trade executed for {symbol}")
                    except Exception as e:
                        logger.error(f"ERROR: Error executing additional trade for {symbol}: {str(e)}")
        
        # Display current positions
        if self.positions:
            logger.info("POSITIONS: Current open positions:")
            for symbol, pos in self.positions.items():
                current_price = self.get_current_price(symbol)
                pnl = ((current_price - pos['price']) / pos['price']) * 100 if pos['side'] == 'buy' else ((pos['price'] - current_price) / pos['price']) * 100
                logger.info(f"  {symbol}: {pos['side']} at {pos['price']:.2f} (current: {current_price:.2f}, PnL: {pnl:+.2f}%)")
        else:
            logger.info("POSITIONS: No open positions")
        
        logger.info(f"STATS: Daily trade count: {self.daily_trade_count}/1000")
        logger.info(f"STATS: Trades this cycle: {trades_executed_this_cycle}")
        logger.info("COMPLETE: Trading cycle completed")
    
    def run(self):
        """
        Main agent loop - runs continuously
        """
        logger.info("START: Recall Trading Agent started")
        logger.info(f"EVM CHAIN: {len(self.evm_tokens)} pairs - " + ", ".join([p["symbol"] for p in self.evm_tokens]))
        logger.info(f"SOL CHAIN: {len(self.sol_tokens)} pairs - " + ", ".join([p["symbol"] for p in self.sol_tokens]))
        logger.info(f"TOTAL: {len(self.trading_pairs)} trading pairs across both chains")
        logger.info(f"TRADE AMOUNTS: {self.min_trade_amount}-{self.max_trade_amount} USDC per trade")
        
        cycle_count = 0
        
        while True:
            try:
                cycle_count += 1
                logger.info(f"CYCLE: Starting cycle #{cycle_count}")
                
                # Reset daily counter if needed
                self.reset_daily_counter()
                
                # Run trading cycle
                self.run_trading_cycle()
                
                # Wait before next cycle (5 minutes = 300 seconds)
                wait_time = 5 * 60  # 5 minutes
                logger.info(f"WAIT: Waiting {wait_time//60} minutes until next cycle...")
                time.sleep(wait_time)
                
            except KeyboardInterrupt:
                logger.info("STOP: Agent stopped by user")
                break
            except Exception as e:
                logger.error(f"ERROR: Unexpected error in main loop: {str(e)}")
                logger.info("WAIT: Waiting 5 minutes before retry...")
                time.sleep(300)  # Wait 5 minutes on error


def main():
    """Main entry point"""
    agent = RecallTradingAgent()
    agent.run()


if __name__ == "__main__":
    main()
