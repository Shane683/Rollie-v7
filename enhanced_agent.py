#!/usr/bin/env python3
"""
Enhanced Recall Trading Agent
Integrates all improvements: real market data, enhanced RL, persistent storage, backtesting, and risk management
"""

import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List
import pandas as pd
import numpy as np

from enhanced_strategy import get_enhanced_strategy, EnhancedTradingStrategy
from utils.trading_api import place_trade
from utils.database import get_database
from utils.market_data import get_market_data
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedRecallTradingAgent:
    """
    Enhanced trading agent with all improvements integrated
    """
    
    def __init__(self, 
                 symbols: List[str] = None,
                 min_trade_amount: float = 75.0,
                 max_trade_amount: float = 500.0,
                 cycle_interval: int = 300,  # 5 minutes
                 min_daily_trades: int = 3,
                 max_daily_trades: int = 100,
                 enable_rl: bool = True,
                 enable_backtesting: bool = True):
        
        # Trading configuration
        self.symbols = symbols or ['BTC', 'ETH', 'SOL', 'UNI', 'LINK']
        self.min_trade_amount = min_trade_amount
        self.max_trade_amount = max_trade_amount
        self.cycle_interval = cycle_interval
        self.min_daily_trades = min_daily_trades
        self.max_daily_trades = max_daily_trades
        
        # Feature flags
        self.enable_rl = enable_rl
        self.enable_backtesting = enable_backtesting
        
        # Initialize components
        self.strategy = get_enhanced_strategy(symbols=self.symbols)
        self.db = get_database()
        self.market_data = get_market_data()
        
        # Trading state
        self.last_trade_time = {}
        self.daily_trade_count = 0
        self.last_reset_date = datetime.now().date()
        self.cycle_count = 0
        self.total_profit = 0.0
        
        # Risk management
        self.max_portfolio_risk = 0.2  # 20% max portfolio risk
        self.max_drawdown_limit = 0.15  # 15% max drawdown
        self.correlation_threshold = 0.7
        
        # Performance tracking
        self.performance_history = []
        self.last_performance_update = datetime.now()
        
        logger.info("Enhanced Recall Trading Agent initialized")
        logger.info(f"Symbols: {self.symbols}")
        logger.info(f"Trade limits: {self.min_trade_amount}-{self.max_trade_amount} USDC")
        logger.info(f"Cycle interval: {self.cycle_interval} seconds")
        logger.info(f"RL enabled: {self.enable_rl}")
        logger.info(f"Backtesting enabled: {self.enable_backtesting}")
    
    def reset_daily_counter(self):
        """Reset daily trade counter if new day"""
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.daily_trade_count = 0
            self.last_reset_date = current_date
            logger.info("Daily trade counter reset")
    
    def can_trade(self, symbol: str) -> bool:
        """Check if we can trade this symbol based on constraints"""
        current_time = time.time()
        last_trade = self.last_trade_time.get(symbol, 0)
        
        # Check minimum interval
        if current_time - last_trade < 60:  # 1 minute minimum between trades
            return False
        
        # Check daily limits
        if self.daily_trade_count >= self.max_daily_trades:
            return False
        
        return True
    
    def check_risk_limits(self) -> bool:
        """Check if we're within risk limits"""
        try:
            # Get portfolio risk
            portfolio_risk = self.strategy.calculate_portfolio_risk()
            
            # Check portfolio risk limit
            if portfolio_risk['total_risk'] > self.max_portfolio_risk:
                logger.warning(f"Portfolio risk too high: {portfolio_risk['total_risk']:.2%}")
                return False
            
            # Check drawdown limit
            if portfolio_risk['max_drawdown'] > self.max_drawdown_limit:
                logger.warning(f"Maximum drawdown exceeded: {portfolio_risk['max_drawdown']:.2%}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking risk limits: {e}")
            return True  # Allow trading if risk check fails
    
    def execute_enhanced_trade(self, symbol: str, action: str, confidence: float) -> bool:
        """Execute trade with enhanced risk management and logging"""
        try:
            # Get current price
            current_prices = self.market_data.get_live_prices([symbol])
            if not current_prices or symbol not in current_prices:
                logger.warning(f"No current price available for {symbol}")
                return False
            
            current_price = current_prices[symbol]
            
            # Calculate trade amount based on confidence
            trade_amount = self.min_trade_amount + (confidence * (self.max_trade_amount - self.min_trade_amount))
            trade_amount = min(trade_amount, self.max_trade_amount)
            
            # Execute trade using the enhanced strategy
            success = self.strategy.execute_trade(
                symbol=symbol,
                action=action,
                confidence=confidence,
                amount=trade_amount,
                current_price=current_price
            )
            
            if success:
                # Update tracking
                self.last_trade_time[symbol] = time.time()
                self.daily_trade_count += 1
                
                # Log to database
                self.db.add_trade(
                    transaction_id=f"enhanced_{symbol}_{int(time.time())}",
                    symbol=symbol,
                    side=action,
                    amount=trade_amount / current_price,
                    price=current_price,
                    usdc_value=trade_amount,
                    fees=trade_amount * 0.001,  # 0.1% fee
                    metadata={
                        'confidence': confidence,
                        'strategy': 'enhanced',
                        'cycle': self.cycle_count
                    }
                )
                
                logger.info(f"SUCCESS: {action} {trade_amount:.2f} USDC worth of {symbol} at {current_price:.2f}")
                return True
            else:
                logger.error(f"FAILED: Trade execution failed for {symbol}")
                return False
                
        except Exception as e:
            logger.error(f"Error executing enhanced trade: {e}")
            return False
    
    def run_enhanced_trading_cycle(self):
        """Run one enhanced trading cycle"""
        logger.info(f"CYCLE: Starting enhanced trading cycle #{self.cycle_count}")
        
        # Reset daily counter if needed
        self.reset_daily_counter()
        
        # Check risk limits
        if not self.check_risk_limits():
            logger.warning("Risk limits exceeded, skipping cycle")
            return
        
        trades_executed = 0
        
        # Process each symbol
        for symbol in self.symbols:
            try:
                if not self.can_trade(symbol):
                    logger.info(f"SKIP: {symbol} - cooldown or daily limit")
                    continue
                
                # Get enhanced trading signal
                action, confidence, reasoning = self.strategy.get_enhanced_trading_signal(symbol)
                
                logger.info(f"SIGNAL: {symbol} - {action} (confidence: {confidence:.2f})")
                logger.info(f"REASON: {reasoning}")
                
                # Execute trade if not hold
                if action != "hold":
                    success = self.execute_enhanced_trade(symbol, action, confidence)
                    if success:
                        trades_executed += 1
                        logger.info(f"SUCCESS: {action} trade executed for {symbol}")
                    else:
                        logger.warning(f"FAILED: {action} trade failed for {symbol}")
                else:
                    logger.info(f"HOLD: No action for {symbol}")
                
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
                continue
        
        # Force trades if below minimum
        if self.daily_trade_count < self.min_daily_trades:
            logger.warning(f"Below minimum trades ({self.daily_trade_count}/{self.min_daily_trades}), forcing trades...")
            self._force_additional_trades()
        
        # Update performance metrics
        self._update_performance_metrics()
        
        # Display cycle summary
        self._display_cycle_summary(trades_executed)
        
        self.cycle_count += 1
    
    def _force_additional_trades(self):
        """Force additional trades to meet minimum requirements"""
        try:
            for symbol in self.symbols:
                if self.daily_trade_count >= self.min_daily_trades:
                    break
                
                if self.can_trade(symbol):
                    logger.info(f"FORCE: Executing forced buy for {symbol}")
                    success = self.execute_enhanced_trade(symbol, "buy", 0.5)  # Moderate confidence
                    if success:
                        logger.info(f"FORCE SUCCESS: Forced trade executed for {symbol}")
                    else:
                        logger.warning(f"FORCE FAILED: Forced trade failed for {symbol}")
                
        except Exception as e:
            logger.error(f"Error in forced trades: {e}")
    
    def _update_performance_metrics(self):
        """Update performance metrics"""
        try:
            # Update strategy performance metrics
            self.strategy.update_performance_metrics()
            
            # Get current performance
            performance = self.db.get_performance_summary(1)
            
            # Update agent performance history
            self.performance_history.append({
                'timestamp': datetime.now(),
                'cycle': self.cycle_count,
                'daily_trades': self.daily_trade_count,
                'total_trades': performance.get('total_trades', 0),
                'win_rate': performance.get('win_rate', 0),
                'net_pnl': performance.get('net_pnl', 0)
            })
            
            # Keep only last 100 entries
            if len(self.performance_history) > 100:
                self.performance_history = self.performance_history[-100:]
            
            self.last_performance_update = datetime.now()
            
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
    
    def _display_cycle_summary(self, trades_executed: int):
        """Display cycle summary"""
        try:
            # Get current positions
            positions = self.db.get_open_positions()
            
            # Get performance summary
            performance = self.db.get_performance_summary(1)
            
            logger.info("=" * 60)
            logger.info("CYCLE SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Cycle: #{self.cycle_count}")
            logger.info(f"Trades executed this cycle: {trades_executed}")
            logger.info(f"Daily trade count: {self.daily_trade_count}")
            logger.info(f"Open positions: {len(positions)}")
            logger.info(f"Total trades (today): {performance.get('total_trades', 0)}")
            logger.info(f"Win rate: {performance.get('win_rate', 0):.1f}%")
            logger.info(f"Net PnL: ${performance.get('net_pnl', 0):.2f}")
            
            if positions:
                logger.info("Open positions:")
                for pos in positions:
                    logger.info(f"  {pos['symbol']}: {pos['amount']:.6f} @ ${pos['current_price']:.2f} (PnL: ${pos.get('unrealized_pnl', 0):.2f})")
            
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error displaying cycle summary: {e}")
    
    def run_backtest(self, start_date: str, end_date: str) -> Dict[str, Any]:
        """Run backtest with enhanced strategy"""
        try:
            if not self.enable_backtesting:
                logger.warning("Backtesting is disabled")
                return {}
            
            logger.info(f"Starting backtest from {start_date} to {end_date}")
            
            result = self.strategy.run_backtest(start_date, end_date)
            
            logger.info("Backtest completed:")
            logger.info(f"  Total return: {result.total_return:.2%}")
            logger.info(f"  Sharpe ratio: {result.sharpe_ratio:.2f}")
            logger.info(f"  Max drawdown: {result.max_drawdown:.2%}")
            logger.info(f"  Win rate: {result.win_rate:.1f}%")
            logger.info(f"  Total trades: {result.total_trades}")
            
            return {
                'total_return': result.total_return,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown': result.max_drawdown,
                'win_rate': result.win_rate,
                'total_trades': result.total_trades
            }
            
        except Exception as e:
            logger.error(f"Error running backtest: {e}")
            return {}
    
    def run(self):
        """Main agent loop"""
        logger.info("START: Enhanced Recall Trading Agent started")
        logger.info(f"Symbols: {', '.join(self.symbols)}")
        logger.info(f"Trade limits: {self.min_trade_amount}-{self.max_trade_amount} USDC")
        logger.info(f"Cycle interval: {self.cycle_interval} seconds")
        
        # Run initial backtest if enabled
        if self.enable_backtesting:
            logger.info("Running initial backtest...")
            backtest_result = self.run_backtest('2024-01-01', '2024-12-31')
            if backtest_result:
                logger.info("Initial backtest completed successfully")
        
        # Main trading loop
        while True:
            try:
                # Run trading cycle
                self.run_enhanced_trading_cycle()
                
                # Wait for next cycle
                logger.info(f"WAIT: Waiting {self.cycle_interval} seconds until next cycle...")
                time.sleep(self.cycle_interval)
                
            except KeyboardInterrupt:
                logger.info("STOP: Agent stopped by user")
                break
            except Exception as e:
                logger.error(f"ERROR: Unexpected error in main loop: {e}")
                logger.info("WAIT: Waiting 5 minutes before retry...")
                time.sleep(300)  # Wait 5 minutes on error
    
    def get_status(self) -> Dict[str, Any]:
        """Get current agent status"""
        try:
            positions = self.db.get_open_positions()
            performance = self.db.get_performance_summary(1)
            
            return {
                'cycle_count': self.cycle_count,
                'daily_trades': self.daily_trade_count,
                'open_positions': len(positions),
                'total_trades': performance.get('total_trades', 0),
                'win_rate': performance.get('win_rate', 0),
                'net_pnl': performance.get('net_pnl', 0),
                'last_update': self.last_performance_update.isoformat(),
                'symbols': self.symbols,
                'risk_limits': {
                    'max_portfolio_risk': self.max_portfolio_risk,
                    'max_drawdown': self.max_drawdown_limit
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting status: {e}")
            return {}


def main():
    """Main entry point"""
    # Create enhanced agent
    agent = EnhancedRecallTradingAgent(
        symbols=['BTC', 'ETH', 'SOL', 'UNI', 'LINK'],
        min_trade_amount=75.0,
        max_trade_amount=500.0,
        cycle_interval=300,  # 5 minutes
        min_daily_trades=3,
        max_daily_trades=100,
        enable_rl=True,
        enable_backtesting=True
    )
    
    # Run agent
    agent.run()


if __name__ == "__main__":
    main()
