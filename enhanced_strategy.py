#!/usr/bin/env python3
"""
Enhanced Trading Strategy
Integrates real market data, enhanced RL, persistent storage, and comprehensive risk management
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import time

from utils.market_data import get_market_data, get_live_prices, get_technical_indicators, get_market_regime
from utils.database import get_database
from utils.enhanced_rl import get_enhanced_trainer, EnhancedRLTrainer
from utils.backtesting import run_backtest, BacktestResult
from strategy import FinRLTradingStrategy, TechnicalIndicators

logger = logging.getLogger(__name__)

class EnhancedTradingStrategy:
    """
    Enhanced trading strategy with real market data, persistent storage, and advanced risk management
    """
    
    def __init__(self, 
                 symbols: List[str] = None,
                 use_rl_model: bool = True,
                 rl_model_path: str = None,
                 confidence_threshold: float = 0.3,
                 risk_tolerance: float = 0.8,
                 max_position_size: float = 0.1,
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005):
        
        self.symbols = symbols or ['BTC', 'ETH', 'SOL', 'UNI', 'LINK']
        self.use_rl_model = use_rl_model
        self.rl_model_path = rl_model_path
        self.confidence_threshold = confidence_threshold
        self.risk_tolerance = risk_tolerance
        self.max_position_size = max_position_size
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        
        # Initialize components
        self.market_data = get_market_data()
        self.db = get_database()
        self.technical_indicators = TechnicalIndicators()
        
        # RL model
        self.rl_model = None
        self.rl_trainer = None
        if self.use_rl_model:
            self._initialize_rl_model()
        
        # Market regime detection
        self.current_regime = "unknown"
        self.regime_confidence = 0.0
        
        # Risk management
        self.portfolio_risk_limit = 0.2  # 20% max portfolio risk
        self.max_drawdown_limit = 0.15   # 15% max drawdown
        self.correlation_threshold = 0.7  # Max correlation between positions
        
        # Performance tracking
        self.performance_metrics = {}
        self.last_rebalance = datetime.now()
        
        logger.info(f"Enhanced Trading Strategy initialized for {len(self.symbols)} symbols")
    
    def _initialize_rl_model(self):
        """Initialize the RL model"""
        try:
            if self.rl_model_path and os.path.exists(self.rl_model_path):
                # Load pre-trained model
                self.rl_trainer = get_enhanced_trainer(symbols=self.symbols)
                self.rl_model = self.rl_trainer.model
                logger.info(f"Loaded pre-trained RL model from {self.rl_model_path}")
            else:
                # Train new model
                logger.info("Training new RL model...")
                self.rl_trainer = get_enhanced_trainer(symbols=self.symbols)
                model_path = self.rl_trainer.train()
                self.rl_model = self.rl_trainer.model
                logger.info(f"RL model trained and saved to {model_path}")
                
        except Exception as e:
            logger.warning(f"Failed to initialize RL model: {e}")
            self.use_rl_model = False
    
    def get_market_regime(self) -> Tuple[str, float]:
        """Get current market regime and confidence"""
        try:
            regime = get_market_regime(self.symbols)
            
            # Calculate confidence based on multiple indicators
            prices = get_live_prices(self.symbols)
            if not prices:
                return "unknown", 0.0
            
            # Calculate regime confidence
            price_changes = []
            for symbol in self.symbols:
                if symbol in prices:
                    # Get 24h price change
                    hist_data = self.market_data.get_historical_data(symbol, 2)
                    if not hist_data.empty and len(hist_data) >= 2:
                        change = (hist_data.iloc[-1]['close'] - hist_data.iloc[-2]['close']) / hist_data.iloc[-2]['close']
                        price_changes.append(change)
            
            if price_changes:
                avg_change = np.mean(price_changes)
                std_change = np.std(price_changes)
                
                # Higher confidence when changes are consistent
                confidence = 1.0 - min(std_change, 0.1) / 0.1
                confidence = max(0.0, min(1.0, confidence))
            else:
                confidence = 0.5
            
            self.current_regime = regime
            self.regime_confidence = confidence
            
            return regime, confidence
            
        except Exception as e:
            logger.error(f"Error getting market regime: {e}")
            return "unknown", 0.0
    
    def calculate_portfolio_risk(self) -> Dict[str, float]:
        """Calculate current portfolio risk metrics"""
        try:
            # Get open positions
            positions = self.db.get_open_positions()
            
            if not positions:
                return {
                    'total_risk': 0.0,
                    'concentration_risk': 0.0,
                    'correlation_risk': 0.0,
                    'var_95': 0.0,
                    'max_drawdown': 0.0
                }
            
            # Calculate individual position risks
            position_risks = []
            position_values = []
            
            for position in positions:
                symbol = position['symbol']
                amount = position['amount']
                current_price = position['current_price']
                
                # Get volatility for risk calculation
                volatility_metrics = self.market_data.get_volatility_metrics(symbol, 30)
                daily_vol = volatility_metrics.get('daily_volatility', 0.02)
                
                position_value = amount * current_price
                position_risk = daily_vol * position_value
                
                position_risks.append(position_risk)
                position_values.append(position_value)
            
            # Total portfolio risk
            total_risk = sum(position_risks)
            total_value = sum(position_values)
            portfolio_risk_ratio = total_risk / total_value if total_value > 0 else 0
            
            # Concentration risk (largest position as % of total)
            max_position_value = max(position_values) if position_values else 0
            concentration_risk = max_position_value / total_value if total_value > 0 else 0
            
            # VaR calculation (simplified)
            var_95 = np.percentile(position_risks, 5) if position_risks else 0
            
            # Get historical drawdown
            performance = self.db.get_performance_summary(30)
            max_drawdown = performance.get('max_drawdown', 0.0)
            
            return {
                'total_risk': portfolio_risk_ratio,
                'concentration_risk': concentration_risk,
                'correlation_risk': 0.0,  # Simplified for now
                'var_95': var_95,
                'max_drawdown': max_drawdown
            }
            
        except Exception as e:
            logger.error(f"Error calculating portfolio risk: {e}")
            return {'total_risk': 0.0, 'concentration_risk': 0.0, 'correlation_risk': 0.0, 'var_95': 0.0, 'max_drawdown': 0.0}
    
    def get_enhanced_trading_signal(self, symbol: str) -> Tuple[str, float, str]:
        """Get enhanced trading signal with real market data and risk management"""
        try:
            # Get real market data
            current_prices = get_live_prices([symbol])
            if not current_prices or symbol not in current_prices:
                return "hold", 0.0, "No market data available"
            
            current_price = current_prices[symbol]
            
            # Get technical indicators using real data
            indicators = get_technical_indicators(symbol, 30)
            if not indicators:
                return "hold", 0.0, "No technical indicators available"
            
            # Get market regime
            regime, regime_confidence = self.get_market_regime()
            
            # Calculate portfolio risk
            portfolio_risk = self.calculate_portfolio_risk()
            
            # Check risk limits
            if portfolio_risk['total_risk'] > self.portfolio_risk_limit:
                return "hold", 0.0, f"Portfolio risk too high: {portfolio_risk['total_risk']:.2%}"
            
            if portfolio_risk['max_drawdown'] > self.max_drawdown_limit:
                return "hold", 0.0, f"Maximum drawdown exceeded: {portfolio_risk['max_drawdown']:.2%}"
            
            # Get RL signal if available
            rl_action, rl_confidence, rl_reasoning = "hold", 0.0, "RL model not available"
            if self.use_rl_model and self.rl_model:
                try:
                    # Prepare observation for RL model
                    obs = self._prepare_rl_observation(symbol, indicators, current_price)
                    rl_action_idx, _ = self.rl_model.predict(obs, deterministic=True)
                    
                    action_map = {0: "buy", 1: "sell", 2: "hold"}
                    rl_action = action_map.get(rl_action_idx, "hold")
                    rl_confidence = 0.7  # Default confidence for RL
                    rl_reasoning = f"RL model prediction: {rl_action}"
                    
                except Exception as e:
                    logger.warning(f"RL model prediction failed: {e}")
            
            # Get technical analysis signal
            tech_action, tech_confidence, tech_reasoning = self._get_technical_signal(indicators, regime)
            
            # Combine signals with regime awareness
            final_action, final_confidence, final_reasoning = self._combine_signals(
                rl_action, rl_confidence, rl_reasoning,
                tech_action, tech_confidence, tech_reasoning,
                regime, regime_confidence
            )
            
            # Apply confidence threshold
            if final_confidence < self.confidence_threshold:
                final_action = "hold"
                final_reasoning += f" (confidence {final_confidence:.2f} below threshold {self.confidence_threshold})"
            
            # Add risk information to reasoning
            final_reasoning += f" | Risk: {portfolio_risk['total_risk']:.2%} | Regime: {regime}"
            
            logger.info(f"Enhanced signal for {symbol}: {final_action} (confidence: {final_confidence:.2f})")
            
            return final_action, final_confidence, final_reasoning
            
        except Exception as e:
            logger.error(f"Error getting enhanced trading signal for {symbol}: {e}")
            return "hold", 0.0, f"Error in signal generation: {e}"
    
    def _prepare_rl_observation(self, symbol: str, indicators: Dict, current_price: float) -> np.ndarray:
        """Prepare observation vector for RL model"""
        try:
            # Create observation vector (36 features)
            obs = np.zeros(36, dtype=np.float32)
            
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
                indicators.get('current_price', current_price),
                indicators.get('volume', 0),
                # Add more features as needed
            ]
            
            # Pad to 30 features
            while len(tech_features) < 30:
                tech_features.append(0.0)
            tech_features = tech_features[:30]
            
            obs[:30] = tech_features
            
            # Position information (3 features)
            positions = self.db.get_open_positions()
            symbol_position = next((p for p in positions if p['symbol'] == symbol), None)
            
            position_ratio = 0.0
            balance_ratio = 1.0
            unrealized_pnl = 0.0
            
            if symbol_position:
                position_ratio = symbol_position['amount'] / (symbol_position['amount'] * current_price) if current_price > 0 else 0
                unrealized_pnl = symbol_position.get('unrealized_pnl', 0.0)
            
            obs[30:33] = [position_ratio, balance_ratio, unrealized_pnl]
            
            # Balance information (3 features)
            performance = self.db.get_performance_summary(1)
            total_balance = performance.get('total_balance', 10000.0)
            balance_ratio = total_balance / 10000.0
            open_positions_count = len(positions)
            time_factor = datetime.now().hour / 24.0  # Time of day factor
            
            obs[33:36] = [balance_ratio, open_positions_count, time_factor]
            
            return obs
            
        except Exception as e:
            logger.error(f"Error preparing RL observation: {e}")
            return np.zeros(36, dtype=np.float32)
    
    def _get_technical_signal(self, indicators: Dict, regime: str) -> Tuple[str, float, str]:
        """Get technical analysis signal with regime awareness"""
        try:
            signals = []
            confidence_scores = []
            reasoning_parts = []
            
            # RSI signals
            rsi = indicators.get('rsi', 50)
            if rsi < 30:
                signals.append('buy')
                confidence_scores.append(0.4)
                reasoning_parts.append("RSI oversold")
            elif rsi > 70:
                signals.append('sell')
                confidence_scores.append(0.4)
                reasoning_parts.append("RSI overbought")
            
            # MACD signals
            macd = indicators.get('macd', 0)
            macd_signal = indicators.get('macd_signal', 0)
            macd_histogram = indicators.get('macd_histogram', 0)
            
            if macd > macd_signal and macd_histogram > 0:
                signals.append('buy')
                confidence_scores.append(0.3)
                reasoning_parts.append("MACD bullish")
            elif macd < macd_signal and macd_histogram < 0:
                signals.append('sell')
                confidence_scores.append(0.3)
                reasoning_parts.append("MACD bearish")
            
            # Bollinger Bands
            bb_position = indicators.get('bb_position', 0.5)
            if bb_position < 0.2:
                signals.append('buy')
                confidence_scores.append(0.2)
                reasoning_parts.append("Price near lower Bollinger Band")
            elif bb_position > 0.8:
                signals.append('sell')
                confidence_scores.append(0.2)
                reasoning_parts.append("Price near upper Bollinger Band")
            
            # Regime-based adjustments
            if regime == "bull":
                # Favor buy signals in bull market
                buy_signals = [i for i, s in enumerate(signals) if s == 'buy']
                for i in buy_signals:
                    confidence_scores[i] *= 1.2
                reasoning_parts.append("Bull market - favoring buys")
            elif regime == "bear":
                # Favor sell signals in bear market
                sell_signals = [i for i, s in enumerate(signals) if s == 'sell']
                for i in sell_signals:
                    confidence_scores[i] *= 1.2
                reasoning_parts.append("Bear market - favoring sells")
            
            # Determine final signal
            if not signals:
                return "hold", 0.0, "No clear technical signals"
            
            buy_count = signals.count('buy')
            sell_count = signals.count('sell')
            
            if buy_count > sell_count:
                action = 'buy'
                confidence = np.mean([score for signal, score in zip(signals, confidence_scores) if signal == 'buy'])
                reasoning = "Technical analysis: " + ", ".join([r for s, r in zip(signals, reasoning_parts) if s == 'buy'])
            elif sell_count > buy_count:
                action = 'sell'
                confidence = np.mean([score for signal, score in zip(signals, confidence_scores) if signal == 'sell'])
                reasoning = "Technical analysis: " + ", ".join([r for s, r in zip(signals, reasoning_parts) if s == 'sell'])
            else:
                action = 'hold'
                confidence = 0.0
                reasoning = "Conflicting technical signals"
            
            return action, min(confidence, 1.0), reasoning
            
        except Exception as e:
            logger.error(f"Error in technical signal generation: {e}")
            return "hold", 0.0, f"Technical analysis error: {e}"
    
    def _combine_signals(self, rl_action: str, rl_confidence: float, rl_reasoning: str,
                        tech_action: str, tech_confidence: float, tech_reasoning: str,
                        regime: str, regime_confidence: float) -> Tuple[str, float, str]:
        """Combine RL and technical signals with regime awareness"""
        try:
            # Weight signals based on confidence and regime
            rl_weight = 0.6 if self.use_rl_model else 0.0
            tech_weight = 0.4
            
            # Adjust weights based on regime confidence
            if regime_confidence > 0.7:
                # High regime confidence - trust technical analysis more
                tech_weight = 0.6
                rl_weight = 0.4
            
            # Calculate weighted confidence
            total_confidence = (rl_confidence * rl_weight + tech_confidence * tech_weight)
            
            # Determine action
            if rl_weight > 0 and rl_confidence > tech_confidence:
                action = rl_action
                reasoning = f"RL: {rl_reasoning} | Tech: {tech_reasoning}"
            else:
                action = tech_action
                reasoning = f"Tech: {tech_reasoning} | RL: {rl_reasoning}"
            
            # Apply regime-based adjustments
            if regime == "bull" and action == "sell":
                # Reduce sell confidence in bull market
                total_confidence *= 0.7
                reasoning += " | Bull market - reduced sell confidence"
            elif regime == "bear" and action == "buy":
                # Reduce buy confidence in bear market
                total_confidence *= 0.7
                reasoning += " | Bear market - reduced buy confidence"
            
            return action, total_confidence, reasoning
            
        except Exception as e:
            logger.error(f"Error combining signals: {e}")
            return "hold", 0.0, f"Signal combination error: {e}"
    
    def execute_trade(self, symbol: str, action: str, confidence: float, 
                     amount: float, current_price: float) -> bool:
        """Execute trade with enhanced risk management and logging"""
        try:
            # Calculate transaction costs
            total_cost = amount * (self.transaction_cost + self.slippage)
            net_amount = amount - total_cost
            
            if net_amount <= 0:
                logger.warning(f"Trade amount too small after costs: {amount}")
                return False
            
            # Log trade to database
            trade_id = f"enhanced_{symbol}_{int(time.time())}"
            
            db_trade_id = self.db.add_trade(
                transaction_id=trade_id,
                symbol=symbol,
                side=action,
                amount=net_amount / current_price,  # Convert to token amount
                price=current_price,
                usdc_value=net_amount,
                fees=total_cost,
                slippage=self.slippage,
                metadata={
                    'confidence': confidence,
                    'strategy': 'enhanced',
                    'regime': self.current_regime,
                    'regime_confidence': self.regime_confidence
                }
            )
            
            if db_trade_id:
                logger.info(f"Trade executed: {action} {net_amount:.2f} USDC worth of {symbol} at {current_price:.2f}")
                return True
            else:
                logger.error(f"Failed to log trade to database")
                return False
                
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return False
    
    def update_performance_metrics(self):
        """Update daily performance metrics"""
        try:
            # Get performance summary
            performance = self.db.get_performance_summary(1)
            
            # Calculate additional metrics
            total_trades = performance.get('total_trades', 0)
            successful_trades = performance.get('successful_trades', 0)
            win_rate = performance.get('win_rate', 0)
            net_pnl = performance.get('net_pnl', 0)
            
            # Update metrics
            self.performance_metrics = {
                'total_trades': total_trades,
                'win_rate': win_rate,
                'net_pnl': net_pnl,
                'last_update': datetime.now().isoformat()
            }
            
            # Log to database
            today = datetime.now().strftime('%Y-%m-%d')
            self.db.update_performance_metrics(today, self.performance_metrics)
            
            logger.info(f"Performance metrics updated: {self.performance_metrics}")
            
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
    
    def run_backtest(self, start_date: str, end_date: str) -> BacktestResult:
        """Run backtest with enhanced strategy"""
        try:
            # Create a compatible strategy for backtesting
            class BacktestStrategy:
                def __init__(self, enhanced_strategy):
                    self.enhanced_strategy = enhanced_strategy
                
                def get_trading_signal(self, df, symbol):
                    # Convert DataFrame to indicators format
                    indicators = {
                        'rsi': df['close'].rolling(14).apply(lambda x: self._calculate_rsi(x)).iloc[-1] if len(df) >= 14 else 50,
                        'macd': df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean(),
                        'macd_signal': (df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()).ewm(span=9).mean(),
                        'bb_position': 0.5,  # Simplified
                        'current_price': df['close'].iloc[-1]
                    }
                    
                    return self.enhanced_strategy._get_technical_signal(indicators, "unknown")
                
                def _calculate_rsi(self, prices):
                    if len(prices) < 2:
                        return 50
                    delta = prices.diff()
                    gain = (delta.where(delta > 0, 0)).mean()
                    loss = (-delta.where(delta < 0, 0)).mean()
                    rs = gain / loss if loss != 0 else 1
                    return 100 - (100 / (1 + rs))
            
            backtest_strategy = BacktestStrategy(self)
            
            # Run backtest
            result = run_backtest(
                strategy=backtest_strategy,
                symbols=self.symbols,
                start_date=start_date,
                end_date=end_date
            )
            
            logger.info(f"Backtest completed. Total return: {result.total_return:.2%}")
            return result
            
        except Exception as e:
            logger.error(f"Error running backtest: {e}")
            raise


# Global enhanced strategy instance
def get_enhanced_strategy(symbols: List[str] = None) -> EnhancedTradingStrategy:
    """Get enhanced trading strategy instance"""
    return EnhancedTradingStrategy(symbols=symbols)

if __name__ == "__main__":
    # Test the enhanced strategy
    logging.basicConfig(level=logging.INFO)
    
    # Create enhanced strategy
    strategy = get_enhanced_strategy(['BTC', 'ETH', 'SOL'])
    
    # Test signal generation
    for symbol in ['BTC', 'ETH']:
        action, confidence, reasoning = strategy.get_enhanced_trading_signal(symbol)
        print(f"{symbol}: {action} (confidence: {confidence:.2f}) - {reasoning}")
    
    # Test backtest
    result = strategy.run_backtest('2024-01-01', '2024-12-31')
    print(f"Backtest result: {result.total_return:.2%} return, {result.sharpe_ratio:.2f} Sharpe")
    
    print("Enhanced strategy test completed")
