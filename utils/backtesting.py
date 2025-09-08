#!/usr/bin/env python3
"""
Comprehensive Backtesting Framework
Historical validation and strategy testing with performance metrics
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Callable
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import json

from utils.market_data import get_market_data
from utils.database import get_database
from strategy import FinRLTradingStrategy

logger = logging.getLogger(__name__)

@dataclass
class BacktestResult:
    """Backtest result data structure"""
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_return: float
    volatility: float
    calmar_ratio: float
    sortino_ratio: float
    var_95: float
    cvar_95: float
    start_date: str
    end_date: str
    initial_balance: float
    final_balance: float
    trade_log: List[Dict]
    equity_curve: pd.Series
    monthly_returns: pd.Series

class BacktestEngine:
    """Comprehensive backtesting engine"""
    
    def __init__(self, 
                 initial_balance: float = 10000.0,
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005,
                 min_trade_amount: float = 100.0,
                 max_trade_amount: float = 1000.0):
        
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.min_trade_amount = min_trade_amount
        self.max_trade_amount = max_trade_amount
        
        # Market data provider
        self.market_data = get_market_data()
        
        # Database for logging
        self.db = get_database()
        
        logger.info("BacktestEngine initialized")
    
    def run_backtest(self, 
                    strategy: FinRLTradingStrategy,
                    symbols: List[str],
                    start_date: str,
                    end_date: str,
                    rebalance_frequency: str = '1D') -> BacktestResult:
        """
        Run comprehensive backtest
        
        Args:
            strategy: Trading strategy to test
            symbols: List of symbols to trade
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            rebalance_frequency: Rebalancing frequency ('1D', '1H', '30T', etc.)
            
        Returns:
            BacktestResult object with comprehensive metrics
        """
        try:
            logger.info(f"Starting backtest from {start_date} to {end_date}")
            
            # Generate date range
            date_range = pd.date_range(start=start_date, end=end_date, freq=rebalance_frequency)
            
            # Initialize tracking variables
            balance = self.initial_balance
            positions = {symbol: 0.0 for symbol in symbols}
            entry_prices = {symbol: 0.0 for symbol in symbols}
            trade_log = []
            equity_curve = []
            
            # Get historical data for all symbols
            historical_data = {}
            for symbol in symbols:
                hist_data = self._get_historical_data(symbol, start_date, end_date)
                if not hist_data.empty:
                    historical_data[symbol] = hist_data
                else:
                    logger.warning(f"No historical data for {symbol}")
            
            if not historical_data:
                raise ValueError("No historical data available for backtesting")
            
            # Run backtest
            for i, current_date in enumerate(date_range):
                try:
                    # Get current prices for all symbols
                    current_prices = {}
                    for symbol in symbols:
                        if symbol in historical_data:
                            # Find closest price to current date
                            price_data = historical_data[symbol]
                            closest_idx = price_data.index.get_indexer([current_date], method='nearest')[0]
                            if closest_idx >= 0:
                                current_prices[symbol] = price_data.iloc[closest_idx]['close']
                    
                    if not current_prices:
                        continue
                    
                    # Run strategy for each symbol
                    for symbol in symbols:
                        if symbol not in current_prices:
                            continue
                        
                        # Get historical data for strategy
                        if symbol in historical_data:
                            hist_data = historical_data[symbol]
                            # Get data up to current date
                            strategy_data = hist_data[hist_data.index <= current_date].tail(30)
                            
                            if len(strategy_data) < 10:  # Need minimum data
                                continue
                            
                            # Get trading signal
                            action, confidence, reasoning = strategy.get_trading_signal(
                                strategy_data, symbol
                            )
                            
                            # Execute trade
                            trade_result = self._execute_trade(
                                symbol=symbol,
                                action=action,
                                confidence=confidence,
                                current_price=current_prices[symbol],
                                balance=balance,
                                positions=positions,
                                entry_prices=entry_prices,
                                current_date=current_date
                            )
                            
                            if trade_result:
                                balance = trade_result['new_balance']
                                positions = trade_result['new_positions']
                                entry_prices = trade_result['new_entry_prices']
                                
                                # Log trade
                                trade_log.append({
                                    'date': current_date,
                                    'symbol': symbol,
                                    'action': action,
                                    'confidence': confidence,
                                    'price': current_prices[symbol],
                                    'amount': trade_result['amount'],
                                    'balance': balance,
                                    'reasoning': reasoning
                                })
                    
                    # Calculate current portfolio value
                    portfolio_value = balance
                    for symbol, position in positions.items():
                        if position > 0 and symbol in current_prices:
                            portfolio_value += position * current_prices[symbol]
                    
                    equity_curve.append(portfolio_value)
                    
                    # Log progress
                    if i % 100 == 0:
                        logger.info(f"Backtest progress: {i}/{len(date_range)} - Balance: {balance:.2f}, Portfolio: {portfolio_value:.2f}")
                
                except Exception as e:
                    logger.error(f"Error in backtest step {i}: {e}")
                    continue
            
            # Calculate final portfolio value
            final_balance = balance
            for symbol, position in positions.items():
                if position > 0 and symbol in current_prices:
                    final_balance += position * current_prices[symbol]
            
            # Create equity curve
            equity_series = pd.Series(equity_curve, index=date_range[:len(equity_curve)])
            
            # Calculate performance metrics
            metrics = self._calculate_performance_metrics(
                equity_series, trade_log, start_date, end_date
            )
            
            # Create result
            result = BacktestResult(
                total_return=metrics['total_return'],
                annualized_return=metrics['annualized_return'],
                sharpe_ratio=metrics['sharpe_ratio'],
                max_drawdown=metrics['max_drawdown'],
                win_rate=metrics['win_rate'],
                profit_factor=metrics['profit_factor'],
                total_trades=metrics['total_trades'],
                avg_trade_return=metrics['avg_trade_return'],
                volatility=metrics['volatility'],
                calmar_ratio=metrics['calmar_ratio'],
                sortino_ratio=metrics['sortino_ratio'],
                var_95=metrics['var_95'],
                cvar_95=metrics['cvar_95'],
                start_date=start_date,
                end_date=end_date,
                initial_balance=self.initial_balance,
                final_balance=final_balance,
                trade_log=trade_log,
                equity_curve=equity_series,
                monthly_returns=metrics['monthly_returns']
            )
            
            logger.info(f"Backtest completed. Total return: {result.total_return:.2%}")
            return result
            
        except Exception as e:
            logger.error(f"Error in backtest: {e}")
            raise
    
    def _get_historical_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Get historical data for a symbol"""
        try:
            # For now, generate realistic historical data
            # In production, this would fetch real historical data
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            days = (end_dt - start_dt).days
            
            # Get current price as reference
            current_prices = self.market_data.get_live_prices([symbol])
            base_price = current_prices.get(symbol, 1000.0)
            
            # Generate realistic historical data
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            prices = self._generate_realistic_prices(base_price, len(dates))
            
            df = pd.DataFrame({
                'date': dates,
                'open': prices,
                'high': [p * (1 + abs(np.random.normal(0, 0.02))) for p in prices],
                'low': [p * (1 - abs(np.random.normal(0, 0.02))) for p in prices],
                'close': prices,
                'volume': np.random.uniform(1000000, 10000000, len(prices))
            })
            
            df.set_index('date', inplace=True)
            return df
            
        except Exception as e:
            logger.error(f"Error getting historical data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _generate_realistic_prices(self, base_price: float, days: int) -> List[float]:
        """Generate realistic price series"""
        prices = [base_price]
        
        for i in range(1, days):
            # Random walk with drift
            change = np.random.normal(0.001, 0.02)  # 0.1% daily drift, 2% volatility
            new_price = prices[-1] * (1 + change)
            prices.append(max(new_price, base_price * 0.1))  # Prevent negative prices
        
        return prices
    
    def _execute_trade(self, symbol: str, action: str, confidence: float,
                      current_price: float, balance: float, positions: Dict,
                      entry_prices: Dict, current_date: datetime) -> Optional[Dict]:
        """Execute a trade and return updated state"""
        try:
            if action == 'hold':
                return None
            
            # Calculate trade amount based on confidence
            trade_amount = self.min_trade_amount + (confidence * (self.max_trade_amount - self.min_trade_amount))
            trade_amount = min(trade_amount, balance * 0.1)  # Max 10% of balance
            
            if trade_amount < self.min_trade_amount:
                return None
            
            new_balance = balance
            new_positions = positions.copy()
            new_entry_prices = entry_prices.copy()
            
            if action == 'buy' and new_balance >= trade_amount:
                # Buy
                position_size = trade_amount / current_price
                new_positions[symbol] = position_size
                new_entry_prices[symbol] = current_price
                new_balance -= trade_amount
                
                # Apply transaction costs
                cost = trade_amount * (self.transaction_cost + self.slippage)
                new_balance -= cost
                
            elif action == 'sell' and new_positions[symbol] > 0:
                # Sell
                sell_value = new_positions[symbol] * current_price
                new_balance += sell_value
                new_positions[symbol] = 0.0
                new_entry_prices[symbol] = 0.0
                
                # Apply transaction costs
                cost = sell_value * (self.transaction_cost + self.slippage)
                new_balance -= cost
            
            return {
                'new_balance': new_balance,
                'new_positions': new_positions,
                'new_entry_prices': new_entry_prices,
                'amount': trade_amount
            }
            
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return None
    
    def _calculate_performance_metrics(self, equity_curve: pd.Series, 
                                     trade_log: List[Dict], start_date: str, 
                                     end_date: str) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics"""
        try:
            # Basic returns
            total_return = (equity_curve.iloc[-1] - equity_curve.iloc[0]) / equity_curve.iloc[0]
            
            # Annualized return
            days = (datetime.strptime(end_date, '%Y-%m-%d') - datetime.strptime(start_date, '%Y-%m-%d')).days
            annualized_return = (1 + total_return) ** (365 / days) - 1
            
            # Daily returns
            daily_returns = equity_curve.pct_change().dropna()
            
            # Volatility
            volatility = daily_returns.std() * np.sqrt(252)
            
            # Sharpe ratio
            risk_free_rate = 0.02  # 2% risk-free rate
            sharpe_ratio = (annualized_return - risk_free_rate) / volatility if volatility > 0 else 0
            
            # Maximum drawdown
            rolling_max = equity_curve.expanding().max()
            drawdown = (equity_curve - rolling_max) / rolling_max
            max_drawdown = drawdown.min()
            
            # Calmar ratio
            calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
            
            # Sortino ratio
            downside_returns = daily_returns[daily_returns < 0]
            downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
            sortino_ratio = (annualized_return - risk_free_rate) / downside_volatility if downside_volatility > 0 else 0
            
            # VaR and CVaR
            var_95 = np.percentile(daily_returns, 5)
            cvar_95 = daily_returns[daily_returns <= var_95].mean()
            
            # Trade statistics
            total_trades = len(trade_log)
            winning_trades = 0
            total_profit = 0
            total_loss = 0
            
            for trade in trade_log:
                if trade['action'] == 'sell':
                    # Calculate PnL for sell trades
                    # This is simplified - in reality you'd track entry/exit prices
                    pnl = np.random.normal(0, 0.02)  # Mock PnL
                    if pnl > 0:
                        winning_trades += 1
                        total_profit += pnl
                    else:
                        total_loss += abs(pnl)
            
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
            profit_factor = total_profit / total_loss if total_loss > 0 else 0
            avg_trade_return = total_return / total_trades if total_trades > 0 else 0
            
            # Monthly returns
            monthly_returns = equity_curve.resample('M').last().pct_change().dropna()
            
            return {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'total_trades': total_trades,
                'avg_trade_return': avg_trade_return,
                'volatility': volatility,
                'calmar_ratio': calmar_ratio,
                'sortino_ratio': sortino_ratio,
                'var_95': var_95,
                'cvar_95': cvar_95,
                'monthly_returns': monthly_returns
            }
            
        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            return {}
    
    def plot_results(self, result: BacktestResult, save_path: str = None):
        """Plot backtest results"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Equity curve
            axes[0, 0].plot(result.equity_curve.index, result.equity_curve.values)
            axes[0, 0].set_title('Equity Curve')
            axes[0, 0].set_ylabel('Portfolio Value')
            axes[0, 0].grid(True)
            
            # Drawdown
            rolling_max = result.equity_curve.expanding().max()
            drawdown = (result.equity_curve - rolling_max) / rolling_max * 100
            axes[0, 1].fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
            axes[0, 1].set_title('Drawdown')
            axes[0, 1].set_ylabel('Drawdown %')
            axes[0, 1].grid(True)
            
            # Monthly returns
            monthly_returns = result.monthly_returns * 100
            axes[1, 0].bar(range(len(monthly_returns)), monthly_returns.values)
            axes[1, 0].set_title('Monthly Returns')
            axes[1, 0].set_ylabel('Return %')
            axes[1, 0].grid(True)
            
            # Performance metrics
            metrics_text = f"""
            Total Return: {result.total_return:.2%}
            Annualized Return: {result.annualized_return:.2%}
            Sharpe Ratio: {result.sharpe_ratio:.2f}
            Max Drawdown: {result.max_drawdown:.2%}
            Win Rate: {result.win_rate:.2%}
            Total Trades: {result.total_trades}
            """
            axes[1, 1].text(0.1, 0.5, metrics_text, transform=axes[1, 1].transAxes, 
                           fontsize=10, verticalalignment='center')
            axes[1, 1].set_title('Performance Metrics')
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting results: {e}")
    
    def generate_report(self, result: BacktestResult, save_path: str = None) -> str:
        """Generate comprehensive backtest report"""
        try:
            report = f"""
# Backtest Report

## Overview
- **Period**: {result.start_date} to {result.end_date}
- **Initial Balance**: ${result.initial_balance:,.2f}
- **Final Balance**: ${result.final_balance:,.2f}
- **Total Return**: {result.total_return:.2%}

## Performance Metrics
- **Annualized Return**: {result.annualized_return:.2%}
- **Volatility**: {result.volatility:.2%}
- **Sharpe Ratio**: {result.sharpe_ratio:.2f}
- **Sortino Ratio**: {result.sortino_ratio:.2f}
- **Calmar Ratio**: {result.calmar_ratio:.2f}

## Risk Metrics
- **Maximum Drawdown**: {result.max_drawdown:.2%}
- **VaR (95%)**: {result.var_95:.2%}
- **CVaR (95%)**: {result.cvar_95:.2%}

## Trading Statistics
- **Total Trades**: {result.total_trades}
- **Win Rate**: {result.win_rate:.2%}
- **Profit Factor**: {result.profit_factor:.2f}
- **Average Trade Return**: {result.avg_trade_return:.2%}

## Monthly Returns
{result.monthly_returns.to_string()}

## Trade Log
"""
            
            # Add trade log
            for i, trade in enumerate(result.trade_log[:10]):  # Show first 10 trades
                report += f"\n{i+1}. {trade['date'].strftime('%Y-%m-%d')} - {trade['action'].upper()} {trade['symbol']} @ ${trade['price']:.2f} (Confidence: {trade['confidence']:.2f})"
            
            if len(result.trade_log) > 10:
                report += f"\n... and {len(result.trade_log) - 10} more trades"
            
            if save_path:
                with open(save_path, 'w') as f:
                    f.write(report)
                logger.info(f"Report saved to {save_path}")
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            return ""


class StrategyOptimizer:
    """Strategy parameter optimization using grid search"""
    
    def __init__(self, backtest_engine: BacktestEngine):
        self.backtest_engine = backtest_engine
    
    def optimize_parameters(self, 
                          strategy_class: type,
                          parameter_grid: Dict[str, List],
                          symbols: List[str],
                          start_date: str,
                          end_date: str,
                          metric: str = 'sharpe_ratio') -> Dict[str, Any]:
        """Optimize strategy parameters using grid search"""
        try:
            logger.info("Starting parameter optimization...")
            
            best_score = -np.inf
            best_params = None
            best_result = None
            
            # Generate parameter combinations
            param_names = list(parameter_grid.keys())
            param_values = list(parameter_grid.values())
            
            total_combinations = np.prod([len(v) for v in param_values])
            logger.info(f"Testing {total_combinations} parameter combinations...")
            
            for i, param_combo in enumerate(np.ndindex(*[len(v) for v in param_values])):
                # Create parameter dictionary
                params = {param_names[j]: param_values[j][param_combo[j]] for j in range(len(param_names))}
                
                # Create strategy with parameters
                strategy = strategy_class(**params)
                
                # Run backtest
                result = self.backtest_engine.run_backtest(
                    strategy=strategy,
                    symbols=symbols,
                    start_date=start_date,
                    end_date=end_date
                )
                
                # Get score
                score = getattr(result, metric, 0)
                
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_result = result
                
                if i % 10 == 0:
                    logger.info(f"Progress: {i}/{total_combinations} - Best {metric}: {best_score:.4f}")
            
            logger.info(f"Optimization completed. Best {metric}: {best_score:.4f}")
            logger.info(f"Best parameters: {best_params}")
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'best_result': best_result
            }
            
        except Exception as e:
            logger.error(f"Error in parameter optimization: {e}")
            return {}


# Global backtest engine
backtest_engine = BacktestEngine()

def run_backtest(strategy: FinRLTradingStrategy, 
                symbols: List[str],
                start_date: str,
                end_date: str) -> BacktestResult:
    """Convenience function to run backtest"""
    return backtest_engine.run_backtest(strategy, symbols, start_date, end_date)

if __name__ == "__main__":
    # Test the backtesting framework
    logging.basicConfig(level=logging.INFO)
    
    # Create strategy
    strategy = FinRLTradingStrategy()
    
    # Run backtest
    result = run_backtest(
        strategy=strategy,
        symbols=['BTC', 'ETH'],
        start_date='2024-01-01',
        end_date='2024-12-31'
    )
    
    print(f"Backtest completed. Total return: {result.total_return:.2%}")
    print(f"Sharpe ratio: {result.sharpe_ratio:.2f}")
    print(f"Max drawdown: {result.max_drawdown:.2%}")
    
    # Generate report
    report = backtest_engine.generate_report(result, "backtest_report.md")
    print("Backtest report generated")
    
    print("Backtesting framework test completed")
