#!/usr/bin/env python3
"""
Persistent Database System
SQLite-based database for position tracking, trade history, and performance metrics
"""

import sqlite3
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import os

logger = logging.getLogger(__name__)

class TradingDatabase:
    """SQLite database for persistent trading data storage"""
    
    def __init__(self, db_path: str = "trading_data.db"):
        self.db_path = db_path
        self.init_database()
        logger.info(f"TradingDatabase initialized: {db_path}")
    
    def init_database(self):
        """Initialize database tables"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Positions table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS positions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        amount REAL NOT NULL,
                        entry_price REAL NOT NULL,
                        current_price REAL,
                        unrealized_pnl REAL DEFAULT 0,
                        realized_pnl REAL DEFAULT 0,
                        status TEXT DEFAULT 'open',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        closed_at TIMESTAMP,
                        metadata TEXT
                    )
                """)
                
                # Trades table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        transaction_id TEXT UNIQUE,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        amount REAL NOT NULL,
                        price REAL NOT NULL,
                        usdc_value REAL NOT NULL,
                        fees REAL DEFAULT 0,
                        slippage REAL DEFAULT 0,
                        status TEXT DEFAULT 'completed',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        metadata TEXT
                    )
                """)
                
                # Performance metrics table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS performance_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date DATE NOT NULL,
                        total_trades INTEGER DEFAULT 0,
                        successful_trades INTEGER DEFAULT 0,
                        total_volume REAL DEFAULT 0,
                        total_pnl REAL DEFAULT 0,
                        realized_pnl REAL DEFAULT 0,
                        unrealized_pnl REAL DEFAULT 0,
                        max_drawdown REAL DEFAULT 0,
                        sharpe_ratio REAL DEFAULT 0,
                        win_rate REAL DEFAULT 0,
                        avg_trade_size REAL DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Market data cache table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS market_data_cache (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        data_type TEXT NOT NULL,
                        data_json TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        expires_at TIMESTAMP NOT NULL
                    )
                """)
                
                # Strategy parameters table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS strategy_parameters (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        parameter_name TEXT UNIQUE NOT NULL,
                        parameter_value TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Create indexes for better performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_positions_symbol ON positions(symbol)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_created_at ON trades(created_at)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_performance_date ON performance_metrics(date)")
                
                conn.commit()
                logger.info("Database tables initialized successfully")
                
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
            raise
    
    def add_position(self, symbol: str, side: str, amount: float, entry_price: float, 
                    metadata: Optional[Dict] = None) -> int:
        """Add a new position"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                metadata_json = json.dumps(metadata) if metadata else None
                
                cursor.execute("""
                    INSERT INTO positions (symbol, side, amount, entry_price, current_price, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (symbol, side, amount, entry_price, entry_price, metadata_json))
                
                position_id = cursor.lastrowid
                conn.commit()
                
                logger.info(f"Added position {position_id}: {side} {amount} {symbol} at {entry_price}")
                return position_id
                
        except Exception as e:
            logger.error(f"Error adding position: {e}")
            return None
    
    def update_position(self, position_id: int, current_price: float, 
                       unrealized_pnl: float = None) -> bool:
        """Update position with current price and PnL"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                if unrealized_pnl is None:
                    # Calculate unrealized PnL
                    cursor.execute("""
                        SELECT side, amount, entry_price FROM positions WHERE id = ?
                    """, (position_id,))
                    
                    result = cursor.fetchone()
                    if result:
                        side, amount, entry_price = result
                        if side == 'buy':
                            unrealized_pnl = (current_price - entry_price) * amount
                        else:  # sell
                            unrealized_pnl = (entry_price - current_price) * amount
                
                cursor.execute("""
                    UPDATE positions 
                    SET current_price = ?, unrealized_pnl = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (current_price, unrealized_pnl, position_id))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error updating position {position_id}: {e}")
            return False
    
    def close_position(self, position_id: int, close_price: float, 
                      realized_pnl: float = None) -> bool:
        """Close a position"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                if realized_pnl is None:
                    # Calculate realized PnL
                    cursor.execute("""
                        SELECT side, amount, entry_price FROM positions WHERE id = ?
                    """, (position_id,))
                    
                    result = cursor.fetchone()
                    if result:
                        side, amount, entry_price = result
                        if side == 'buy':
                            realized_pnl = (close_price - entry_price) * amount
                        else:  # sell
                            realized_pnl = (entry_price - close_price) * amount
                
                cursor.execute("""
                    UPDATE positions 
                    SET status = 'closed', current_price = ?, realized_pnl = ?, 
                        closed_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (close_price, realized_pnl, position_id))
                
                conn.commit()
                logger.info(f"Closed position {position_id} at {close_price}, PnL: {realized_pnl}")
                return True
                
        except Exception as e:
            logger.error(f"Error closing position {position_id}: {e}")
            return False
    
    def add_trade(self, transaction_id: str, symbol: str, side: str, amount: float,
                 price: float, usdc_value: float, fees: float = 0, slippage: float = 0,
                 metadata: Optional[Dict] = None) -> int:
        """Add a completed trade"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                metadata_json = json.dumps(metadata) if metadata else None
                
                cursor.execute("""
                    INSERT INTO trades (transaction_id, symbol, side, amount, price, 
                                      usdc_value, fees, slippage, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (transaction_id, symbol, side, amount, price, usdc_value, 
                      fees, slippage, metadata_json))
                
                trade_id = cursor.lastrowid
                conn.commit()
                
                logger.info(f"Added trade {trade_id}: {side} {amount} {symbol} at {price}")
                return trade_id
                
        except Exception as e:
            logger.error(f"Error adding trade: {e}")
            return None
    
    def get_open_positions(self) -> List[Dict]:
        """Get all open positions"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT id, symbol, side, amount, entry_price, current_price, 
                           unrealized_pnl, created_at, metadata
                    FROM positions 
                    WHERE status = 'open'
                    ORDER BY created_at DESC
                """)
                
                columns = [desc[0] for desc in cursor.description]
                positions = []
                
                for row in cursor.fetchall():
                    position = dict(zip(columns, row))
                    if position['metadata']:
                        position['metadata'] = json.loads(position['metadata'])
                    positions.append(position)
                
                return positions
                
        except Exception as e:
            logger.error(f"Error getting open positions: {e}")
            return []
    
    def get_trade_history(self, symbol: Optional[str] = None, 
                         days: int = 30) -> List[Dict]:
        """Get trade history"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                query = """
                    SELECT id, transaction_id, symbol, side, amount, price, 
                           usdc_value, fees, slippage, created_at, metadata
                    FROM trades 
                    WHERE created_at >= datetime('now', '-{} days')
                """.format(days)
                
                params = []
                if symbol:
                    query += " AND symbol = ?"
                    params.append(symbol)
                
                query += " ORDER BY created_at DESC"
                
                cursor.execute(query, params)
                
                columns = [desc[0] for desc in cursor.description]
                trades = []
                
                for row in cursor.fetchall():
                    trade = dict(zip(columns, row))
                    if trade['metadata']:
                        trade['metadata'] = json.loads(trade['metadata'])
                    trades.append(trade)
                
                return trades
                
        except Exception as e:
            logger.error(f"Error getting trade history: {e}")
            return []
    
    def update_performance_metrics(self, date: str, metrics: Dict[str, Any]) -> bool:
        """Update daily performance metrics"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Check if record exists
                cursor.execute("SELECT id FROM performance_metrics WHERE date = ?", (date,))
                exists = cursor.fetchone()
                
                if exists:
                    # Update existing record
                    set_clause = ", ".join([f"{k} = ?" for k in metrics.keys()])
                    values = list(metrics.values()) + [date]
                    
                    cursor.execute(f"""
                        UPDATE performance_metrics 
                        SET {set_clause}, updated_at = CURRENT_TIMESTAMP
                        WHERE date = ?
                    """, values)
                else:
                    # Insert new record
                    columns = list(metrics.keys())
                    placeholders = ", ".join(["?" for _ in columns])
                    values = list(metrics.values())
                    
                    cursor.execute(f"""
                        INSERT INTO performance_metrics (date, {", ".join(columns)})
                        VALUES (?, {placeholders})
                    """, [date] + values)
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
            return False
    
    def get_performance_summary(self, days: int = 30) -> Dict[str, Any]:
        """Get performance summary for the last N days"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Get trade statistics
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total_trades,
                        SUM(CASE WHEN side = 'buy' THEN usdc_value ELSE -usdc_value END) as net_pnl,
                        SUM(usdc_value) as total_volume,
                        AVG(usdc_value) as avg_trade_size,
                        COUNT(CASE WHEN side = 'buy' AND usdc_value > 0 THEN 1 END) as successful_trades
                    FROM trades 
                    WHERE created_at >= datetime('now', '-{} days')
                """.format(days))
                
                trade_stats = cursor.fetchone()
                
                # Get position statistics
                cursor.execute("""
                    SELECT 
                        COUNT(*) as open_positions,
                        SUM(unrealized_pnl) as total_unrealized_pnl
                    FROM positions 
                    WHERE status = 'open'
                """)
                
                position_stats = cursor.fetchone()
                
                # Calculate win rate
                total_trades = trade_stats[0] or 0
                successful_trades = trade_stats[4] or 0
                win_rate = (successful_trades / total_trades * 100) if total_trades > 0 else 0
                
                return {
                    'total_trades': total_trades,
                    'successful_trades': successful_trades,
                    'win_rate': win_rate,
                    'net_pnl': trade_stats[1] or 0,
                    'total_volume': trade_stats[2] or 0,
                    'avg_trade_size': trade_stats[3] or 0,
                    'open_positions': position_stats[0] or 0,
                    'total_unrealized_pnl': position_stats[1] or 0
                }
                
        except Exception as e:
            logger.error(f"Error getting performance summary: {e}")
            return {}
    
    def cache_market_data(self, symbol: str, data_type: str, data: Dict, 
                         expires_minutes: int = 5) -> bool:
        """Cache market data with expiration"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                expires_at = datetime.now() + timedelta(minutes=expires_minutes)
                data_json = json.dumps(data)
                
                cursor.execute("""
                    INSERT OR REPLACE INTO market_data_cache 
                    (symbol, data_type, data_json, expires_at)
                    VALUES (?, ?, ?, ?)
                """, (symbol, data_type, data_json, expires_at))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error caching market data: {e}")
            return False
    
    def get_cached_market_data(self, symbol: str, data_type: str) -> Optional[Dict]:
        """Get cached market data if not expired"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT data_json FROM market_data_cache 
                    WHERE symbol = ? AND data_type = ? AND expires_at > datetime('now')
                    ORDER BY created_at DESC LIMIT 1
                """, (symbol, data_type))
                
                result = cursor.fetchone()
                if result:
                    return json.loads(result[0])
                return None
                
        except Exception as e:
            logger.error(f"Error getting cached market data: {e}")
            return None
    
    def cleanup_expired_cache(self) -> int:
        """Remove expired cache entries"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    DELETE FROM market_data_cache 
                    WHERE expires_at < datetime('now')
                """)
                
                deleted_count = cursor.rowcount
                conn.commit()
                
                if deleted_count > 0:
                    logger.info(f"Cleaned up {deleted_count} expired cache entries")
                
                return deleted_count
                
        except Exception as e:
            logger.error(f"Error cleaning up cache: {e}")
            return 0
    
    def export_data(self, table: str, format: str = 'csv') -> str:
        """Export table data to CSV or JSON"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{table}_{timestamp}.{format}"
                
                if format == 'csv':
                    df.to_csv(filename, index=False)
                elif format == 'json':
                    df.to_json(filename, orient='records', indent=2)
                
                logger.info(f"Exported {table} to {filename}")
                return filename
                
        except Exception as e:
            logger.error(f"Error exporting data: {e}")
            return None


# Global database instance
db = TradingDatabase()

def get_database() -> TradingDatabase:
    """Get the global database instance"""
    return db

if __name__ == "__main__":
    # Test the database
    logging.basicConfig(level=logging.INFO)
    
    db = TradingDatabase("test_trading.db")
    
    # Test adding a position
    position_id = db.add_position("BTC-USDC", "buy", 0.001, 50000.0)
    print(f"Added position: {position_id}")
    
    # Test updating position
    db.update_position(position_id, 51000.0)
    print("Updated position")
    
    # Test adding a trade
    trade_id = db.add_trade("tx123", "BTC-USDC", "buy", 0.001, 50000.0, 50.0)
    print(f"Added trade: {trade_id}")
    
    # Test getting open positions
    positions = db.get_open_positions()
    print(f"Open positions: {len(positions)}")
    
    # Test getting trade history
    trades = db.get_trade_history()
    print(f"Trade history: {len(trades)}")
    
    # Test performance summary
    summary = db.get_performance_summary()
    print(f"Performance summary: {summary}")
    
    # Clean up test database
    os.remove("test_trading.db")
    print("Test completed and cleaned up")
