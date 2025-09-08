"""
Trading API module for Recall competition
Handles communication with the Recall API for trade execution
"""

import os
import time
import requests
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from .token_mapping import validate_trade_request, get_trade_payload

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class RecallTradingAPI:
    """
    API client for Recall competition trading
    """
    
    def __init__(self):
        self.api_key = os.getenv('RECALL_API_KEY')
        self.base_url = os.getenv('RECALL_API_URL', 'https://api.sandbox.competitions.recall.network')
        
        if not self.api_key:
            raise ValueError("RECALL_API_KEY not found in environment variables")
        
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'User-Agent': 'Recall-Trading-Agent/1.0'
        }
        
        logger.info(f"Initialized Recall API client with base URL: {self.base_url}")
    
    def place_trade(self, base: str, quote: str, side: str, amount: float, slippage: float = 0.005, reason: str = "AI Trading Signal", min_amount: float = 75.0, max_amount: float = 500.0) -> Optional[Dict[str, Any]]:
        """
        Place a trade order through the Recall API with balance checking and trade limits
        
        Args:
            base: Base currency (e.g., 'USDC')
            quote: Quote currency (e.g., 'ETH' -> will be converted to 'WETH')
            side: 'buy' or 'sell'
            amount: Amount to trade
            slippage: Maximum acceptable slippage (default 0.5%)
            min_amount: Minimum trade amount (default 75 USDC)
            max_amount: Maximum trade amount (default 500 USDC)
            
        Returns:
            Dict containing trade result or None if failed
        """
        try:
            import json
            
            # Convert ETH/BTC to WETH/WBTC for mapping
            quote_mapped = quote
            if quote.upper() == "ETH":
                quote_mapped = "WETH"
            elif quote.upper() == "BTC":
                quote_mapped = "WBTC"
            
            # Apply trade limits (only for USDC base trades)
            original_amount = amount
            if base.upper() == "USDC":
                # For USDC trades, apply amount limits directly
                if amount < min_amount:
                    logger.warning(f"Trade amount {amount} USDC below minimum {min_amount} USDC, skipping trade")
                    return {
                        'success': False,
                        'error': f"Trade amount {amount} USDC below minimum {min_amount} USDC",
                        'status_code': 400,
                        'skipped': True
                    }
                elif amount > max_amount:
                    logger.warning(f"Trade amount {amount} USDC above maximum {max_amount} USDC, reducing to {max_amount} USDC")
                    amount = max_amount
            else:
                # For token trades, we can't apply USDC limits directly to token amounts
                # The API will handle the conversion and apply limits based on USDC value
                logger.info(f"Selling {amount} {base} - USDC value will be calculated by API")
            
            # Get current balances before trading
            logger.info("Checking current balances...")
            balances = self.get_balances()
            
            if balances:
                logger.info(f"Current balances: {json.dumps(balances, indent=2)}")
                
                # Extract available balance for the base token
                available_balance = None
                if isinstance(balances, dict):
                    # Try different possible balance structures
                    if 'balances' in balances:
                        balance_data = balances['balances']
                    elif 'data' in balances:
                        balance_data = balances['data']
                    else:
                        balance_data = balances
                    
                    # Look for USDC balance
                    if isinstance(balance_data, dict):
                        for key, value in balance_data.items():
                            if 'USDC' in str(key).upper() or 'usdc' in str(key).lower():
                                if isinstance(value, (int, float)):
                                    available_balance = float(value)
                                    break
                                elif isinstance(value, dict) and 'balance' in value:
                                    available_balance = float(value['balance'])
                                    break
                
                # Adjust amount if insufficient balance (only for USDC base trades)
                if base.upper() == "USDC" and available_balance is not None and amount > available_balance:
                    original_amount = amount
                    amount = available_balance * 0.9  # Use 90% of available balance
                    
                    # Ensure adjusted amount respects trade limits
                    if amount < min_amount:
                        logger.warning(f"Adjusted amount {amount} USDC below minimum {min_amount} USDC, skipping trade")
                        return {
                            'success': False,
                            'error': f"Adjusted amount {amount} USDC below minimum {min_amount} USDC",
                            'status_code': 400,
                            'skipped': True
                        }
                    
                    logger.warning(f"Adjusting trade size to avoid insufficient balance")
                    logger.warning(f"   Original amount: {original_amount} USDC")
                    logger.warning(f"   Available balance: {available_balance} USDC")
                    logger.warning(f"   Adjusted amount: {amount} USDC")
                elif base.upper() == "USDC" and available_balance is not None:
                    logger.info(f"Sufficient balance: {available_balance} USDC >= {amount} USDC")
                elif base.upper() != "USDC":
                    logger.info(f"Selling {amount} {base} - balance check not applicable for token sales")
                else:
                    logger.warning(f"Could not determine available balance, proceeding with original amount: {amount} USDC")
            else:
                if base.upper() == "USDC":
                    logger.warning(f"Could not retrieve balances, proceeding with original amount: {amount} USDC")
                else:
                    logger.info(f"Proceeding with token sale: {amount} {base}")
            
            # Get trade payload from token mapping
            trade_payload = get_trade_payload(base, quote_mapped, side, amount)
            if not trade_payload:
                logger.warning(f"WARNING: Token {base}-{quote_mapped} not supported, skipping trade")
                return {
                    'success': False,
                    'error': f"Token {base}-{quote_mapped} not supported",
                    'status_code': 400,
                    'skipped': True
                }
            
            logger.info(f"Placing trade: {side} {amount} {base} for {quote_mapped}")
            
            # Print the payload clearly before sending
            logger.info("=" * 60)
            logger.info("PAYLOAD BEING SENT:")
            logger.info(f"JSON: {json.dumps(trade_payload, indent=2)}")
            logger.info("=" * 60)
            
            # Make API request
            response = requests.post(
                f"{self.base_url}/api/trade/execute",
                json=trade_payload,
                headers=self.headers,
                timeout=30
            )
            
            # Print the original JSON response
            logger.info("=" * 60)
            logger.info("API RESPONSE RECEIVED:")
            logger.info(f"Status Code: {response.status_code}")
            logger.info(f"Response Text: {response.text}")
            try:
                response_json = response.json()
                logger.info(f"Response JSON: {json.dumps(response_json, indent=2)}")
            except:
                logger.info("Response is not valid JSON")
            logger.info("=" * 60)
            
            # Handle response
            if response.status_code == 200:
                result = response.json()
                result['success'] = True
                logger.info(f"SUCCESS: Trade successful: {result}")
                return result
            else:
                error_msg = f"API request failed with status {response.status_code}: {response.text}"
                logger.error(f"ERROR: {error_msg}")
                logger.error(f"Trade failed: {base}-{quote_mapped} {side} {amount} - {error_msg}")
                return {
                    'success': False,
                    'error': error_msg,
                    'status_code': response.status_code,
                    'trade_details': {
                        'base': base,
                        'quote': quote_mapped,
                        'side': side,
                        'amount': amount,
                        'payload': trade_payload
                    }
                }
                
        except requests.exceptions.Timeout:
            error_msg = "API request timed out"
            logger.error(f"ERROR: {error_msg}")
            return {'success': False, 'error': error_msg}
            
        except requests.exceptions.ConnectionError:
            error_msg = "Failed to connect to API"
            logger.error(f"ERROR: {error_msg}")
            return {'success': False, 'error': error_msg}
            
        except requests.exceptions.RequestException as e:
            error_msg = f"Request error: {str(e)}"
            logger.error(f"ERROR: {error_msg}")
            return {'success': False, 'error': error_msg}
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(f"ERROR: {error_msg}")
            return {'success': False, 'error': error_msg}
    
    def get_balances(self) -> Optional[Dict[str, Any]]:
        """
        Get current account balances by chain
        
        Returns:
            Dict containing account balances by chain or None if failed
        """
        try:
            # Try different possible endpoints for balance
            endpoints = [
                '/api/balances',
                '/api/account/balances', 
                '/api/wallet/balances',
                '/api/account/balance'
            ]
            
            for endpoint in endpoints:
                try:
                    response = requests.get(
                        f"{self.base_url}{endpoint}",
                        headers=self.headers,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        logger.info(f"Balances retrieved from {endpoint}: {result}")
                        return result
                    else:
                        logger.debug(f"{endpoint}: {response.status_code} - {response.text[:100]}")
                        
                except Exception as e:
                    logger.debug(f"{endpoint}: {str(e)}")
                    continue
            
            logger.warning("No balance endpoint available")
            return None
                
        except Exception as e:
            logger.error(f"Error getting balances: {str(e)}")
            return None

    def get_account_balance(self) -> Optional[Dict[str, Any]]:
        """
        Get current account balance (legacy method)
        
        Returns:
            Dict containing account balances or None if failed
        """
        return self.get_balances()
    
    def get_trade_history(self, limit: int = 10) -> Optional[Dict[str, Any]]:
        """
        Get recent trade history
        
        Args:
            limit: Number of recent trades to retrieve
            
        Returns:
            Dict containing trade history or None if failed
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/trade/history",
                headers=self.headers,
                params={'limit': limit},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"Trade history retrieved: {len(result.get('trades', []))} trades")
                return result
            else:
                logger.error(f"Failed to get trade history: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting trade history: {str(e)}")
            return None


# Global API instance
_api_instance = None


def get_api_instance() -> RecallTradingAPI:
    """Get or create global API instance"""
    global _api_instance
    if _api_instance is None:
        _api_instance = RecallTradingAPI()
    return _api_instance


def place_trade(base: str, quote: str, side: str, amount: float, slippage: float = 0.005, reason: str = "AI Trading Signal", min_amount: float = 75.0, max_amount: float = 500.0) -> Optional[Dict[str, Any]]:
    """
    Convenience function to place a trade with trade limits
    
    Args:
        base: Base currency (e.g., 'USDC')
        quote: Quote currency (e.g., 'WETH')
        side: 'buy' or 'sell'
        amount: Amount to trade
        slippage: Maximum acceptable slippage (default 0.5%)
        min_amount: Minimum trade amount (default 75 USDC)
        max_amount: Maximum trade amount (default 500 USDC)
        
    Returns:
        Dict containing trade result or None if failed
    """
    api = get_api_instance()
    return api.place_trade(base, quote, side, amount, slippage, reason, min_amount, max_amount)


def get_balances() -> Optional[Dict[str, Any]]:
    """Convenience function to get account balances by chain"""
    api = get_api_instance()
    return api.get_balances()

def get_account_balance() -> Optional[Dict[str, Any]]:
    """Convenience function to get account balance (legacy)"""
    api = get_api_instance()
    return api.get_account_balance()


def get_trade_history(limit: int = 10) -> Optional[Dict[str, Any]]:
    """Convenience function to get trade history"""
    api = get_api_instance()
    return api.get_trade_history(limit)


if __name__ == "__main__":
    # Test the API
    import time
    
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Recall Trading API...")
    
    # Test trade execution
    result = place_trade("USDC", "WETH", "buy", 10.0, 0.005)
    print(f"Trade result: {result}")
    
    # Test balance retrieval
    balance = get_account_balance()
    print(f"Account balance: {balance}")
    
    # Test trade history
    history = get_trade_history(5)
    print(f"Trade history: {history}")
