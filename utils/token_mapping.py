"""
Token Mapping Configuration for Recall API
Maps trading symbols to their contract addresses and API identifiers
"""

from typing import Dict, Optional, Set, Tuple

# Token mapping for Recall API
# Format: {chain: {symbol: contract_address}}
TOKEN_MAPPING = {
    "ethereum": {
        "USDC": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "WETH": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
        "WBTC": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
    },
    "solana": {
        "USDC": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
        "SOL": "So1111111111111111111111111111111111111112",
        "UNI": "DE1ftuApPfQN7T61xVTMx8zfo5hdsr6YjRjSo1y5D8EW",
        "LINK": "9yctuQ3X9gH5MZxD9koWWXjtaUkhgk1KmpoA1r9ZWbGu",
    }
}

# Supported trading pairs with chain mapping
SUPPORTED_PAIRS = {
    # Buying pairs (USDC -> other tokens)
    "USDC-WETH": {"base": "USDC", "quote": "WETH", "chain": "ethereum", "supported": True},
    "USDC-WBTC": {"base": "USDC", "quote": "WBTC", "chain": "ethereum", "supported": True},
    "USDC-SOL": {"base": "USDC", "quote": "SOL", "chain": "solana", "supported": True},
    "USDC-UNI": {"base": "USDC", "quote": "UNI", "chain": "solana", "supported": True},
    "USDC-LINK": {"base": "USDC", "quote": "LINK", "chain": "solana", "supported": True},
    
    # Selling pairs (other tokens -> USDC)
    "WETH-USDC": {"base": "WETH", "quote": "USDC", "chain": "ethereum", "supported": True},
    "WBTC-USDC": {"base": "WBTC", "quote": "USDC", "chain": "ethereum", "supported": True},
    "SOL-USDC": {"base": "SOL", "quote": "USDC", "chain": "solana", "supported": True},
    "UNI-USDC": {"base": "UNI", "quote": "USDC", "chain": "solana", "supported": True},
    "LINK-USDC": {"base": "LINK", "quote": "USDC", "chain": "solana", "supported": True},
}

def get_token_address(symbol: str, chain: str) -> Optional[str]:
    """
    Get contract address for token on specific chain
    
    Args:
        symbol: Token symbol
        chain: Chain name ('ethereum' or 'solana')
        
    Returns:
        Contract address or None if not found
    """
    return TOKEN_MAPPING.get(chain, {}).get(symbol.upper())

def get_chain_for_pair(base: str, quote: str) -> Optional[str]:
    """
    Get chain for trading pair
    
    Args:
        base: Base token symbol
        quote: Quote token symbol
        
    Returns:
        Chain name or None if pair not supported
    """
    pair_key = f"{base.upper()}-{quote.upper()}"
    return SUPPORTED_PAIRS.get(pair_key, {}).get("chain")

def is_pair_supported(base: str, quote: str) -> bool:
    """
    Check if trading pair is supported
    
    Args:
        base: Base token symbol
        quote: Quote token symbol
        
    Returns:
        True if supported, False otherwise
    """
    pair_key = f"{base.upper()}-{quote.upper()}"
    return SUPPORTED_PAIRS.get(pair_key, {}).get("supported", False)

def get_supported_pairs() -> Set[str]:
    """
    Get list of supported trading pairs
    
    Returns:
        Set of supported pair symbols
    """
    return {pair for pair, info in SUPPORTED_PAIRS.items() if info["supported"]}

def validate_trade_request(base: str, quote: str, side: str, amount: float) -> Tuple[bool, str]:
    """
    Validate trade request before sending to API
    
    Args:
        base: Base token symbol
        quote: Quote token symbol
        side: Trade side ('buy' or 'sell')
        amount: Trade amount
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check if pair is supported
    if not is_pair_supported(base, quote):
        return False, f"Trading pair '{base}-{quote}' is not supported by the API"
    
    # Check side
    if side not in ['buy', 'sell']:
        return False, f"Invalid side '{side}'. Must be 'buy' or 'sell'"
    
    # Check amount
    if amount <= 0:
        return False, f"Invalid amount {amount}. Must be positive"
    
    return True, ""

def get_trade_payload(base: str, quote: str, side: str, amount: float, reason: str = "AI Trading Signal") -> Optional[Dict]:
    """
    Get properly formatted trade payload for API (using original format)
    
    Args:
        base: Base token symbol
        quote: Quote token symbol
        side: Trade side ('buy' or 'sell')
        amount: Trade amount
        reason: Reason for the trade
        
    Returns:
        Formatted payload dict or None if invalid
    """
    # Get chain for this pair
    chain = get_chain_for_pair(base, quote)
    if not chain:
        return None
    
    # Get actual token symbols for the chain
    pair_info = SUPPORTED_PAIRS.get(f"{base.upper()}-{quote.upper()}")
    if not pair_info:
        return None
    
    base_token = pair_info["base"]
    quote_token = pair_info["quote"]
    
    # Get contract addresses
    base_address = get_token_address(base_token, chain)
    quote_address = get_token_address(quote_token, chain)
    
    if not base_address or not quote_address:
        return None
    
    # Return original payload format that API expects
    return {
        "fromToken": base_address,
        "toToken": quote_address,
        "side": side.lower(),
        "amount": float(amount),
        "chain": chain,
        "reason": reason
    }

if __name__ == "__main__":
    # Test token mapping
    print("=== Token Mapping Test ===")
    
    # Test supported pairs
    print("\n=== Supported Pairs ===")
    for pair in get_supported_pairs():
        print(f"✓ {pair}")
    
    # Test payload generation
    print("\n=== Trade Payload Test ===")
    test_cases = [
        ("USDC", "ETH", "buy", 10.0),
        ("USDC", "BTC", "sell", 5.0),
        ("USDC", "SOL", "buy", 10.0),
        ("USDC", "UNI", "sell", 5.0),
        ("USDC", "LINK", "buy", 10.0),
    ]
    
    for base, quote, side, amount in test_cases:
        payload = get_trade_payload(base, quote, side, amount)
        if payload:
            print(f"✓ {base}-{quote} {side} {amount}: {payload}")
        else:
            print(f"✗ {base}-{quote} {side} {amount}: Failed to generate payload")
    
    # Test validation
    print("\n=== Validation Test ===")
    validation_cases = [
        ("USDC", "ETH", "buy", 100.0),
        ("USDC", "WLFI", "buy", 100.0),
        ("USDC", "TRUMP", "sell", 50.0),
        ("INVALID", "ETH", "buy", 100.0),
    ]
    
    for base, quote, side, amount in validation_cases:
        is_valid, error = validate_trade_request(base, quote, side, amount)
        status = "✓" if is_valid else "✗"
        print(f"{status} {base}-{quote} {side} {amount}: {error if not is_valid else 'Valid'}")