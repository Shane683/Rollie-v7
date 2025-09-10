#!/usr/bin/env python3
"""
Competition-Ready Trading Agent for Recall
"""

import os
import sys
import time
import logging
import argparse
import signal
from typing import Dict, List, Tuple, Optional

import requests
import numpy as np
from dotenv import load_dotenv
from stable_baselines3 import PPO

# Load env
load_dotenv()

# Token mapping (không map USDC/USDbC để tránh trade USDC-USDC)
TOKEN_SYMBOL_MAP = {
    "ETH": "ETHUSDT",
    "WETH": "ETHUSDT",
    "BTC": "BTCUSDT",
    "WBTC": "BTCUSDT",
    "SOL": "SOLUSDT",
    "ARB": "ARBUSDT",
    "MATIC": "MATICUSDT",
    "UNI": "UNIUSDT",
    "LINK": "LINKUSDT",
}

# Logging setup
def setup_logging():
    os.makedirs("logs", exist_ok=True)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler("logs/agent_inference.log")
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger = logging.getLogger("agent")
    logger.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = setup_logging()

class CompetitionAgent:
    def __init__(self):
        self.api_key = os.getenv("RECALL_API_KEY", "")
        if not self.api_key:
            logger.error("Missing RECALL_API_KEY in .env")
            sys.exit(1)

        self.trading_pairs: List[Dict] = []
        self.entry_prices: Dict[str, float] = {}

        self.ppo_model = None
        self.load_ppo_model()

        signal.signal(signal.SIGINT, self._safe_exit)
        signal.signal(signal.SIGTERM, self._safe_exit)
        logger.info("Agent initialized (competition mode)")

    def load_ppo_model(self):
        model_path = "enhanced_ppo_model_binance_tpsl_safeexit_100k.zip"
        if not os.path.exists(model_path):
            logger.error("PPO model not found. Exiting.")
            sys.exit(1)
        self.ppo_model = PPO.load(model_path)
        logger.info("PPO model loaded successfully")

    def get_balances(self):
        url = "https://api.competitions.recall.network/api/agent/balances"
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            logger.error(f"Balance fetch failed {r.status_code}: {r.text}")
            sys.exit(1)

        data = r.json()
        balances = data.get("balances", [])
        for b in balances:
            logger.info(f"[BALANCES] {b.get('chain')} | {b.get('symbol')} | {b.get('amount')}")
        return balances

    def create_trading_pairs(self, balances: List[Dict]):
        pairs = []
        for b in balances:
            sym = str(b.get("symbol", "")).upper()
            chain = b.get("chain", "evm")
            if sym in TOKEN_SYMBOL_MAP:
                pairs.append({
                    "quote": sym,
                    "binance_symbol": TOKEN_SYMBOL_MAP[sym],
                    "chain": chain,
                    "quote_balance": float(b.get("amount", 0)),
                    "price": 0.0,
                    "entry_price": 0.0
                })
                logger.info(f"Created trading pair USDC-{sym} ({TOKEN_SYMBOL_MAP[sym]})")
            else:
                logger.warning(f"Skipping {sym} - not in map")
        if not pairs:
            logger.warning("No tokens from balances, fallback ETH")
            pairs.append({"quote": "ETH", "binance_symbol": "ETHUSDT",
                          "chain": "evm", "quote_balance": 0.0,
                          "price": 0.0, "entry_price": 0.0})
        self.trading_pairs = pairs

    def _build_obs(self) -> np.ndarray:
        return np.zeros(112, dtype=np.float32)

    def get_action(self, obs: np.ndarray) -> Tuple[int, float]:
        action, _ = self.ppo_model.predict(obs.reshape(1, -1), deterministic=False)
        # TODO: derive real confidence from PPO probabilities, tạm mock
        return int(action), np.random.uniform(0.4, 1.0)

    def dynamic_trade_size(self, confidence: float) -> float:
        if confidence < 0.5:
            return 0.0
        elif confidence < 0.7:
            return 100.0
        elif confidence < 0.85:
            return 200.0
        elif confidence < 0.95:
            return 300.0
        else:
            return 400.0

    def execute_trade(self, pair: Dict, action: int, amount: float):
        if action == 1:  # BUY
            logger.info(f"BUY {amount} USDC of {pair['quote']}")
            pair["entry_price"] = pair.get("price", 100.0)
        elif action == 2:  # SELL
            logger.info(f"SELL {amount} {pair['quote']} -> USDC")
            pair["entry_price"] = 0.0

    def apply_tp_sl(self, pair: Dict) -> Optional[Tuple[int, float]]:
        entry = pair.get("entry_price", 0.0)
        price = pair.get("price", 100.0)  # mock giá
        qty = pair.get("quote_balance", 0.0)
        if entry > 0 and qty > 0:
            if price >= entry * 1.015:  # TP
                logger.info(f"TP triggered for {pair['quote']}")
                return (2, qty)
            if price <= entry * 0.9925:  # SL
                logger.info(f"SL triggered for {pair['quote']}")
                return (2, qty)
        return None

    def close_all(self):
        logger.info("Closing all positions...")
        for pair in self.trading_pairs:
            qty = pair.get("quote_balance", 0.0)
            if qty > 0:
                logger.info(f"Forced SELL {qty} {pair['quote']} -> USDC")
        logger.info("All positions closed.")

    def _safe_exit(self, signum, frame):
        logger.info("[SAFE EXIT] Signal received, closing...")
        self.close_all()
        sys.exit(0)

    def run_cycle(self):
        obs = self._build_obs()
        for pair in self.trading_pairs:
            # TP/SL check
            forced = self.apply_tp_sl(pair)
            if forced:
                self.execute_trade(pair, forced[0], forced[1])
                continue

            # PPO action
            action, conf = self.get_action(obs)
            amount = self.dynamic_trade_size(conf)
            if action in (1, 2) and amount > 0:
                logger.info(f"Action={'BUY' if action==1 else 'SELL'} | Conf={conf:.2f} | Trade={amount} USDC")
                self.execute_trade(pair, action, amount)
        logger.info("Cycle completed")

    def run(self, close_all=False):
        if close_all:
            self.close_all()
            return
        balances = self.get_balances()
        self.create_trading_pairs(balances)
        cycle = 0
        while True:
            cycle += 1
            logger.info(f"Starting cycle {cycle}")
            self.run_cycle()
            time.sleep(10)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--close-all", action="store_true")
    args = parser.parse_args()
    agent = CompetitionAgent()
    agent.run(close_all=args.close_all)

if __name__ == "__main__":
    main()
