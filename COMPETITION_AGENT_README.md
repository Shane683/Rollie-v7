# 🏆 Competition-Ready Trading Agent for Recall

A fully compliant, multi-chain, multi-token trading agent designed for the Recall competition with advanced PPO reinforcement learning and adaptive risk management.

## 🚀 Features

### ✅ Full Recall Compliance
- **Multi-chain support**: Ethereum, Solana, Polygon
- **Automatic balance fetching**: Uses `/balances` API endpoint
- **CMC token filtering**: Real-time token discovery with volume/liquidity checks
- **Rate limiting**: 100 trades/minute, 300 price queries/minute
- **Dynamic slippage**: Calculated based on trade size and market conditions

### 🧠 Advanced AI Trading
- **PPO Model Integration**: Uses trained reinforcement learning model
- **Technical Filters**: SMA20, RSI, momentum, and volatility filters
- **Fallback Strategy**: Rule-based trading when PPO model unavailable
- **Multi-token Support**: Trades across all valid tokens from CMC

### 🛡️ Adaptive Risk Management
- **No Stop Trading**: Continues trading with adaptive risk control
- **Loss Protection**: Reduces position size to 50% when daily loss > -5%
- **Profit Protection**: Reduces risk to 10% when daily profit > +10%
- **Portfolio Limits**: Max 25% per trade, min 0.000001 tokens

### 📊 Comprehensive Logging
- **Detailed Trade Logs**: Timestamp, chain, token, action, amount, price, slippage
- **Risk Control Alerts**: Clear warnings when risk management activates
- **Performance Tracking**: Real-time PnL and portfolio value monitoring
- **File Logging**: All logs saved to `logs/agent_inference_competition.log`

## 🛠️ Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install additional competition dependencies
pip install stable-baselines3[extra] tqdm rich requests pandas numpy python-dotenv

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

## 🔧 Configuration

### Environment Variables (.env)
```bash
# API Keys
CMC_API_KEY=your_coinmarketcap_api_key
RECALL_API_KEY=your_recall_api_key
RECALL_API_URL=https://api.sandbox.competitions.recall.network

# Trading Parameters
MIN_TRADE_AMOUNT=75.0
MAX_TRADE_AMOUNT=500.0
CYCLE_INTERVAL=300

# Risk Management
MAX_PORTFOLIO_RISK=0.2
MAX_DRAWDOWN_LIMIT=0.15
```

## 🚀 Usage

### Basic Usage
```bash
# Run in sandbox mode (default)
python agent_inference.py

# Run in competition mode
python agent_inference.py --mode competition

# Close all positions and exit
python agent_inference.py --close-all
```

### Command Line Options
- `--mode`: Choose between 'sandbox' or 'competition' mode
- `--close-all`: Close all positions and exit immediately

## 📈 Trading Strategy

### 1. Token Discovery
- Fetches top 200 tokens from CMC API
- Filters by volume (>$1M), market cap (>$10M), liquidity score (>0.3)
- Maps tokens to appropriate chains (Ethereum, Solana, Polygon)
- Cross-references with supported token mappings

### 2. Balance Management
- Automatically fetches balances from Recall API
- Supports multi-chain balance tracking
- Sandbox mode: Default 10,000 USDC on Ethereum
- Competition mode: Uses actual API balances

### 3. Trading Execution
- PPO model predicts actions (Buy/Sell/Hold)
- Technical filters validate signals
- Dynamic position sizing based on risk control
- Real-time balance updates after each trade

### 4. Risk Control
- **Normal Trading**: 100% position size
- **Loss Mode**: 50% position size when daily PnL < -5%
- **Profit Mode**: 10% position size when daily PnL > +10%
- **Never Stops**: Always continues trading with adjusted risk

## 📊 Performance Monitoring

### Real-time Metrics
- Daily PnL tracking
- Portfolio value monitoring
- Risk control status
- Trade execution statistics

### Logging Output
```
2025-09-07 10:30:15 - INFO - TRADE: BUY 0.008392 BTC @ $119155.70 (Slippage: 0.0005, PnL: +2.45%)
2025-09-07 10:30:16 - WARNING - ⚠️ Risk Control Activated: Daily profit > +10%
2025-09-07 10:30:17 - INFO - Cycle completed - Daily PnL: +12.34%, Risk Control: Active
```

## 🔄 Trading Cycle

1. **Initialize**: Fetch balances and valid tokens
2. **Risk Update**: Calculate daily PnL and adjust risk
3. **Token Processing**: For each valid token:
   - Get PPO action prediction
   - Apply technical filters
   - Calculate trade amount
   - Execute trade if valid
4. **Logging**: Record all trades and metrics
5. **Wait**: Sleep for cycle interval (default 5 minutes)
6. **Repeat**: Continue indefinitely

## 🛡️ Error Handling

- **API Failures**: Graceful fallback to rule-based strategy
- **Rate Limiting**: Automatic throttling to prevent API limits
- **Invalid Trades**: Skip invalid trades and continue
- **Network Issues**: Retry with exponential backoff
- **Model Errors**: Fallback to random strategy

## 📁 File Structure

```
├── agent_inference.py          # Main competition agent
├── config.py                   # Configuration management
├── utils/
│   ├── trading_api.py         # Recall API integration
│   ├── market_data.py         # CMC API integration
│   └── token_mapping.py       # Token address mappings
├── logs/
│   └── agent_inference_competition.log
├── enhanced_ppo_model_filter.zip  # Trained PPO model
└── requirements.txt           # Dependencies
```

## 🎯 Competition Readiness

### ✅ Recall Rules Compliance
- [x] Multi-chain support (Ethereum, Solana, Polygon)
- [x] Automatic balance fetching from `/balances` API
- [x] CMC token filtering with volume/liquidity checks
- [x] Proper rate limiting (100 trades/min, 300 queries/min)
- [x] Dynamic slippage calculation
- [x] Min trade: 0.000001 tokens, Max: 25% portfolio
- [x] No shorting (trade ≤ available balance)

### ✅ Advanced Features
- [x] PPO reinforcement learning integration
- [x] Technical analysis filters
- [x] Adaptive risk management
- [x] Comprehensive logging
- [x] Error handling and recovery
- [x] Real-time performance monitoring

### ✅ Production Ready
- [x] Robust error handling
- [x] Rate limiting compliance
- [x] Multi-token support
- [x] Continuous trading (no stop conditions)
- [x] Detailed logging and monitoring
- [x] Easy deployment and configuration

## 🚀 Quick Start

1. **Set up environment**:
   ```bash
   pip install -r requirements.txt
   cp .env.example .env
   # Edit .env with your API keys
   ```

2. **Run agent**:
   ```bash
   python agent_inference.py --mode sandbox
   ```

3. **Monitor performance**:
   ```bash
   tail -f logs/agent_inference_competition.log
   ```

4. **Close positions** (if needed):
   ```bash
   python agent_inference.py --close-all
   ```

## 📞 Support

For issues or questions:
- Check logs in `logs/agent_inference_competition.log`
- Verify API keys in `.env` file
- Ensure all dependencies are installed
- Check Recall API documentation for latest changes

---

**Ready for Recall Competition! 🏆**
