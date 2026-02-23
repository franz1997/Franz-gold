# XAUUSD Gold CFD – AI Price Predictor

Predicts the **next-day closing price** of XAUUSD (Gold CFD) using two complementary models:

| Model | Method |
|---|---|
| **Least Squares** | `numpy.linalg.lstsq` – ordinary linear regression on 22 technical indicators |
| **LSTM Neural Network** | PyTorch LSTM with soft-attention – learns temporal patterns over a 20-day rolling window |
| **Ensemble** | Average of both model predictions |

Daily automatic update keeps predictions fresh after each market close.

---

## Architecture

```
Franz-gold/
├── app.py               # Streamlit dashboard (main UI)
├── train.py             # Standalone CLI training script
├── scheduler.py         # Daily auto-update daemon
├── config.py            # All hyper-parameters
├── requirements.txt
└── src/
    ├── data.py          # Yahoo Finance downloader + CSV cache
    ├── features.py      # 22 technical indicators (SMA, EMA, RSI, MACD, BB, ATR…)
    ├── least_squares.py # Numpy lstsq model
    ├── neural_network.py# _LSTMNet (LSTM + attention + FC head)
    └── predictor.py     # Training pipeline + prediction cache
```

### Feature Engineering (22 indicators)
`SMA 5/10/20/50` · `EMA 5/10/20` · `RSI-14` · `MACD / Signal / Histogram`
`Bollinger Band width & position` · `Momentum 5/10/20` · `Return 1d/5d`
`High-Low range` · `ATR-14` · `52-week high/low ratio`

### Least Squares
Solves **Θ = argmin‖A·Θ − y‖²** via `numpy.linalg.lstsq` with StandardScaler normalisation.
Features from day *T* → predict close of day *T+1*.

### LSTM Neural Network
```
Input (20 × F) → LSTM (2 layers, 64 hidden) → Soft-Attention → FC(64→32→1) → Price
```
Trained with Adam + ReduceLROnPlateau + early stopping (patience 15).
Features from days *T-19 … T* → predict close of day *T+1*.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (downloads ~5 years of data, then trains both models)
python train.py

# 3. Launch the Streamlit dashboard
streamlit run app.py

# 4. (Optional) Start the daily scheduler in a separate terminal
python scheduler.py
```

---

## Daily Auto-Update

`scheduler.py` uses the `schedule` library to:
1. Incrementally download new bars from Yahoo Finance every day at **22:00 UTC** (after New York close).
2. Re-train both models on the updated dataset.
3. Write `data/latest_prediction.json` — the Streamlit dashboard reads this file automatically.

Change the time in `config.py`:
```python
UPDATE_HOUR   = 22   # UTC hour
UPDATE_MINUTE = 0
```

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `TICKER` | `GC=F` | Yahoo Finance symbol (Gold Futures ≈ XAUUSD CFD) |
| `HISTORY_YEARS` | `5` | Years of historical data |
| `LOOKBACK` | `20` | LSTM input sequence length (trading days) |
| `EPOCHS` | `150` | Max training epochs |
| `HIDDEN_SIZE` | `64` | LSTM hidden state size |
| `NUM_LAYERS` | `2` | LSTM layers |
| `TRAIN_RATIO` | `0.80` | Train / test split |
| `EARLY_STOPPING_PATIENCE` | `15` | Stop if val-loss doesn't improve |

---

## Data Source

Daily OHLCV data is fetched from **Yahoo Finance** via `yfinance`.
Primary ticker: `GC=F` (COMEX Gold Futures) — a highly correlated proxy for XAUUSD CFD.
Fallback: `XAUUSD=X` (spot gold rate).
Data is cached locally in `data/gold_daily.csv` and updated incrementally.

---

## Disclaimer

This tool is for **educational and research purposes only**.
Gold prices are influenced by many unpredictable macro-economic factors.
Do not use these predictions as the sole basis for trading decisions.
