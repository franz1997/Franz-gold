import os

# ── Ticker ──────────────────────────────────────────────────────────────────
TICKER = "GC=F"           # Gold Futures (COMEX) – proxy for XAUUSD CFD
TICKER_ALT = "XAUUSD=X"  # Spot gold fallback
DISPLAY_NAME = "XAUUSD Gold CFD"

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR   = os.path.join(BASE_DIR, "logs")

for _d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── Data ────────────────────────────────────────────────────────────────────
HISTORY_YEARS = 5
LOOKBACK      = 20   # Trading days used as LSTM input sequence

# ── Training ────────────────────────────────────────────────────────────────
TRAIN_RATIO               = 0.80
EPOCHS                    = 150
BATCH_SIZE                = 32
HIDDEN_SIZE               = 64
NUM_LAYERS                = 2
DROPOUT                   = 0.2
LEARNING_RATE             = 0.001
EARLY_STOPPING_PATIENCE   = 15

# ── Scheduler ───────────────────────────────────────────────────────────────
UPDATE_HOUR   = 22   # 22:00 UTC  (after NY market close)
UPDATE_MINUTE = 0
