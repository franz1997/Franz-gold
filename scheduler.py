"""
Daily scheduler – runs as a background process.

Usage
-----
    python scheduler.py

Behaviour
---------
Every day at UPDATE_HOUR:UPDATE_MINUTE UTC the scheduler will:
  1. Download the latest gold price bars (incremental update).
  2. Re-train both the Least Squares and LSTM models.
  3. Save the next-day prediction to  data/latest_prediction.json.

The Streamlit dashboard reads the cached JSON, so no restart is needed.
"""
import logging
import os
import sys
import time
from datetime import datetime

import schedule

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import UPDATE_HOUR, UPDATE_MINUTE

# ── Logging ──────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join("logs", "scheduler.log")),
    ],
)
logger = logging.getLogger("scheduler")


# ── Job ───────────────────────────────────────────────────────────────────────

def daily_job():
    """Full retrain + predict cycle."""
    logger.info("=" * 60)
    logger.info("Daily update started at %s UTC", datetime.utcnow().isoformat(timespec="seconds"))

    try:
        from src.predictor import train
        results = train()
        logger.info("Training complete.  Metrics: %s", results)
    except Exception as exc:
        logger.exception("Daily update FAILED: %s", exc)

    logger.info("Daily update finished at %s UTC", datetime.utcnow().isoformat(timespec="seconds"))
    logger.info("=" * 60)


# ── Schedule ──────────────────────────────────────────────────────────────────

run_time = f"{UPDATE_HOUR:02d}:{UPDATE_MINUTE:02d}"
schedule.every().day.at(run_time).do(daily_job)

logger.info(
    "Scheduler started.  Daily job at %s UTC.",
    run_time,
)
logger.info("Press Ctrl-C to stop.")

if __name__ == "__main__":
    # Run immediately on first start if no prediction exists
    from config import DATA_DIR
    pred_file = os.path.join(DATA_DIR, "latest_prediction.json")
    if not os.path.exists(pred_file):
        logger.info("No prediction file found – running initial training now…")
        daily_job()

    while True:
        schedule.run_pending()
        time.sleep(30)
