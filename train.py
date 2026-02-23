"""
Standalone training script.

Usage
-----
    python train.py

Trains both models on the latest data and prints a prediction for the
next trading day.  Useful for testing outside the Streamlit UI.
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)

from src.predictor import train, load_latest_prediction


def main():
    print("=" * 60)
    print("  XAUUSD Gold CFD – Model Training")
    print("=" * 60)

    def cb(step, total, msg):
        bar = "█" * step + "░" * (total - step)
        print(f"  [{bar}]  {msg}")

    results = train(progress_cb=cb)

    print()
    print("── Least Squares (Test Set) ──")
    ls = results.get("least_squares", {}).get("test", {})
    print(f"   R²:   {ls.get('r2',0):.4f}")
    print(f"   MAE:  ${ls.get('mae',0):.2f}")
    print(f"   RMSE: ${ls.get('rmse',0):.2f}")

    print()
    print("── Neural Network / LSTM (Test Set) ──")
    nn = results.get("neural_network", {}).get("test", {})
    print(f"   R²:   {nn.get('r2',0):.4f}")
    print(f"   MAE:  ${nn.get('mae',0):.2f}")
    print(f"   RMSE: ${nn.get('rmse',0):.2f}")

    print()
    pred = load_latest_prediction()
    if pred:
        print(f"── Next-Day Prediction ({pred.get('next_date','')}) ──")
        print(f"   Last Close:        ${pred.get('last_close',0):,.2f}")
        p = pred.get("predictions", {})
        for k, v in p.items():
            print(f"   {k:<20} ${v:,.2f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
