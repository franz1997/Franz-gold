"""
LSTM neural network for next-day gold price prediction.

Architecture
------------
  Input   : sequence of LOOKBACK × F feature vectors
  LSTM    : NUM_LAYERS stacked LSTM cells with hidden size HIDDEN_SIZE
  Attention: soft-attention over LSTM time steps
  Head    : two FC layers → scalar price prediction
"""
import os
import pickle
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MODELS_DIR, HIDDEN_SIZE, NUM_LAYERS, DROPOUT,
    LEARNING_RATE, EPOCHS, BATCH_SIZE, LOOKBACK,
    EARLY_STOPPING_PATIENCE,
)

logger = logging.getLogger(__name__)

NN_WEIGHTS_FILE = os.path.join(MODELS_DIR, "lstm_weights.pth")
NN_SCALERS_FILE = os.path.join(MODELS_DIR, "lstm_scalers.pkl")


# ── Torch model definition ──────────────────────────────────────────────────

class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.attn = nn.Linear(hidden_size, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch, seq_len, features)
        out, _ = self.lstm(x)                                # (B, T, H)
        w      = torch.softmax(self.attn(out), dim=1)        # (B, T, 1)
        ctx    = (out * w).sum(dim=1)                        # (B, H)
        return self.head(ctx).squeeze(-1)                    # (B,)


# ── Sequence builder ────────────────────────────────────────────────────────

def _make_sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    """
    X[i] holds features used to predict y[i] (y is already the next-day close).

    Returns
    -------
    X_seq : (N - lookback, lookback, F)
    y_seq : (N - lookback,)

    X_seq[j] = X[j : j + lookback]
    y_seq[j] = y[j + lookback - 1]   (= next-day close after the last feature row)
    """
    Xs, ys = [], []
    for j in range(len(X) - lookback):
        Xs.append(X[j: j + lookback])
        ys.append(y[j + lookback - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


# ── Public wrapper ──────────────────────────────────────────────────────────

class NeuralNetworkModel:
    """
    Wraps _LSTMNet with sklearn-style fit / predict interface,
    including StandardScaler normalisation and persistence.
    """

    def __init__(self, input_size: int, lookback: int = LOOKBACK):
        self.input_size = input_size
        self.lookback   = lookback
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net        = _LSTMNet(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(self.device)
        self.scaler_X   = StandardScaler()
        self.scaler_y   = StandardScaler()
        self._fitted    = False

    # ── training ─────────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        y_next: np.ndarray,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        lr: float = LEARNING_RATE,
    ) -> "NeuralNetworkModel":
        """
        Parameters
        ----------
        X      : (N, F) feature matrix
        y_next : (N-1,) next-day close prices  (y_next[i] = close[i+1])
        """
        # ── scale ──────────────────────────────────────────────────────────
        X_s  = self.scaler_X.fit_transform(X[:-1])          # align lengths
        y_s  = self.scaler_y.fit_transform(
                    y_next.reshape(-1, 1)).ravel()

        # ── sequences ──────────────────────────────────────────────────────
        X_seq, y_seq = _make_sequences(X_s, y_s, self.lookback)

        split   = int(0.9 * len(X_seq))
        X_tr, X_vl = X_seq[:split], X_seq[split:]
        y_tr, y_vl = y_seq[:split], y_seq[split:]

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size, shuffle=True,
        )
        Xv = torch.from_numpy(X_vl).to(self.device)
        yv = torch.from_numpy(y_vl).to(self.device)

        opt      = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        sched    = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5)
        crit     = nn.MSELoss()

        best_val  = float("inf")
        best_sd   = None
        patience_ = 0

        for epoch in range(1, epochs + 1):
            self.net.train()
            tr_loss = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = crit(self.net(Xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tr_loss += loss.item()

            self.net.eval()
            with torch.no_grad():
                val_loss = crit(self.net(Xv), yv).item()

            sched.step(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_sd  = {k: v.clone() for k, v in self.net.state_dict().items()}
                patience_ = 0
            else:
                patience_ += 1
                if patience_ >= EARLY_STOPPING_PATIENCE:
                    logger.info("Early stopping at epoch %d (val=%.6f).", epoch, best_val)
                    break

            if epoch % 25 == 0:
                logger.info("Epoch %3d/%d | train=%.5f | val=%.5f", epoch, epochs, tr_loss / len(loader), val_loss)

        if best_sd is not None:
            self.net.load_state_dict(best_sd)
        self.net.eval()
        self._fitted = True
        return self

    # ── inference ────────────────────────────────────────────────────────────

    def predict_next(self, X: np.ndarray) -> float:
        """Predict the NEXT day's close using the last *lookback* rows of X."""
        if not self._fitted:
            raise RuntimeError("Model not fitted yet.")
        X_s   = self.scaler_X.transform(X)
        seq   = torch.from_numpy(
                    X_s[-self.lookback:].reshape(1, self.lookback, -1).astype(np.float32)
                ).to(self.device)
        with torch.no_grad():
            y_s = self.net(seq).cpu().numpy()
        return float(self.scaler_y.inverse_transform(y_s.reshape(-1, 1))[0, 0])

    def predict_all(self, X: np.ndarray, y_next: np.ndarray) -> np.ndarray:
        """Return in-sample predictions aligned with *y_next*."""
        X_s      = self.scaler_X.transform(X[:-1])
        y_s      = self.scaler_y.transform(y_next.reshape(-1, 1)).ravel()
        X_seq, _ = _make_sequences(X_s, y_s, self.lookback)

        out = []
        self.net.eval()
        with torch.no_grad():
            for i in range(0, len(X_seq), 256):
                batch = torch.from_numpy(X_seq[i: i + 256]).to(self.device)
                out.append(self.net(batch).cpu().numpy())
        preds_s = np.concatenate(out)
        return self.scaler_y.inverse_transform(preds_s.reshape(-1, 1)).ravel()

    def metrics(self, X: np.ndarray, y_next: np.ndarray) -> dict:
        preds = self.predict_all(X, y_next)
        # align targets with predictions (predictions start at index lookback-1)
        targets = y_next[self.lookback - 1:]
        n = min(len(preds), len(targets))
        preds, targets = preds[:n], targets[:n]
        ss_res = np.sum((targets - preds) ** 2)
        ss_tot = np.sum((targets - targets.mean()) ** 2)
        return {
            "r2":   float(1 - ss_res / (ss_tot + 1e-12)),
            "mae":  float(mean_absolute_error(targets, preds)),
            "rmse": float(np.sqrt(mean_squared_error(targets, preds))),
        }

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self):
        torch.save(
            {"state_dict": self.net.state_dict(),
             "input_size": self.input_size,
             "lookback":   self.lookback},
            NN_WEIGHTS_FILE,
        )
        with open(NN_SCALERS_FILE, "wb") as fh:
            pickle.dump({"X": self.scaler_X, "y": self.scaler_y}, fh)
        logger.info("LSTM model saved → %s", NN_WEIGHTS_FILE)

    @classmethod
    def load(cls) -> "NeuralNetworkModel":
        ckpt = torch.load(NN_WEIGHTS_FILE, map_location="cpu")
        obj  = cls(ckpt["input_size"], ckpt["lookback"])
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net.eval()
        with open(NN_SCALERS_FILE, "rb") as fh:
            sc = pickle.load(fh)
        obj.scaler_X = sc["X"]
        obj.scaler_y = sc["y"]
        obj._fitted  = True
        return obj

    @classmethod
    def exists(cls) -> bool:
        return os.path.exists(NN_WEIGHTS_FILE) and os.path.exists(NN_SCALERS_FILE)
