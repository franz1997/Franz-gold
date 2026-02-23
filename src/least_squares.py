"""
Least-squares linear regression implemented with numpy.linalg.lstsq.

The model solves:   Θ = argmin‖A·Θ − y‖²
where A = [1 | X_scaled] (optionally with quadratic terms for degree-2).
"""
import os
import pickle
import logging

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR

logger = logging.getLogger(__name__)

LS_MODEL_FILE = os.path.join(MODELS_DIR, "least_squares.pkl")


class LeastSquaresModel:
    """
    Next-day gold price predictor via ordinary least squares.

    Parameters
    ----------
    degree : int
        1 → plain linear; 2 → adds x² terms for each feature.
    """

    def __init__(self, degree: int = 1):
        self.degree      = degree
        self.scaler_X    = StandardScaler()
        self.scaler_y    = StandardScaler()
        self.theta       = None   # coefficient vector
        self.n_features_ = None

    # ── private helpers ──────────────────────────────────────────────────────

    def _design(self, X_scaled: np.ndarray) -> np.ndarray:
        """Build design matrix [1 | X | X²] depending on *self.degree*."""
        bias = np.ones((len(X_scaled), 1))
        parts = [bias, X_scaled]
        if self.degree >= 2:
            parts.append(X_scaled ** 2)
        return np.hstack(parts)

    # ── public API ───────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LeastSquaresModel":
        """Fit the model using numpy.linalg.lstsq."""
        self.n_features_ = X.shape[1]
        X_s = self.scaler_X.fit_transform(X)
        y_s = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        A         = self._design(X_s)
        self.theta, _, _, _ = np.linalg.lstsq(A, y_s, rcond=None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None:
            raise RuntimeError("Model not fitted yet.")
        X_s = self.scaler_X.transform(X)
        A   = self._design(X_s)
        y_s = A @ self.theta
        return self.scaler_y.inverse_transform(y_s.reshape(-1, 1)).ravel()

    def metrics(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_hat = self.predict(X)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return {
            "r2":   float(1 - ss_res / (ss_tot + 1e-12)),
            "mae":  float(mean_absolute_error(y, y_hat)),
            "rmse": float(np.sqrt(mean_squared_error(y, y_hat))),
        }

    # ── persistence ─────────────────────────────────────────────────────────

    def save(self):
        with open(LS_MODEL_FILE, "wb") as fh:
            pickle.dump(self, fh)
        logger.info("Least-squares model saved → %s", LS_MODEL_FILE)

    @classmethod
    def load(cls) -> "LeastSquaresModel":
        with open(LS_MODEL_FILE, "rb") as fh:
            return pickle.load(fh)

    @classmethod
    def exists(cls) -> bool:
        return os.path.exists(LS_MODEL_FILE)
