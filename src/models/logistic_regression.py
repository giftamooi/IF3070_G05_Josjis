#logistic regression
import numpy as np
from typing import Optional

class LogisticRegressionScratch:
    valid_penalties = ("none", "l1", "l2", "elasticnet")

    def __init__(
            self,
            penalty: str = "none",
            lamda: float = 0.01,
            l1_ratio: float = 0.5,
            epochs: int = 1000,
            learning_rate: float = 0.01,
            batch_size: Optional[int] = None,
            seed: int = 42,
            record_history: bool = True,
    ):
        if penalty not in self.valid_penalties:
            raise ValueError(f"Penalty harus termasuk dalam jenis: {self.valid_penalties}")
        self.penalty = penalty
        self.lamda = lamda
        self.l1_ratio = l1_ratio
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed
        self.record_history = record_history

        self.w = None
        self.b = 0.0
        self.loss_history = []
        self.param_history = []

    # method _reg_settings
    # mengubah nama penalty menjadi lamda, l1_ratio yang dipakai rumus elastic net
    def _reg_settings(self):
        if self.penalty == "none":
            return 0.0, 0.0
        if self.penalty == "l1":
            return self.lamda, 1.0
        if self.penalty == "l2":
            return self.lamda, 0.0
        return self.lamda, self.l1_ratio

    # method _sigmoid
    # menghitung fungsi sigmoid/probabilitas untuk input z
    @staticmethod
    def _sigmoid(z):
        out = np.empty_like(z, dtype=float)
        # if z pos pakai rumus biasa, if neg use the other formula && avoid overflow
        pos = z >= 0
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        return out

    # method _loss
    # menghitung total loss = log-loss (rata-rata) + penalti regularisasi
    def _loss(self, X, y):
        p = self._sigmoid(X @ self.w + self.b)
        p = np.clip(p, 1e-15, 1 - 1e-15) # 0 < p < 1, avoid log(0)
        # mean of log p untuk y=1 + log (1-p) untuk y=0
        data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) 
        lam, r = self._reg_settings()
        # regularisasi with elasticnet : lamda * (r * L1 + (1-r)/2 * L2) /
        reg = lam * (r * np.sum(np.abs(self.w)) + (1 - r) / 2 * np.sum(self.w ** 2))
        return data_loss + reg

    # method _record
    # menyimpan nilai loss setiap epoch (untuk plot kurva loss)
    def _record(self, X, y):
        if self.record_history:
            self.loss_history.append(self._loss(X, y))

    # method _check_X
    # memastikan X berupa array numpy 2D tanpa NaN
    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X harus 2D (n_samples, n_features)")
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN, lakukan imputasi di preprocessing dulu")
        return X

if __name__ == "__main__":
    m = LogisticRegressionScratch(penalty="l1", lamda=0.1)
    print(m._reg_settings())                                       
    print(m._sigmoid(np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])))  