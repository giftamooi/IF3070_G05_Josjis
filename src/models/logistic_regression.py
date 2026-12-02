#logistic regression
import json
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

    # method fit
    # data training
    def fit(self, X, y):
        X = self._check_X(X)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape

        # inisialisasi bobot = 0 for all weights
        self.w = np.zeros(d)
        self.b = 0.0
        self.loss_history = []

        lam, r = self._reg_settings()
        lr = self.learning_rate
        batch = n if self.batch_size is None else int(self.batch_size)
        rng = np.random.default_rng(self.seed)

        self._record(X, y)
        for epoch in range(self.epochs):
            if batch < n:
                idx = rng.permutation(n)
            else:
                idx = np.arange(n)

            for start in range(0, n, batch):
                bi = idx[start:start + batch]
                Xb, yb = X[bi], y[bi]
                m = len(bi)

                p = self._sigmoid(Xb @ self.w + self.b)
                error = p - yb

                grad_w = Xb.T @ error / m + lam * (1 - r) * self.w
                grad_b = error.sum() / m

                self.w = self.w - lr * grad_w
                self.b = self.b - lr * grad_b

                if lam > 0 and r > 0:
                    thr = lr * lam * r
                    self.w = np.sign(self.w) * np.maximum(np.abs(self.w) - thr, 0.0)

            self._record(X, y)
        return self

    # method predict_proba
    # menghitung probabilitas [P(y=0), P(y=1)] untuk setiap website
    def predict_proba(self, X):
        if self.w is None:
            raise RuntimeError("Panggil fit() dulu sebelum predict")
        X = self._check_X(X)
        p1 = self._sigmoid(X @ self.w + self.b)
        return np.column_stack([1 - p1, p1])

    # method predict
    # mengubah probabilitas menjadi binary dari threshold
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    # return all params
    def get_params(self):
        return {
            "penalty": self.penalty, "lam": self.lam, "l1_ratio": self.l1_ratio,
            "learning_rate": self.learning_rate, "n_epochs": self.n_epochs,
            "batch_size": self.batch_size, "l1_method": self.l1_method,
            "tol": self.tol, "seed": self.seed,
        }

    # method save
    # menyimpan bobot + hyperparameter ke file .npz
    def save(self, path):
        if self.w is None:
            raise RuntimeError("Panggil fit() dulu sebelum save")
        np.savez(path, w=self.w, b=np.array([self.b]),
                 params=np.array(json.dumps(self.get_params())))

    # method load
    # membuat model baru dari file .npz hasil save()
    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        model = cls(**json.loads(str(data["params"])))
        model.w = data["w"]
        model.b = float(data["b"][0])
        return model

if __name__ == "__main__":
    m = LogisticRegressionScratch(penalty="l1", lamda=0.1)
    print(m._reg_settings())                                       
    print(m._sigmoid(np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])))  