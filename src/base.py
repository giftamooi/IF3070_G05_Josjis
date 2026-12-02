# kontrak interface yg dipake semua model from scratch
import pickle
from pathlib import Path
import numpy as np

class BaseModel:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.is_fitted = False
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        raise NotImplementedError("fit() harus diimplementasikan di subclass")

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba() harus diimplementasikan di subclass")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, cls):
            raise TypeError(f"File {path} bukan instance dari {cls.__name__}")
        return model

    def check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit. Panggil fit() dulu sebelum predict_proba().")

    def reset(self):
        self.is_fitted = False
        self.rng = np.random.default_rng(self.seed)