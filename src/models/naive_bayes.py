# sumber gaussian naive bayes : https://scikit-learn.org/stable/modules/naive_bayes

import numpy as np
import json

class NaiveBayesScratch:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.mean_ = None
        self.var_ = None
        self.prior_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_ = np.unique(y) #simpan lavel ke self.classes_

        mean, var, prior = [], [], []
        for c in self.classes_:
            X_c = X[y==c]
            mean.append(X_c.mean(axis=0)) #hitung mean
            var.append(X_c.var(axis=0)) #hitung var
            prior.append(len(X_c) / len(X)) #hitung prior

        #simpan di self
        self.mean_ = np.array(mean)
        self.var_ = np.array(var)
        self.prior_ = np.array(prior)

        # var_smoothing biar tidak bagi nol: https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB
        self.var_ = self.var_ + self.var_smoothing * X.var(axis=0).max()
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)

        skor = []
        for i in range(len(self.classes_)):
            log_prior = np.log(self.prior_[i])
            #log Gaussian untuk menghindari underflow https://scikit-learn.org/stable/modules/naive_bayes
            log_lik = (-0.5 * np.log(2 * np.pi * self.var_[i]) - (X - self.mean_[i]) ** 2 / (2 * self.var_[i]))
            skor.append(log_prior + log_lik.sum(axis=1))

        return np.array(skor).T

    def predict_proba(self, X):
        skor = self._joint_log_likelihood(X)
        #log-sum-exp untuk menghindari overflow https://www.youtube.com/watch?v=IO2FW7I92cQ
        skor = skor - skor.max(axis=1, keepdims=True)
        skor_biasa = np.exp(skor)

        return skor_biasa / skor_biasa.sum(axis=1, keepdims=True)

    def predict (self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_params(self):
        return {"var_smoothing": self.var_smoothing}

    #simpan .npz + JSON https://numpy.org/doc/stable/reference/generated/numpy.savez
    def save(self, path):
        if self.mean_ is None:
            raise RuntimeError("Panggil fit() terlebih dahulu sebelum save")

        np.savez(
            path,
            classes=self.classes_,
            mean=self.mean_,
            var=self.var_,
            prior=self.prior_,
            params=np.array(json.dumps(self.get_params()))
        )

    @classmethod
    #load .npz https://numpy.org/doc/stable/reference/generated/numpy.load
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(**json.loads(str(data["params"])))

            model.classes_ = data["classes"]
            model.mean_ = data["mean"]
            model.var_ = data["var"]
            model.prior_ = data["prior"]

        return model