# sumber gaussian naive bayes : https://scikit-learn.org/stable/modules/naive_bayes

import numpy as np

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

        self.var_ = self.var_ + self.var_smoothing * X.var(axis=0).max()
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)

        skor = []
        for i in range(len(self.classes_)):
            log_prior = np.log(self.prior_[i])
            log_lik = (-0.5 * np.log(2 * np.pi * self.var_[i]) - (X - self.mean_[i]) ** 2 / (2 * self.var_[i]))
            skor.append(log_prior + log_lik.sum(axis=1))

        return np.array(skor).T

    def predict_proba(self, X):
        skor = self._joint_log_likelihood(X)
        skor = skor - skor.max(axis=1, keepdims=True)
        skor_biasa = np.exp(skor)

        return skor_biasa / skor_biasa.sum(axis=1, keepdims=True)

    def predict (self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

        