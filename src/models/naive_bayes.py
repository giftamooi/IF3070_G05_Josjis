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

        