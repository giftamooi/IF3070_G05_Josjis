import numpy as np


class LinearRegression:

    def __init__(
        self,
        learning_rate=0.01,
        epochs=3000,
        regularization=None,
        lambda_=0.0,
        momentum=0.0
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization = regularization
        self.lambda_ = lambda_
        self.momentum = momentum

        self.weights = None
        self.bias = None
        self.loss_history = []

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        return X @ self.weights + self.bias

    def _compute_loss(self, y, y_pred):
        loss = np.mean((y_pred - y) ** 2)

        if self.regularization == "l1":
            loss += self.lambda_ * np.sum(np.abs(self.weights))
        elif self.regularization == "l2":
            loss += self.lambda_ * np.sum(self.weights ** 2)

        return loss

    def _compute_gradients(self, X, y, y_pred):
        n_samples = X.shape[0]
        error = y_pred - y

        weight_gradient = (2 / n_samples) * (X.T @ error)
        bias_gradient = (2 / n_samples) * np.sum(error)

        if self.regularization == "l1":
            weight_gradient += self.lambda_ * np.sign(self.weights)
        elif self.regularization == "l2":
            weight_gradient += 2 * self.lambda_ * self.weights

        return weight_gradient, bias_gradient

    def fit(self, X, y):
        # batch gradient descent
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        self.weights = np.zeros(X.shape[1])
        self.bias = float(np.mean(y))
        self.loss_history = []

        if self.momentum != 0.0:
            if self.regularization != "l2" or not 0 < self.momentum < 1:
                raise ValueError("momentum harus 0 - 1 dan dipakai di L2")
            return self._fit_l2_with_momentum(X, y)

        for _ in range(self.epochs):
            y_pred = self.predict(X)

            loss = self._compute_loss(y, y_pred)

            if not np.isfinite(loss):
                raise ValueError("loss tidak valid")
            self.loss_history.append(loss)

            weight_gradient, bias_gradient = self._compute_gradients(X, y, y_pred)

            self.weights -= self.learning_rate * weight_gradient
            self.bias -= self.learning_rate * bias_gradient

        return self

    def _fit_l2_with_momentum(self, X, y):
        n_samples, n_features = X.shape

        gram = np.empty((n_features + 1, n_features + 1))
        gram[:-1, :-1] = (X.T @ X) / n_samples
        gram[:-1, -1] = gram[-1, :-1] = X.mean(axis=0)
        gram[-1, -1] = 1.0

        feature_indices = np.arange(n_features)
        gram[feature_indices, feature_indices] += self.lambda_

        xy = np.r_[(X.T @ y) / n_samples, self.bias]
        mean_y_squared = np.mean(y ** 2)

        parameters = np.r_[self.weights, self.bias]
        step = np.zeros_like(parameters)

        for _ in range(self.epochs):
            gram_product = gram @ parameters
            loss = mean_y_squared + parameters @ (gram_product - 2 * xy)

            if not np.isfinite(loss):
                raise ValueError("loss tidak valid")
            self.loss_history.append(loss)

            gradient = 2 * (gram_product - xy)

            # momentum polyak 
            step = self.momentum * step - self.learning_rate * gradient
            parameters += step

        self.weights = parameters[:-1].copy()
        self.bias = float(parameters[-1])

        return self

    def save(self, filepath):
        if self.weights is None:
            raise ValueError("weights belum diinisialisasi")

        np.savez(
            filepath,
            weights=self.weights,
            bias=self.bias,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            regularization=self.regularization or "none",
            lambda_=self.lambda_,
            momentum=self.momentum,
        )

    @classmethod
    def load(cls, filepath):
        with np.load(filepath) as data:
            regularization = data["regularization"].item()
            if regularization == "none":
                regularization = None

            model = cls(
                learning_rate=float(data["learning_rate"].item()),
                epochs=int(data["epochs"].item()),
                regularization=regularization,
                lambda_=float(data["lambda_"].item()),
                momentum=float(data["momentum"].item()) if "momentum" in data else 0.0,
            )

            model.weights = data["weights"].copy()
            model.bias = float(data["bias"].item())

        return model
