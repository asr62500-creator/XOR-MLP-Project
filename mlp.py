import numpy as np

class MLP:
    def __init__(self, input_size, hidden_size=None, learning_rate=0.01, seed=42):
        self.hidden_size = hidden_size or min(256, max(8, 2 ** (input_size - 1)))
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1 / input_size), (input_size, self.hidden_size))
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = rng.normal(0, np.sqrt(1 / self.hidden_size), (self.hidden_size, 1))
        self.b2 = np.zeros((1, 1))
        self.learning_rate = learning_rate
        self.loss_history = []

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -30, 30)
        return 1 / (1 + np.exp(-z))

    def forward(self, X):
        self.a1 = np.tanh(X @ self.W1 + self.b1)
        self.a2 = self.sigmoid(self.a1 @ self.W2 + self.b2)
        return self.a2

    def train(self, X, Y, epochs=5000):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float).reshape(-1, 1)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, epochs + 1):
            output = self.forward(X)
            dz2 = output - Y
            dw2 = self.a1.T @ dz2 / len(X)
            db2 = dz2.mean(axis=0, keepdims=True)
            dz1 = (dz2 @ self.W2.T) * (1 - self.a1 ** 2)
            dw1 = X.T @ dz1 / len(X)
            db1 = dz1.mean(axis=0, keepdims=True)
            grads = [dw1, db1, dw2, db2]

            for i, (param, grad) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * grad
                v[i] = beta2 * v[i] + (1 - beta2) * grad ** 2
                m_hat = m[i] / (1 - beta1 ** step)
                v_hat = v[i] / (1 - beta2 ** step)
                param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

            if step == 1 or step % 100 == 0:
                pred = np.clip(self.forward(X), 1e-9, 1 - 1e-9)
                loss = -np.mean(Y * np.log(pred) + (1 - Y) * np.log(1 - pred))
                self.loss_history.append(loss)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        hidden = np.tanh(X @ self.W1 + self.b1)
        return self.sigmoid(hidden @ self.W2 + self.b2)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
