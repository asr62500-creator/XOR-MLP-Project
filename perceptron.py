import numpy as np

class Perceptron:
    def __init__(self, input_size, learning_rate=0.1):
        self.weights = np.zeros(input_size)
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return ((X @ self.weights + self.bias) >= 0).astype(int)

    def train(self, X, Y, epochs=100):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=int).reshape(-1)
        for _ in range(epochs):
            errors = 0
            for row, target in zip(X, Y):
                error = int(target) - int(self.predict(row))
                if error:
                    self.weights += self.learning_rate * error * row
                    self.bias += self.learning_rate * error
                    errors += 1
            if errors == 0:
                break
        return self
