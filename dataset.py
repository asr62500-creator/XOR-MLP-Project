import numpy as np
from itertools import product

def generate_xor_data(n_inputs):
    if not 2 <= n_inputs <= 10:
        raise ValueError("Number of inputs must be between 2 and 10.")
    X = np.array(list(product([0, 1], repeat=n_inputs)), dtype=float)
    Y = (X.sum(axis=1) % 2).reshape(-1, 1)
    return X, Y
