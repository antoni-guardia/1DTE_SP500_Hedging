import numpy as np


def svi(a_tilde, c, d, y):
    return a_tilde + d * y + c * np.sqrt(y**2 + 1)
