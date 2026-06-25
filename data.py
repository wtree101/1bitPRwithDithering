import numpy as np

DTYPE = np.float64


def _inner_products(A, x):
    support = np.flatnonzero(x)
    if support.size == 0:
        return np.zeros(A.shape[0], dtype=A.dtype)
    if support.size < x.size:
        return A[:, support] @ x[support]
    return A @ x


def sample_data(d, m, tau_mode="uniform", tau_lambda=1.0, label_mode="sign"):
    """Generate 1-bit phase retrieval data for factorized X.

    Returns:
        x_star: (d,)
        A: (m, d)
        tau: (m,)
        y: (m,) in {-1, 1} or {0, 1}
    """
    x_star = np.random.randn(d).astype(DTYPE)
    x_star /= np.linalg.norm(x_star) + 1e-12

    A = np.random.randn(m, d).astype(DTYPE)

    if tau_mode == "uniform":
        tau = np.random.uniform(0.0, tau_lambda, m).astype(DTYPE)
    elif tau_mode == "fixed":
        tau = np.zeros(m, dtype=DTYPE)
    else:
        raise ValueError("tau_mode must be 'uniform' or 'fixed'")

    margins = np.abs(_inner_products(A, x_star)) - tau
    if label_mode == "sign":
        y = np.where(margins >= 0.0, 1.0, -1.0).astype(DTYPE)
    elif label_mode == "indicator":
        y = (margins >= 0.0).astype(DTYPE)
    else:
        raise ValueError("label_mode must be 'sign' or 'indicator'")

    return x_star, A, tau, y


def generate_ground_truth(n, norm_x=1.0):
    x = np.random.randn(n)
    x = x / (np.linalg.norm(x) + 1e-12) * norm_x
    return x


def generate_measurements(x, m, tau_mode="fixed", tau_value=1.0):
    n = len(x)
    A = np.random.randn(m, n)

    if tau_mode == "fixed":
        tau = tau_value * np.ones(m)
    elif tau_mode == "gaussian":
        tau = np.abs(np.random.randn(m))
    elif tau_mode == "uniform":
        tau = np.random.uniform(0.0, tau_value, m)
    else:
        raise ValueError("tau_mode must be 'fixed', 'gaussian', or 'uniform'")

    inner_products = _inner_products(A, x)
    y = np.sign(np.abs(inner_products) - tau)
    y[y == 0] = 1

    return A, y, tau
