import math

import numpy as np

from data import DTYPE, sample_data


def _vectorized_erf(x):
    return np.vectorize(math.erf, otypes=[float])(x)


def _invert_erf(y):
    """Inverse error function for scalar y in (-1, 1)."""
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erf(mid) < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _gaussian_tail(z):
    """2 * int_z^infty phi(u) du = 2 * (1 - Phi(z))."""
    z = np.asarray(z, dtype=DTYPE)
    cdf = 0.5 * (1.0 + _vectorized_erf(z / np.sqrt(2.0)))
    return 2.0 * (1.0 - cdf)


def leading_eigenvector(Z):
    vals, vecs = np.linalg.eigh(Z)
    idx = np.argmax(vals)
    val = max(vals[idx], 0.0)
    return vecs[:, idx] * np.sqrt(val)


def recovery_errors(X, x_star):
    Z = X @ X.T
    x_hat = leading_eigenvector(Z)
    x_star = x_star / (np.linalg.norm(x_star) + 1e-12)

    err_sign = min(
        np.linalg.norm(x_hat - x_star),
        np.linalg.norm(x_hat + x_star),
    ) / (np.linalg.norm(x_star) + 1e-12)

    Z_star = np.outer(x_star, x_star)
    err_Z = np.linalg.norm(Z - Z_star, ord="fro") / (
        np.linalg.norm(Z_star, ord="fro") + 1e-12
    )
    return err_sign, err_Z


def compute_dist(u, v):
    return min(np.linalg.norm(u - v), np.linalg.norm(u + v))


def compute_gradient(u, A, y, tau):
    m, n = A.shape
    inner_products = A @ u

    sign_diff = np.sign(np.abs(inner_products) - tau)
    sign_diff[sign_diff == 0] = 1

    weights = (sign_diff - y) * np.sign(inner_products)
    return (A.T @ weights) / (2 * m)


def _gradient_step_size(tau, tau_mode, dist_param):
    if tau_mode == "fixed":
        return np.sqrt(np.pi * np.e / 2) * np.mean(tau)
    if tau_mode == "uniform":
        return dist_param
    raise ValueError("tau_mode must be 'fixed' or 'uniform'")


def project_sparse(x, sparsity):
    if sparsity >= x.size:
        return x

    projected = np.zeros_like(x)
    support = np.argpartition(np.abs(x), -sparsity)[-sparsity:]
    projected[support] = x[support]
    return projected


def sparse_support_recall(x_hat, x_true, sparsity):
    true_support = set(np.flatnonzero(x_true))
    estimated_support = set(np.argpartition(np.abs(x_hat), -sparsity)[-sparsity:])
    return len(true_support & estimated_support) / sparsity


def _run_projected_gradient_descent(
    x_init,
    A,
    y,
    tau,
    tau_mode,
    dist_param,
    x_true,
    max_iter=1000,
    step_size=None,
    tol=None,
    verbose=False,
    project_fn=None,
    keep_best=False,
):
    if step_size is None:
        step_size = _gradient_step_size(tau, tau_mode, dist_param)

    project = project_fn or (lambda x: x)
    x = project(x_init.copy())
    best_x = x.copy()
    best_error = compute_dist(x, x_true)
    errors = [best_error]

    for t in range(max_iter):
        grad = compute_gradient(x, A, y, tau)
        x_new = project(x - step_size * grad)

        error = compute_dist(x_new, x_true)
        errors.append(error)
        if error < best_error:
            best_error = error
            best_x = x_new.copy()

        if verbose and t % 100 == 0:
            print(
                f"Iter {t}: dist={error:.6f}, grad_norm={np.linalg.norm(grad):.6f}"
            )

        if tol is not None and np.linalg.norm(grad) < tol:
            break

        x = x_new

    return (best_x if keep_best else x), errors


def gradient_descent(
    x_init,
    A,
    y,
    tau,
    tau_mode,
    dist_param,
    x_true,
    max_iter=1000,
    step_size=None,
    tol=None,
    verbose=False,
):
    return _run_projected_gradient_descent(
        x_init=x_init,
        A=A,
        y=y,
        tau=tau,
        tau_mode=tau_mode,
        dist_param=dist_param,
        x_true=x_true,
        max_iter=max_iter,
        step_size=step_size,
        tol=tol,
        verbose=verbose,
    )


def projected_gradient_descent(
    x_init,
    A,
    y,
    tau,
    tau_mode,
    dist_param,
    x_true,
    sparsity,
    max_iter=1000,
    step_size=None,
    tol=None,
    verbose=False,
):
    x, _ = _run_projected_gradient_descent(
        x_init=x_init,
        A=A,
        y=y,
        tau=tau,
        tau_mode=tau_mode,
        dist_param=dist_param,
        x_true=x_true,
        max_iter=max_iter,
        step_size=step_size,
        tol=tol,
        verbose=verbose,
        project_fn=lambda z: project_sparse(z, sparsity),
        keep_best=True,
    )
    return x


def f_count(r):
    """Count-based calibration: E[1(y_i = 1)] = f_count(||x|| / lambda)."""
    r = np.asarray(r, dtype=DTYPE)
    term1 = np.sqrt(2.0 / np.pi) * r * (1.0 - np.exp(-1.0 / (2.0 * r**2)))
    term2 = _gaussian_tail(1.0 / r)
    return term1 + term2


def f_spectral(r):
    """Spectral calibration: E[lambda_1(S_hat)] = f_spectral(||x|| / lambda).

    The first term has twice the coefficient of f_count; see spectral_comparison.md.
    """
    r = np.asarray(r, dtype=DTYPE)
    term1 = 2.0 * np.sqrt(2.0 / np.pi) * r * (1.0 - np.exp(-1.0 / (2.0 * r**2)))
    term2 = _gaussian_tail(1.0 / r)
    return term1 + term2


def f_function(r):
    """Backward-compatible alias for the count-based calibration curve."""
    return f_count(r)


def f_count_derivative(r):
    r = np.asarray(r, dtype=DTYPE)
    exp_term = np.exp(-1.0 / (2.0 * r**2))
    return np.sqrt(2.0 / np.pi) * (
        (1.0 - exp_term) + exp_term / (r**2)
    ) + (2.0 / (r**2)) * np.exp(-0.5 / (r**2)) / np.sqrt(2.0 * np.pi)


def f_spectral_derivative(r):
    r = np.asarray(r, dtype=DTYPE)
    exp_term = np.exp(-1.0 / (2.0 * r**2))
    return 2.0 * np.sqrt(2.0 / np.pi) * (
        (1.0 - exp_term) + exp_term / (r**2)
    ) + (2.0 / (r**2)) * np.exp(-0.5 / (r**2)) / np.sqrt(2.0 * np.pi)


def invert_f(
    target_value,
    r_min=0.0001,
    r_max=50.0,
    max_iter=200,
    f_fn=None,
):
    """Invert a monotone calibration curve f(r) = target_value via bisection."""
    target_value = float(target_value)
    f_fn = f_fn or f_count
    if target_value < 0:
        raise ValueError("target_value must be non-negative")

    f_at_lo = float(f_fn(r_min))
    f_at_hi = float(f_fn(r_max))

    if target_value <= f_at_lo:
        return r_min
    if target_value >= f_at_hi:
        return r_max

    lo = r_min
    hi = r_max
    f_lo = f_at_lo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = float(f_fn(mid))
        if abs(f_mid - target_value) < 1e-12:
            return mid
        if f_mid < target_value:
            lo = mid
            f_lo = f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_spectral_matrix(A, y, is_shift=True):
    m, n = A.shape
    S_hat = np.zeros((n, n))
    if is_shift:
        for i in range(m):
            S_hat += (y[i] + 1) / 2 * np.outer(A[i], A[i]) #pontential problem: outer inner product is n by n
    else:
        for i in range(m):
            S_hat += y[i] * np.outer(A[i], A[i])
    return S_hat / m


def _estimate_signal_norm(
    y,
    tau,
    tau_mode,
    dist_param,
    lambda1_hat,
    norm_method,
):
    tau_mean = np.mean(tau) if hasattr(tau, "__len__") else tau

    if tau_mode == "fixed":
        if norm_method == "spectral":
            raise ValueError("norm_method='spectral' is only implemented for uniform tau")
        lambda_hat_empirical = np.mean(y == 1)
        lambda_hat_empirical = np.clip(lambda_hat_empirical, 0.01, 0.99)
        z = math.sqrt(2) * _invert_erf(lambda_hat_empirical - 1)
        lambda_hat = -tau_mean / z  #checked, consistent with paper
    elif tau_mode == "uniform":
        if norm_method == "count":
            empirical_stat = np.mean(y == 1)
            empirical_stat = np.clip(empirical_stat, 0.01, 0.99)
            r_hat = invert_f(empirical_stat, f_fn=f_count)
            lambda_hat = r_hat * dist_param
        elif norm_method == "spectral":
            r_cap = 5.0
            f_cap = float(f_spectral(r_cap))
            empirical_stat = np.clip(lambda1_hat, 0.01, f_cap)
            r_hat = invert_f(empirical_stat, f_fn=f_spectral, r_max=r_cap)
            lambda_hat = r_hat * dist_param
        else:
            raise ValueError("norm_method must be 'count' or 'spectral'")
    else:
        raise ValueError("tau_mode must be 'fixed' or 'uniform'")

    if not np.isfinite(lambda_hat) or lambda_hat <= 0:
        lambda_hat = np.sqrt(max(lambda1_hat, 1e-6))
    return lambda_hat


def spectral_initialization(
    A,
    y,
    tau,
    tau_mode,
    dist_param,
    estimate_norm=True,
    oracle_norm=None,
    is_shift=True,
    norm_method="count",
):
    """Spectral initialization with optional norm calibration.

    norm_method:
        - "count": invert f_count from mean(y == 1)
        - "spectral": invert f_spectral from lambda_1(S_hat)
        - "oracle": use oracle_norm (requires estimate_norm=False)
    """
    S_hat = _build_spectral_matrix(A, y, is_shift=is_shift)
    eigenvalues, eigenvectors = np.linalg.eigh(S_hat)
    idx = np.argmax(eigenvalues)
    v_hat = eigenvectors[:, idx]
    lambda1_hat = float(eigenvalues[idx])

    if estimate_norm:
        lambda_hat = _estimate_signal_norm(
            y,
            tau,
            tau_mode,
            dist_param,
            lambda1_hat,
            norm_method,
        )
    else:
        lambda_hat = oracle_norm

    x_init = lambda_hat * v_hat
    return x_init


def sparse_spectral_initialization(
    A,
    y,
    tau,
    tau_mode,
    dist_param,
    sparsity,
    estimate_norm=True,
    oracle_norm=None,
    is_shift=True,
    norm_method="count",
):
    """Sparse spectral initialization via diagonal support selection.

    Estimate the support from the largest k diagonal entries of S_hat, then run
    the spectral method on the corresponding rows and columns of S_hat.
    """
    _, n = A.shape
    if not 1 <= sparsity <= n:
        raise ValueError("sparsity must be between 1 and n")

    S_hat = _build_spectral_matrix(A, y, is_shift=is_shift)
    support = np.argpartition(np.diag(S_hat), -sparsity)[-sparsity:]
    S_support = S_hat[np.ix_(support, support)]

    eigenvalues, eigenvectors = np.linalg.eigh(S_support)
    idx = np.argmax(eigenvalues)
    v_support = eigenvectors[:, idx]
    lambda1_hat = float(eigenvalues[idx])

    if estimate_norm:
        lambda_hat = _estimate_signal_norm(
            y,
            tau,
            tau_mode,
            dist_param,
            lambda1_hat,
            norm_method,
        )
    else:
        lambda_hat = oracle_norm

    x_init = np.zeros(n)
    x_init[support] = lambda_hat * v_support
    return x_init


def init_X_random(d, p, scale=0.1):
    return scale * np.random.randn(d, p).astype(DTYPE)


def init_X_from_vector(x_init, p=1):
    if p != 1:
        raise ValueError("init_X_from_vector only supports p=1")
    return x_init.reshape(-1, 1).astype(DTYPE)


def run_subgrad_custom(
    d,
    m,
    p,
    loss_fn,
    steps=1000,
    lr=0.5,
    lr_decay=0.0,
    tau_mode="uniform",
    tau_lambda=2.0,
    label_mode="sign",
    seed=None,
    X_init=None,
):
    if seed is not None:
        np.random.seed(seed)

    x_star, A, tau, y = sample_data(
        d, m, tau_mode=tau_mode, tau_lambda=tau_lambda, label_mode=label_mode
    )

    X = X_init if X_init is not None else init_X_random(d, p)

    for t in range(steps):
        loss, grad = loss_fn(X, A, tau, y, label_mode=label_mode)
        step = lr / (1.0 + lr_decay * t)
        X = X - step * grad

    err_sign, err_Z = recovery_errors(X, x_star)
    return {
        "loss": loss,
        "err_sign": err_sign,
        "err_Z": err_Z,
        "X": X,
        "x_star": x_star,
    }
