import numpy as np

from data import DTYPE


def hinge_loss_and_grad(X, A, tau, y, label_mode="sign", gamma=0.5):
    """Hinge loss on squared margin: max(0, gamma - y * b)."""
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    b = s - tau * tau

    margins = sign_y * b
    r = gamma - margins
    active = r > 0.0

    loss = np.mean(np.maximum(0.0, r))
    if not np.any(active):
        return loss, np.zeros_like(X)

    scale = -(2.0 * sign_y[active])
    A_act = A[active]
    V_act = V[active]
    grad = (A_act.T @ (V_act * scale[:, None])) / m
    return loss, grad


def hinge_loss_and_grad_sqrt(X, A, tau, y, label_mode="sign", eps=1e-12):
    """Hinge loss on sqrt margin: max(0, -y * (sqrt(s) - tau))."""
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    sqrt_s = np.sqrt(s + eps)
    b = sqrt_s - tau

    margins = sign_y * b
    active = margins < 0.0

    loss = np.mean(np.maximum(0.0, -margins))
    if not np.any(active):
        return loss, np.zeros_like(X)

    scale = -(sign_y[active] / (sqrt_s[active] + eps))
    A_act = A[active]
    V_act = V[active]
    grad = (A_act.T @ (V_act * scale[:, None])) / m
    return loss, grad


def squared_hinge_loss_and_grad(X, A, tau, y, label_mode="sign", gamma=0.0):
    """Squared hinge loss on squared margin: max(0, gamma - y * b)^2."""
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    b = s - tau * tau

    margins = sign_y * b
    r = gamma - margins
    active = r > 0.0

    loss = np.mean(np.maximum(0.0, r) ** 2)
    if not np.any(active):
        return loss, np.zeros_like(X)

    scale = -4.0 * sign_y[active] * r[active]
    A_act = A[active]
    V_act = V[active]
    grad = (A_act.T @ (V_act * scale[:, None])) / m
    return loss, grad


def sqrt_squared_hinge_loss_and_grad(
    X, A, tau, y, label_mode="sign", gamma=0.0, eps=1e-12
):
    """Squared hinge loss on sqrt margin: max(0, gamma - y * (sqrt(s) - tau))^2."""
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    sqrt_s = np.sqrt(s + eps)
    b = sqrt_s - tau

    margins = sign_y * b
    r = gamma - margins
    active = r > 0.0

    loss = np.mean(np.maximum(0.0, r) ** 2)
    if not np.any(active):
        return loss, np.zeros_like(X)

    scale = -2.0 * sign_y[active] * r[active] / (sqrt_s[active] + eps)
    A_act = A[active]
    V_act = V[active]
    grad = (A_act.T @ (V_act * scale[:, None])) / m
    return loss, grad


def adaptive_hinge_loss_and_grad(X, A, tau, y, label_mode="sign", eps=0.0):
    """Adaptive hinge loss with label-dependent margin.

    For sign_y > 0: max(0, tau - sqrt(s + eps))
    For sign_y < 0: max(0, s - tau^2)
    where s = a_i^T X X^T a_i.
    """
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    sqrt_s = np.sqrt(s + eps)
    tau_sq = tau * tau

    mask_pos = sign_y > 0.0
    mask_neg = sign_y < 0.0

    loss_terms = np.zeros(m, dtype=DTYPE)
    if np.any(mask_pos):
        loss_terms[mask_pos] = np.maximum(0.0, tau[mask_pos] - sqrt_s[mask_pos])
    if np.any(mask_neg):
        loss_terms[mask_neg] = np.maximum(0.0, s[mask_neg] - tau_sq[mask_neg])

    loss = np.mean(loss_terms)

    active_pos = mask_pos & (tau - sqrt_s > 0.0)
    active_neg = mask_neg & (s - tau_sq > 0.0)
    if not (np.any(active_pos) or np.any(active_neg)):
        return loss, np.zeros_like(X)

    scale = np.zeros(m, dtype=DTYPE)
    if np.any(active_pos):
        scale[active_pos] = -1.0 / (sqrt_s[active_pos] + eps)
    if np.any(active_neg):
        scale[active_neg] = 2.0

    grad = (A.T @ (V * scale[:, None])) / m
    return loss, grad


def _sigmoid_neg(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = np.exp(-x[pos]) / (1.0 + np.exp(-x[pos]))
    out[~pos] = 1.0 / (1.0 + np.exp(x[~pos]))
    return out


def logistic_loss_and_grad(X, A, tau, y, label_mode="sign"):
    """Logistic loss on squared margin: log(1 + exp(-y * b))."""
    m, d = A.shape
    sign_y = y
    if label_mode == "indicator":
        sign_y = 2.0 * y - 1.0

    V = A @ X
    s = np.sum(V * V, axis=1)
    b = s - tau * tau

    margins = sign_y * b
    loss = np.mean(np.logaddexp(0.0, -margins))

    prob = _sigmoid_neg(margins)
    scale = -(2.0 * sign_y) * prob
    grad = (A.T @ (V * scale[:, None])) / m
    return loss, grad


LOSS_REGISTRY = {
    "hinge_sq": hinge_loss_and_grad,
    "hinge_sqrt": hinge_loss_and_grad_sqrt,
    "sq_hinge": squared_hinge_loss_and_grad,
    "sqrt_sq_hinge": sqrt_squared_hinge_loss_and_grad,
    "adaptive_hinge": adaptive_hinge_loss_and_grad,
    "logistic": logistic_loss_and_grad,
}


def get_loss_fn(name):
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss: {name}")
    return LOSS_REGISTRY[name]
