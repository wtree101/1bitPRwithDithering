"""Compare count-based and spectral norm calibration for 1-bit phase retrieval."""

import numpy as np

from data import generate_ground_truth, generate_measurements
from optim import (
    compute_dist,
    f_count,
    f_count_derivative,
    f_spectral,
    f_spectral_derivative,
    spectral_initialization,
)


def estimate_norm_from_data(A, y, tau, dist_param, norm_method="count"):
    """Estimate ||x|| using count or spectral calibration."""
    return spectral_initialization(
        A,
        y,
        tau,
        tau_mode="uniform",
        dist_param=dist_param,
        estimate_norm=True,
        norm_method=norm_method,
    )


def run_norm_estimation_trial(
    n,
    m,
    norm_x,
    dist_param,
    seed=None,
):
    if seed is not None:
        np.random.seed(seed)

    x_true = generate_ground_truth(n, norm_x=norm_x)
    A, y, tau = generate_measurements(
        x_true, m, tau_mode="uniform", tau_value=dist_param
    )

    x_count = estimate_norm_from_data(A, y, tau, dist_param, norm_method="count")
    x_spec = estimate_norm_from_data(A, y, tau, dist_param, norm_method="spectral")

    norm_count = np.linalg.norm(x_count)
    norm_spec = np.linalg.norm(x_spec)
    true_norm = np.linalg.norm(x_true)

    return {
        "true_norm": true_norm,
        "norm_count": norm_count,
        "norm_spectral": norm_spec,
        "rel_err_count": abs(norm_count - true_norm) / true_norm,
        "rel_err_spectral": abs(norm_spec - true_norm) / true_norm,
        "dir_err_count": compute_dist(x_count, x_true) / true_norm,
        "dir_err_spectral": compute_dist(x_spec, x_true) / true_norm,
        "x_true": x_true,
        "x_count": x_count,
        "x_spectral": x_spec,
    }


def run_norm_estimation_experiment(
    n=20,
    m_list=(100, 300, 1000, 3000),
    norm_x=2.0,
    dist_param=3.0,
    trials=50,
    seed=0,
):
    results = {}
    for m in m_list:
        count_errs = []
        spec_errs = []
        count_norm_errs = []
        spec_norm_errs = []

        for trial in range(trials):
            out = run_norm_estimation_trial(
                n=n,
                m=m,
                norm_x=norm_x,
                dist_param=dist_param,
                seed=seed + trial + 1000 * m,
            )
            count_errs.append(out["dir_err_count"])
            spec_errs.append(out["dir_err_spectral"])
            count_norm_errs.append(out["rel_err_count"])
            spec_norm_errs.append(out["rel_err_spectral"])

        results[m] = {
            "count_dir_mean": float(np.mean(count_errs)),
            "count_dir_std": float(np.std(count_errs)),
            "spectral_dir_mean": float(np.mean(spec_errs)),
            "spectral_dir_std": float(np.std(spec_errs)),
            "count_norm_mean": float(np.mean(count_norm_errs)),
            "count_norm_std": float(np.std(count_norm_errs)),
            "spectral_norm_mean": float(np.mean(spec_norm_errs)),
            "spectral_norm_std": float(np.std(spec_norm_errs)),
        }

    return results
