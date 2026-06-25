import numpy as np
import matplotlib.pyplot as plt

from data import DTYPE, generate_ground_truth, generate_measurements, sample_data
from optim import f_count, f_count_derivative, f_spectral, f_spectral_derivative


def plot_calibration_curves(r_max=3.0, num_points=400, save_path=None):
    """Plot count-based and spectral calibration curves f(r)."""
    r = np.linspace(1e-3, r_max, num_points)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(r, f_count(r), label=r"$f_{\mathrm{count}}(r)$", linewidth=2)
    axes[0].plot(r, f_spectral(r), label=r"$f_{\mathrm{spectral}}(r)$", linewidth=2)
    axes[0].set_xlabel(r"$r = \|x\| / \lambda$")
    axes[0].set_ylabel(r"$f(r)$")
    axes[0].set_title("Calibration curves")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(r, f_count_derivative(r), label=r"$f'_{\mathrm{count}}(r)$", linewidth=2)
    axes[1].plot(
        r, f_spectral_derivative(r), label=r"$f'_{\mathrm{spectral}}(r)$", linewidth=2
    )
    axes[1].set_xlabel(r"$r = \|x\| / \lambda$")
    axes[1].set_ylabel(r"$f'(r)$")
    axes[1].set_title("Derivatives (both strictly positive on r > 0)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_norm_estimation_results(results, title_prefix="Spectral init"):
    """Plot norm and direction errors for count vs spectral calibration."""
    m_vals = sorted(results.keys())
    count_norm = [results[m]["count_norm_mean"] for m in m_vals]
    spec_norm = [results[m]["spectral_norm_mean"] for m in m_vals]
    count_norm_std = [results[m]["count_norm_std"] for m in m_vals]
    spec_norm_std = [results[m]["spectral_norm_std"] for m in m_vals]
    count_dir = [results[m]["count_dir_mean"] for m in m_vals]
    spec_dir = [results[m]["spectral_dir_mean"] for m in m_vals]
    count_dir_std = [results[m]["count_dir_std"] for m in m_vals]
    spec_dir_std = [results[m]["spectral_dir_std"] for m in m_vals]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].errorbar(
        m_vals,
        count_norm,
        yerr=count_norm_std,
        marker="o",
        capsize=3,
        label="count: mean(y=1)",
    )
    axes[0].errorbar(
        m_vals,
        spec_norm,
        yerr=spec_norm_std,
        marker="s",
        capsize=3,
        label=r"spectral: $\lambda_1(\hat S)$",
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("m (number of measurements)")
    axes[0].set_ylabel("Relative norm error")
    axes[0].set_title(f"{title_prefix}: norm estimation")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    axes[1].errorbar(
        m_vals,
        count_dir,
        yerr=count_dir_std,
        marker="o",
        capsize=3,
        label="count calibration",
    )
    axes[1].errorbar(
        m_vals,
        spec_dir,
        yerr=spec_dir_std,
        marker="s",
        capsize=3,
        label="spectral calibration",
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("m (number of measurements)")
    axes[1].set_ylabel("Sign-invariant direction error / ||x||")
    axes[1].set_title(f"{title_prefix}: full initialization quality")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def plot_empirical_vs_theory(
    n=20,
    m=1000,
    norm_x=2.0,
    dist_param=3.0,
    trials=200,
    seed=0,
):
    """Compare empirical calibration statistics with their population curves."""
    r_true = norm_x / dist_param
    count_stats = []
    spec_stats = []

    for trial in range(trials):
        np.random.seed(seed + trial)
        x_true = generate_ground_truth(n, norm_x=norm_x)
        A, y, tau = generate_measurements(
            x_true, m, tau_mode="uniform", tau_value=dist_param
        )
        S_hat = np.zeros((n, n))
        for i in range(m):
            S_hat += (y[i] + 1) / 2 * np.outer(A[i], A[i])
        S_hat /= m
        count_stats.append(np.mean(y == 1))
        spec_stats.append(np.max(np.linalg.eigh(S_hat)[0]))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.axvline(r_true, color="k", linestyle=":", linewidth=1.5, label=r"true $r=\|x\|/\lambda$")
    ax.axhline(np.mean(count_stats), color="C0", linestyle="--", alpha=0.8)
    ax.axhline(np.mean(spec_stats), color="C1", linestyle="--", alpha=0.8)
    ax.scatter(
        [r_true],
        [np.mean(count_stats)],
        color="C0",
        s=80,
        zorder=3,
        label=f"count stat: mean(y=1)={np.mean(count_stats):.3f}",
    )
    ax.scatter(
        [r_true],
        [np.mean(spec_stats)],
        color="C1",
        s=80,
        zorder=3,
        label=rf"spectral stat: $\lambda_1$={np.mean(spec_stats):.3f}",
    )

    r = np.linspace(0.05, 3.0, 300)
    ax.plot(r, f_count(r), color="C0", linewidth=2, label=r"$f_{\mathrm{count}}(r)$")
    ax.plot(r, f_spectral(r), color="C1", linewidth=2, label=r"$f_{\mathrm{spectral}}(r)$")
    ax.set_xlabel(r"$r = \|x\| / \lambda$")
    ax.set_ylabel("Calibration value")
    ax.set_title(f"Empirical stats vs theory (n={n}, m={m}, ||x||={norm_x}, lambda={dist_param})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()


def plot_norm_scatter(trial_outputs, save_path=None):
    """Scatter true norm vs estimated norm for one configuration."""
    true_norm = trial_outputs[0]["true_norm"]
    est_count = [out["norm_count"] for out in trial_outputs]
    est_spec = [out["norm_spectral"] for out in trial_outputs]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(
        [true_norm] * len(est_count),
        est_count,
        alpha=0.6,
        label="count",
    )
    ax.scatter(
        [true_norm] * len(est_spec),
        est_spec,
        alpha=0.6,
        label="spectral",
    )
    lim = max(max(est_count), max(est_spec), true_norm) * 1.1
    ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="y = x")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("True ||x||")
    ax.set_ylabel("Estimated ||x||")
    ax.set_title("Norm estimates (single configuration)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_loss_surface_3d(
    loss_fn,
    loss_name,
    loss_kwargs=None,
    d=2,
    p=1,
    m=50,
    tau_mode="uniform",
    tau_lambda=3.0,
    label_mode="sign",
    seed=0,
    grid_min=-2.0,
    grid_max=2.0,
    grid_size=80,
):
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        raise ImportError("Plotly is required: pip install plotly") from exc

    loss_kwargs = loss_kwargs or {}

    np.random.seed(seed)
    x_star, A, tau, y = sample_data(
        d, m, tau_mode=tau_mode, tau_lambda=tau_lambda, label_mode=label_mode
    )

    grid = np.linspace(grid_min, grid_max, grid_size)
    X1, X2 = np.meshgrid(grid, grid)
    loss = np.zeros_like(X1)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            X = np.array([[X1[i, j]], [X2[i, j]]], dtype=DTYPE)
            loss[i, j], _ = loss_fn(X, A, tau, y, label_mode=label_mode, **loss_kwargs)
    # Clip z-values to [0,1]; set out-of-range values to NaN so they are not plotted
    loss = loss.astype(float)
    out_of_range = (loss < 0.0) | (loss > 0.5)
    loss[out_of_range] = np.nan
    fig = go.Figure(
        data=[go.Surface(x=X1, y=X2, z=loss, colorscale="Viridis", opacity=0.9)]
    )

    x_star_unit = x_star / (np.linalg.norm(x_star) + 1e-12)
    x0 = float(x_star_unit[0])
    y0 = float(x_star_unit[1])
    z0, _ = loss_fn(
        np.array([[x0], [y0]], dtype=DTYPE),
        A,
        tau,
        y,
        label_mode=label_mode,
        **loss_kwargs,
    )
    # Only add ground-truth marker if within plotted z-range
    if (0.0 <= z0) and (z0 <= 1.0):
        fig.add_trace(
            go.Scatter3d(
                x=[x0],
                y=[y0],
                z=[z0],
                mode="markers",
                marker=dict(color="white", size=6, symbol="diamond"),
                name="ground truth",
            )
        )

    fig.update_layout(
        title=f"1-bit PR {loss_name} loss landscape (n=2, p=1)",
        scene=dict(
            xaxis_title="x1",
            yaxis_title="x2",
            zaxis_title=f"{loss_name} loss",
        ),
        width=800,
        height=600,
        margin=dict(l=0, r=0, b=0, t=40),
    )

    fig.show()


def plot_loglog_curves(curves, title, ref_n=None):
    plt.figure(figsize=(7.5, 4.5))
    all_band_vals = []
    for name, stats in curves.items():
        m_vals = np.array(stats["m"])
        mean = np.array(stats["mean"])
        std = np.array(stats["std"])
        lower = np.maximum(mean - std, 1e-8)
        upper = np.maximum(mean + std, 1e-8)
        plt.loglog(m_vals, mean, marker="o", label=name)
        plt.fill_between(m_vals, lower, upper, alpha=0.15)
        all_band_vals.extend([lower, upper])

    if ref_n is not None:
        m_ref = curves[next(iter(curves))]["m"][0]
        ref_scale = np.mean([curves[name]["mean"][0] for name in curves])
        ref_nm = ref_scale * (ref_n / m_ref)
        ref_sqrt = ref_scale * np.sqrt(ref_n / m_ref)
        m_grid = np.array(curves[next(iter(curves))]["m"])
        nm_line = ref_nm * (m_ref / m_grid)
        sqrt_line = ref_sqrt * np.sqrt(m_ref / m_grid)
        plt.loglog(m_grid, nm_line, "k--", label="n/m", linewidth=1.6, zorder=5)
        plt.loglog(
            m_grid, sqrt_line, "k-.", label="sqrt(n/m)", linewidth=1.6, zorder=5
        )

        band_vals = np.concatenate(all_band_vals + [nm_line, sqrt_line])
        y_min = np.min(band_vals)
        y_max = np.max(band_vals)
        plt.ylim(max(y_min * 0.8, 1e-8), y_max * 1.2)

    plt.xlabel("m (number of measurements)")
    plt.ylabel("Relative error (sign-invariant)")
    plt.title(title)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.show()


def plot_p_overparam(results_by_loss):
    for loss_name, results in results_by_loss.items():
        plt.figure(figsize=(7, 4))
        for p, stats in results.items():
            m_vals = np.array(stats["m"])
            mean = np.array(stats["mean"])
            std = np.array(stats["std"])
            lower = np.maximum(mean - std, 1e-12)
            upper = mean + std
            plt.plot(m_vals, mean, marker="o", label=f"p={p}")
            plt.fill_between(m_vals, lower, upper, alpha=0.2)
        plt.xlabel("m (number of measurements)")
        plt.ylabel("Relative error (sign-invariant)")
        plt.xscale("log")
        plt.yscale("log")
        plt.title(f"{loss_name}: effect of p")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()
