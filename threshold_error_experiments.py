"""Reusable experiments from threshold_error_rhs.ipynb.

The notebook remains useful for exploration, while this module provides the
same experiment families as scriptable functions:

- threshold sweeps over fixed tau and dithered lambda
- norm sweeps with fixed tau/lambda
- convergence-rate sweeps over m with fixed lambda
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from optim import (
    compute_dist,
    gradient_descent,
    projected_gradient_descent,
    sparse_spectral_initialization,
    sparse_support_recall,
    spectral_initialization,
)
from threshold_dithering_comparison import (
    SETTING_COMPRESSED,
    SETTING_UNSTRUCTURED,
    TAU_FIXED,
    TAU_UNIFORM,
    ThresholdDitheringConfig,
    generate_phase_retrieval_labels,
    generate_signal,
)


MetricRow = dict[str, float | int | str]


def run_single_recovery(
    *,
    cfg: ThresholdDitheringConfig,
    setting: str,
    tau_mode: str,
    threshold_value: float,
    trial: int,
    m: int,
    norm_x: float,
) -> MetricRow:
    rng = np.random.default_rng(
        cfg.seed
        + 271_828
        + 10_000 * trial
        + 1_000_000 * int(round(1000 * threshold_value))
        + 37 * m
        + 101 * cfg.n
        + 1_000_003 * (setting == SETTING_COMPRESSED)
    )
    x_true = generate_signal(cfg.n, norm_x, setting, cfg.sparsity, rng)
    a_mat = rng.standard_normal((m, cfg.n))
    y_vec, tau_vec = generate_phase_retrieval_labels(
        x_true,
        a_mat,
        tau_mode,
        threshold_value,
        rng,
    )

    if setting == SETTING_COMPRESSED:
        x_init = sparse_spectral_initialization(
            a_mat,
            y_vec,
            tau_vec,
            tau_mode=tau_mode,
            dist_param=threshold_value,
            sparsity=cfg.sparsity,
            estimate_norm=True,
            norm_method="count",
        )
        x_final = projected_gradient_descent(
            x_init=x_init,
            A=a_mat,
            y=y_vec,
            tau=tau_vec,
            tau_mode=tau_mode,
            dist_param=threshold_value,
            x_true=x_true,
            sparsity=cfg.sparsity,
            max_iter=cfg.max_iter,
            optimize_on_support=True,
        )
        support_recall = float(sparse_support_recall(x_final, x_true, cfg.sparsity))
    elif setting == SETTING_UNSTRUCTURED:
        x_init = spectral_initialization(
            a_mat,
            y_vec,
            tau_vec,
            tau_mode=tau_mode,
            dist_param=threshold_value,
            estimate_norm=True,
            norm_method="count",
        )
        x_final, _ = gradient_descent(
            x_init=x_init,
            A=a_mat,
            y=y_vec,
            tau=tau_vec,
            tau_mode=tau_mode,
            dist_param=threshold_value,
            x_true=x_true,
            max_iter=cfg.max_iter,
        )
        support_recall = float("nan")
    else:
        raise ValueError(f"Unknown setting: {setting}")

    true_norm = np.linalg.norm(x_true)
    return {
        "setting": setting,
        "tau_mode": tau_mode,
        "threshold_value": float(threshold_value),
        "n": cfg.n,
        "sparsity": cfg.sparsity,
        "m": m,
        "norm_x": float(norm_x),
        "trial": trial,
        "positive_rate": float(np.mean(y_vec == 1.0)),
        "init_relative_error": float(compute_dist(x_init, x_true) / true_norm),
        "final_relative_error": float(compute_dist(x_final, x_true) / true_norm),
        "norm_relative_error": float(abs(np.linalg.norm(x_init) - true_norm) / true_norm),
        "support_recall": support_recall,
    }


def summarize_rows(rows: list[MetricRow], group_keys: tuple[str, ...]) -> list[MetricRow]:
    grouped: dict[tuple[float | int | str, ...], list[MetricRow]] = {}
    for row in rows:
        key = tuple(_group_value(row[key]) for key in group_keys)
        grouped.setdefault(key, []).append(row)

    summary: list[MetricRow] = []
    for key, items in sorted(grouped.items()):
        out: MetricRow = dict(zip(group_keys, key))
        out["trials"] = len(items)
        for metric in (
            "positive_rate",
            "init_relative_error",
            "final_relative_error",
            "norm_relative_error",
            "support_recall",
        ):
            values = np.array([float(item[metric]) for item in items], dtype=float)
            out[f"{metric}_mean"] = (
                float("nan") if np.all(np.isnan(values)) else float(np.nanmean(values))
            )
        summary.append(out)
    return summary


def _group_value(value: float | int | str) -> float | int | str:
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    return float(value)


def run_threshold_sweep(
    *,
    cfg: ThresholdDitheringConfig,
    setting: str,
    tau_grid: np.ndarray,
    lambda_grid: np.ndarray,
    m: int,
    norm_x: float,
    progress: bool = False,
) -> list[MetricRow]:
    rows: list[MetricRow] = []
    grids = ((TAU_FIXED, tau_grid), (TAU_UNIFORM, lambda_grid))
    for tau_mode, grid in grids:
        for index, threshold_value in enumerate(grid, start=1):
            if progress:
                print(f"  {setting} {tau_mode}={threshold_value:g} ({index}/{len(grid)})")
            for trial in range(cfg.trials):
                rows.append(
                    run_single_recovery(
                        cfg=cfg,
                        setting=setting,
                        tau_mode=tau_mode,
                        threshold_value=float(threshold_value),
                        trial=trial,
                        m=m,
                        norm_x=norm_x,
                    )
                )
    return summarize_rows(rows, ("setting", "tau_mode", "threshold_value", "n", "sparsity", "m", "norm_x"))


def best_thresholds(rows: list[MetricRow]) -> dict[str, float]:
    best: dict[str, float] = {}
    for tau_mode in (TAU_FIXED, TAU_UNIFORM):
        mode_rows = [row for row in rows if row["tau_mode"] == tau_mode]
        if not mode_rows:
            raise ValueError(f"No rows found for tau_mode={tau_mode}")
        best_row = min(mode_rows, key=lambda row: float(row["final_relative_error_mean"]))
        best[tau_mode] = float(best_row["threshold_value"])
    return best


def run_norm_sweep(
    *,
    cfg: ThresholdDitheringConfig,
    setting: str,
    fixed_tau: float,
    fixed_lambda: float,
    norm_grid: np.ndarray,
    m: int,
    progress: bool = False,
) -> list[MetricRow]:
    rows: list[MetricRow] = []
    settings = ((TAU_FIXED, fixed_tau), (TAU_UNIFORM, fixed_lambda))
    for index, norm_x in enumerate(norm_grid, start=1):
        if progress:
            print(f"  {setting} norm={norm_x:g} ({index}/{len(norm_grid)})")
        for tau_mode, threshold_value in settings:
            for trial in range(cfg.trials):
                rows.append(
                    run_single_recovery(
                        cfg=cfg,
                        setting=setting,
                        tau_mode=tau_mode,
                        threshold_value=float(threshold_value),
                        trial=trial,
                        m=m,
                        norm_x=float(norm_x),
                    )
                )
    return summarize_rows(
        rows,
        ("setting", "tau_mode", "threshold_value", "n", "sparsity", "m", "norm_x"),
    )


def run_convergence_rate(
    *,
    setting: str,
    n_values: tuple[int, ...],
    m_values: np.ndarray,
    lambda_value: float,
    norm_x: float,
    sparsity: int,
    trials: int,
    max_iter: int,
    seed: int,
    sparsity_values: tuple[int, ...] | None = None,
    progress: bool = False,
) -> list[MetricRow]:
    rows: list[MetricRow] = []
    rate_sparsity_values = sparsity_values or (sparsity,)
    for n in n_values:
        for rate_sparsity in rate_sparsity_values:
            cfg = ThresholdDitheringConfig(
                n=n,
                sparsity=rate_sparsity,
                tau_value=lambda_value,
                trials=trials,
                max_iter=max_iter,
                seed=seed + n + rate_sparsity,
            )
            for index, m in enumerate(m_values, start=1):
                if progress:
                    if setting == SETTING_COMPRESSED:
                        print(f"  {setting} n={n} k={rate_sparsity} m={int(m)} ({index}/{len(m_values)})")
                    else:
                        print(f"  {setting} n={n} m={int(m)} ({index}/{len(m_values)})")
                for trial in range(cfg.trials):
                    rows.append(
                        run_single_recovery(
                            cfg=cfg,
                            setting=setting,
                            tau_mode=TAU_UNIFORM,
                            threshold_value=lambda_value,
                            trial=trial,
                            m=int(m),
                            norm_x=norm_x,
                        )
                    )
    return summarize_rows(
        rows,
        ("setting", "tau_mode", "threshold_value", "n", "sparsity", "m", "norm_x"),
    )

def log_norm_grid(low: float = 0.1, mid: float = 1.0, high: float = 5.0) -> np.ndarray:
    return np.unique(
        np.concatenate(
            [
                np.geomspace(low, mid, 16),
                np.geomspace(mid, high, 16),
            ]
        )
    )


def write_summary_csv(rows: list[MetricRow], path: Path) -> None:
    if not rows:
        raise ValueError("No rows to write")

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_threshold_sweep(rows: list[MetricRow], path: Path) -> None:
    plt = _import_pyplot()
    colors = {TAU_FIXED: "#2563eb", TAU_UNIFORM: "#dc2626"}
    labels = {TAU_FIXED: "fixed tau", TAU_UNIFORM: "uniform lambda"}
    setting = str(rows[0]["setting"])
    norm_x = float(rows[0]["norm_x"])
    n = int(rows[0]["n"])
    sparsity = int(rows[0]["sparsity"])
    m = int(rows[0]["m"])

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)
    for tau_mode in (TAU_FIXED, TAU_UNIFORM):
        mode_rows = sorted(
            [row for row in rows if row["tau_mode"] == tau_mode],
            key=lambda row: float(row["threshold_value"]),
        )
        xs = np.array([float(row["threshold_value"]) for row in mode_rows])
        ys = np.array([float(row["final_relative_error_mean"]) for row in mode_rows])
        best_index = int(np.argmin(ys))
        best_x = xs[best_index]
        best_y = ys[best_index]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=colors[tau_mode], label=labels[tau_mode])
        ax.axvline(best_x, color=colors[tau_mode], linestyle="--", alpha=0.75)
        ax.scatter([best_x], [best_y], color=colors[tau_mode], s=72, zorder=3)
        ax.annotate(
            f"{best_x:.3g}",
            xy=(best_x, best_y),
            xytext=(8, 10),
            textcoords="offset points",
            color=colors[tau_mode],
            fontsize=11,
            fontweight="bold",
        )

    title = rf"{setting} threshold tuning, $\|x\|_2={norm_x:g}$, n={n}, m={m}"
    if setting == SETTING_COMPRESSED:
        title += f", k={sparsity}"
    ax.set_title(title)
    ax.set_xlabel("threshold parameter")
    ax.set_ylabel("final relative error")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_norm_sweep(rows: list[MetricRow], path: Path) -> None:
    plt = _import_pyplot()
    colors = {TAU_FIXED: "#2563eb", TAU_UNIFORM: "#dc2626"}
    setting = str(rows[0]["setting"])
    n = int(rows[0]["n"])
    sparsity = int(rows[0]["sparsity"])
    m = int(rows[0]["m"])

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)
    for tau_mode in (TAU_FIXED, TAU_UNIFORM):
        mode_rows = sorted(
            [row for row in rows if row["tau_mode"] == tau_mode],
            key=lambda row: float(row["norm_x"]),
        )
        xs = np.array([float(row["norm_x"]) for row in mode_rows])
        ys = np.array([float(row["final_relative_error_mean"]) for row in mode_rows])
        threshold_value = float(mode_rows[0]["threshold_value"])
        threshold_label = r"\tau" if tau_mode == TAU_FIXED else r"\lambda"
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            color=colors[tau_mode],
            label=rf"{tau_mode} ${threshold_label}={threshold_value:.3g}$",
        )

    title = f"{setting} norm sweep, n={n}, m={m}"
    if setting == SETTING_COMPRESSED:
        title += f", k={sparsity}"
    ax.set_title(title)
    ax.set_xlabel(r"$\|x\|_2$")
    ax.set_ylabel("final relative error")
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_convergence_rate(rows: list[MetricRow], path: Path) -> None:
    plt = _import_pyplot()
    setting = str(rows[0]["setting"])
    norm_x = float(rows[0]["norm_x"])
    lambda_value = float(rows[0]["threshold_value"])
    n_values = sorted({int(row["n"]) for row in rows})
    sparsity_values = sorted({int(row["sparsity"]) for row in rows})
    m_values = np.array(sorted({int(row["m"]) for row in rows}), dtype=float)

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)

    colors = {40: "#2563eb", 80: "#dc2626"}
    fallback_colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]
    if setting == SETTING_COMPRESSED:
        fixed_n = n_values[0]
        first_k = sparsity_values[0]
        first_rows = sorted(
            [row for row in rows if int(row["n"]) == fixed_n and int(row["sparsity"]) == first_k],
            key=lambda row: int(row["m"]),
        )
        first_errors = np.array([float(row["final_relative_error_mean"]) for row in first_rows])
        reference_scale = first_errors[0] / (first_k / m_values[0])
        ax.plot(
            m_values,
            reference_scale * first_k / m_values,
            linestyle="--",
            linewidth=2.2,
            color="#111827",
            label=r"slope $k/m$",
        )
        for index, sparsity in enumerate(sparsity_values):
            k_rows = sorted(
                [row for row in rows if int(row["n"]) == fixed_n and int(row["sparsity"]) == sparsity],
                key=lambda row: int(row["m"]),
            )
            xs = np.array([float(row["m"]) for row in k_rows])
            ys = np.array([float(row["final_relative_error_mean"]) for row in k_rows])
            color = fallback_colors[index % len(fallback_colors)]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                color=color,
                label=rf"k={sparsity}, $\lambda={lambda_value:g}$",
            )
        title = rf"{setting} convergence, $\|x\|_2={norm_x:g}$, n={fixed_n}"
    else:
        first_n = n_values[0]
        first_rows = sorted(
            [row for row in rows if int(row["n"]) == first_n],
            key=lambda row: int(row["m"]),
        )
        first_errors = np.array([float(row["final_relative_error_mean"]) for row in first_rows])
        reference_scale = first_errors[0] / (first_n / m_values[0])
        ax.plot(
            m_values,
            reference_scale * first_n / m_values,
            linestyle="--",
            linewidth=2.2,
            color="#111827",
            label=r"slope $n/m$",
        )
        for index, n in enumerate(n_values):
            n_rows = sorted(
                [row for row in rows if int(row["n"]) == n],
                key=lambda row: int(row["m"]),
            )
            xs = np.array([float(row["m"]) for row in n_rows])
            ys = np.array([float(row["final_relative_error_mean"]) for row in n_rows])
            color = colors.get(n, fallback_colors[index % len(fallback_colors)])
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2,
                color=color,
                label=rf"n={n}, $\lambda={lambda_value:g}$",
            )
        title = rf"{setting} convergence, $\|x\|_2={norm_x:g}$"
    ax.set_title(title)
    ax.set_xlabel("m")
    ax.set_ylabel("final relative error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Matplotlib is required to write PNG figures.") from exc
    return plt


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
