"""Compare fixed thresholds and uniform dithering across signal norms.

The unstructured setting uses dense signals with m proportional to n. The
compressed setting uses k-sparse signals with m proportional to k log(n / k)
and projected gradient steps.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from optim import (
    compute_dist,
    gradient_descent,
    phase_retrieval_inner_products,
    projected_gradient_descent,
    sparse_spectral_initialization,
    sparse_support_recall,
    spectral_initialization,
)


SETTING_UNSTRUCTURED = "unstructured"
SETTING_COMPRESSED = "compressed"
TAU_FIXED = "fixed"
TAU_UNIFORM = "uniform"


@dataclass(frozen=True)
class ThresholdDitheringConfig:
    n: int = 80
    sparsity: int = 8
    norm_values: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0)
    tau_value: float = 1.0
    m_factor: float = 8.0
    trials: int = 10
    max_iter: int = 250
    seed: int = 0
    tau_modes: tuple[str, ...] = (TAU_FIXED, TAU_UNIFORM)
    settings: tuple[str, ...] = (SETTING_UNSTRUCTURED, SETTING_COMPRESSED)


@dataclass(frozen=True)
class TrialMetrics:
    setting: str
    tau_mode: str
    n: int
    sparsity: int
    norm_x: float
    m: int
    trial: int
    positive_rate: float
    init_relative_error: float
    final_relative_error: float
    norm_relative_error: float
    support_recall: float | None


def measurement_count(setting: str, n: int, sparsity: int, m_factor: float) -> int:
    if setting == SETTING_UNSTRUCTURED:
        return max(1, int(round(m_factor * n)))
    if setting == SETTING_COMPRESSED:
        complexity = sparsity * math.log(math.e * n / sparsity)
        return max(sparsity + 1, int(round(m_factor * complexity)))
    raise ValueError(f"Unknown setting: {setting}")


def generate_signal(
    n: int,
    norm_x: float,
    setting: str,
    sparsity: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if setting == SETTING_UNSTRUCTURED:
        x = rng.standard_normal(n)
    elif setting == SETTING_COMPRESSED:
        if not 1 <= sparsity <= n:
            raise ValueError("sparsity must be between 1 and n")
        x = np.zeros(n)
        support = rng.choice(n, size=sparsity, replace=False)
        x[support] = rng.standard_normal(sparsity)
    else:
        raise ValueError(f"Unknown setting: {setting}")

    return x / (np.linalg.norm(x) + 1e-12) * norm_x


def generate_phase_retrieval_labels(
    x: np.ndarray,
    A: np.ndarray,
    tau_mode: str,
    tau_value: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    m = A.shape[0]
    if tau_mode == TAU_FIXED:
        tau = tau_value * np.ones(m)
    elif tau_mode == TAU_UNIFORM:
        tau = rng.uniform(0.0, tau_value, size=m)
    else:
        raise ValueError(f"Unknown tau mode: {tau_mode}")

    y = np.sign(np.abs(phase_retrieval_inner_products(A, x)) - tau)
    y[y == 0.0] = 1.0
    return y, tau


def run_trial_group(
    cfg: ThresholdDitheringConfig,
    setting: str,
    norm_x: float,
    trial: int,
    m: int | None = None,
) -> list[TrialMetrics]:
    m = m or measurement_count(setting, cfg.n, cfg.sparsity, cfg.m_factor)
    rng = np.random.default_rng(
        cfg.seed + 10_000 * trial + 100 * int(100 * norm_x) + 1_000_000 * m
    )
    x_true = generate_signal(cfg.n, norm_x, setting, cfg.sparsity, rng)
    A = rng.standard_normal((m, cfg.n))
    true_norm = np.linalg.norm(x_true)

    metrics = []
    for tau_mode in cfg.tau_modes:
        y, tau = generate_phase_retrieval_labels(x_true, A, tau_mode, cfg.tau_value, rng)
        if setting == SETTING_COMPRESSED:
            x_init = sparse_spectral_initialization(
                A,
                y,
                tau,
                tau_mode=tau_mode,
                dist_param=cfg.tau_value,
                sparsity=cfg.sparsity,
                estimate_norm=True,
                norm_method="count",
            )
            x_final = projected_gradient_descent(
                x_init=x_init,
                A=A,
                y=y,
                tau=tau,
                tau_mode=tau_mode,
                dist_param=cfg.tau_value,
                x_true=x_true,
                sparsity=cfg.sparsity,
                max_iter=cfg.max_iter,
                optimize_on_support=True,
            )
            support_recall = sparse_support_recall(x_final, x_true, cfg.sparsity)
        else:
            x_init = spectral_initialization(
                A,
                y,
                tau,
                tau_mode=tau_mode,
                dist_param=cfg.tau_value,
                estimate_norm=True,
                norm_method="count",
            )
            x_final, _ = gradient_descent(
                x_init=x_init,
                A=A,
                y=y,
                tau=tau,
                tau_mode=tau_mode,
                dist_param=cfg.tau_value,
                x_true=x_true,
                max_iter=cfg.max_iter,
            )
            support_recall = None

        metrics.append(
            TrialMetrics(
                setting=setting,
                tau_mode=tau_mode,
                n=cfg.n,
                sparsity=cfg.sparsity,
                norm_x=norm_x,
                m=m,
                trial=trial,
                positive_rate=float(np.mean(y == 1.0)),
                init_relative_error=float(compute_dist(x_init, x_true) / true_norm),
                final_relative_error=float(compute_dist(x_final, x_true) / true_norm),
                norm_relative_error=float(abs(np.linalg.norm(x_init) - true_norm) / true_norm),
                support_recall=support_recall,
            )
        )

    return metrics


def aggregate_metrics(trials: list[TrialMetrics]) -> list[dict[str, float | int | str]]:
    groups: dict[tuple[str, str, int, int, float, int], list[TrialMetrics]] = {}
    for item in trials:
        groups.setdefault(
            (item.setting, item.tau_mode, item.n, item.sparsity, item.norm_x, item.m),
            [],
        ).append(item)

    rows: list[dict[str, float | int | str]] = []
    for (setting, tau_mode, n, sparsity, norm_x, m), items in sorted(groups.items()):
        row: dict[str, float | int | str] = {
            "setting": setting,
            "tau_mode": tau_mode,
            "n": n,
            "sparsity": sparsity,
            "norm_x": norm_x,
            "m": m,
            "trials": len(items),
        }

        for metric in (
            "positive_rate",
            "init_relative_error",
            "final_relative_error",
            "norm_relative_error",
        ):
            values = np.array([getattr(item, metric) for item in items], dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))

        support_values = [item.support_recall for item in items if item.support_recall is not None]
        if support_values:
            values = np.array(support_values, dtype=float)
            row["support_recall_mean"] = float(np.mean(values))
            row["support_recall_std"] = float(np.std(values))
        else:
            row["support_recall_mean"] = float("nan")
            row["support_recall_std"] = float("nan")

        rows.append(row)

    return rows


def run_threshold_dithering_experiment(
    cfg: ThresholdDitheringConfig,
) -> list[dict[str, float | int | str]]:
    trials: list[TrialMetrics] = []
    for setting in cfg.settings:
        for norm_x in cfg.norm_values:
            for trial in range(cfg.trials):
                trials.extend(run_trial_group(cfg, setting, norm_x, trial))
    return aggregate_metrics(trials)


def default_error_vs_m_values(
    setting: str,
    n: int,
    sparsity: int,
    min_factor: float | None = None,
    max_factor: float | None = None,
    num_points: int = 8,
) -> tuple[int, ...]:
    if setting in (SETTING_UNSTRUCTURED, SETTING_COMPRESSED):
        return log_spaced_m_values(
            base=n,
            min_factor=2.0 if min_factor is None else min_factor,
            max_factor=16.0 if max_factor is None else max_factor,
            num_points=num_points,
            min_m=1 if setting == SETTING_UNSTRUCTURED else sparsity + 1,
        )

    raise ValueError(f"Unknown setting: {setting}")


def log_spaced_m_values(
    *,
    base: float,
    min_factor: float,
    max_factor: float,
    num_points: int,
    min_m: int,
) -> tuple[int, ...]:
    if base <= 0.0:
        raise ValueError("base must be positive")
    if min_factor <= 0.0 or max_factor <= 0.0:
        raise ValueError("m factors must be positive")
    if min_factor > max_factor:
        raise ValueError("min_factor must be no larger than max_factor")
    if num_points < 2:
        raise ValueError("num_points must be at least 2")

    values = np.geomspace(min_factor * base, max_factor * base, num_points)
    return tuple(sorted({max(min_m, int(round(value))) for value in values}))


def run_error_vs_m_experiment(
    cfg: ThresholdDitheringConfig,
    *,
    setting: str,
    norm_x: float,
    m_values: tuple[int, ...] | None = None,
    progress: bool = False,
) -> list[dict[str, float | int | str]]:
    m_values = m_values or default_error_vs_m_values(setting, cfg.n, cfg.sparsity)

    trials: list[TrialMetrics] = []
    for index, m in enumerate(m_values, start=1):
        if progress:
            print(f"  m={m} ({index}/{len(m_values)})", flush=True)
        for trial in range(cfg.trials):
            trials.extend(run_trial_group(cfg, setting, norm_x, trial, m=m))
    return aggregate_metrics(trials)


def write_summary_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    if not rows:
        raise ValueError("No rows to write")

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    rows: list[dict[str, float | int | str]],
    metric: str,
    save_path: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Matplotlib is required for plotting; CSV output is still available.") from exc

    settings = sorted({str(row["setting"]) for row in rows})
    fig, axes = plt.subplots(1, len(settings), figsize=(6.4 * len(settings), 4.5), sharey=True)
    if len(settings) == 1:
        axes = [axes]

    for ax, setting in zip(axes, settings):
        setting_rows = [row for row in rows if row["setting"] == setting]
        for tau_mode in (TAU_FIXED, TAU_UNIFORM):
            mode_rows = sorted(
                [row for row in setting_rows if row["tau_mode"] == tau_mode],
                key=lambda row: float(row["norm_x"]),
            )
            if not mode_rows:
                continue

            x_vals = np.array([float(row["norm_x"]) for row in mode_rows])
            means = np.array([float(row[f"{metric}_mean"]) for row in mode_rows])
            stds = np.array([float(row[f"{metric}_std"]) for row in mode_rows])
            ax.errorbar(
                x_vals,
                means,
                yerr=stds,
                marker="o" if tau_mode == TAU_FIXED else "s",
                capsize=3,
                label=tau_mode,
            )

        ax.set_xscale("log")
        if "error" in metric:
            ax.set_yscale("log")
        ax.set_xlabel(r"$\|x\|_2$")
        ax.set_title(setting)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    axes[0].set_ylabel(metric.replace("_", " "))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_default_metrics(
    rows: list[dict[str, float | int | str]],
    output_dir: Path,
) -> None:
    for metric in (
        "positive_rate",
        "init_relative_error",
        "final_relative_error",
        "norm_relative_error",
    ):
        plot_metric(rows, metric, output_dir / f"{metric}.png")


def _svg_polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _scale_log(
    value: float,
    min_value: float,
    max_value: float,
    start: float,
    end: float,
) -> float:
    log_min = math.log10(min_value)
    log_max = math.log10(max_value)
    if abs(log_max - log_min) < 1e-12:
        return 0.5 * (start + end)
    return start + (math.log10(value) - log_min) / (log_max - log_min) * (end - start)


def _reference_for_setting(
    setting: str,
    n: int | None,
    sparsity: int | None,
) -> tuple[str | None, int | None]:
    if setting == SETTING_UNSTRUCTURED and n is not None:
        return "n/m", n
    if setting == SETTING_COMPRESSED and sparsity is not None:
        return "k/m", sparsity
    return None, None


def _error_vs_m_title(
    *,
    setting: str,
    norm_x: float | int | str,
    n: int | None,
    sparsity: int | None,
) -> str:
    title_parts = [f"Error vs m ({setting}", f"n={n}", f"||x||={norm_x}"]
    if setting == SETTING_COMPRESSED and sparsity is not None:
        title_parts.insert(2, f"k={sparsity}")
    return ", ".join(title_parts) + ")"


def write_error_vs_m_png(
    rows: list[dict[str, float | int | str]],
    save_path: Path,
    *,
    metric: str = "final_relative_error",
    n: int | None = None,
    sparsity: int | None = None,
    dpi: int = 220,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Matplotlib is required for direct PNG output.") from exc

    save_path.parent.mkdir(parents=True, exist_ok=True)
    setting = str(rows[0]["setting"])
    norm_x = rows[0]["norm_x"]
    reference_label, reference_numerator = _reference_for_setting(setting, n, sparsity)
    colors = {TAU_FIXED: "#1f77b4", TAU_UNIFORM: "#d62728"}

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=dpi)
    for tau_mode in (TAU_FIXED, TAU_UNIFORM):
        mode_rows = sorted(
            [row for row in rows if row["tau_mode"] == tau_mode],
            key=lambda row: float(row["m"]),
        )
        if not mode_rows:
            continue

        m_vals = np.array([float(row["m"]) for row in mode_rows])
        means = np.array([float(row[f"{metric}_mean"]) for row in mode_rows])
        stds = np.array([float(row[f"{metric}_std"]) for row in mode_rows])
        ax.errorbar(
            m_vals,
            np.maximum(means, 1e-12),
            yerr=stds,
            marker="o" if tau_mode == TAU_FIXED else "s",
            markersize=6,
            linewidth=2.4,
            capsize=3,
            color=colors[tau_mode],
            label=tau_mode,
        )

    if reference_label is not None and reference_numerator is not None:
        m_grid = np.array(sorted({float(row["m"]) for row in rows}))
        ax.plot(
            m_grid,
            reference_numerator / m_grid,
            linestyle="--",
            linewidth=2.0,
            color="#333333",
            label=reference_label,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("m", fontsize=18)
    ax.set_ylabel(metric.replace("_", " "), fontsize=18)
    ax.set_title(
        _error_vs_m_title(setting=setting, norm_x=norm_x, n=n, sparsity=sparsity),
        fontsize=18,
    )
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=15)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_error_vs_m_svg(
    rows: list[dict[str, float | int | str]],
    save_path: Path,
    *,
    metric: str = "final_relative_error",
    n: int | None = None,
    sparsity: int | None = None,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    m_values = sorted({float(row["m"]) for row in rows})
    setting = str(rows[0]["setting"])
    reference_label, reference_numerator = _reference_for_setting(setting, n, sparsity)

    y_values = [
        max(float(row[f"{metric}_mean"]), 1e-12)
        for row in rows
        if row[f"{metric}_mean"] == row[f"{metric}_mean"]
    ]
    if reference_numerator is not None:
        y_values.extend(reference_numerator / m for m in m_values)
    if not m_values or not y_values:
        raise ValueError("Cannot plot empty error-vs-m rows")

    width, height = 900, 580
    left, right, top, bottom = 105, 45, 58, 92
    title_font = 24
    tick_font = 24
    axis_font = 24
    legend_font = 24
    plot_width = width - left - right
    plot_height = height - top - bottom
    min_m, max_m = min(m_values), max(m_values)
    min_y = max(min(y_values) * 0.75, 1e-12)
    max_y = max(y_values) * 1.25
    if max_y <= min_y:
        max_y = min_y * 10.0

    colors = {TAU_FIXED: "#1f77b4", TAU_UNIFORM: "#d62728"}
    lines = []
    labels = []
    for tau_mode in (TAU_FIXED, TAU_UNIFORM):
        mode_rows = sorted(
            [row for row in rows if row["tau_mode"] == tau_mode],
            key=lambda row: float(row["m"]),
        )
        if not mode_rows:
            continue

        points = []
        for row in mode_rows:
            x = _scale_log(float(row["m"]), min_m, max_m, left, left + plot_width)
            y = _scale_log(
                max(float(row[f"{metric}_mean"]), 1e-12),
                min_y,
                max_y,
                top + plot_height,
                top,
            )
            points.append((x, y))

        color = colors[tau_mode]
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'points="{_svg_polyline(points)}" />'
        )
        lines.extend(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.2" fill="{color}" />'
            for x, y in points
        )
        labels.append((tau_mode, color))

    if reference_label is not None and reference_numerator is not None:
        color = "#333333"
        points = [
            (
                _scale_log(m, min_m, max_m, left, left + plot_width),
                _scale_log(reference_numerator / m, min_y, max_y, top + plot_height, top),
            )
            for m in m_values
        ]
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-dasharray="7 5" points="{_svg_polyline(points)}" />'
        )
        labels.append((reference_label, color))

    x_ticks = sorted({int(value) for value in m_values})
    if len(x_ticks) > 8:
        x_ticks = x_ticks[:: max(1, len(x_ticks) // 8)]
    y_ticks = [min_y, math.sqrt(min_y * max_y), max_y]

    tick_elements = []
    for m in x_ticks:
        x = _scale_log(m, min_m, max_m, left, left + plot_width)
        tick_elements.append(
            f'<line x1="{x:.2f}" y1="{top + plot_height}" x2="{x:.2f}" '
            f'y2="{top + plot_height + 6}" stroke="#333" />'
        )
        tick_elements.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 24}" '
            f'text-anchor="middle" font-size="{tick_font}">{m}</text>'
        )

    for value in y_ticks:
        y = _scale_log(value, min_y, max_y, top + plot_height, top)
        tick_elements.append(
            f'<line x1="{left - 6}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" '
            f'stroke="#333" />'
        )
        tick_elements.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="{tick_font}">{value:.2g}</text>'
        )
        tick_elements.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
            f'stroke="#ddd" stroke-dasharray="3 4" />'
        )

    legend = []
    for idx, (label, color) in enumerate(labels):
        y = top + 28 + 28 * idx
        legend.append(f'<line x1="{width - 175}" y1="{y}" x2="{width - 135}" y2="{y}" stroke="{color}" stroke-width="2.8" />')
        legend.append(f'<text x="{width - 122}" y="{y + 5}" font-size="{legend_font}">{label}</text>')

    norm_x = rows[0]["norm_x"]
    title = _error_vs_m_title(setting=setting, norm_x=norm_x, n=n, sparsity=sparsity)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white" />
<text x="{width / 2}" y="34" text-anchor="middle" font-size="{title_font}">{title}</text>
<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#333" />
{"".join(tick_elements)}
{"".join(lines)}
{"".join(legend)}
<text x="{left + plot_width / 2}" y="{height - 28}" text-anchor="middle" font-size="{axis_font}">m</text>
<text x="28" y="{top + plot_height / 2}" transform="rotate(-90 28 {top + plot_height / 2})" text-anchor="middle" font-size="{axis_font}">{metric.replace("_", " ")}</text>
</svg>
"""
    save_path.write_text(svg)
