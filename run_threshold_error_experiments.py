"""Run threshold-error experiments migrated from threshold_error_rhs.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from threshold_dithering_comparison import (
    SETTING_COMPRESSED,
    SETTING_UNSTRUCTURED,
    TAU_FIXED,
    TAU_UNIFORM,
    ThresholdDitheringConfig,
)
from threshold_error_experiments import (
    best_thresholds,
    log_norm_grid,
    plot_convergence_rate,
    plot_norm_sweep,
    plot_threshold_sweep,
    run_convergence_rate,
    run_norm_sweep,
    run_threshold_sweep,
    write_summary_csv,
)


SETTING_BOTH = "both"
DEFAULT_TAU_GRID = tuple(np.r_[0.01, 0.05, np.linspace(0.1, 3.0, 30)])
DEFAULT_LAMBDA_GRID = tuple(np.r_[0.01, 0.05, np.linspace(0.1, 6.0, 60)])
DEFAULT_RATE_M_VALUES = tuple(range(200, 4001, 300))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run threshold tuning, norm sweeps, and n/m convergence-rate "
            "experiments from threshold_error_rhs.ipynb."
        )
    )
    parser.add_argument(
        "--setting",
        choices=(SETTING_UNSTRUCTURED, SETTING_COMPRESSED, SETTING_BOTH),
        default=SETTING_BOTH,
        help="Signal model to run.",
    )
    parser.add_argument("--n", type=int, default=30, help="Ambient dimension.")
    parser.add_argument("--m", type=int, default=2000, help="Measurements for threshold/norm sweeps.")
    parser.add_argument(
        "--compressed-n",
        type=int,
        default=500,
        help="Ambient dimension for compressed runs.",
    )
    parser.add_argument(
        "--compressed-k",
        type=int,
        default=3,
        help="Sparsity for compressed runs.",
    )
    parser.add_argument("--norm", type=float, default=1.0, help="Fixed norm for threshold sweeps.")
    parser.add_argument("--trials", type=int, default=50, help="Trials per grid point.")
    parser.add_argument("--max-iter", type=int, default=500, help="Gradient steps per trial.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--tau-grid",
        type=float,
        nargs="+",
        default=DEFAULT_TAU_GRID,
        help="Fixed-threshold tau grid. Defaults to 0.01, 0.05 plus np.linspace(0.1, 3.0, 30).",
    )
    parser.add_argument(
        "--lambda-grid",
        type=float,
        nargs="+",
        default=DEFAULT_LAMBDA_GRID,
        help="Dithered lambda grid. Defaults to 0.01, 0.05 plus np.linspace(0.1, 6.0, 60).",
    )
    parser.add_argument(
        "--fixed-tau",
        type=float,
        default=None,
        help="Tau for norm sweep. Defaults to threshold-sweep minimizer.",
    )
    parser.add_argument(
        "--fixed-lambda",
        type=float,
        default=None,
        help="Lambda for norm sweep. Defaults to threshold-sweep minimizer.",
    )
    parser.add_argument(
        "--rate-lambda",
        type=float,
        default=1.4,
        help="Fixed lambda for convergence-rate curves.",
    )
    parser.add_argument(
        "--rate-n-values",
        type=int,
        nargs="+",
        default=(30, 60),
        help="Ambient dimensions for convergence-rate curves.",
    )
    parser.add_argument(
        "--compressed-rate-k-values",
        type=int,
        nargs="+",
        default=(3, 6),
        help="Sparsity values for compressed convergence-rate curves.",
    )
    parser.add_argument(
        "--rate-m-values",
        type=int,
        nargs="+",
        default=DEFAULT_RATE_M_VALUES,
        help="Measurement counts for convergence-rate curves.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "threshold_error",
        help="Directory for CSV and PNG outputs.",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Write CSVs but skip PNG figures.")
    parser.add_argument("--quick", action="store_true", help="Run a small smoke-test configuration.")
    return parser.parse_args()


def settings_from_args(setting: str) -> tuple[str, ...]:
    if setting == SETTING_BOTH:
        return (SETTING_UNSTRUCTURED, SETTING_COMPRESSED)
    return (setting,)


def main() -> None:
    args = parse_args()
    if args.quick:
        args.n = 16
        args.m = 64
        args.compressed_n = 18
        args.compressed_k = 3
        args.trials = 1
        args.max_iter = 5
        args.tau_grid = [0.5, 1.0]
        args.lambda_grid = [0.5, 1.0]
        args.rate_n_values = [16, 24]
        args.compressed_rate_k_values = [3, 6]
        args.rate_m_values = [32, 48, 64]

    tau_grid = np.array(args.tau_grid, dtype=float)
    lambda_grid = np.array(args.lambda_grid, dtype=float)
    norm_grid = log_norm_grid()
    rate_m_values = np.array(args.rate_m_values, dtype=int)
    output_dir = args.output_dir

    for setting in settings_from_args(args.setting):
        if setting == SETTING_COMPRESSED:
            n = args.compressed_n or args.n
            sparsity = args.compressed_k
            rate_n_values = (n,)
            rate_sparsity_values = tuple(args.compressed_rate_k_values)
        else:
            n = args.n
            sparsity = args.compressed_k
            rate_n_values = tuple(args.rate_n_values)
            rate_sparsity_values = None
        cfg = ThresholdDitheringConfig(
            n=n,
            sparsity=sparsity,
            tau_value=1.0,
            trials=args.trials,
            max_iter=args.max_iter,
            seed=args.seed,
        )
        setting_dir = output_dir / setting
        if setting == SETTING_COMPRESSED:
            print(
                f"Running {setting}: n={cfg.n}, k={cfg.sparsity}, m={args.m}, "
                f"trials={cfg.trials}, max_iter={cfg.max_iter}"
            )
        else:
            print(
                f"Running {setting}: n={cfg.n}, m={args.m}, "
                f"trials={cfg.trials}, max_iter={cfg.max_iter}"
            )

        threshold_rows = run_threshold_sweep(
            cfg=cfg,
            setting=setting,
            tau_grid=tau_grid,
            lambda_grid=lambda_grid,
            m=args.m,
            norm_x=args.norm,
            progress=True,
        )
        thresholds = best_thresholds(threshold_rows)
        fixed_tau = thresholds[TAU_FIXED] if args.fixed_tau is None else args.fixed_tau
        fixed_lambda = thresholds[TAU_UNIFORM] if args.fixed_lambda is None else args.fixed_lambda

        threshold_csv = setting_dir / "threshold_sweep.csv"
        threshold_png = setting_dir / "threshold_sweep.png"
        write_summary_csv(threshold_rows, threshold_csv)
        if not args.skip_plots:
            plot_threshold_sweep(threshold_rows, threshold_png)

        print(
            f"  best tau={thresholds[TAU_FIXED]:.4g}, "
            f"best lambda={thresholds[TAU_UNIFORM]:.4g}"
        )

        norm_rows = run_norm_sweep(
            cfg=cfg,
            setting=setting,
            fixed_tau=fixed_tau,
            fixed_lambda=fixed_lambda,
            norm_grid=norm_grid,
            m=args.m,
            progress=True,
        )
        norm_csv = setting_dir / "norm_sweep.csv"
        norm_png = setting_dir / "norm_sweep.png"
        write_summary_csv(norm_rows, norm_csv)
        if not args.skip_plots:
            plot_norm_sweep(norm_rows, norm_png)

        rate_rows = run_convergence_rate(
            setting=setting,
            n_values=rate_n_values,
            m_values=rate_m_values,
            lambda_value=args.rate_lambda,
            norm_x=args.norm,
            sparsity=sparsity,
            sparsity_values=rate_sparsity_values,
            trials=args.trials,
            max_iter=args.max_iter,
            seed=args.seed + 314_159,
            progress=True,
        )
        rate_csv = setting_dir / "convergence_rate.csv"
        rate_png = setting_dir / "convergence_rate.png"
        write_summary_csv(rate_rows, rate_csv)
        if not args.skip_plots:
            plot_convergence_rate(rate_rows, rate_png)

        print(f"  wrote {threshold_csv}")
        print(f"  wrote {norm_csv}")
        print(f"  wrote {rate_csv}")
        if not args.skip_plots:
            print(f"  wrote {threshold_png}")
            print(f"  wrote {norm_png}")
            print(f"  wrote {rate_png}")


if __name__ == "__main__":
    main()
