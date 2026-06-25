"""Run fixed-threshold vs uniform-dithering experiments across signal norms."""

from __future__ import annotations

import argparse
from pathlib import Path

from threshold_dithering_comparison import (
    ThresholdDitheringConfig,
    plot_default_metrics,
    run_threshold_dithering_experiment,
    write_summary_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed thresholds and uniform dithering for dense "
            "unstructured and sparse compressed one-bit phase retrieval."
        )
    )
    parser.add_argument("--quick", action="store_true", help="Run a small smoke-test grid.")
    parser.add_argument("--trials", type=int, default=None, help="Number of trials per grid point.")
    parser.add_argument("--max-iter", type=int, default=None, help="Gradient iterations per trial.")
    parser.add_argument("--n", type=int, default=80, help="Ambient dimension.")
    parser.add_argument("--sparsity", type=int, default=8, help="Sparsity for compressed setting.")
    parser.add_argument("--m-factor", type=float, default=8.0, help="Measurement multiplier.")
    parser.add_argument("--tau", type=float, default=1.0, help="Fixed threshold / uniform upper bound.")
    parser.add_argument(
        "--norms",
        type=float,
        nargs="+",
        default=None,
        help="Signal norms to test.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "threshold_dithering",
        help="Directory for CSV and plots.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ThresholdDitheringConfig:
    if args.quick:
        return ThresholdDitheringConfig(
            n=32,
            sparsity=4,
            norm_values=(0.1, 0.5, 1.0),
            tau_value=args.tau,
            m_factor=5.0,
            trials=2 if args.trials is None else args.trials,
            max_iter=40 if args.max_iter is None else args.max_iter,
        )

    return ThresholdDitheringConfig(
        n=args.n,
        sparsity=args.sparsity,
        norm_values=tuple(args.norms or (0.1, 0.25, 0.5, 1.0, 2.0)),
        tau_value=args.tau,
        m_factor=args.m_factor,
        trials=10 if args.trials is None else args.trials,
        max_iter=250 if args.max_iter is None else args.max_iter,
    )


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    header = (
        "setting      tau       ||x||   m     pos_rate   init_err   final_err  norm_err  supp_rec"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        support = row["support_recall_mean"]
        support_text = "   --   " if support != support else f"{float(support):7.3f}"
        print(
            f"{str(row['setting']):<12} "
            f"{str(row['tau_mode']):<8} "
            f"{float(row['norm_x']):5.2f} "
            f"{int(row['m']):5d} "
            f"{float(row['positive_rate_mean']):9.3f} "
            f"{float(row['init_relative_error_mean']):9.3f} "
            f"{float(row['final_relative_error_mean']):9.3f} "
            f"{float(row['norm_relative_error_mean']):8.3f} "
            f"{support_text}"
        )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    output_dir = args.output_dir

    print(
        "Running threshold/dithering comparison: "
        f"n={cfg.n}, k={cfg.sparsity}, norms={cfg.norm_values}, "
        f"trials={cfg.trials}, max_iter={cfg.max_iter}"
    )
    rows = run_threshold_dithering_experiment(cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    write_summary_csv(rows, csv_path)
    try:
        plot_default_metrics(rows, output_dir)
        plot_message = f"Wrote plots to {output_dir}"
    except ImportError as exc:
        plot_message = f"Skipped plots: {exc}"

    print_summary(rows)
    print(f"\nWrote summary to {csv_path}")
    print(plot_message)


if __name__ == "__main__":
    main()
