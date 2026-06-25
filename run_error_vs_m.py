"""Run fixed-threshold vs uniform-dithering error curves over m."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from threshold_dithering_comparison import (
    SETTING_COMPRESSED,
    SETTING_UNSTRUCTURED,
    ThresholdDitheringConfig,
    default_error_vs_m_values,
    run_error_vs_m_experiment,
    write_error_vs_m_png,
    write_error_vs_m_svg,
    write_summary_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot final recovery error vs m for a fixed signal norm."
    )
    parser.add_argument(
        "--setting",
        choices=(SETTING_UNSTRUCTURED, SETTING_COMPRESSED),
        default=SETTING_UNSTRUCTURED,
        help="Signal model to use.",
    )
    parser.add_argument("--norm", type=float, default=1.0, help="Ground-truth signal norm.")
    parser.add_argument("--n", type=int, default=80, help="Ambient dimension.")
    parser.add_argument("--sparsity", type=int, default=8, help="Sparsity for compressed setting.")
    parser.add_argument("--trials", type=int, default=10, help="Trials per m value.")
    parser.add_argument("--max-iter", type=int, default=250, help="Gradient steps per trial.")
    parser.add_argument("--tau", type=float, default=1.0, help="Fixed threshold / uniform upper bound.")
    parser.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=None,
        help="Explicit m grid. Defaults depend on the setting.",
    )
    parser.add_argument(
        "--m-min-factor",
        type=float,
        default=None,
        help=(
            "Smallest log-grid multiplier. Multiplies n for unstructured and "
            "k log(en/k) for compressed."
        ),
    )
    parser.add_argument(
        "--m-max-factor",
        type=float,
        default=None,
        help=(
            "Largest log-grid multiplier. Multiplies n for unstructured and "
            "k log(en/k) for compressed."
        ),
    )
    parser.add_argument(
        "--m-points",
        type=int,
        default=None,
        help="Number of geometrically spaced m values.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "error_vs_m",
        help="Directory for CSV and figure output.",
    )
    parser.add_argument("--quick", action="store_true", help="Run a small smoke-test grid.")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ThresholdDitheringConfig:
    if args.quick:
        return ThresholdDitheringConfig(
            n=32,
            sparsity=4,
            tau_value=args.tau,
            trials=2,
            max_iter=40,
        )

    return ThresholdDitheringConfig(
        n=args.n,
        sparsity=args.sparsity,
        tau_value=args.tau,
        trials=args.trials,
        max_iter=args.max_iter,
    )


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    header = "tau       m      final_err  init_err   pos_rate   norm_err  supp_rec"
    print(header)
    print("-" * len(header))
    for row in rows:
        support = row["support_recall_mean"]
        support_text = "   --   " if support != support else f"{float(support):7.3f}"
        print(
            f"{str(row['tau_mode']):<8} "
            f"{int(row['m']):6d} "
            f"{float(row['final_relative_error_mean']):9.3f} "
            f"{float(row['init_relative_error_mean']):8.3f} "
            f"{float(row['positive_rate_mean']):9.3f} "
            f"{float(row['norm_relative_error_mean']):8.3f} "
            f"{support_text}"
        )


def convert_svg_to_png(svg_path: Path, png_path: Path) -> bool:
    magick = shutil.which("magick") or shutil.which("convert")
    if magick is None:
        return False

    cache_dir = png_path.parent / ".fontconfig-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(cache_dir)

    subprocess.run(
        [magick, str(svg_path), str(png_path)],
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return True


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    if args.m_values is not None:
        m_values = tuple(args.m_values)
    else:
        default_points = 8
        if args.quick:
            default_points = 5
        max_factor = args.m_max_factor
        if args.quick and max_factor is None:
            max_factor = 12.0
        m_values = default_error_vs_m_values(
            args.setting,
            cfg.n,
            cfg.sparsity,
            min_factor=args.m_min_factor,
            max_factor=max_factor,
            num_points=args.m_points or default_points,
        )
    output_dir = args.output_dir / args.setting / f"norm_{args.norm:g}"

    print(
        "Running error-vs-m comparison: "
        f"setting={args.setting}, n={cfg.n}, k={cfg.sparsity}, "
        f"||x||={args.norm}, trials={cfg.trials}, m_values={m_values}"
    )
    rows = run_error_vs_m_experiment(
        cfg,
        setting=args.setting,
        norm_x=args.norm,
        m_values=m_values,
        progress=True,
    )

    csv_path = output_dir / "summary.csv"
    svg_path = output_dir / "final_relative_error.svg"
    png_path = output_dir / "final_relative_error.png"
    write_summary_csv(rows, csv_path)
    write_error_vs_m_svg(rows, svg_path, n=cfg.n, sparsity=cfg.sparsity)
    png_method = "matplotlib"
    try:
        write_error_vs_m_png(rows, png_path, n=cfg.n, sparsity=cfg.sparsity)
        wrote_png = True
    except ImportError:
        png_method = "ImageMagick SVG conversion"
        wrote_png = convert_svg_to_png(svg_path, png_path)

    print_summary(rows)
    print(f"\nWrote summary to {csv_path}")
    print(f"Wrote SVG figure to {svg_path}")
    if wrote_png:
        print(f"Wrote PNG figure to {png_path} ({png_method})")
    else:
        print("Skipped PNG figure: ImageMagick was not found.")


if __name__ == "__main__":
    main()
