"""Demo: compare count-based vs spectral norm calibration."""

from plots import (
    plot_calibration_curves,
    plot_empirical_vs_theory,
    plot_norm_estimation_results,
    plot_norm_scatter,
)
from spectral_comparison import run_norm_estimation_experiment, run_norm_estimation_trial


def main():
    cfg = {
        "n": 20,
        "m_list": [100, 300, 1000, 3000],
        "norm_x": 2.0,
        "dist_param": 3.0,
        "trials": 40,
        "seed": 42,
    }

    print("Plotting calibration curves f_count and f_spectral ...")
    plot_calibration_curves(r_max=3.0)

    print("Plotting empirical statistics against theory ...")
    plot_empirical_vs_theory(
        n=cfg["n"],
        m=1000,
        norm_x=cfg["norm_x"],
        dist_param=cfg["dist_param"],
        trials=200,
        seed=cfg["seed"],
    )

    print(
        "Running norm-estimation experiment: "
        f"n={cfg['n']}, ||x||={cfg['norm_x']}, lambda={cfg['dist_param']}"
    )
    results = run_norm_estimation_experiment(**cfg)
    plot_norm_estimation_results(
        results,
        title_prefix=f"n={cfg['n']}, ||x||={cfg['norm_x']}, lambda={cfg['dist_param']}",
    )

    print("Scatter for m=1000 ...")
    trials = [
        run_norm_estimation_trial(
            n=cfg["n"],
            m=1000,
            norm_x=cfg["norm_x"],
            dist_param=cfg["dist_param"],
            seed=cfg["seed"] + t,
        )
        for t in range(30)
    ]
    plot_norm_scatter(trials)


if __name__ == "__main__":
    main()
