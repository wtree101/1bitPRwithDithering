Code extracted from the one-bit notebooks and organized as modules.

Run demos from the code directory:

    python run_experiments.py

Modules:
- data.py: data generation utilities
- losses.py: loss functions and gradients
- optim.py: optimization, spectral init, calibration curves f_count / f_spectral
- spectral_comparison.py: count vs spectral norm-estimation experiments
- threshold_dithering_comparison.py: fixed-threshold vs uniform-dithering comparison over signal norms
- threshold_error_experiments.py: scriptable threshold-error notebook experiments
- experiments.py: experiment runners
- plots.py: plotting helpers

Spectral norm calibration comparison:

    python run_spectral_comparison.py

Fixed threshold vs uniform dithering over different signal norms:

    python run_threshold_dithering_comparison.py

Fixed-norm error vs number of measurements:

    python run_error_vs_m.py --setting unstructured --norm 1.0
    python run_error_vs_m.py --setting compressed --norm 1.0

The default `m` sweep is geometrically spaced on the same ambient scale for
both settings (`m = factor * n`); the SVG also includes a dashed reference line:
`n/m` for unstructured runs and `k/m` for compressed runs. To control the sweep
explicitly:

The runner writes `summary.csv`, `final_relative_error.png`, and
`final_relative_error.svg`. If Matplotlib is available, the PNG is rendered
directly with Matplotlib; otherwise the runner falls back to SVG conversion.

    python run_error_vs_m.py --setting compressed --norm 1.0 --m-min-factor 2 --m-max-factor 16 --m-points 8

For a faster exploratory run, reduce trials / iterations / grid size:

    python run_error_vs_m.py --setting unstructured --norm 1.0 --trials 3 --max-iter 100 --m-points 6

For a quick smoke test:

    python run_threshold_dithering_comparison.py --quick
    python run_error_vs_m.py --quick --setting compressed --norm 1.0

This comparison uses the existing one-bit phase retrieval observation model
`sign(|Ax| - tau)`. The "unstructured" setting uses dense signals with
`m proportional to n`; the "compressed" setting uses k-sparse signals with
`m proportional to k log(n/k)` and projected gradient steps.

Threshold-error notebook experiments:

    python run_threshold_error_experiments.py

This runner is the script version of `threshold_error_rhs.ipynb`. It writes CSV
summaries and PNG figures for:

- threshold tuning over fixed `tau` and uniform-dithering `lambda`
- norm sweeps using the minimizing `tau` / `lambda`
- log-log convergence-rate curves versus `m`, with a reference `n/m` slope

Run only one signal model:

    python run_threshold_error_experiments.py --setting unstructured
    python run_threshold_error_experiments.py --setting compressed

When running both signal models, the compressed/sparse case can use its own
ambient dimension and sparsity:

    python run_threshold_error_experiments.py --setting both --n 40 --compressed-n 80 --compressed-k 12

The unstructured case uses `--n`; the compressed case uses `--compressed-n` and
`--compressed-k`.

The convergence-rate experiment uses fixed `lambda=1.4` by default and compares
`n=40` and `n=80` over `m=40, ..., 2000`. Override these values as needed:

    python run_threshold_error_experiments.py --rate-lambda 1.4 --rate-n-values 40 80 --rate-m-values 40 80 160 320 640 1280 2000

For compressed convergence-rate curves, `n` is fixed by `--compressed-n` and
the runner varies `k` with `--compressed-rate-k-values`:

    python run_threshold_error_experiments.py --setting both --compressed-n 500 --compressed-rate-k-values 3 6

For a quick smoke test that skips PNG rendering:

    python run_threshold_error_experiments.py --quick --skip-plots

By default outputs are written under `outputs/threshold_error/<setting>/`:

- `threshold_sweep.csv` and `threshold_sweep.png`
- `norm_sweep.csv` and `norm_sweep.png`
- `convergence_rate.csv` and `convergence_rate.png`
