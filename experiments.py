import numpy as np

from losses import get_loss_fn
from optim import run_subgrad_custom


def _aggregate_stats(errs):
    return float(np.mean(errs)), float(np.std(errs))


def compare_losses_fixed_p(cfg):
    d = cfg["d"]
    m_list = cfg["m_list"]
    p = cfg["p"]
    steps = cfg["steps"]
    lr = cfg["lr"]
    lr_decay = cfg.get("lr_decay", 0.0)
    trials = cfg["trials"]
    tau_mode = cfg.get("tau_mode", "uniform")
    tau_lambda = cfg.get("tau_lambda", 2.0)
    label_mode = cfg.get("label_mode", "sign")
    loss_names = cfg["loss_names"]
    loss_kwargs = cfg.get("loss_kwargs", {})

    curves = {name: {"m": [], "mean": [], "std": []} for name in loss_names}

    for m in m_list:
        for name in loss_names:
            loss_fn = get_loss_fn(name)
            errs = []
            for trial in range(trials):
                kwargs = loss_kwargs.get(name, {})
                out = run_subgrad_custom(
                    d=d,
                    m=m,
                    p=p,
                    loss_fn=lambda X, A, tau, y, label_mode="sign", _fn=loss_fn, _kw=kwargs: _fn(
                        X, A, tau, y, label_mode=label_mode, **_kw
                    ),
                    steps=steps,
                    lr=lr,
                    lr_decay=lr_decay,
                    tau_mode=tau_mode,
                    tau_lambda=tau_lambda,
                    label_mode=label_mode,
                    seed=trial,
                )
                errs.append(out["err_sign"])
            mean, std = _aggregate_stats(errs)
            curves[name]["m"].append(m)
            curves[name]["mean"].append(mean)
            curves[name]["std"].append(std)

    return curves


def compare_p_overparam(cfg):
    d = cfg["d"]
    m_list = cfg["m_list"]
    p_list = cfg["p_list"]
    steps = cfg["steps"]
    lr = cfg["lr"]
    lr_decay = cfg.get("lr_decay", 0.0)
    trials = cfg["trials"]
    tau_mode = cfg.get("tau_mode", "uniform")
    tau_lambda = cfg.get("tau_lambda", 2.0)
    label_mode = cfg.get("label_mode", "sign")
    loss_names = cfg["loss_names"]
    loss_kwargs = cfg.get("loss_kwargs", {})

    results = {name: {} for name in loss_names}

    for name in loss_names:
        loss_fn = get_loss_fn(name)
        results[name] = {p: {"m": [], "mean": [], "std": []} for p in p_list}
        for p in p_list:
            for m in m_list:
                errs = []
                for trial in range(trials):
                    kwargs = loss_kwargs.get(name, {})
                    out = run_subgrad_custom(
                        d=d,
                        m=m,
                        p=p,
                        loss_fn=lambda X, A, tau, y, label_mode="sign", _fn=loss_fn, _kw=kwargs: _fn(
                            X, A, tau, y, label_mode=label_mode, **_kw
                        ),
                        steps=steps,
                        lr=lr,
                        lr_decay=lr_decay,
                        tau_mode=tau_mode,
                        tau_lambda=tau_lambda,
                        label_mode=label_mode,
                        seed=trial,
                    )
                    errs.append(out["err_sign"])
                mean, std = _aggregate_stats(errs)
                results[name][p]["m"].append(m)
                results[name][p]["mean"].append(mean)
                results[name][p]["std"].append(std)

    return results
