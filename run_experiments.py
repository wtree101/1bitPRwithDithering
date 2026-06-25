from losses import get_loss_fn
from experiments import compare_losses_fixed_p, compare_p_overparam
from plots import plot_loglog_curves, plot_p_overparam, plot_loss_surface_3d


def demo_compare_losses_fixed_p():
    cfg = {
        "d": 10,
        "m_list": [20, 50, 100, 300, 500, ],
        "p": 4,
        "steps": 1000,
        "lr": 0.05,
        "lr_decay": 0.0,
        "trials": 3,
        "tau_mode": "uniform",
        "tau_lambda": 3.0,
        "label_mode": "sign",
        "loss_names": [
            "hinge_sqrt",
            "sqrt_sq_hinge",
            "adaptive_hinge",

        ],
        "loss_kwargs": {
            "sq_hinge": {"gamma": 0.0},
            "sqrt_sq_hinge": {"gamma": 0.0},
        },
    }
    curves = compare_losses_fixed_p(cfg)
    plot_loglog_curves(curves, title="Loss comparison (log-log)", ref_n=cfg["d"])


def demo_compare_p_overparam():
    cfg = {
        "d": 50,
        "m_list": [100, 200,  400,  800, 1600,3200],
        "p_list": [1, 2, 4, 8],
        "steps": 1500,
        "lr": 0.2,
        "lr_decay": 0.0,
        "trials": 5,
        "tau_mode": "uniform",
        "tau_lambda": 3.0,
        "label_mode": "sign",
        "loss_names": ["hinge_sqrt", "sqrt_sq_hinge", "adaptive_hinge", "logistic"],
        "loss_kwargs": {"sqrt_sq_hinge": {"gamma": 0.0}},
    }
    results = compare_p_overparam(cfg)
    plot_p_overparam(results)


def demo_plot_3d():
    loss_fn = get_loss_fn("hinge_sqrt")
    plot_loss_surface_3d(
        loss_fn,
        loss_name="hinge_sqrt",
        loss_kwargs={},
        d=2,
        p=1,
        m=1000,
        tau_mode="uniform",
        tau_lambda=3.0,
        label_mode="sign",
        seed=0,
    )


if __name__ == "__main__":
    #demo_compare_losses_fixed_p()
    #demo_compare_p_overparam()
    demo_plot_3d()
