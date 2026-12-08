import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history, run_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)   # epochs are 1-indexed
    ax.plot(epochs, history["train_loss"], label="train")
    ax.plot(epochs, history["val_loss"], label="val")

    best = history.get("best_epoch", 0)
    if best >= 1:
        ax.axvline(best, color="k", ls=":", lw=1)
        ax.scatter([best], [history["val_loss"][best - 1]], color="k", zorder=3, label=f"best epoch ({best})")

    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss.pdf", dpi=100)
    plt.close(fig)


def plot_trajectories(true, pred, N, run_dir, integrator="true"):
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(N):
        c = f"C{i}"
        ax.plot(true[:, 4*i], true[:, 4*i+1], color=c, ls="--", label=f"body {i+1} ({integrator})")
        ax.plot(pred[:, 4*i], pred[:, 4*i+1], color=c, label=f"body {i+1} (model)")

        ax.scatter(true[-1, 4 * i], true[-1, 4 * i + 1], facecolors='none', edgecolors=c, marker="o")  # end
        ax.scatter(pred[-1, 4 * i], pred[-1, 4 * i + 1], color=c, marker="o")  # end
    
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run_dir / "trajectories.pdf", dpi=150)
    plt.close(fig)

def plot_invariants(metrics, dt, run_dir, model_name, integrator="true"):
    inv = metrics["invariants"]
    err = metrics["error"]["pred"]
    scale = metrics["scale"]

    steps = len(inv["true"]["energy"])
    t = np.arange(steps) * dt

    true_e = np.asarray(inv["true"]["energy"], dtype=float)
    pred_e = np.asarray(inv["pred"]["energy"], dtype=float)

    true_p = np.linalg.norm(np.asarray(inv["true"]["linear_momentum"], dtype=float), axis=1)
    pred_p = np.linalg.norm(np.asarray(inv["pred"]["linear_momentum"], dtype=float), axis=1)

    true_l = np.asarray(inv["true"]["angular_momentum"], dtype=float)
    pred_l = np.asarray(inv["pred"]["angular_momentum"], dtype=float)

    abs_e = np.asarray(err["energy"]["abs"], dtype=float)
    abs_p = np.asarray(err["linear_momentum"]["abs"], dtype=float)
    abs_l = np.asarray(err["angular_momentum"]["abs"], dtype=float)

    s_e = float(np.asarray(scale["energy"], dtype=float).mean())
    s_l = float(np.asarray(scale["angular_momentum"], dtype=float).mean())

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    # Row 0: actual values
    axes[0, 0].plot(t, true_e, color="red", ls="--", label=integrator)
    axes[0, 0].plot(t, pred_e, color="red", label=model_name)
    axes[0, 0].set_title(f"Total Energy ({model_name})")
    axes[0, 0].set_ylabel(r"energy, $\text{M}_\text{U} \cdot \text{AU}^2 \cdot \text{T}_\text{U}^{-2}$")
    axes[0, 0].set_xlabel("time, TU")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(t, true_p, color="blue", ls="--", label=integrator)
    axes[0, 1].plot(t, pred_p, color="blue", label=model_name)
    axes[0, 1].set_title(f"Total Linear Momentum ({model_name})")
    axes[0, 1].set_ylabel(r"linear momentum, $\text{M}_\text{U} \cdot \text{AU} \cdot \text{T}_\text{U}^{-1}$")
    axes[0, 1].set_xlabel("time, TU")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[0, 2].plot(t, true_l, color="green", ls="--", label=integrator)
    axes[0, 2].plot(t, pred_l, color="green", label=model_name)
    axes[0, 2].set_title(f"Total Angular Momentum ({model_name})")
    axes[0, 2].set_ylabel(r"angular momentum, $\text{M}_\text{U} \cdot \text{AU}^2 \cdot \text{T}_\text{U}^{-1}$")
    axes[0, 2].set_xlabel("time, TU")
    axes[0, 2].grid(True)
    axes[0, 2].legend()

    # Row 1: errors
    axes[1, 0].plot(t, abs_e, color="red")
    axes[1, 0].set_title(f"Energy Error ({model_name})")
    axes[1, 0].set_ylabel(r"absolute error, $\text{M}_\text{U} \cdot \text{AU}^2 \cdot \text{T}_\text{U}^{-2}$")
    axes[1, 0].set_xlabel("time, TU")
    axes[1, 0].grid(True)
    sec_e = axes[1, 0].secondary_yaxis(
        "right",
        functions=(lambda y, s=s_e: 100.0 * y / max(s, 1e-12),
                   lambda y, s=s_e: y * max(s, 1e-12) / 100.0),
    )
    sec_e.set_ylabel("relative error, %")

    axes[1, 1].plot(t, abs_p, color="blue")
    axes[1, 1].set_title(f"Linear Momentum Error ({model_name})")
    axes[1, 1].set_ylabel(r"absolute error, $\text{M}_\text{U} \cdot \text{AU} \cdot \text{T}_\text{U}^{-1}$")
    axes[1, 1].set_xlabel("time, TU")
    axes[1, 1].grid(True)

    axes[1, 2].plot(t, abs_l, color="green")
    axes[1, 2].set_title(f"Angular Momentum Error ({model_name})")
    axes[1, 2].set_ylabel(r"absolute error, $\text{M}_\text{U} \cdot \text{AU}^2 \cdot \text{T}_\text{U}^{-1}$")
    axes[1, 2].set_xlabel("time, TU")
    axes[1, 2].grid(True)
    sec_l = axes[1, 2].secondary_yaxis(
        "right",
        functions=(lambda y, s=s_l: 100.0 * y / max(s, 1e-12),
                   lambda y, s=s_l: y * max(s, 1e-12) / 100.0),
    )
    sec_l.set_ylabel("relative error, %")

    fig.tight_layout()
    fig.savefig(run_dir / "invariants.pdf", dpi=150)
    plt.close(fig)