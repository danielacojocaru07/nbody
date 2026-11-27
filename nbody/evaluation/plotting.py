import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history, run_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (normalised)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "loss.pdf", dpi=100)
    plt.close(fig)


def plot_trajectories(true, pred, N, run_dir, integrator="true"):
    """x-y trajectories of every body: ground truth (solid) vs rollout (dashed)."""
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