import json
import random
from datetime import datetime

import numpy as np
import torch

import config


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_run_dir(model_name):
    run_dir = config.RUNS_DIR / f"{model_name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_checkpoint(model, history, run_dir, stats=None):
    torch.save({"model": model.state_dict(), "stats": stats}, run_dir / "model.pt")
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved checkpoint and history to {run_dir}")


def save_rollout(run_dir, true, pred, masses, N, dt, method, metrics):
    data = {"N": N, "dt": dt, "integrator": method,
            "masses": masses.tolist(),
            "true": true.tolist(),      # [steps + 1, 4N]
            "pred": pred.tolist(),
            **metrics}                  # integrator, steps, invariants, drift, error
    with open(run_dir / "rollout.json", "w") as f:
        json.dump(data, f)
    print(f"saved rollout data to {run_dir}")