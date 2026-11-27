import numpy as np
import torch

import config
from ..physics.simulator import generate_bodies, simulate
from ..physics.invariants import trajectory_invariants


@torch.no_grad()
def run_simulation(model, steps, N, dt, device, stats, 
                   method=config.SIM_METHOD, seed=config.SEED):
    """Validation rollout, like the notebook: draw a random initial configuration,
    simulate the ground truth with the numerical method (RK4 by default), then let the
    model roll out from the same initial state, feeding its own predictions back in.

    Returns (true_traj, pred_traj), each [steps + 1, 4N] ordered x1, y1, vx1, vy1, x2, ...
    """
    bodies = generate_bodies(N, method, seed=seed)
    traj, masses = simulate(bodies, steps, method, dt=dt)
    true = traj.reshape(steps + 1, 4 * N).astype(np.float32)
    masses = masses.astype(np.float32)

    model.eval()
    pred = np.zeros_like(true)
    pred[0] = state = true[0]

    layout = stats["layout"]
    if layout not in ("flat", "graph"):
        raise NotImplementedError(f"Rollout for layout '{layout}' is not implemented yet.")

    for t in range(1, steps + 1):
        if layout == "graph":
            x = np.concatenate([masses[:, None], state.reshape(N, 4)], axis=1)  # [N, 5]
        else:
            x = np.concatenate([masses, state])                                 # [5N]

        x = (x - stats["x_mean"]) / stats["x_std"]
        out = model(torch.from_numpy(x).float().unsqueeze(0).to(device)).cpu().numpy()[0]

        delta = out * stats["y_std"] + stats["y_mean"]  # denormalize before flattening
        state = state + delta.reshape(-1)
        pred[t] = state

    metrics = run_invariants(true, pred, masses, method)
    return true, pred, masses, metrics


def run_invariants(true, pred, masses, method):
    """Invariants over the rollout, drift summaries and pred-vs-true errors (JSON-ready)."""
    softened = method != "kepler"
    eps = 1e-12
    out = {"integrator": method, "steps": len(true) - 1,
           "invariants": {}, "drift": {}, "error": {}}

    inv = {}
    for name, traj in (("true", true), ("pred", pred)):
        inv[name] = trajectory_invariants(traj, masses, softened)
        out["invariants"][name] = {k: v.tolist() for k, v in inv[name].items()}

        E, p, L = (inv[name][k] for k in ("energy", "linear_momentum", "angular_momentum"))
        out["drift"][name] = {
            "energy_rel_max": float(np.max(np.abs(E - E[0])) / max(abs(E[0]), eps)),
            "angular_rel_max": float(np.max(np.abs(L - L[0])) / max(abs(L[0]), eps)),
            "momentum_abs_max": float(np.max(np.linalg.norm(p - p[0], axis=1))),
        }

    # pred vs true, per step
    t, p = inv["true"], inv["pred"]
    s = true.reshape(len(true), -1, 4)
    p_scale = (np.asarray(masses)[None] * np.linalg.norm(s[..., 2:], axis=-1)).sum(1)  # sum m|v|

    abs_err = {
        "energy": np.abs(p["energy"] - t["energy"]),
        "linear_momentum": np.linalg.norm(p["linear_momentum"] - t["linear_momentum"], axis=1),
        "angular_momentum": np.abs(p["angular_momentum"] - t["angular_momentum"]),
    }
    scale = {
        "energy": np.abs(t["energy"]),
        "linear_momentum": p_scale,
        "angular_momentum": np.abs(t["angular_momentum"]),
    }
    for k, a in abs_err.items():
        r = a / np.maximum(scale[k], eps)
        summ = lambda x: {"mean": float(x.mean()), "max": float(x.max()), "final": float(x[-1])}
        out["error"][k] = {"abs": a.tolist(), "rel": r.tolist(),
                           "summary": {"abs": summ(a), "rel": summ(r)}}
    return out