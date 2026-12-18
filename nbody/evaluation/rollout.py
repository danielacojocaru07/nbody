import numpy as np
import torch

import config
from ..physics.simulator import generate_bodies, simulate
from ..physics.invariants import trajectory_invariants
from nbody.evaluation.continous import physics_informed_trajectory


@torch.no_grad()
def run_simulation(model, steps, N, dt, device, stats, method=config.SIM_METHOD, seed=config.SEED):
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
    if layout == "physical":
        pred = physics_informed_trajectory(model, true[0], masses, steps, dt, device)
        return true, pred, masses, run_invariants(true, pred, masses, method)
    if layout not in ("flat", "graph", "sequence"):
        raise NotImplementedError(f"Rollout for layout '{layout}' is not implemented yet.")

    seq_len = stats["seq_len"] or getattr(config, "SEQ_LEN", 1)
    history = []

    for t in range(1, steps + 1):
        if layout == "graph":
            x = np.concatenate([masses[:, None], state.reshape(N, 4)], axis=1)  # [N, 5]
        elif layout == "sequence":
            cur = np.concatenate([masses, state])                               # [5N]
            history.append(cur)
            pad = max(0, seq_len - len(history))
            x = np.stack([history[0]] * pad + history[-seq_len:], axis=0)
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
    softened = method != "kepler"
    out = {"integrator": method, "steps": len(true) - 1, "invariants": {}, "error": {}, "drift": {}}

    inv = {name: trajectory_invariants(traj, masses, softened)
           for name, traj in (("true", true), ("pred", pred))}

    Q0 = {k: v[0] for k, v in inv["true"].items()}
    v0 = true[0].reshape(-1, 4)[:, 2:]
    nominal = {
        "energy": abs(Q0["energy"]),
        "linear_momentum": float((np.asarray(masses) * np.linalg.norm(v0, axis=1)).sum()),  # P(0) ~ 0, so use sum m|v|
        "angular_momentum": abs(Q0["angular_momentum"]),
    }
    nominal = {k: (s if s > 1e-15 else 1.0) for k, s in nominal.items()}
    out["scale"] = {k: float(s) for k, s in nominal.items()} 
    summ = lambda x: {"mean": float(x.mean()), "max": float(x.max()), "final": float(x[-1])}

    for name in ("true", "pred"):
        out["invariants"][name] = {k: v.tolist() for k, v in inv[name].items()}
        out["error"][name] = {}
        for k, q in inv[name].items():
            diff = q - Q0[k]
            abs_err = np.linalg.norm(diff.reshape(len(diff), -1), axis=1)   # scalar or 2-vector per step
            rel_err = abs_err / nominal[k]
            out["error"][name][k] = {"abs": abs_err.tolist(), "rel": rel_err.tolist(),
                                     "summary": {"abs": summ(abs_err), "rel": summ(rel_err)}}

        e = out["error"][name]
        out["drift"][name] = {
            "energy_rel_max": e["energy"]["summary"]["rel"]["max"],
            "angular_rel_max": e["angular_momentum"]["summary"]["rel"]["max"],
            "momentum_abs_max": e["linear_momentum"]["summary"]["abs"]["max"],
        }
    return out