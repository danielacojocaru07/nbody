import numpy as np
import torch
from nbody.physics.equations import d_dt


def physics_informed_trajectory(model, state0, masses, steps, dt, device):
        """PINN: no stepping - positions at every t in one pass, velocities = dq/dt via autograd.
        Returns [steps + 1, 4N] ordered x1, y1, vx1, vy1, x2, ..."""
        S, N = steps + 1, len(masses)
        t = np.arange(S, dtype=np.float32)[:, None] * dt                                 # [S, 1]
        x = np.concatenate([t, np.tile(masses, (S, 1)), np.tile(state0, (S, 1))], axis=1)  # [S, 1+5N]
        with torch.enable_grad():                                                        # run_simulation is no_grad
            x = torch.from_numpy(x).to(device).requires_grad_(True)
            q = model(x)                                                                 # [S, 2N]
            v = d_dt(q, x)                                                               # [S, 2N]
        return torch.cat([q.view(S, N, 2), v.view(S, N, 2)], dim=2).reshape(S, 4 * N).detach().cpu().numpy()