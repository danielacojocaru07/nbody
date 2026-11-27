import numpy as np

from config import SEED
from .constants import TU_AU, dt as DEFAULT_DT
from .integrators import BODY_CLASSES, step_euler, step_verlet, step_rk4


def generate_bodies(N, method="rk4", seed=SEED):
    """Random initial conditions exactly as in the notebook: masses in [0.5, 2],
    positions in [-1, 1]^2, velocities in ~[-0.95, 0.95], zero total linear momentum."""
    r = np.random.RandomState(seed)
    bodies = []
    sum_vx = 0.0
    sum_vy = 0.0

    for i in range(N):
        mass = r.uniform(0.5, 2)
        x_pos = r.uniform(-1, 1)
        y_pos = r.uniform(-1, 1)

        if i < N - 1:
            vx = r.uniform(-2e4, 2e4) * TU_AU
            vy = r.uniform(-2e4, 2e4) * TU_AU
            sum_vx += mass * vx
            sum_vy += mass * vy
        else:
            vx = -sum_vx / mass
            vy = -sum_vy / mass

        bodies.append(BODY_CLASSES[method](mass, np.array([x_pos, y_pos]), np.array([vx, vy])))
    return bodies


def simulate(bodies, steps, method="rk4", dt=DEFAULT_DT):
    """Run the simulation.

    Returns (trajectory, masses): trajectory has shape [steps + 1, N, 4] with
    (x, y, vx, vy) per body, row 0 being the initial state; masses has shape [N].
    """
    N = len(bodies)
    masses = np.array([b.mass for b in bodies])
    traj = np.zeros((steps + 1, N, 4))

    def snapshot(t):
        for i, b in enumerate(bodies):
            traj[t, i, :2] = b.position
            traj[t, i, 2:] = b.velocity

    snapshot(0)

    if method == "kepler":
        if N != 2:
            raise ValueError("The Kepler solver only supports 2 bodies.")
        bodies[0].init_orbit(bodies[1])
        t_now = 0.0
        for t in range(1, steps + 1):
            t_now += dt
            bodies[0].step_kepler(t_now, bodies[1])
            snapshot(t)
    elif method == "euler":
        for t in range(1, steps + 1):
            step_euler(bodies, dt)
            snapshot(t)
    elif method == "verlet":
        for t in range(1, steps + 1):
            step_verlet(bodies, dt)
            snapshot(t)
    elif method == "rk4":
        for t in range(1, steps + 1):
            step_rk4(bodies, dt)
            snapshot(t)
    else:
        raise ValueError(f"Unknown method '{method}' (use 'kepler', 'euler', 'verlet', or 'rk4').")
    return traj, masses