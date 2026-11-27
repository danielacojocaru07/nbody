import numpy as np
from .constants import epsilon

def KE(m, v): return 0.5 * m * np.dot(v, v)


def PE(m1, m2, r1, r2, softened=True):
    r_vec = r1 - r2
    r2_val = np.dot(r_vec, r_vec)
    if not softened:                   # Kepler: unsoftened
        return -m1 * m2 / np.sqrt(r2_val)
    return -m1 * m2 / np.sqrt(r2_val + epsilon**2)


def P(m, v): return m * np.array(v)


def L(m, r, v): return m * (r[0] * v[1] - r[1] * v[0])


def energy(bodies, softened=True):
    ke = 0.0
    pe = 0.0
    for i, body in enumerate(bodies):
        ke += KE(body.mass, body.velocity)
        for j in range(i + 1, len(bodies)):
            pe += PE(body.mass, bodies[j].mass, body.position, bodies[j].position, softened)
    return ke + pe


def linear_momentum(bodies):
    current_p = np.array([0.0, 0.0])
    for body in bodies:
        current_p += P(body.mass, body.velocity)
    return current_p


def angular_momentum(bodies):
    return sum(L(b.mass, b.position, b.velocity) for b in bodies)


def trajectory_invariants(traj, masses, softened=True):
    """traj: [T, 4N] ordered x1,y1,vx1,vy1,x2,... ; masses: [N].
    Returns per-step arrays: energy [T], linear_momentum [T, 2], angular_momentum [T]
    (same definitions as above, G = 1)."""
    T = traj.shape[0]
    N = len(masses)
    s = traj.reshape(T, N, 4).astype(np.float64)
    r, v = s[..., :2], s[..., 2:]
    m = np.asarray(masses, dtype=np.float64)

    ke = 0.5 * (m[None] * (v ** 2).sum(-1)).sum(1)

    diff = r[:, :, None, :] - r[:, None, :, :]                  # [T, N, N, 2]
    d2 = (diff ** 2).sum(-1) + (epsilon ** 2 if softened else 0.0)
    i, j = np.triu_indices(N, 1)
    pe = -((m[i] * m[j])[None] / np.sqrt(d2[:, i, j])).sum(1)

    return {
        "energy": ke + pe,
        "linear_momentum": (m[None, :, None] * v).sum(1),
        "angular_momentum": (m[None] * (r[..., 0] * v[..., 1] - r[..., 1] * v[..., 0])).sum(1),
    }