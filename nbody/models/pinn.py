import torch
import torch.nn as nn

from nbody.models.mlp import MLP
from nbody.training.losses import pinn_loss


class PINN(nn.Module):
    # Ablation of the HNN: same velocity Verlet, but the network learns the acceleration a(m, q)
    # directly instead of a potential V whose gradient gives the force.

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        self.n = input_dim // 5
        self.dt = float(dt)
        self.mlp = MLP(3 * self.n, hidden_dim, 2 * self.n, num_layers)  # [masses, q] -> a

    def acceleration(self, masses, q):  # masses: [B, N], q: [B, 2N] = [x1..xN, y1..yN] -> a: [B, 2N]
        return self.mlp(torch.cat([masses, q], dim=-1))

    def forward(self, x):  # x: [B, 5N] = [masses, x1, y1, vx1, vy1, ...]
        B = x.size(0)
        N = self.n
        h = self.dt

        masses = x[:, :N]
        state = x[:, N:].reshape(B, N, 4)
        m_xy = torch.cat([masses, masses], dim=-1)  # [B, 2N]

        q = torch.cat([state[:, :, 0], state[:, :, 1]], dim=-1)
        p = torch.cat([state[:, :, 2], state[:, :, 3]], dim=-1) * m_xy

        # velocity Verlet, as in the HNN, with force = m * a instead of -dV/dq
        F = m_xy * self.acceleration(masses, q)
        p_half = p + 0.5 * h * F
        q_new = q + h * p_half / m_xy
        F_new = m_xy * self.acceleration(masses, q_new)

        dq = h * p_half / m_xy                              # q(t+h) - q(t)
        dv = 0.5 * h * (F + F_new) / m_xy                   # v(t+h) - v(t)

        delta = torch.stack([dq[:, :N], dq[:, N:], dv[:, :N], dv[:, N:]], dim=-1)  # [B, N, 4]
        return delta.reshape(B, 4 * N)

    def compute_loss(self, x, y):
        return pinn_loss(self, x, y)
