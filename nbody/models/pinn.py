import torch
import torch.nn as nn

from nbody.models.mlp import MLP
from nbody.training.losses import pinn_loss


##### NOT ACTUALLY A PINN ######
# More like a neural force-field + integrator + physics loss

class PINN(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        self.n = input_dim // 5
        self.dt = float(dt)
        N = self.n

        i, j = torch.triu_indices(N, N, offset=1)               # unordered pairs i < j (MLP input, as in the HNN)
        self.register_buffer("pair_i", i, persistent=False)
        self.register_buffer("pair_j", j, persistent=False)
        oi, oj = (1 - torch.eye(N, dtype=torch.long)).nonzero().T  # ordered pairs i != j (one coefficient each)
        self.register_buffer("dir_i", oi, persistent=False)
        self.register_buffer("dir_j", oj, persistent=False)

        self.mlp = MLP(N + len(i), hidden_dim, len(oi), num_layers)  # [masses, d_ij] -> c_ij

    def acceleration(self, masses, q):  # masses: [B, N], q: [B, 2N] = [x1..xN, y1..yN] -> a: [B, 2N]
        # same input as the HNN potential; distances carry no direction, so the MLP outputs a
        # coefficient c_ij per ordered pair and a_i = sum_j c_ij * (q_j - q_i)
        N = self.n
        i, j = self.pair_i, self.pair_j
        dx = q[:, i] - q[:, j]
        dy = q[:, N + i] - q[:, N + j]
        d = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)                 # pairwise distance, [B, P]
        c = self.mlp(torch.cat([masses, d], dim=-1))             # [B, N(N-1)]

        oi, oj = self.dir_i, self.dir_j
        ax = torch.zeros_like(masses).index_add_(1, oi, c * (q[:, oj] - q[:, oi]))
        ay = torch.zeros_like(masses).index_add_(1, oi, c * (q[:, N + oj] - q[:, N + oi]))
        return torch.cat([ax, ay], dim=-1)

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
