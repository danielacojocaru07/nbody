import torch
import torch.nn as nn


class HNN(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        assert num_layers >= 2, "HNN should have at least 2 layers!"
        assert input_dim % 5 == 0, f"Expected input_dim divisible by 5, got {input_dim}!"
        self.n = input_dim // 5
        self.dt = float(dt)

        i, j = torch.triu_indices(self.n, self.n, offset=1)  # all pairs i < j
        self.register_buffer("pair_i", i, persistent=False)
        self.register_buffer("pair_j", j, persistent=False)

        potential_in_dim = self.n + len(i)  # [all masses, all d_ij]
        layers = [nn.Linear(potential_in_dim, hidden_dim)]
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.Linear(hidden_dim, 1, bias=False))  # total potential energy V

        self.layers = nn.ModuleList(layers)
        self.act = nn.SiLU()

    def potential(self, masses, q):  # masses: [B, N], q: [B, 2N] -> V: [B]
        N = self.n
        i, j = self.pair_i, self.pair_j
        dx = q[:, i] - q[:, j]                              # x differences, [B, P]
        dy = q[:, N + i] - q[:, N + j]                      # y differences, [B, P]
        d = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)            # pairwise distance, [B, P]

        h = torch.cat([masses, d], dim=-1)                  # [B, N + P]
        for layer in self.layers[:-1]:
            h = self.act(layer(h))
        return self.layers[-1](h).squeeze(-1)               # [B]

    def potential_gradient(self, masses, q):
        V = self.potential(masses, q)
        return torch.autograd.grad(V.sum(), q, create_graph=self.training)[0]

    def forward(self, x):  # x: [B, 5N] = [masses, x1, y1, vx1, vy1, ...]
        B = x.size(0)
        N = self.n
        h = self.dt

        masses = x[:, :N]
        state = x[:, N:].reshape(B, N, 4)
        m_xy = torch.cat([masses, masses], dim=-1)  # [B, 2N]

        q = torch.cat([state[:, :, 0], state[:, :, 1]], dim=-1).detach().requires_grad_(True)
        p = (torch.cat([state[:, :, 2], state[:, :, 3]], dim=-1) * m_xy).detach()

        # velocity Verlet with the learned potential
        with torch.enable_grad():
            dV_dq = self.potential_gradient(masses, q)
            p_half = p - 0.5 * h * dV_dq
            q_new = q + h * p_half / m_xy
            dV_dq_new = self.potential_gradient(masses, q_new)

        dq = h * p_half / m_xy                              # q(t+h) - q(t)
        dv = -0.5 * h * (dV_dq + dV_dq_new) / m_xy          # v(t+h) - v(t)

        delta = torch.stack([dq[:, :N], dq[:, N:], dv[:, :N], dv[:, N:]], dim=-1)  # [B, N, 4]
        return delta.reshape(B, 4 * N)

# import torch
# import torch.nn as nn

# from nbody.physics.constants import epsilon


# class HNN(nn.Module):

#     def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
#         super().__init__()
#         assert num_layers >= 2, "HNN should have at least 2 layers!"
#         assert input_dim % 5 == 0, f"Expected input_dim divisible by 5, got {input_dim}!"
#         self.n = input_dim // 5
#         self.dt = float(dt)

#         i, j = torch.triu_indices(self.n, self.n, offset=1)  # all pairs i < j
#         self.register_buffer("pair_i", i, persistent=False)
#         self.register_buffer("pair_j", j, persistent=False)

#         potential_in_dim = self.n + 2 * len(i)  # [all masses, all d_ij, all 1 / d_ij]
#         layers = [nn.Linear(potential_in_dim, hidden_dim)]
#         for _ in range(num_layers - 2):
#             layers.append(nn.Linear(hidden_dim, hidden_dim))
#         layers.append(nn.Linear(hidden_dim, 1, bias=False))  # total potential energy V

#         self.layers = nn.ModuleList(layers)
#         self.act = nn.SiLU()

#     def potential(self, masses, q):  # masses: [B, N], q: [B, 2N] -> V: [B]
#         N = self.n
#         i, j = self.pair_i, self.pair_j
#         dx = q[:, i] - q[:, j]                              # x differences, [B, P]
#         dy = q[:, N + i] - q[:, N + j]                      # y differences, [B, P]
#         d = torch.sqrt(dx ** 2 + dy ** 2 + epsilon ** 2)    # softened distance, [B, P]

#         h = torch.cat([masses, d, 1.0 / d], dim=-1)         # [B, N + 2P]
#         for layer in self.layers[:-1]:
#             h = self.act(layer(h))
#         return self.layers[-1](h).squeeze(-1)               # [B]

#     def potential_gradient(self, masses, q):
#         V = self.potential(masses, q)
#         return torch.autograd.grad(V.sum(), q, create_graph=self.training)[0]

#     def forward(self, x):  # x: [B, 5N] = [masses, x1, y1, vx1, vy1, ...]
#         B = x.size(0)
#         N = self.n
#         h = self.dt

#         masses = x[:, :N]
#         state = x[:, N:].reshape(B, N, 4)
#         m_xy = torch.cat([masses, masses], dim=-1)  # [B, 2N]

#         q = torch.cat([state[:, :, 0], state[:, :, 1]], dim=-1).detach().requires_grad_(True)
#         p = (torch.cat([state[:, :, 2], state[:, :, 3]], dim=-1) * m_xy).detach()

#         # velocity Verlet with the learned potential
#         with torch.enable_grad():
#             dV_dq = self.potential_gradient(masses, q)
#             p_half = p - 0.5 * h * dV_dq
#             q_new = q + h * p_half / m_xy
#             dV_dq_new = self.potential_gradient(masses, q_new)

#         dq = h * p_half / m_xy                              # q(t+h) - q(t)
#         dv = -0.5 * h * (dV_dq + dV_dq_new) / m_xy          # v(t+h) - v(t)

#         delta = torch.stack([dq[:, :N], dq[:, N:], dv[:, :N], dv[:, N:]], dim=-1)  # [B, N, 4]
#         return delta.reshape(B, 4 * N)