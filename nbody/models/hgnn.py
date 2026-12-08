import torch
import torch.nn as nn

from nbody.models.layers import EdgeLayer


class HGNN(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        assert num_layers >= 2, "HGNN should have at least 2 layers!"
        assert input_dim == 5, f"Expected 5 features per body [m, x, y, vx, vy], got {input_dim}!"
        self.dt = float(dt)

        self.node_embed = nn.Linear(1, hidden_dim)   # [m_i]
        self.edge_embed = nn.Linear(1, hidden_dim)   # [d_ij]
        self.layers = nn.ModuleList([EdgeLayer(hidden_dim) for _ in range(num_layers - 2)])
        self.node_out = nn.Linear(hidden_dim, 1, bias=False)   # per-body energy V_i
        self.edge_out = nn.Linear(hidden_dim, 1, bias=False)   # per-pair energy V_ij
        self.act = nn.SiLU()

    def potential(self, masses, q):  # masses: [B, N], q: [B, N, 2] -> V: [B]
        N = masses.size(1)
        adj = 1.0 - torch.eye(N, device=q.device, dtype=q.dtype)

        diff = q.unsqueeze(2) - q.unsqueeze(1)                                # [B, N, N, 2]
        d = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + 1e-8)          # pairwise distance
        e = self.act(self.edge_embed(d))                                      # [B, N, N, H]
        z = self.act(self.node_embed(masses.unsqueeze(-1)))                   # [B, N, H]

        for layer in self.layers:
            z, e = layer(z, e, adj)

        V_node = self.node_out(z).squeeze(-1).sum(dim=-1)                     # [B]
        V_edge = (self.edge_out(e).squeeze(-1) * adj).sum(dim=(-2, -1))       # [B], every pair i != j
        return V_node + V_edge

    def potential_gradient(self, masses, q):
        V = self.potential(masses, q)
        return torch.autograd.grad(V.sum(), q, create_graph=self.training)[0]

    def forward(self, x):  # x: [B, N, 5] = per body [m, x, y, vx, vy]
        h = self.dt

        masses = x[..., 0]                      # [B, N]
        m = masses.unsqueeze(-1)                # [B, N, 1]

        q = x[..., 1:3].detach().requires_grad_(True)   # [B, N, 2]
        p = (x[..., 3:5] * m).detach()                  # [B, N, 2]

        # velocity Verlet with the learned potential
        with torch.enable_grad():
            dV_dq = self.potential_gradient(masses, q)
            p_half = p - 0.5 * h * dV_dq
            q_new = q + h * p_half / m
            dV_dq_new = self.potential_gradient(masses, q_new)

        dq = h * p_half / m                                 # q(t+h) - q(t)
        dv = -0.5 * h * (dV_dq + dV_dq_new) / m             # v(t+h) - v(t)
        return torch.cat([dq, dv], dim=-1)                  # [B, N, 4]

# import torch
# import torch.nn as nn

# from nbody.models.layers import EdgeLayer
# from nbody.physics.constants import epsilon


# class HGNN(nn.Module):

#     def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
#         super().__init__()
#         assert num_layers >= 2, "HGNN should have at least 2 layers!"
#         assert input_dim % 5 == 0, f"Expected input_dim divisible by 5, got {input_dim}!"
#         self.n = input_dim // 5
#         self.dt = float(dt)

#         self.node_embed = nn.Linear(1, hidden_dim)   # [m_i]
#         self.edge_embed = nn.Linear(2, hidden_dim)   # [d_ij, 1 / d_ij]
#         self.layers = nn.ModuleList([EdgeLayer(hidden_dim) for _ in range(num_layers - 2)])
#         self.node_out = nn.Linear(hidden_dim, 1, bias=False)   # per-body energy V_i
#         self.edge_out = nn.Linear(hidden_dim, 1, bias=False)   # per-pair energy V_ij
#         self.act = nn.SiLU()

#     def potential(self, masses, q):  # masses: [B, N], q: [B, N, 2] -> V: [B]
#         N = masses.size(1)
#         adj = 1.0 - torch.eye(N, device=q.device, dtype=q.dtype)

#         diff = q.unsqueeze(2) - q.unsqueeze(1)                                # [B, N, N, 2]
#         d = torch.sqrt((diff ** 2).sum(dim=-1, keepdim=True) + epsilon ** 2)  # softened distance
#         e = self.act(self.edge_embed(torch.cat([d, 1.0 / d], dim=-1)))        # [B, N, N, H]
#         z = self.act(self.node_embed(masses.unsqueeze(-1)))                   # [B, N, H]

#         for layer in self.layers:
#             z, e = layer(z, e, adj)

#         V_node = self.node_out(z).squeeze(-1).sum(dim=-1)                     # [B]
#         V_edge = (self.edge_out(e).squeeze(-1) * adj).sum(dim=(-2, -1))       # [B], every pair i != j
#         return V_node + V_edge

#     def potential_gradient(self, masses, q):
#         V = self.potential(masses, q)
#         return torch.autograd.grad(V.sum(), q, create_graph=self.training)[0]

#     def forward(self, x):  # x: [B, N, 5] = per body [m, x, y, vx, vy]
#         h = self.dt

#         masses = x[..., 0]                      # [B, N]
#         m = masses.unsqueeze(-1)                # [B, N, 1]

#         q = x[..., 1:3].detach().requires_grad_(True)   # [B, N, 2]
#         p = (x[..., 3:5] * m).detach()                  # [B, N, 2]

#         # velocity Verlet with the learned potential
#         with torch.enable_grad():
#             dV_dq = self.potential_gradient(masses, q)
#             p_half = p - 0.5 * h * dV_dq
#             q_new = q + h * p_half / m
#             dV_dq_new = self.potential_gradient(masses, q_new)

#         dq = h * p_half / m                                 # q(t+h) - q(t)
#         dv = -0.5 * h * (dV_dq + dV_dq_new) / m             # v(t+h) - v(t)
#         return torch.cat([dq, dv], dim=-1)                  # [B, N, 4]