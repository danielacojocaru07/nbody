import torch
import torch.nn as nn

from nbody.models.layers import GNNLayer


class HGNN(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        assert num_layers >= 2, "HGNN should have at least 2 layers!"
        assert input_dim % 5 == 0, f"Expected input_dim divisible by 5, got {input_dim}!"
        self.n = input_dim // 5
        self.dt = float(dt)

        node_in_dim = 5  # [m_i, x_i, y_i, px_i, py_i] per body
        layers = [GNNLayer(node_in_dim, hidden_dim)]
        for _ in range(num_layers - 2):
            layers.append(GNNLayer(hidden_dim, hidden_dim))
        layers.append(GNNLayer(hidden_dim, 1))  # per-node energy contribution -> [B, N, 1]

        self.layers = nn.ModuleList(layers)
        self.act = nn.SiLU()

    def hamiltonian(self, masses, q, p):
        N = self.n
        qx, qy = q[:, :N], q[:, N:]
        px, py = p[:, :N], p[:, N:]

        h = torch.stack([masses, qx, qy, px, py], dim=-1)  # [B, N, 5]
        adj = 1.0 - torch.eye(N, device=h.device, dtype=h.dtype)
        adj = adj / max(N - 1, 1)

        for layer in self.layers[:-1]:
            h = self.act(layer(h, adj))
        return self.layers[-1](h, adj).squeeze(-1).sum(dim=-1)  # [B]

    def time_derivatives(self, x):
        B = x.size(0)
        N = self.n
        masses = x[:, :N]
        pos_xy = x[:, N : 3 * N]
        vel_xy = x[:, 3 * N : 5 * N]

        m_xy = torch.cat([masses, masses], dim=-1).clamp_min(1e-8)
        q = pos_xy.detach().requires_grad_(True)
        p = (vel_xy * m_xy).detach().requires_grad_(True)

        H = self.hamiltonian(masses, q, p)
        dH_dp, dH_dq = torch.autograd.grad(
            outputs=H,
            inputs=(p, q),
            grad_outputs=torch.ones_like(H),
            create_graph=self.training,
            retain_graph=self.training,
        )

        dq_dt = dH_dp
        dv_dt = (-dH_dq) / m_xy
        grouped = torch.cat([dq_dt, dv_dt], dim=-1).view(B, 4, N)
        return grouped.permute(0, 2, 1).contiguous().view(B, 4 * N)

    def forward(self, x):  # x: [B, 5N]
        return self.time_derivatives(x) * self.dt  # [B, 4N]