import torch
import torch.nn as nn


class HNN(nn.Module):
    """Hamiltonian Neural Network for 2D N-body dynamics.

    Input x shape: [B, 5N] -> [m (N), x (N), y (N), vx (N), vy (N)]
    Output shape:  [B, 4N] -> predicted state delta over `dt`
    """

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        assert num_layers >= 2, "HNN should have at least 2 layers."
        assert input_dim % 5 == 0, f"Expected input_dim divisible by 5, got {input_dim}."
        self.n = input_dim // 5
        self.dt = float(dt*50)
        layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1)) # scalar Hamiltonian H
        self.layers = nn.Sequential(*layers)

    def hamiltonian(self, masses, q, p):
        # masses: [B, N], q: [B, 2N], p: [B, 2N]
        inp = torch.cat([masses, q, p], dim=-1)
        return self.layers(inp).squeeze(-1) # [B]

    def time_derivatives(self, x):
        """Compute [dx/dt, dy/dt, dvx/dt, dvy/dt] of shape [B, 4N]."""
        B = x.size(0)
        N = self.n
        masses = x[:, :N]
        pos_xy = x[:, N : 3 * N]
        vel_xy = x[:, 3 * N : 5 * N]

        # Momentum p = m * v
        m_xy = torch.cat([masses, masses], dim=-1).clamp_min(1e-8)
        q = pos_xy.detach().requires_grad_(True)
        p = (vel_xy * m_xy).detach().requires_grad_(True)

        with torch.enable_grad():
            H = self.hamiltonian(masses, q, p)

            # Hamilton's equations: dq/dt = dH/dp, dp/dt = -dH/dq
            dH_dp, dH_dq = torch.autograd.grad(
                outputs=H,
                inputs=(p, q),
                grad_outputs=torch.ones_like(H),
                create_graph=self.training,
                retain_graph=self.training,
            )

        dq_dt = dH_dp
        dp_dt = -dH_dq
        dv_dt = dp_dt / m_xy

        grouped = torch.cat([dq_dt, dv_dt], dim=-1).view(B, 4, N)
        return grouped.permute(0, 2, 1).contiguous().view(B, 4 * N)

    def forward(self, x):
        # First-order Euler step over `dt`; for higher energy accuracy you can use RK4
        return self.time_derivatives(x) * self.dt
        