
import torch
import torch.nn as nn


class PairwisePotential(nn.Module):
    """
    Learnable pairwise potential energy.
    Input features for each pair (i,j): squared_distance, mass_sum, mass_product
    The same MLP is shared by all particle pairs.
    """

    def __init__(self, hidden_dim, num_layers=2):
        super().__init__()
        layers = [nn.Linear(3, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1, bias=False))
        self.layers = nn.Sequential(*layers)

    def forward(self, q, masses):
        N = masses.size(1)
        x = q[:, :N]
        y = q[:, N:]

        positions = torch.stack([x, y], dim=-1)
        delta = (positions.unsqueeze(2) - positions.unsqueeze(1))
        r2 = (delta ** 2).sum(dim=-1)

        i, j = torch.triu_indices(N, N, offset=1, device=q.device)
        r2_ij = r2[:, i, j]
        mi = masses[:, i]
        mj = masses[:, j]

        features = torch.stack([r2_ij, mi + mj, mi * mj], dim=-1)
        V_ij = self.layers(features).squeeze(-1)

        return V_ij.sum(dim=-1)


class HNN(nn.Module):
    """
    Flat Hamiltonian Neural Network for 2D N-body dynamics.
    Input: [B, 5N] = [masses, interleaved states]
    State: [x1, y1, vx1, vy1, ..., xN, yN, vxN, vyN]
    Internal canonical coordinates:
        q = [x1,...,xN,y1,...,yN]
        p = [px1,...,pxN,py1,...,pyN]
    Output: [B, 4N] = physical state increments over dt.
    """

    def __init__(self, input_dim, hidden_dim, num_layers=2, dt=0.1):
        super().__init__()
        assert num_layers >= 2
        assert input_dim % 5 == 0
        self.n = input_dim // 5
        self.dt = float(dt)
        self.potential = PairwisePotential(hidden_dim=hidden_dim, num_layers=num_layers)

    def kinetic_energy(self, p, masses):
        N = self.n
        m_xy = torch.cat([masses, masses], dim=-1)
        return ((p ** 2) / (2.0 * m_xy)).sum(dim=-1)

    def hamiltonian(self, masses, q, p):
        T = self.kinetic_energy(p, masses)
        V = self.potential(q, masses)
        return T + V

    def potential_gradient(self, q, masses):
        V = self.potential(q, masses)
        dV_dq = torch.autograd.grad(V.sum(), q, create_graph=self.training)[0]
        return dV_dq

    def time_derivatives(self, x):
        B = x.size(0)
        N = self.n

        masses = x[:, :N]
        state = x[:, N:].reshape(B, N, 4)

        q_raw = torch.cat([state[:, :, 0], state[:, :, 1]], dim=-1)
        v_raw = torch.cat([state[:, :, 2], state[:, :, 3]], dim=-1)
        
        m_xy = torch.cat([masses, masses], dim=-1)

        q = q_raw.detach().requires_grad_(True)
        p = (v_raw * m_xy).detach().requires_grad_(True)

        with torch.enable_grad():
            H = self.hamiltonian(masses, q, p)
            dH_dp, dH_dq = torch.autograd.grad(H.sum(), (p, q), create_graph=self.training)

        dq_dt = dH_dp
        dv_dt = -dH_dq / m_xy

        dx = dq_dt[:, :N]
        dy = dq_dt[:, N:]

        dvx = dv_dt[:, :N]
        dvy = dv_dt[:, N:]

        derivatives = torch.stack([dx, dy, dvx, dvy], dim=-1)
        return derivatives.reshape(B, 4 * N)

    def forward(self, x):
        B = x.size(0)
        N = self.n
        h = self.dt

        masses = x[:, :N]
        state = x[:, N:].reshape(B, N, 4)

        q_raw = torch.cat([state[:, :, 0], state[:, :, 1]], dim=-1)
        v_raw = torch.cat([state[:, :, 2], state[:, :, 3]], dim=-1)

        m_xy = torch.cat([masses, masses], dim=-1)

        q = q_raw.detach().requires_grad_(True)
        p = (v_raw * m_xy).detach().requires_grad_(True)

        with torch.enable_grad():
            dV_dq = self.potential_gradient(q, masses)
            p_half = p - 0.5 * h * dV_dq
            q_new = q + h * p_half / m_xy
            dV_dq_new = self.potential_gradient(q_new, masses)
            p_new = p_half - 0.5 * h * dV_dq_new

        v_new = p_new / m_xy

        dx = q_new[:, :N] - q[:, :N]
        dy = q_new[:, N:] - q[:, N:]

        dvx = v_new[:, :N] - v_raw[:, :N]
        dvy = v_new[:, N:] - v_raw[:, N:]

        delta = torch.stack([dx, dy, dvx, dvy], dim=-1)
        return delta.reshape(B, 4 * N)