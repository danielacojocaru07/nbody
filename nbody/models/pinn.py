import torch
import torch.nn as nn

from nbody.models.mlp import MLP

# class PINN(nn.Module):
#     def __init__(self, n_bodies, dim=3, hidden_dim=128, num_layers=4,
#                  masses=None, G=1.0, softening=1e-3):
#         super().__init__()
#         self.n, self.d = n_bodies, dim
#         self.net = MLP(1, hidden_dim, n_bodies * dim, num_layers)
#         m = torch.ones(n_bodies) if masses is None else torch.as_tensor(masses, dtype=torch.float32)
#         self.register_buffer("m", m)
#         self.register_buffer("offdiag", 1.0 - torch.eye(n_bodies))
#         self.G, self.eps = G, softening

#     def forward(self, t):                       # t: (B, 1) -> x: (B, N, D)
#         return self.net(t).view(-1, self.n, self.d)

#     def gravity(self, x):                       # x: (B, N, D) -> a: (B, N, D)
#         diff = x.unsqueeze(1) - x.unsqueeze(2)  # diff[b,i,j] = x_j - x_i
#         dist2 = (diff ** 2).sum(-1) + self.eps ** 2
#         w = dist2.pow(-1.5) * self.offdiag      # mask self-interaction
#         return self.G * (self.m[None, None, :, None] * w.unsqueeze(-1) * diff).sum(2)

#     def time_derivative(self, y, t):            # d y / d t for y: (B, N, D)
#         flat = y.reshape(y.shape[0], -1)
#         cols = [torch.autograd.grad(flat[:, k].sum(), t, create_graph=True)[0]
#                 for k in range(flat.shape[1])]
#         return torch.cat(cols, dim=1).view_as(y)

#     def physics_residual(self, t):
#         t = t.clone().requires_grad_(True)
#         x = self(t)
#         v = self.time_derivative(x, t)
#         a = self.time_derivative(v, t)
#         return a - self.gravity(x)              # x_tt - F(x)/m should be 0

#     def loss(self, t_data, x_data, t_col, x0=None, v0=None,
#              w_data=1.0, w_phys=1.0, w_ic=1.0):
#         l_data = ((self(t_data) - x_data) ** 2).mean()
#         l_phys = (self.physics_residual(t_col) ** 2).mean()
#         total = w_data * l_data + w_phys * l_phys
#         if x0 is not None:                      # initial conditions at t=0
#             t0 = torch.zeros(1, 1, requires_grad=True)
#             x_pred = self(t0)
#             l_ic = ((x_pred - x0) ** 2).mean()
#             if v0 is not None:
#                 l_ic = l_ic + ((self.time_derivative(x_pred, t0) - v0) ** 2).mean()
#             total = total + w_ic * l_ic
#         return total