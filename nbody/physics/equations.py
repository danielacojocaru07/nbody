import torch

from nbody.physics.constants import G, epsilon


def gravity(q, m):
    # right-hand side: softened Newtonian acceleration (torch, batched): q [B, N, 2], m [B, N] -> [B, N, 2]
    r = q[:, None, :, :] - q[:, :, None, :]                    # r[b, i, j] = q_j - q_i
    d3 = (r.pow(2).sum(-1, keepdim=True) + epsilon**2) ** 1.5  # self term: r = 0, so it adds 0
    return G * (m[:, None, :, None] * r / d3).sum(dim=2)


def d_dt(y, x):
    # left-hand side: derivative of every output column w.r.t. time (the first input column), via autograd
    return torch.stack([torch.autograd.grad(y[:, k].sum(), x, create_graph=True)[0][:, 0] for k in range(y.shape[1])], dim=1)
