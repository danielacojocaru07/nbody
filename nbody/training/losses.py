import torch
import torch.nn.functional as F

import config
from nbody.physics.equations import gravity


def pinn_loss(model, x, y, w_phys=config.PINN_W_PHYS):
    # data (same as the HNN: MSE on the state change) + w_phys * physics residual: a_θ(m, q) = gravity(q, m)
    N = model.n
    m = x[:, :N]
    s = x[:, N:].reshape(-1, N, 4)
    loss_data = F.mse_loss(model(x), y)

    a = model.acceleration(m, torch.cat([s[..., 0], s[..., 1]], dim=-1))  # [B, 2N] = [ax1..axN, ay1..ayN]
    g = gravity(s[..., :2], m)                                           # [B, N, 2]
    loss_phys = F.mse_loss(a, torch.cat([g[..., 0], g[..., 1]], dim=-1))

    return loss_data + w_phys * loss_phys
