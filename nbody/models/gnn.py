import torch
import torch.nn as nn

from nbody.models.layers import GNNLayer


class GNN(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super().__init__()
        assert num_layers >= 2, "GNN should have at lest 2 layers!"
        layers = [GNNLayer(input_dim, hidden_dim)]
        for _ in range(num_layers - 2):
            layers.append(GNNLayer(hidden_dim, hidden_dim))
        layers.append(GNNLayer(hidden_dim, output_dim))
        self.layers = nn.ModuleList(layers)
        self.act = nn.SiLU()

    def forward(self, x):                       # x: [B, N, input_dim]
        N = x.size(-2)
        adj = 1.0 - torch.eye(N, device=x.device, dtype=x.dtype)
        adj = adj / max(N - 1, 1)               # mean over the other bodies

        for layer in self.layers[:-1]:
            x = self.act(layer(x, adj))
        return self.layers[-1](x, adj)          # [B, N, output_dim]