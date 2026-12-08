import torch
import torch.nn as nn


class GNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.self_layer = nn.Linear(input_dim, output_dim)
        self.neigh_layer = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x, adj):
        return self.self_layer(x) + self.neigh_layer(adj @ x)


class EdgeLayer(nn.Module):
    """Message passing with edge features: messages depend on both bodies and on the edge."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.msg_layer = nn.Linear(3 * hidden_dim, hidden_dim)
        self.node_layer = nn.Linear(2 * hidden_dim, hidden_dim)
        self.edge_layer = nn.Linear(2 * hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, z, e, adj):  # z: [B, N, H], e: [B, N, N, H], adj: [N, N]
        N = z.size(1)
        z_i = z.unsqueeze(2).expand(-1, -1, N, -1)
        z_j = z.unsqueeze(1).expand(-1, N, -1, -1)
        msg = self.act(self.msg_layer(torch.cat([z_i, z_j, e], dim=-1)))   # [B, N, N, H]
        msg = msg * adj[None, :, :, None]                                  # no self messages
        agg = msg.sum(dim=2)                                               # [B, N, H]

        z = z + self.act(self.node_layer(torch.cat([z, agg], dim=-1)))
        e = e + self.act(self.edge_layer(torch.cat([e, msg], dim=-1)))
        return z, e