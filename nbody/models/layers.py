import torch.nn as nn

class GNNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.self_layer = nn.Linear(input_dim, output_dim)
        self.neigh_layer = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x, adj):
        return self.self_layer(x) + self.neigh_layer(adj @ x)