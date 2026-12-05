import torch.nn as nn

from nbody.models.mlp import MLP

class PINN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_hidden_layers):
        super(PINN, self).__init__()
        self.mlp = MLP(input_dim, hidden_dim, output_dim, num_hidden_layers)

    def forward(self, x):
        return self.mlp(x)