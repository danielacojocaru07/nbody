import torch.nn as nn


class LSTM(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super().__init__()
        assert num_layers >= 1, "LSTM should have at least 1 layer!"
        layers = [nn.LSTM(input_dim, hidden_dim, batch_first=True)]
        for _ in range(num_layers - 1):
            layers.append(nn.LSTM(hidden_dim, hidden_dim, batch_first=True))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        for lstm in self.layers:
            x, _ = lstm(x)
        # x shape after loop: (batch_size, seq_len, hidden_dim)
        return self.head(x[:, -1, :])