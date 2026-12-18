import config
from nbody.models.mlp import MLP
from nbody.models.gnn import GNN
from nbody.models.lstm import LSTM
from nbody.models.hnn import HNN
from nbody.models.hgnn import HGNN
from nbody.models.pinn import PINN


def build_model(name, X_train, Y_train, dt=None):
    """Create a model from its CLI name; dimensions are inferred from the data."""
    in_dim, out_dim = X_train.shape[-1], Y_train.shape[-1]
    if name == "mlp":
        return MLP(in_dim, config.HIDDEN_DIM, out_dim, num_layers=config.NUM_LAYERS)
    if name == "gnn":
        return GNN(in_dim, config.HIDDEN_DIM, out_dim, num_layers=config.NUM_LAYERS)
    if name == "lstm":
        return LSTM(in_dim, config.HIDDEN_DIM, out_dim, num_layers=config.NUM_LAYERS)
    if name == "hnn":
        return HNN(in_dim, config.HIDDEN_DIM, num_layers=config.NUM_LAYERS, dt=dt)
    if name == "hgnn":
        return HGNN(in_dim, config.HIDDEN_DIM, num_layers=config.NUM_LAYERS, dt=dt)
    if name == "pinn":
        return PINN(in_dim, config.HIDDEN_DIM, num_layers=config.NUM_LAYERS, dt=dt)
    raise NotImplementedError(
        f"Model '{name}' is not implemented yet. Add it in models/ and register it in build_model()."
    )