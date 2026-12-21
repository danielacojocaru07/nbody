import config
from nbody.models.mlp import MLP
from nbody.models.gnn import GNN
from nbody.models.lstm import LSTM
from nbody.models.hnn import HNN
from nbody.models.hgnn import HGNN
from nbody.models.pinn import PINN
from nbody.models.node import NODE


# One entry per model (the CLI name is the key):
#   layout:   tensor shape the model consumes: "flat" [B, 5N], "sequence" [B, L, 5N], "graph" [B, N, 5]
#   physical: the model steps in physical units itself (Verlet with dt and masses, autograd w.r.t.
#             its inputs), so it gets dt and raw, un-normalised data
MODELS = {
    #  name    class   layout      physical
    "mlp":  (MLP,   "flat",     False),
    "lstm": (LSTM,  "sequence", False),
    "gnn":  (GNN,   "graph",    False),
    "node": (NODE,  "flat",     True),
    "pinn": (PINN,  "flat",     True),
    "hnn":  (HNN,   "flat",     True),
    "hgnn": (HGNN,  "graph",    True),
}


def build_model(name, X_train, Y_train, dt=None):
    """Create a model from its CLI name; dimensions are inferred from the data."""
    cls, _, physical = MODELS[name]
    in_dim, out_dim = X_train.shape[-1], Y_train.shape[-1]
    if physical:
        return cls(in_dim, config.HIDDEN_DIM, num_layers=config.NUM_LAYERS, dt=dt)
    return cls(in_dim, config.HIDDEN_DIM, out_dim, num_layers=config.NUM_LAYERS)
