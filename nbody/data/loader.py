import numpy as np
import pandas as pd
import torch

import config
from .normalize import Normalizer


SEQUENCE_MODELS = {"lstm"}
GRAPH_MODELS = {"gnn", "hgnn", "gnode", "pignn"}
HAMILTONIAN_MODELS = {"hnn", "hgnn"}
PHYSICAL_MODELS = {"pinn", "pignn"}
 
 
def layout_of(model_name):
    """Which tensor layout a model consumes: 'flat', 'sequence' or 'graph'."""
    if model_name in SEQUENCE_MODELS:
        return "sequence"
    if model_name in GRAPH_MODELS:
        return "graph"
    return "flat"
 
 
def get_columns(N):
    """Column names for N bodies: masses and per-body [x, y, vx, vy]."""
    time_col = "time"
    mass_cols = [f"m{i}" for i in range(1, N + 1)]
    state_cols = [f"{c}{i}" for i in range(1, N + 1) for c in ("x", "y", "vx", "vy")]
    return time_col, mass_cols, state_cols
 
 
def fully_connected_adj(N):
    """Adjacency of the N-body graph: every body interacts with every other one
    (no self loops; add them / normalise inside the model)."""
    return torch.ones(N, N) - torch.eye(N)
 
 
def load_and_split(path=config.DATASET_PATH, max_sims=None, seed=config.SEED):
    """Read the CSV and split it *by simulation* into train / val / test frames.
 
    Returns df_train, df_val, df_test, N (number of bodies), dt (time step).
    """
    df = pd.read_csv(path)
    df = df.sort_values(["id_sim", "time"]).reset_index(drop=True)
 
    N = sum(1 for c in df.columns if c.startswith("m") and c[1:].isdigit())
    first = df[df["id_sim"] == df["id_sim"].iloc[0]]
    dt = float(np.median(np.diff(first["time"].values)))
 
    rng = np.random.default_rng(seed)
    ids = rng.permutation(df["id_sim"].unique())
    if max_sims is not None:                       # tiny debug runs
        ids = ids[:max_sims]
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least 3 simulations to split, got {n}.")
 
    n_train = max(1, int(config.TRAIN_FRAC * n))
    n_val = max(1, int(config.VAL_FRAC * n))
    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]
 
    def pick(sim_ids):
        return df[df["id_sim"].isin(sim_ids)].reset_index(drop=True)
 
    return pick(train_ids), pick(val_ids), pick(test_ids), N, dt
 
 
def make_pairs(df, N, layout, seq_len=None):
    """Build raw (un-normalised) (X, Y) pairs for one split.
 
    Target is the state change over one step, state_{t+1} - state_t, except for the
    'physical' layout (PINN): input [t, masses, initial state], target positions at t.
    Only rows whose next row belongs to the same simulation yield a sample.
 
    For the 'sequence' layout the input is the window of the last `seq_len` states
    ending at t (masses attached to every step). Windows never cross simulations:
    near the start of a simulation the window is left-padded by repeating its first
    state, so a rollout can start from a single initial condition.
    """
    time_col, mass_cols, state_cols = get_columns(N)
    masses = df[mass_cols].values.astype(np.float32)                         # [R, N]
    states = df[state_cols].values.astype(np.float32).reshape(-1, N, 4)      # [R, N, 4]

    if layout == "physical":
        # PINN: (t, masses, initial state of its sim) -> positions at t; every row is a sample
        start = np.arange(len(df)) - df.groupby("id_sim").cumcount().values  # first row of each sim
        time = df[time_col].values.astype(np.float32)
        t_rel = (time - time[start])[:, None]                                # [R, 1] time since sim start
        X = np.concatenate([t_rel, masses, states[start].reshape(len(df), -1)], axis=1)  # [R, 1+5N]
        return X, states[:, :, :2].reshape(len(df), -1)                      # [R, 2N]
 
    t = np.flatnonzero((df["id_sim"] == df["id_sim"].shift(-1)).values)      # valid rows
    delta = states[t + 1] - states[t]                                        # [V, N, 4]
 
    if layout == "graph":
        node = np.concatenate([masses[:, :, None], states], axis=-1)         # [R, N, 5]
        return node[t], delta
 
    flat = np.concatenate([masses, states.reshape(len(states), -1)], axis=1)  # [R, 5N]
    Y = delta.reshape(len(t), -1)                                            # [V, 4N]
    if layout == "flat":
        return flat[t], Y
 
    if layout == "sequence":
        L = seq_len or config.SEQ_LEN
        pos = df.groupby("id_sim").cumcount().values                         # row index inside its sim
        sim_start = t - pos[t]
        idx = np.maximum(t[:, None] + np.arange(-L + 1, 1), sim_start[:, None])  # [V, L]
        return flat[idx], Y                                                  # [V, L, 5N]
 
    raise ValueError(f"Unknown layout '{layout}'.")
 
 
def prepare_data(df_train, df_val, df_test, model_name, N):
    """Build normalised tensors (statistics from the training split only).

    Returns (X_train, Y_train, X_val, Y_val, X_test, Y_test), normalizer
    where `normalizer` is needed later to de-normalise predictions in rollouts;
    it also records `layout` and `seq_len` so rollouts can rebuild the same inputs.
    """
    layout = layout_of(model_name)
    seq_len = config.SEQ_LEN if layout == "sequence" else None

    Xtr, Ytr = make_pairs(df_train, N, layout, seq_len)
    Xva, Yva = make_pairs(df_val, N, layout, seq_len)
    Xte, Yte = make_pairs(df_test, N, layout, seq_len)

    # no normalisation for Hamiltonian / PINN models: they differentiate w.r.t. their inputs
    if model_name in HAMILTONIAN_MODELS or model_name in PHYSICAL_MODELS:

        x_mean = np.zeros(Xtr.shape[1:], dtype=np.float32)
        x_std = np.ones(Xtr.shape[1:], dtype=np.float32)

        y_mean = np.zeros(Ytr.shape[1:], dtype=np.float32)
        y_std = np.ones(Ytr.shape[1:], dtype=np.float32)

        norm = Normalizer(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std, layout=layout, seq_len=seq_len)

        def to_t(X, Y):
            return (torch.from_numpy(X.astype(np.float32)), torch.from_numpy(Y.astype(np.float32)))

    else:
        norm = Normalizer.fit(Xtr, Ytr, layout=layout, seq_len=seq_len)

        def to_t(X, Y):
            return (torch.from_numpy(norm.x(X)), torch.from_numpy(norm.y(Y)))

    data = (*to_t(Xtr, Ytr), *to_t(Xva, Yva), *to_t(Xte, Yte))
    print(f"[{layout}] train {tuple(data[0].shape)} | val {tuple(data[2].shape)} | test {tuple(data[4].shape)}")
    return data, norm
