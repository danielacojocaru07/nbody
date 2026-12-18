import torch
from pathlib import Path

# paths
ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "dataset.csv"
RUNS_DIR = ROOT_DIR / "output"

# reproducibility
SEED = 42

# data split (by simulation, not by row); the rest is the test set
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

# model
HIDDEN_DIM = 128
NUM_LAYERS = 5             # MLP: input layer + (NUM_LAYERS - 2) hidden + output layer

# training (defaults; CLI args in main.py override epochs / batch size / lr)
EPOCHS = 100
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0            # max grad norm, None to disable

# early stopping (epochs without val improvement), None to disable
EARLY_STOP_PATIENCE = 15

# rollout validation (ground truth from simulator.py)
ROLLOUT_STEPS = 2000
SIM_METHOD = "rk4"           # "rk4" (default), or "kepler" for 2-body systems

# logging
LOG_EVERY = 1

# sequence layout (for LSTM)
SEQ_LEN = 10

# PINN loss: data + PINN_W_PHYS * physics residual (0 = pure force-MLP + Verlet, no physics)
PINN_W_PHYS = 1e-6