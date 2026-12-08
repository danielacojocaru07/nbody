# nbody

Neural networks that learn the dynamics of the planar gravitational N-body problem.

Each model predicts the change in state over one time step, `state(t+1) - state(t)`. For a rollout, the predictions are fed back into the model, and the result is compared with a numerical integrator, including how well it conserves energy and momentum.

> **Work in progress.** The data pipeline, numerical solvers, training, evaluation and MLP/GNN baselines are in place. Development continues with Hamiltonian and physics-informed models.

## Status

| Component | Status |
|---|---|
| Euler-Cromer, velocity Verlet, RK4 and two-body Kepler solvers | Implemented (see [Known limitations](#known-limitations)) |
| CSV loading, split by simulation, normalization | Implemented |
| Training, early stopping, one-step evaluation | Implemented |
| Autoregressive rollout, invariant tracking, plots | Implemented for `flat` and `graph` layouts |
| MLP | Integrated |
| GNN | Integrated |
| LSTM | In development: sequence data preparation exists, but the model is not registered and sequence rollout is missing |
| GNODE | Planned |
| PI-GNN and physics loss terms | Planned |
| Hamiltonian models | Planned |
| PINN | Commented-out prototype, not part of the pipeline |

## Installation

Build your Python environment and activate it:

```bash
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies in your Python environment:

```bash
pip install numpy pandas torch matplotlib
```

For development tools:

```bash
pip install pytest ruff
```

The Kaggle client (`pip install kaggle`) is optional. You only need it for [Method B](#method-b-kaggle-command-line) of the dataset download below; training and evaluation do not use it.

Run all commands from the project root.

## Getting the dataset

The dataset is not stored in this repository (`data/dataset.csv` is git-ignored). Download it from Kaggle: [Three-body System Evolution Dataset](https://www.kaggle.com/datasets/danielacojocaru/three-body-system-evolution-dataset). Choose **one** of the two methods below.

### Method A: manual download (no Kaggle API needed)

1. Create a free account at [kaggle.com](https://www.kaggle.com) and log in.
2. Open the dataset page linked above and click **Download**. You get a `.zip` file.
3. Unzip it.
4. Create a `data` folder in the project root if it does not exist, and copy the CSV file into it as `data/dataset.csv`:

```powershell
mkdir data
copy "$HOME\Downloads\<name-of-the-file>.csv" data\dataset.csv
```

Alternatively, keep the original file name and pass its path with `--data data\<name-of-the-file>.csv` when running `main.py`.

### Method B: Kaggle command line

1. Create a free account at [kaggle.com](https://www.kaggle.com) and log in.
2. Click your profile picture, then **Settings**. Under **API**, click **Create New Token**. A file called `kaggle.json` is downloaded.
3. Move it to `C:\Users\<your-user>\.kaggle\kaggle.json` (create the `.kaggle` folder if needed). Never put this file inside the repository, because it contains your private key.
4. With the virtual environment active, install the client and download the dataset:

   ```powershell
   pip install kaggle
   kaggle datasets download -d danielacojocaru/three-body-system-evolution-dataset -p data --unzip
   ```

5. Check that the CSV is in `data/`. If it is not called `dataset.csv`, rename it or use `--data`.

If you get a 403 error, open the dataset page once in the browser while logged in and accept any terms it shows.

### Check the file

The file must follow the [dataset format](#dataset-format) below (`id_sim`, `time`, `m1..mN`, and `x1, y1, vx1, vy1, ...`). Quick check:

```powershell
python -c "import pandas as pd; print(pd.read_csv('data/dataset.csv', nrows=3).T)"
```

If the column names or units differ, the data has to be converted before training.

## Usage

The pipeline reads `data/dataset.csv`. See [Getting the dataset](#getting-the-dataset), or pass another path with `--data`.

```bash
python main.py --model mlp
python main.py --model gnn
```

Short run to check the pipeline:

```bash
python main.py --model gnn --epochs 3 --max-sims 10
```

| Argument | Default | Description |
|---|---|---|
| `--model` | required | `mlp` or `gnn`. The parser also accepts `lstm`, `gnode` and `pignn`, which cannot be trained yet |
| `--data` | `data/dataset.csv` | Dataset path |
| `--epochs` | `100` | Maximum number of epochs |
| `--batch-size` | `512` | Batch size |
| `--lr` | `1e-3` | Learning rate |
| `--integrator` | `rk4` | Rollout reference: `rk4`, `verlet`, `euler` or `kepler` (two bodies only) |
| `--steps` | `2000` | Rollout length |
| `--max-sims` | all | Limit the number of simulations; use at least 4 to get non-empty train, validation and test sets with the default split |

## Dataset format

One CSV row per simulation and time step. For N bodies:

| Columns | Meaning |
|---|---|
| `id_sim` | Simulation identifier |
| `time` | Simulation time |
| `m1`, ..., `mN` | Masses |
| `x1`, `y1`, `vx1`, `vy1`, ..., `xN`, `yN`, `vxN`, `vyN` | Position and velocity of each body |

N is inferred from the mass columns. The time step is the median time difference within one simulation, so all simulations should use the same constant step.

## Pipeline

1. **Load and split.** Whole simulations are assigned to train (70%), validation (15%) or test (the rest), so rows from one simulation never appear in two splits. Train and validation counts are rounded down, with at least one simulation each for train and validation.
2. **Prepare.** Inputs and targets are normalized with statistics from the training split only.
3. **Train.** Adam with MSE loss, gradient clipping and early stopping. The weights with the lowest validation loss are restored, so they may come from an earlier epoch than the last one.
4. **Evaluate.** One-step MSE and MAE on the test set, in normalized and physical units. Physical errors refer to the state change per step.
5. **Roll out.** The model starts from a generated initial state and uses its own predictions as the next inputs.
6. **Save.** Rollout data, plots, training history and checkpoint.

### Input layouts

| Layout | Models | Input shape | Target shape |
|---|---|---|---|
| `flat` | MLP | `[samples, 5N]`: all masses, then all states | `[samples, 4N]` |
| `graph` | GNN, GNODE, PI-GNN | `[samples, N, 5]`: mass and state per body | `[samples, N, 4]` |
| `sequence` | LSTM | `[samples, SEQ_LEN, 5N]` | `[samples, 4N]` |

The GNODE, PI-GNN and LSTM rows describe data preparation only. Sequence windows never cross simulations; early windows are padded with the first state.

## Models

### MLP

Fully connected network with SiLU activations. It receives the whole system as one vector.

### GNN

Message-passing baseline on a fully connected graph. Each layer transforms a body's own features separately from the mean of the other bodies' features:

```
h_i' = W_self h_i + b + W_neigh mean_{j != i}(h_j)
```

SiLU is applied after every layer except the last. Weights are shared across bodies, so reordering the input bodies reorders the predictions in the same way. The adjacency is built inside the model. There are no explicit edge features or pairwise messages.

When comparing the GNN with the MLP:

- Use physical-unit errors. The GNN shares normalization statistics across bodies, while the MLP normalizes each vector position separately.
- Report parameter counts, since equal width and depth do not mean equal model size.

## Physics and simulation

The simulator uses G = 1 and these reference units:

| Quantity | Value |
|---|---|
| Mass unit | 1e30 kg |
| Length unit | 1 AU |
| Time unit | `sqrt(AU³ / (G_real · MU))`, about 7.08e6 s |
| Default time step | 0.001 (rollouts in `main.py` use the dataset's step) |
| Softening ε | 0.05 |

Initial conditions are random: masses in [0.5, 2], positions in [-1, 1]², and zero total linear momentum. Velocity components of the first N-1 bodies are sampled from ±2e4 m/s and converted to simulation units; the last body's velocity balances the momentum.

The Euler, Verlet and RK4 solvers use softened gravity. The Kepler solver and its energy calculation are unsoftened.

The rollout reports, for both the reference and predicted trajectories:

- energy, linear momentum and angular momentum at every step;
- maximum relative drift in energy and angular momentum, and maximum absolute drift in linear momentum;
- absolute and relative differences in these three quantities between prediction and reference.

These differences measure invariants, not position or velocity error along the trajectory.

## Configuration

Defaults are defined in `config.py`; physical constants are in `nbody/physics/constants.py`.

| Setting | Default |
|---|---|
| `SEED` | 42 |
| `TRAIN_FRAC` / `VAL_FRAC` | 0.70 / 0.15 |
| `HIDDEN_DIM` / `NUM_LAYERS` | 128 / 5 (`NUM_LAYERS` counts all layers, including the output layer) |
| `WEIGHT_DECAY` | 0.0 |
| `GRAD_CLIP` | 1.0 |
| `EARLY_STOP_PATIENCE` | 15 |
| `LOG_EVERY` | 1 |
| `SEQ_LEN` | 10 |

## Reproducibility

`SEED` controls weight initialization, batch shuffling, the data split and the rollout's initial condition. Repeating a run with the same data, code, settings and hardware is expected to give matching results, but fully deterministic GPU execution is not enforced.

Two runs with different epoch limits can return the same model if the longer run never improves on the shorter run's best validation loss. Check `best_epoch` in `history.json`.

## Outputs

Each run creates its own directory:

```
output/<model>_<timestamp>/
├── model.pt           # model weights and Normalizer object
├── history.json       # losses, best epoch and test metrics
├── rollout.json       # masses, trajectories, invariants, drift and invariant errors
├── loss.pdf           # train and validation loss
└── trajectories.pdf   # reference (dashed) and model rollout (solid)
```

`model.pt` does not store architecture settings, so rebuilding a model requires the matching configuration. Because it contains a Python `Normalizer` object, recent PyTorch versions need `torch.load(..., weights_only=False)`. Use this only for files you trust.

## Project structure

```
n-body/
├── config.py                  # paths, seed, split and training settings
├── main.py                    # command-line entry point
├── pyproject.toml
├── nbody/
│   ├── physics/
│   │   ├── constants.py       # units, softening, default time step
│   │   ├── integrators.py     # body classes and solver steps
│   │   ├── simulator.py       # initial conditions and simulation
│   │   └── invariants.py      # energy and momenta (NumPy)
│   ├── data/
│   │   ├── loader.py          # CSV loading, splitting, input layouts
│   │   └── normalize.py       # fit, apply and invert normalization
│   ├── models/
│   │   ├── mlp.py
│   │   ├── gnn.py
│   │   ├── layers.py          # GNN layer
│   │   └── registry.py        # build_model
│   ├── training/
│   │   └── trainer.py         # training loop and early stopping
│   ├── evaluation/
│   │   ├── onestep.py         # one-step test metrics
│   │   ├── rollout.py         # autoregressive rollout and invariant errors
│   │   └── plotting.py
│   └── utils.py               # seeds, run directories, saving
├── data/                      # dataset.csv
└── output/                    # run results
```

The tree lists the core files of the current pipeline.

## Known limitations

- **Verlet startup:** accelerations start at zero instead of being computed from the initial positions. This makes the first step inaccurate and affects the rest of the trajectory.
- **Kepler reference frame:** the first state keeps the generated positions, while later states are centered on the center of mass. This can cause a jump after the first step. The solver handles bound (elliptical) orbits only, so some random initial conditions may fail.
- **Packaging:** the package list in `pyproject.toml` does not match the `nbody/` layout, so install dependencies directly as shown above.
- **Rollout evaluation:** it uses a single initial condition. If the dataset was generated with the same generator, seed and N, check that this condition is not in the training split.

## Roadmap

- **Hamiltonian models:** learn a scalar Hamiltonian and obtain the dynamics from its derivatives. This needs canonical coordinates (positions and momenta, `p = m·v`), derivative targets or integration over a step, and gradients enabled during evaluation and rollout.
- **GNODE:** learn continuous-time dynamics on the body graph and integrate them over each step.
- **PI-GNN:** add physics-based loss terms through the trainer's `compute_loss(x, y)` hook. Inputs and targets there are normalized, so physical constraints must denormalize them first and may need access to the normalizer and time step.
- **LSTM:** add and register the model, then support sequence inputs in the rollout.
- **Evaluation:** add several rollout initial conditions, multiple training seeds and trajectory error metrics.

Hamiltonian and continuous-time models will also require changes to the current "predict the state change" interface or an adapter that returns it. A conservative Hamiltonian alone does not guarantee that a rollout conserves energy; the integrator matters too.
