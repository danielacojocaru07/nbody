# nbody

## Project structure

```
n-body/
├── config.py                  # paths, seed, split fractions
├── nbody/
│   ├── physics/
│   │   ├── constants.py       # G, MU, AU, TU, epsilon, dt
│   │   ├── integrators.py
│   │   ├── simulator.py
│   │   └── invariants.py      # energy, momentum, angular momentum (torch)
│   ├── data/
│   │   ├── loader.py          # read CSV, split by simulation
│   │   ├── normalize.py       # Normalizer: fit / apply / invert
│   ├── models/
│   │   ├── mlp.py
│   │   ├── lstm.py
│   │   ├── gnn.py
│   │   ├── layers.py
│   │   ├── gnode.py
│   │   ├── pignn.py
│   │   └── registry.py        # build_model
│   ├── training/
│   │   ├── trainer.py         # run_epoch, train_model
│   │   └── losses.py          # MSE + physics terms (PI-GNN)
│   ├── evaluation/
│   │   ├── onestep.py         # one-step normalised / physical MSE, MAE
│   │   ├── rollout.py         # model-agnostic autoregressive rollout
│   │   └── plotting.py
│   └── utils.py
├── data/                      # dataset.csv (gitignored)
└── output/
    └── <model>_<timestamp>/
        ├── model.pt           # weights + normalizer stats + architecture kwargs
        ├── history.json
        ├── loss.png
        └── trajectories.pdf
```