import argparse

import config
from nbody.data.loader import load_and_split, prepare_data
from nbody.models.registry import MODELS, build_model
from nbody.training.trainer import train_model
from nbody.evaluation.onestep import evaluate_model
from nbody.evaluation.rollout import run_simulation
from nbody.evaluation.plotting import plot_history, plot_trajectories, plot_invariants
from nbody.physics.integrators import BODY_CLASSES
from nbody.utils import set_seed, get_device, make_run_dir, save_checkpoint, save_rollout


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--data", default=str(config.DATASET_PATH))
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--integrator", choices=list(BODY_CLASSES), default=config.SIM_METHOD,
                   help="ground-truth integrator for the rollout comparison (kepler: 2 bodies only)")
    p.add_argument("--steps", type=int, default=config.ROLLOUT_STEPS)   # rollout length
    p.add_argument("--max-sims", type=int, default=None)                # tiny debug runs
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(config.SEED)
    device = get_device()
    run_dir = make_run_dir(args.model)

    df_train, df_val, df_test, N, dt = load_and_split(args.data, max_sims=args.max_sims)
    if args.integrator == "kepler" and N != 2:
        raise SystemExit(f"--integrator kepler only supports 2 bodies, dataset has N={N}")

    _, layout, physical = MODELS[args.model]
    (X_train, Y_train, X_val, Y_val, X_test, Y_test), stats = prepare_data(df_train, df_val, df_test, N, layout, normalize=not physical)
    model = build_model(args.model, X_train, Y_train, dt=dt).to(device) 
    history = train_model(model, X_train, Y_train, X_val, Y_val, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
    history["test"] = evaluate_model(model, X_test, Y_test, device, stats)
    true, pred, masses, metrics = run_simulation(model, args.steps, N, dt, device, stats, method=args.integrator)
    save_rollout(run_dir, true, pred, masses, N, dt, args.integrator, metrics)
    plot_history(history, run_dir)
    plot_trajectories(true, pred, N, run_dir, integrator=args.integrator)
    plot_invariants(metrics, dt, run_dir, args.model, integrator=args.integrator)
    save_checkpoint(model, history, run_dir, stats) 


if __name__ == "__main__":
    main()