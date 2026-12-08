import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import config


def make_loader(X, Y, batch_size, shuffle):
    """Create a DataLoader from numpy arrays or torch tensors."""
    def to_tensor(a):
        return a if torch.is_tensor(a) else torch.as_tensor(a, dtype=torch.float32)
    
    ds = TensorDataset(to_tensor(X), to_tensor(Y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def batch_loss(model, x, y, loss_fn):
    """Models with a custom objective (e.g. PI-GNN physics terms) can expose
    `compute_loss(x, y)`; everything else uses plain MSE on model(x)."""
    if hasattr(model, "compute_loss"):
        return model.compute_loss(x, y)
    return loss_fn(model(x), y)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = batch_loss(model, x, y, loss_fn)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if config.GRAD_CLIP:
                    nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                optimizer.step()
            bs = x.size(0)
            total += loss.item() * bs
            n += bs
    return total / n


def train_model(model, X_train, Y_train, X_val, Y_val,
                epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, device=None,
                lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
                patience=config.EARLY_STOP_PATIENCE):
    """Train `model`, keep the best weights (by validation loss) and return a history dict."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = make_loader(X_train, Y_train, batch_size, shuffle=True)
    val_loader = make_loader(X_val, Y_val, batch_size, shuffle=False)

    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [],
               "best_val": float("inf"), "best_epoch": 0}
    best_state, bad_epochs = None, 0

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # keep the best model (in memory; main.py saves the checkpoint to the run dir)
        if val_loss < history["best_val"]:
            history["best_val"], history["best_epoch"] = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch % config.LOG_EVERY == 0 or epoch == 1:
            print(f"epoch {epoch:>4}/{epochs}: train loss: {train_loss:.10f} | "
                  f"val loss: {val_loss:.10f}")

        if patience is not None and bad_epochs >= patience:
            print(f"early stopping at epoch {epoch} (best epoch: {history['best_epoch']})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history