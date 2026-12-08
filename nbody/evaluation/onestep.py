import torch
import numpy as np

@torch.no_grad()
def evaluate_model(model, X_test, Y_test, device, stats):
    """One-step prediction error on the held-out test simulations."""
    model.eval()
    pred = model(X_test.to(device)).cpu()
    mse_norm = ((pred - Y_test) ** 2).mean().item()
    mae_norm = (pred - Y_test).abs().mean().item()

    # error in physical units (state change per step)
    pred_p = pred.numpy() * stats["y_std"] + stats["y_mean"]
    true_p = Y_test.numpy() * stats["y_std"] + stats["y_mean"]
    mse_phys = float(((pred_p - true_p) ** 2).mean())
    mae_phys = float(np.abs(pred_p - true_p).mean())

    print(f"test one-step (normalised) MSE: {mse_norm:.10f} | MAE: {mae_norm:.10f}")
    print(f"test one-step (physical)   MSE: {mse_phys:.5e} | MAE: {mae_phys:.5e}")
    return {"test_mse_norm": mse_norm, "test_mae_norm": mae_norm,
            "test_mse_phys": mse_phys, "test_mae_phys": mae_phys}