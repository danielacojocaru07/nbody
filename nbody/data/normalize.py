"""Normalizer: fit statistics on the training split, apply them, invert them.

Statistics are taken over every axis except the last one, so the same class
covers all layouts (flat [V, D], sequence [V, L, D], graph [V, N, D]).
"""
import numpy as np
import torch


class Normalizer:
    def __init__(self, x_mean, x_std, y_mean, y_std, layout="flat", seq_len=None):
        self.x_mean, self.x_std = x_mean, x_std
        self.y_mean, self.y_std = y_mean, y_std
        self.layout, self.seq_len = layout, seq_len

    # fit
    @classmethod
    def fit(cls, X, Y, layout="flat", seq_len=None, eps=1e-8):
        ax = lambda a: tuple(range(a.ndim - 1))
        return cls(X.mean(ax(X)), X.std(ax(X)) + eps,
                   Y.mean(ax(Y)), Y.std(ax(Y)) + eps, layout, seq_len)

    # apply / invert (numpy in, numpy out)
    def x(self, X):
        return ((X - self.x_mean) / self.x_std).astype(np.float32)

    def y(self, Y):
        return ((Y - self.y_mean) / self.y_std).astype(np.float32)

    def inv_y(self, Yn):
        """Normalised prediction -> physical state change per step."""
        return Yn * self.y_std + self.y_mean

    # dict-style access, so existing code using stats["y_std"] still works
    def __getitem__(self, key):
        return getattr(self, key)

    # (de)serialisation for model.pt 
    def state_dict(self):
        to_np = lambda a: a.numpy() if torch.is_tensor(a) else np.asarray(a)
        return {k: (to_np(v) if isinstance(v, (np.ndarray, torch.Tensor)) else v)
                for k, v in vars(self).items()}

    @classmethod
    def from_state_dict(cls, d):
        return cls(**d)