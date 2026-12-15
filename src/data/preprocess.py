"""Particles in physical units <-> normalised features for a neural network.

    pre = Preprocessor(fields, categories)     # configs/preprocess/
    pre.fit(particles)                         # training events only
    x = pre.transform(particles)               # (N, K, F) float tensor, empty slots 0
    particles = pre.inverse(x, mask)           # back to physical units

`pre.columns` names the F features. Same transforms and normalisers as lantern.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.data.particles import Particles

TRANSFORMS = ("identity", "log1p", "trig", "onehot")


def fit_scale(x: np.ndarray, normaliser: str) -> tuple[float, float]:
    """(shift, scale); the normalised value is (x - shift) / scale."""
    x = np.asarray(x, np.float64).ravel()
    if normaliser == "none" or x.size == 0:
        return 0.0, 1.0
    if normaliser == "standard":
        return float(x.mean()), float(x.std(ddof=1) if x.size > 1 else 0.0) + 1e-6
    if normaliser == "robust":
        q25, q50, q75 = np.quantile(x, [0.25, 0.5, 0.75])
        return float(q50), float(max(q75 - q25, 1e-6))
    if normaliser == "minmax":
        return float(x.min()), float(x.max() - x.min()) + 1e-6
    raise ValueError(f"Unknown normaliser {normaliser!r}.")


class Preprocessor:
    def __init__(self, fields: dict, categories: dict | None = None):
        self.fields = {k: tuple(v) for k, v in fields.items()}
        self.categories = {k: list(v) for k, v in (categories or {}).items()}
        for name, (transform, _) in self.fields.items():
            if transform not in TRANSFORMS:
                raise ValueError(f"Unknown transform {transform!r}; choose from {TRANSFORMS}.")
            if transform == "onehot" and name not in self.categories:
                raise ValueError(f"{name} is one-hot but has no categories.")
        self.scales: dict[str, tuple[float, float]] = {}

    def _groups(self, field: str) -> list[list]:
        """The values of each one-hot column; a category can be one value or a list."""
        return [c if isinstance(c, list) else [c] for c in self.categories[field]]

    def _names(self, field: str) -> list[str]:
        transform = self.fields[field][0]
        if transform == "trig":
            return [f"{field}_sin", f"{field}_cos"]
        if transform == "onehot":
            return [f"{field}_is_{g[0]}" for g in self._groups(field)]
        return [field]

    @property
    def columns(self) -> list[str]:
        return [n for f in self.fields for n in self._names(f)]

    def _forward(self, field: str, x: torch.Tensor) -> torch.Tensor:
        """Transform the values of real particles, [n] -> [n, width]."""
        transform = self.fields[field][0]
        if transform == "log1p":
            x = torch.log1p(x.abs()) * x.sign()
        elif transform == "trig":
            return torch.stack((x.sin(), x.cos()), dim=-1)
        elif transform == "onehot":
            groups = self._groups(field)
            values = torch.tensor([v for g in groups for v in g], dtype=x.dtype, device=x.device)
            column = torch.tensor([i for i, g in enumerate(groups) for _ in g], device=x.device)
            match = x[:, None] == values
            if not match.any(dim=1).all():
                unknown = x[~match.any(dim=1)].unique().tolist()
                raise ValueError(f"{field} has values {unknown} outside its categories.")
            return F.one_hot(column[match.int().argmax(dim=1)], len(groups)).to(x.dtype)
        return x[:, None]

    def _backward(self, field: str, y: torch.Tensor) -> torch.Tensor:
        """[n, width] -> [n]; also for network output that is not exactly one-hot etc."""
        transform = self.fields[field][0]
        if transform == "log1p":
            return torch.expm1(y[:, 0].abs()) * y[:, 0].sign()
        if transform == "trig":
            return torch.atan2(y[:, 0], y[:, 1])
        if transform == "onehot":
            first = [g[0] for g in self._groups(field)]
            return torch.tensor(first, dtype=y.dtype, device=y.device)[y.argmax(dim=1)]
        return y[:, 0]

    def fit(self, particles: Particles) -> "Preprocessor":
        mask = torch.as_tensor(particles.mask)
        for field, (_, normaliser) in self.fields.items():
            x = self._forward(field, torch.as_tensor(particles.values[field])[mask])
            self.scales[field] = fit_scale(x.cpu().numpy(), normaliser)
        return self

    def transform(self, particles: Particles) -> torch.Tensor:
        if not self.scales:
            raise RuntimeError("Call fit() first.")
        mask = torch.as_tensor(particles.mask)
        parts = []
        for field, (shift, scale) in self.scales.items():
            x = torch.as_tensor(particles.values[field])[mask]
            parts.append((self._forward(field, x) - shift) / scale)
        flat = torch.cat(parts, dim=1)
        out = flat.new_zeros(*mask.shape, flat.shape[1])
        out[mask] = flat
        return out

    def inverse(self, x: torch.Tensor, mask, fields: list[str] | None = None) -> Particles:
        """fields: those x has columns for, in the order of `columns` (default: all)."""
        mask = torch.as_tensor(mask, device=x.device)
        flat = x.detach()[mask]
        values, start = {}, 0
        for field in fields or self.scales:
            shift, scale = self.scales[field]
            width = len(self._names(field))
            y = self._backward(field, flat[:, start : start + width] * scale + shift)
            full = np.zeros(tuple(mask.shape), np.float32)
            full[mask.cpu().numpy()] = y.cpu().numpy()
            values[field], start = full, start + width
        return Particles(values, mask.cpu().numpy())

    def state_dict(self) -> dict:
        """Everything needed to rebuild it: Preprocessor.from_state(state)."""
        return {"fields": self.fields, "categories": self.categories, "scales": self.scales}

    @classmethod
    def from_state(cls, state: dict) -> "Preprocessor":
        pre = cls(state["fields"], state["categories"])
        pre.scales = {k: tuple(v) for k, v in state["scales"].items()}
        return pre
