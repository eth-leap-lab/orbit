"""Example tokenizer: every field of a particle rounded to equal-width bins."""

import json

import numpy as np

from src.data.particles import Particles
from src.tokenization.tokenizer import Tokenizer


class UniformTokenizer(Tokenizer):
    """One token per particle, with one number per field."""

    name = "uniform"
    order_preserving = True

    def __init__(self, steps: dict, categories: dict):
        self.steps = {k: float(v) for k, v in steps.items()}
        self.categories = {k: sorted(v) for k, v in categories.items()}
        self.ranges: dict[str, list[int]] = {}  # field -> [lowest bin, number of bins]

    def _bins(self, field: str, x: np.ndarray) -> np.ndarray:
        if field in self.categories:
            cats = np.array(self.categories[field])
            i = np.searchsorted(cats, x).clip(max=len(cats) - 1)
            if (cats[i] != x).any():
                raise ValueError(f"{field} has values outside its categories.")
            return i
        x = np.log(x) if field == "pt" else x
        return np.round(x / self.steps[field]).astype(np.int64)

    def fit(self, particles: Particles) -> None:
        for field, v in particles.values.items():
            if field in self.categories:
                self.ranges[field] = [0, len(self.categories[field])]
            else:
                bins = self._bins(field, v[particles.mask])
                self.ranges[field] = [int(bins.min()), int(np.ptp(bins)) + 1]

    def encode(self, particles: Particles) -> np.ndarray:
        ids = np.full((*particles.mask.shape, len(self.ranges)), -1, dtype=np.int32)
        for s, (field, (low, size)) in enumerate(self.ranges.items()):
            bins = self._bins(field, particles.values[field][particles.mask])
            # Values outside the range seen in training go to its edge.
            ids[particles.mask, s] = (bins - low).clip(0, size - 1)
        return ids

    def decode(self, ids: np.ndarray) -> Particles:
        mask = ids[..., 0] >= 0
        values = {}
        for s, (field, (low, _)) in enumerate(self.ranges.items()):
            bins = ids[mask, s] + low
            if field in self.categories:
                x = np.array(self.categories[field])[bins]
            else:
                x = bins * self.steps[field]
            values[field] = np.zeros(mask.shape, np.float32)
            values[field][mask] = np.exp(x) if field == "pt" else x
        return Particles(values, mask)

    def meta(self) -> dict:
        return {
            "method": self.name,
            "order_preserving": self.order_preserving,
            "codebook": [size for _, size in self.ranges.values()],
            "fields": list(self.ranges),
            "steps": self.steps,
        }

    def save(self, path: str) -> None:
        state = {"steps": self.steps, "categories": self.categories, "ranges": self.ranges}
        with open(path, "w") as f:
            json.dump(state, f)

    def load(self, path: str) -> None:
        with open(path) as f:
            self.__dict__.update(json.load(f))
