"""Particles, and the shards they are stored in.

    <data_dir>/<label>/vectorized/<split>/<process>/*_x.npy   events, flat float32 rows
                                                    *_y.npy   process index

A row holds, per slot, the fields of one particle, then the number of particles. Empty
slots are all zeros; pt > 0 marks a particle. feature_map.json describes the layout.
"""

import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Particles:
    """Particles of N events: values[field] (N, K) float32, mask (N, K) bool."""

    values: dict[str, np.ndarray]
    mask: np.ndarray

    @property
    def n(self) -> np.ndarray:
        return self.mask.sum(axis=1)

    def __len__(self) -> int:
        return len(self.mask)


@dataclass
class Layout:
    topk: int
    fields: list[str]

    @classmethod
    def read(cls, vec_dir: str) -> "Layout":
        with open(os.path.join(vec_dir, "feature_map.json")) as f:
            spec = json.load(f)["particles"]
        return cls(spec["topk"], [c.split("_", 1)[1] for c in spec["columns"]])


def unflatten(rows, layout: Layout) -> Particles:
    """Particles of stored rows (N, width); NumPy in, NumPy out, and the same for torch."""
    k, f = layout.topk, len(layout.fields)
    block = rows[:, : k * f].reshape(len(rows), k, f)
    values = {name: block[:, :, i] for i, name in enumerate(layout.fields)}
    return Particles(values, values["pt"] > 0)


def flatten(particles: Particles, layout: Layout) -> np.ndarray:
    """Rows (N, width) of particles, as they are stored."""
    n, k = particles.mask.shape
    if k > layout.topk:
        raise ValueError(f"{k} slots do not fit the dataset's {layout.topk}.")
    block = np.zeros((n, layout.topk, len(layout.fields)), dtype=np.float32)
    for i, name in enumerate(layout.fields):
        block[:, :k, i] = np.where(particles.mask, particles.values[name], 0)
    count = particles.n[:, None].astype(np.float32)
    return np.concatenate([block.reshape(n, -1), count], axis=1)


def shard_rows(class_dir: str) -> list[tuple[str, int]]:
    """(shard name, events) of every *_x.npy in a folder, sorted by name."""
    names = sorted(n for n in os.listdir(class_dir) if n.endswith("_x.npy"))
    return [(n, len(np.load(os.path.join(class_dir, n), mmap_mode="r"))) for n in names]


def read_class(
    split_dir: str, process: str, layout: Layout, max_events: int | None = None, seed: int = 0
) -> Particles:
    """Particles of one process: all events, or a seeded random sample of max_events."""
    class_dir = os.path.join(split_dir, process)
    shards = shard_rows(class_dir)
    total = sum(n for _, n in shards)
    rows = np.arange(total)
    if max_events is not None and max_events < total:
        rows = np.sort(np.random.default_rng(seed).choice(total, max_events, replace=False))
    out, offset = [], 0
    for name, n in shards:
        local = rows[(rows >= offset) & (rows < offset + n)] - offset
        if len(local):
            x = np.load(os.path.join(class_dir, name), mmap_mode="r")
            out.append(np.asarray(x[local]))
        offset += n
    return unflatten(np.concatenate(out), layout)


def concat(parts: list[Particles]) -> Particles:
    values = {k: np.concatenate([p.values[k] for p in parts]) for k in parts[0].values}
    return Particles(values, np.concatenate([p.mask for p in parts]))
