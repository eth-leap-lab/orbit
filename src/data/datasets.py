import os
import random
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import IterableDataset

from src.data.particles import shard_rows
from src.data.vectorize import class_seed


class LocalVectorDataset(IterableDataset):
    """Stream a fixed sample of events from .npy shards.

    Which rows of which shard make up the sample is planned once, before the workers
    start, so `num_workers` changes the speed and nothing else. `set_epoch` changes
    the reading order, never which events are taken.

    Args:
        base_dir: directory holding one subdirectory per class
        per_class_limit: events per class; None for all, or {class folder: events}
            (an unlisted folder is read in full)
        shuffle_file_order: shuffle the shard order every epoch
        classnames: classes to read, in label order
        folder_map: class name -> folder name
        seed: decides which events are taken and their order
    """

    def __init__(
        self,
        base_dir,
        per_class_limit=None,
        shuffle_file_order=True,
        classnames=(),
        folder_map=None,
        seed=42,
    ):
        super().__init__()
        self.base_dir = base_dir
        self.per_class_limit = per_class_limit
        self.shuffle = shuffle_file_order
        self.seed = seed
        self.epoch = 0

        folder_map = folder_map or {}
        missing = [c for c in classnames if c not in folder_map]
        if missing:
            raise ValueError(f"Classes {missing} are not in folder_map.")
        class_dirs = [os.path.join(self.base_dir, folder_map[c]) for c in classnames]
        for d in class_dirs:
            if not os.path.isdir(d):
                raise ValueError(f"{d} is not a directory in base_dir {self.base_dir}")

        self.class_dirs = class_dirs
        self.entries = self._build_plan()
        self.num_events = sum(entry[2] for entry in self.entries)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @property
    def plan(self):
        """The entries in the order this epoch reads them."""
        if not self.shuffle:
            return self.entries
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        return [self.entries[i] for i in rng.permutation(len(self.entries))]

    def _build_plan(self):
        """(class_dir, filename, n_rows, row_indices or None) per shard, unshuffled.

        Whole shards where possible (row_indices None); at most one shard per class
        is used partially, with seeded rows rather than the first ones.
        """
        plan = []
        for class_dir in self.class_dirs:
            folder = os.path.basename(class_dir)
            shards = shard_rows(class_dir)
            if not shards:
                raise ValueError(f"No *_x.npy shards in {class_dir}")

            available = sum(rows for _, rows in shards)
            limit = self.per_class_limit
            if isinstance(limit, Mapping):
                limit = limit.get(folder)
            if limit is None:
                for fx, rows in shards:
                    plan.append((class_dir, fx, rows, None))
                print(f"🟢 {folder}: {available:,} events in {len(shards)} shards (no limit)")
                continue

            wanted = int(limit)
            if available < wanted:
                print(
                    f"⚠️  {folder}: {available:,} events available, {wanted:,} requested. "
                    "Taking all of them; the classes are no longer balanced."
                )
                wanted = available

            # Seeded by the class name: one class's sample does not depend on the others.
            rng = np.random.default_rng(class_seed(folder, self.seed))
            order = rng.permutation(len(shards))

            taken = 0
            used = 0
            for idx in order:
                if taken >= wanted:
                    break
                fx, rows = shards[idx]
                missing = wanted - taken
                if rows <= missing:
                    plan.append((class_dir, fx, rows, None))
                    taken += rows
                else:
                    chosen = np.sort(rng.permutation(rows)[:missing])
                    plan.append((class_dir, fx, int(len(chosen)), chosen))
                    taken += len(chosen)
                used += 1

            print(f"🟢 {folder}: {taken:,} events from {used} of {len(shards)} shards")

        return plan

    # No __len__: each worker ends with its own partial batch, so a length computed
    # from num_events would undercount the batches and Lightning would stop early.

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker_info.id, worker_info.num_workers

        # Each worker reads a block of every shard, not whole shards: a batch comes
        # from one worker and a shard holds one class, so this gives every worker (and,
        # with a shuffle buffer much larger than a block, every batch) the class mix.
        for class_dir, fx, n_rows, rows in self.plan:
            begin = worker_id * n_rows // num_workers
            end = (worker_id + 1) * n_rows // num_workers
            if begin == end:
                continue
            X = np.load(os.path.join(class_dir, fx), mmap_mode="r")
            y = np.load(os.path.join(class_dir, fx.replace("_x.npy", "_y.npy")), mmap_mode="r")
            if len(y) != len(X):
                raise ValueError(
                    f"{os.path.join(class_dir, fx)} has {len(X)} rows but its _y.npy has "
                    f"{len(y)} (interrupted write?)."
                )

            # Cloned rows: the shuffle buffer then holds single events, not whole blocks.
            if rows is None:
                xb, yb = np.array(X[begin:end]), np.array(y[begin:end])  # writable copies
            else:
                xb, yb = X[rows[begin:end]], y[rows[begin:end]]
            xt = torch.from_numpy(np.ascontiguousarray(xb)).float()
            yt = torch.from_numpy(np.ascontiguousarray(yb)).long()
            for k in range(len(xt)):
                yield xt[k].clone(), yt[k].clone()


class ShuffleBuffer(IterableDataset):
    """Shuffle a stream through a buffer, with a seeded order per epoch and worker."""

    def __init__(self, dataset, seed: int, buffer_size=20000):
        super().__init__()
        self.dataset = dataset
        self.buffer_size = buffer_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __iter__(self):
        # SeedSequence keeps (seed, epoch, worker) streams apart; seed + worker_id would not.
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        seq = np.random.SeedSequence([self.seed, self.epoch, worker_id])
        seed = int(seq.generate_state(1, np.uint64)[0])

        rng = random.Random(seed)
        buf = []

        for sample in self.dataset:
            buf.append(sample)
            if len(buf) >= self.buffer_size:
                yield _pop_random(buf, rng)

        while buf:
            yield _pop_random(buf, rng)


def _pop_random(buf: list, rng: random.Random):
    """Remove and return a uniformly chosen element in O(1) (swap with the last)."""
    i = rng.randrange(len(buf))
    buf[i], buf[-1] = buf[-1], buf[i]
    return buf.pop()
