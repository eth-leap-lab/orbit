"""The dataset as PyTorch batches, with or without Lightning.

dm.setup()
for batch in dm.train_dataloader():
    batch["x"]      (B, K, F) features; dm.columns names them
    batch["mask"]   (B, K) True for real particles
    batch["label"]  (B,) index into dm.processes
"""

import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from lightning import LightningDataModule
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.datasets import LocalVectorDataset, ShuffleBuffer
from src.data.particles import Layout, concat, read_class, unflatten
from src.data.preprocess import Preprocessor
from src.data.vectorize import load_splits, vectorize


def _plain(cfg):
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg


class EpochLoader(DataLoader):
    """Passes the epoch to the dataset, so that every epoch has a new order."""

    epoch = 0

    def __iter__(self):
        self.dataset.set_epoch(self.epoch)
        self.epoch += 1
        return super().__iter__()


class Collide2vDataModule(LightningDataModule):
    def __init__(
        self,
        label: str,
        source_dir: str,
        data_dir: str,
        splits_dir: str,
        processes: dict[str, str],
        split_counts: dict[str, dict[str, int]],
        particles: dict,
        seed: int = 42,
        batch_size: int = 512,
        num_workers: int = 4,
        buffer_size: int = 20_000,
        preprocess: dict | None = None,
        fit_events: int = 20_000,
    ):
        super().__init__()
        self.source_dir = source_dir
        self.vec_dir = os.path.join(data_dir, label, "vectorized")
        self.splits_file = os.path.join(splits_dir, f"{label}.json")
        self.process_folders = _plain(processes)
        self.processes = list(self.process_folders)
        self.split_counts = _plain(split_counts)
        self.particles = _plain(particles)
        self.seed = seed
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.buffer_size = buffer_size
        self.preprocess = _plain(preprocess)
        self.fit_events = fit_events
        self.preprocessor = None

    def build(self) -> None:
        """Write the dataset (src/prepare_data.py). Finished shards are skipped."""
        files = load_splits(
            self.splits_file, self.source_dir, self.process_folders, self.split_counts, self.seed
        )
        vectorize(self.source_dir, self.vec_dir, self.process_folders, files, self.particles)

    def classes_in(self, split: str) -> list[str]:
        return [p for p in self.processes if self.split_counts[split].get(p, 0) > 0]

    def read(self, split: str, max_events: int | None = None):
        """Particles of a split in physical units, up to max_events per process."""
        path = os.path.join(self.vec_dir, split)
        return concat(
            [
                read_class(path, c, self.layout, max_events, self.seed)
                for c in self.classes_in(split)
            ]
        )

    @property
    def layout(self) -> Layout:
        if not os.path.exists(os.path.join(self.vec_dir, "feature_map.json")):
            raise FileNotFoundError(f"No dataset in {self.vec_dir}: run src/prepare_data.py.")
        return Layout.read(self.vec_dir)

    @property
    def columns(self) -> list[str]:
        return self.preprocessor.columns if self.preprocessor else self.layout.fields

    def setup(self, stage: str | None = None) -> None:
        if self.trainer is not None and self.trainer.world_size > 1:
            raise RuntimeError("Every device would see the same batches: use one device.")
        if self.preprocess and self.preprocessor is None:
            sample = self.read("train", self.fit_events)
            self.preprocessor = Preprocessor(**self.preprocess).fit(sample)

    def _collate(self, events) -> dict:
        rows, labels = zip(*events, strict=True)
        layout = self._layout
        particles = unflatten(torch.stack(rows), layout)
        if self.preprocessor:
            x = self.preprocessor.transform(particles)
        else:
            x = torch.stack([particles.values[f] for f in layout.fields], dim=-1)
        return {"x": x, "mask": particles.mask, "label": torch.stack(labels)}

    def _loader(self, split: str) -> DataLoader:
        self._layout = self.layout
        names = self.classes_in(split)
        stream = LocalVectorDataset(
            os.path.join(self.vec_dir, split),
            per_class_limit={c: self.split_counts[split][c] for c in names},
            shuffle_file_order=split == "train",
            classnames=names,
            folder_map={c: c for c in names},
            seed=self.seed,
        )
        return (EpochLoader if split == "train" else DataLoader)(
            ShuffleBuffer(stream, buffer_size=self.buffer_size, seed=self.seed),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self._collate,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")

    def test_dataloader(self) -> DataLoader:
        return self._loader("test")


def load_datamodule(*overrides: str) -> Collide2vDataModule:
    """The dataset of the configs, for notebooks and your own scripts:
    load_datamodule("data.batch_size=256")."""
    root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("PROJECT_ROOT", str(root))
    with initialize_config_dir(str(root / "configs"), version_base="1.3"):
        cfg = compose("prepare_data", overrides=list(overrides))
    return instantiate(cfg.data)
