"""The whole chain on small fake COLLIDE-2V files: no EOS or GPU needed."""

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.data.datamodule import Collide2vDataModule
from src.tokenization.export import export
from src.tokenization.uniform import UniformTokenizer

PIDS = [-211, 0, 22, 211]
FIELDS = {"pt": "PT", "eta": "Eta", "phi": "Phi", "pdgId": "PID", "puppiWeight": "PuppiW"}
PREPROCESS = {
    "fields": {
        "pt": ["log1p", "robust"],
        "eta": ["identity", "standard"],
        "phi": ["trig", "none"],
        "pdgId": ["onehot", "none"],
        "puppiWeight": ["identity", "minmax"],
    },
    "categories": {"pdgId": PIDS},
}


def fake_file(path, rng, events=40):
    n = rng.integers(0, 12, events)
    total = n.sum()
    columns = {
        "PT": rng.exponential(5, total) + 1,
        "Eta": rng.uniform(-4, 4, total),
        "Phi": rng.uniform(-3.1, 3.1, total),
        "PID": rng.choice(PIDS, total).astype(float),
        "PuppiW": rng.choice([0, 0.5, 1], total),
    }
    table = {
        f"L1T_PUPPIPart_{k}": ak.to_arrow(
            ak.unflatten(v.astype(np.float32), n), extensionarray=False
        )
        for k, v in columns.items()
    }
    pq.write_table(pa.table(table), path)


@pytest.fixture
def dm(tmp_path):
    rng = np.random.default_rng(0)
    for process in ("a", "b"):
        (tmp_path / "source" / process).mkdir(parents=True)
        for i in range(6):
            fake_file(tmp_path / "source" / process / f"{process}-{i}.parquet", rng)
    dm = Collide2vDataModule(
        label="fake",
        source_dir=str(tmp_path / "source"),
        data_dir=str(tmp_path / "data"),
        splits_dir=str(tmp_path / "splits"),
        processes={"a": "a", "b": "b"},
        split_counts={"train": {"a": 80}, "val": {"a": 40}, "test": {"a": 40, "b": 40}},
        particles={
            "collection": "L1T_PUPPIPart",
            "fields": FIELDS,
            "require": "PuppiW",
            "topk": 16,
        },
        batch_size=16,
        num_workers=0,
        preprocess=PREPROCESS,
    )
    dm.build()
    return dm


def test_the_dataset_holds_the_selected_particles_sorted_by_pt(dm):
    p = dm.read("test")
    assert len(p) == 80
    assert (p.values["puppiWeight"][p.mask] > 0).all()
    pt = p.values["pt"]
    assert (np.diff(pt, axis=1) <= 0).all()


def test_changed_settings_need_a_new_label(dm):
    dm.split_counts = {**dm.split_counts, "val": {"a": 10}}
    with pytest.raises(ValueError, match="new data.label"):
        dm.build()


def test_preprocessing_can_be_inverted(dm):
    dm.setup()
    p = dm.read("test")
    back = dm.preprocessor.inverse(dm.preprocessor.transform(p), p.mask)
    for field, v in p.values.items():
        np.testing.assert_allclose(back.values[field], v, atol=1e-4, err_msg=field)


def test_loader_gives_every_event_once_in_a_new_order_each_epoch(dm):
    dm.setup()
    loader = dm.train_dataloader()
    epochs = [torch.cat([b["x"].sum(dim=(1, 2)) for b in loader]) for _ in range(2)]
    assert len(epochs[0]) == 80
    assert not torch.equal(epochs[0], epochs[1])
    torch.testing.assert_close(epochs[0].sort().values, epochs[1].sort().values)


def test_tokenizer_round_trip_and_export(dm, tmp_path):
    steps = {"pt": 0.01, "eta": 0.01, "phi": 0.01, "puppiWeight": 0.1}
    tokenizer = UniformTokenizer(steps, {"pdgId": PIDS})
    tokenizer.fit(dm.read("train"))
    tokenizer.save(str(tmp_path / "tokenizer"))
    loaded = UniformTokenizer(steps, {"pdgId": PIDS})
    loaded.load(str(tmp_path / "tokenizer"))

    p = dm.read("train")
    decoded = loaded.decode(loaded.encode(p))
    assert (decoded.mask == p.mask).all()
    assert (decoded.values["pdgId"] == p.values["pdgId"]).all()
    np.testing.assert_allclose(decoded.values["eta"], p.values["eta"], atol=0.006)

    export(tokenizer, dm.vec_dir, str(tmp_path / "out"))
    dm.vec_dir = str(tmp_path / "out" / "vectorized")
    np.testing.assert_array_equal(dm.read("train").values["pt"], decoded.values["pt"])
