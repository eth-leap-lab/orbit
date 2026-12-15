"""The VQ-VAE on the small fake dataset of test_pipeline.py."""

import numpy as np
import torch
from omegaconf import OmegaConf
from test_pipeline import PREPROCESS, dm  # noqa: F401

from src.data.particles import Particles
from src.data.preprocess import Preprocessor
from src.tokenization.export import export
from src.tokenization.vqvae import VQVAE, Quantizer, VQVAETokenizer

CONFIG = OmegaConf.to_container(OmegaConf.load("configs/preprocess/vqvae.yaml"))
DEFAULT = OmegaConf.to_container(OmegaConf.load("configs/preprocess/default.yaml"))


def test_every_pdgid_has_one_of_the_8_classes():
    groups = CONFIG["categories"]["pdgId"]
    assert len(groups) == 8
    assert sorted(i for g in groups for i in g) == sorted(DEFAULT["categories"]["pdgId"])


def test_hadron_classes_follow_the_charge_not_the_sign_of_the_pdgid():
    ids = np.array([[-211, 3112, -3222, 211, -3112, 3222]], np.float32)
    particles = Particles({"pdgId": ids}, np.ones_like(ids, bool))
    pre = Preprocessor({"pdgId": ["onehot", "none"]}, CONFIG["categories"]).fit(particles)
    assert pre.transform(particles)[0].argmax(dim=1).tolist() == [2, 2, 2, 3, 3, 3]


def test_quantizer_takes_the_nearest_code_and_passes_the_gradient_through():
    q = Quantizer(num_codes=32, latent_dim=3, beta=0.9, reset_after=2)
    z = torch.randn(50, 3, requires_grad=True)
    z_q, idx, _ = q(z)
    assert torch.equal(idx, torch.cdist(z, q.codebook).argmin(dim=1))
    torch.testing.assert_close(z_q, q.codebook[idx])
    z_q.sum().backward()
    assert torch.equal(z.grad, torch.ones_like(z))


def test_unused_codes_move_onto_latents():
    q = Quantizer(num_codes=8, latent_dim=3, beta=0.9, reset_after=2)
    z, idx = torch.randn(5, 3) + 100, torch.tensor([0, 0, 1, 1, 1])
    before = q.codebook.detach().clone()
    q.reset_dead_codes(z, idx)
    assert torch.equal(q.codebook, before)
    q.reset_dead_codes(z, idx)
    assert torch.equal(q.codebook[:2], before[:2])
    assert (q.codebook[2:] > 50).all()


def test_round_trip_and_export(dm, tmp_path):  # noqa: F811
    torch.manual_seed(0)
    fields = {k: v for k, v in PREPROCESS["fields"].items() if k != "pdgId"}
    dm.preprocess = {**PREPROCESS, "fields": {**fields, "pdgId": ["onehot", "none"]}}
    dm.setup()
    n_class = len(PREPROCESS["categories"]["pdgId"])
    args = {"n_in": len(dm.columns), "n_out": len(dm.columns) - n_class, "num_codes": 64}
    saved = VQVAETokenizer(device="cpu").set_network(VQVAE(**args), args, dm.preprocessor)
    saved.save(str(tmp_path / "tokenizer"))
    tokenizer = VQVAETokenizer(device="cpu")
    tokenizer.load(str(tmp_path / "tokenizer"))

    p = dm.read("train")
    assert (p.n == 0).any()
    ids = tokenizer.encode(p)
    np.testing.assert_array_equal(saved.encode(p), ids)
    assert ids.shape == (*p.mask.shape, 1)
    assert ((ids[..., 0] >= 0) == p.mask).all()
    decoded = tokenizer.decode(ids)
    assert (decoded.mask == p.mask).all()
    assert "pdgId" not in decoded.values
    assert all(np.isfinite(v).all() for v in decoded.values.values())

    # The batches, and so the padding, must not change the codes.
    tokenizer.batch_size = 7
    np.testing.assert_array_equal(tokenizer.encode(p), ids)

    export(tokenizer, dm.vec_dir, str(tmp_path / "out"))
    dm.vec_dir = str(tmp_path / "out" / "vectorized")
    exported = dm.read("train")
    assert list(exported.values) == ["pt", "eta", "phi", "puppiWeight"]
    assert (exported.mask == p.mask).all()
    np.testing.assert_allclose(exported.values["pt"], decoded.values["pt"], rtol=1e-3, atol=1e-5)
