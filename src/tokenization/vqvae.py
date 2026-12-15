"""VQ-VAE tokenizer: one code per particle, computed with the whole event in view.

The network is the one of the ORBIT study (gabbro, VQVAETransformer) with a plain vector
quantiser. The particle class is an input only: it is not reconstructed.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.particles import Particles
from src.data.preprocess import Preprocessor
from src.tokenization.tokenizer import Tokenizer

INPUT_ONLY = "pdgId"


class MHA(nn.Module):
    """Self-attention with the parameter names and initialisation of nn.MultiheadAttention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, keep):  # keep: (B, 1, 1, K) bool, True = real particle
        B, K, D = x.shape
        q, k, v = (
            F.linear(x, self.in_proj_weight, self.in_proj_bias)
            .view(B, K, 3, self.heads, D // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.out_proj(o.transpose(1, 2).reshape(B, K, D))


class Block(nn.Module):
    """Pre-norm attention and MLP, each with a learned gate on its residual."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.attn_norm, self.attn = nn.LayerNorm(dim), MHA(dim, heads)
        self.attn_gate = nn.Parameter(torch.ones(dim))
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.mlp_gate = nn.Parameter(torch.ones(dim))

    def forward(self, x, m):  # m: (B, K, 1) bool
        x = x + self.attn(self.attn_norm(x), m[:, None, None, :, 0]) * m * self.attn_gate
        return (x + self.mlp(x) * self.mlp_gate) * m


class Quantizer(nn.Module):
    """Replaces each latent vector by the nearest of K learned code vectors."""

    def __init__(self, num_codes: int, latent_dim: int, beta: float, reset_after: int):
        super().__init__()
        self.beta, self.reset_after = beta, reset_after
        self.codebook = nn.Parameter(torch.randn(num_codes, latent_dim))
        self.register_buffer("unused_steps", torch.zeros(num_codes, dtype=torch.long))

    @torch.no_grad()
    def nearest(self, z):
        # ||z - c||^2 without ||z||^2, which is the same for every code.
        return (self.codebook.square().sum(-1) - 2 * z @ self.codebook.T).argmin(-1)

    def forward(self, z):
        """(n, Z) -> quantised (n, Z), code ids (n,), VQ loss."""
        idx = self.nearest(z)
        c = self.codebook[idx]
        to_codes = (z - c.detach()).square().mean(-1)
        to_latents = (z.detach() - c).square().mean(-1)
        loss = ((1 - self.beta) * to_codes + self.beta * to_latents).sum() / max(len(z), 1)
        # Straight-through: the value is c, the gradient goes to z as if nothing happened.
        return z + (c - z).detach(), idx, loss

    @torch.no_grad()
    def reset_dead_codes(self, z, idx) -> None:
        """Once per optimizer step: move codes unused for reset_after steps onto latents."""
        self.unused_steps += 1
        self.unused_steps[idx] = 0
        dead = (self.unused_steps >= self.reset_after).nonzero()[:, 0]
        if len(dead) and len(z):
            new = z[torch.randperm(len(z), device=z.device).repeat(len(dead) // len(z) + 1)]
            new = new[: len(dead)]
            # The noise (1 % of the length) keeps copies of the same latent apart.
            noise = 0.01 * new.norm(dim=-1, keepdim=True) * torch.randn_like(new)
            self.codebook[dead] = new + noise
            self.unused_steps[dead] = 0


class VQVAE(nn.Module):
    """x (B, K, n_in) -> reconstruction (B, K, n_out) of the first n_out columns."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        num_codes: int = 4096,
        latent_dim: int = 8,
        dim: int = 128,
        heads: int = 8,
        blocks: int = 4,
        beta: float = 0.9,
        reset_after: int = 500,
    ):
        super().__init__()
        self.input_projection = nn.Linear(n_in, dim)
        self.encoder = nn.ModuleList(Block(dim, heads) for _ in range(blocks))
        self.latent_projection_in = nn.Linear(dim, latent_dim)
        self.quantizer = Quantizer(num_codes, latent_dim, beta, reset_after)
        self.latent_projection_out = nn.Linear(latent_dim, dim)
        self.decoder = nn.ModuleList(Block(dim, heads) for _ in range(blocks))
        self.output_projection = nn.Linear(dim, n_out)

    def latents(self, x, mask):
        """Latents (n, Z) of the n real particles of the batch."""
        m = mask[..., None]
        h = self.input_projection(x) * m
        for block in self.encoder:
            h = block(h, m)
        return self.latent_projection_in(h)[mask]

    def reconstruct(self, z, mask):
        m = mask[..., None]
        h = z.new_zeros(*mask.shape, z.shape[-1])
        h[mask] = z
        h = self.latent_projection_out(h) * m
        for block in self.decoder:
            h = block(h, m)
        return self.output_projection(h) * m

    def forward(self, x, mask):
        """For training: reconstruction, VQ loss, and latents and ids of real particles."""
        z = self.latents(x, mask)
        z_q, idx, vq_loss = self.quantizer(z)
        return self.reconstruct(z_q, mask), vq_loss, z.detach(), idx

    def encode(self, x, mask):
        """Code ids (B, K), -1 in empty slots."""
        ids = torch.full(mask.shape, -1, device=x.device)
        ids[mask] = self.quantizer.nearest(self.latents(x, mask))
        return ids

    def decode(self, ids):
        mask = ids >= 0
        return self.reconstruct(self.quantizer.codebook[ids[mask]], mask)


class VQVAETokenizer(Tokenizer):
    """A trained VQVAE behind the tokenizer interface. Decoded particles have no pdgId."""

    name = "vqvae"
    order_preserving = True

    def __init__(self, batch_size: int = 256, device: str | None = None):
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: VQVAE | None = None

    def fit(self, particles: Particles) -> None:
        raise NotImplementedError("Train with src/train_model.py, then use load=<file>.")

    def set_network(self, net: VQVAE, net_args: dict, pre: Preprocessor) -> "VQVAETokenizer":
        self.net, self.net_args, self.pre = net, net_args, pre
        return self

    @torch.no_grad()
    def encode(self, particles: Particles) -> np.ndarray:
        ids = np.full((*particles.mask.shape, 1), -1, dtype=np.int32)
        for i in range(0, len(particles), self.batch_size):
            part = slice(i, i + self.batch_size)
            mask = particles.mask[part]
            k = max(int(mask.sum(1).max()), 1)  # particles fill the first slots
            values = {f: v[part, :k] for f, v in particles.values.items()}
            x = self.pre.transform(Particles(values, mask[:, :k])).to(self.device)
            m = torch.as_tensor(mask[:, :k], device=self.device)
            ids[part, :k, 0] = self.net.encode(x, m).cpu().numpy()
        return ids

    @torch.no_grad()
    def decode(self, ids: np.ndarray) -> Particles:
        mask = ids[..., 0] >= 0
        fields = [f for f in self.pre.fields if f != INPUT_ONLY]
        values = {f: np.zeros(mask.shape, np.float32) for f in fields}
        for i in range(0, len(ids), self.batch_size):
            part = slice(i, i + self.batch_size)
            k = max(int(mask[part].sum(1).max()), 1)
            batch = torch.as_tensor(ids[part, :k, 0], device=self.device).long()
            decoded = self.pre.inverse(self.net.decode(batch), batch >= 0, fields)
            for f in fields:
                values[f][part, :k] = decoded.values[f]
        # pt > 0 marks a particle in the stored dataset.
        values["pt"][mask] = values["pt"][mask].clip(min=1e-3)
        return Particles(values, mask)

    def meta(self) -> dict:
        return {
            "method": self.name,
            "order_preserving": self.order_preserving,
            "codebook": [self.net_args["num_codes"]],
            "not_decoded": [INPUT_ONLY],
            "net": self.net_args,
        }

    def save(self, path: str) -> None:
        state = {
            "net_args": self.net_args,
            "net": self.net.state_dict(),
            "preprocessor": self.pre.state_dict(),
        }
        torch.save(state, path)

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        net = VQVAE(**state["net_args"]).to(self.device).eval()
        net.load_state_dict(state["net"])
        self.set_network(net, state["net_args"], Preprocessor.from_state(state["preprocessor"]))
