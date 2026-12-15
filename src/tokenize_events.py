"""Fit a tokenizer (or load one), encode and decode test events, print what changed.

python src/tokenize_events.py tokenizer=<name> [tokenizer.<key>=...] [export=true]
"""

import os

import hydra
import numpy as np
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.tokenization.export import export


def report(original, decoded, meta: dict) -> None:
    """A first check that encode and decode work, not a full evaluation."""
    bits = sum(int(np.ceil(np.log2(max(size, 2)))) for size in meta["codebook"])
    print(f"{meta['method']}: codebook {meta['codebook']}, {bits} bits per token")
    print(f"particles per event: {original.n.mean():.1f} -> {decoded.n.mean():.1f}")
    if meta["order_preserving"]:
        for field, v in decoded.values.items():
            diff = np.abs(v - original.values[field])[original.mask]
            if field == "phi":
                diff = np.minimum(diff, 2 * np.pi - diff)
            print(f"  {field:12s} mean |decoded - original| = {diff.mean():.4g}")


@hydra.main(version_base="1.3", config_path="../configs", config_name="tokenize_events.yaml")
def main(cfg) -> None:
    dm = hydra.utils.instantiate(cfg.data)
    tokenizer = hydra.utils.instantiate(cfg.tokenizer)
    if cfg.load:
        tokenizer.load(cfg.load)
    else:
        tokenizer.fit(dm.read("train", cfg.fit_events))
        path = os.path.join(
            hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, "tokenizer"
        )
        tokenizer.save(path)
        print(f"Saved the tokenizer: {path}")

    test = dm.read("test", cfg.check_events)
    report(test, tokenizer.decode(tokenizer.encode(test)), tokenizer.meta())

    if cfg.export:
        out = os.path.join(cfg.data_dir, f"{cfg.data.label}_tok_{tokenizer.name}")
        export(tokenizer, dm.vec_dir, out, cfg.overwrite)
        print(f"Written to {out}")


if __name__ == "__main__":
    main()
