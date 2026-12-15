"""Train the VQ-VAE tokenizer. STUB: the training loop is still to be written.

python src/train_model.py
"""

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.datamodule import load_datamodule
from src.tokenization.vqvae import INPUT_ONLY, VQVAE, VQVAETokenizer


def train(net: VQVAE, dm) -> None:
    """TODO: the training loop.

    For each batch of dm.train_dataloader():
        reco, vq_loss, z, idx = net(batch["x"], batch["mask"])
        loss = squared error of reco and the first n_out columns of x, real particles only,
               + alpha * vq_loss
        after the optimizer step: net.quantizer.reset_dead_codes(z, idx)

    ORBIT used alpha = 10, AdamW (weight decay 0.01), learning rate 5e-4 to 1e-3, gradient
    clipping at 1 and 30 epochs. Besides the loss, watch the fraction of codes in use.
    """
    raise NotImplementedError("The training loop is still to be written.")


def main() -> None:
    dm = load_datamodule("preprocess=vqvae", "data.batch_size=256")
    dm.setup()
    n_in = len(dm.columns)
    n_class = sum(c.startswith(f"{INPUT_ONLY}_is_") for c in dm.columns)
    net_args = {"n_in": n_in, "n_out": n_in - n_class, "num_codes": 4096}
    net = VQVAE(**net_args)
    train(net, dm)
    VQVAETokenizer().set_network(net, net_args, dm.preprocessor).save("logs/vqvae_tokenizer")


if __name__ == "__main__":
    main()
