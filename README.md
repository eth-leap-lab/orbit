# orbit

Tokenization studies on COLLIDE-2V:
turn the particles of an event into a few integers (encode) and back into particles
(decode). This repository has the data, a loader with optional preprocessing, and the
interface your tokenizer implements. The final tokenizer goes back into lantern.

## Setup (NGT pod)

Clone into `/shared`, which survives a pod restart:

```bash
cd /shared && git clone https://github.com/eth-leap-lab/orbit.git && cd orbit
# only if `uv` is not installed yet:
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/shared/cache/uv-bin UV_NO_MODIFY_PATH=1 sh
source env.sh        # in every new terminal
uv sync              # once, then source env.sh again
```

## Data

```bash
python src/prepare_data.py       # once per pod: about 5 GB in data/
```

It reads the Parquet files on EOS
(`/eos/project/f/foundational-model-dataset/samples/production_final`); ask for access if
you cannot list that folder. To read a copy instead, set `COLLIDE_DATASET_DIR`.

[configs/data/collide2v.yaml](configs/data/collide2v.yaml) sets the processes, events,
particle collection and fields. **The processes there are a placeholder until we decide on
the subset.** The files of each split are fixed in `splits/`, so everyone has the same
events. hh4b is a signal: it is only in the test split.

About the particles:

- The files also contain the particles that PUPPI rejected, with weight 0. They are dropped.
- `pt` is the particle's pT **before** the PUPPI weight. The PUPPI pT is `pt * puppiWeight`.
- `d0` and `dz` are in mm. `pdgId` 0 is a neutral hadron.

## Write a tokenizer

1. Copy [src/tokenization/uniform.py](src/tokenization/uniform.py), a complete small
   example, and change `fit`, `encode` and `decode`.
   [tokenizer.py](src/tokenization/tokenizer.py) describes the interface.
2. Copy `configs/tokenizer/uniform.yaml` to `configs/tokenizer/<name>.yaml` and point
   `_target_` to your class. The other keys are the arguments of its `__init__`.
3. Run it:

```bash
python src/tokenize_events.py tokenizer=<name>              # fit, encode, decode, compare
python src/tokenize_events.py tokenizer=<name> export=true  # also write every event to data/
python src/tokenize_events.py tokenizer=<name> load=<file>  # use a saved tokenizer
```

`encode` gets particles in physical units and `decode` returns them in physical units, so
that all tokenizers can be compared. What happens in between is up to you.

## Train a network

The loader preprocesses the batches while loading, so there is no preprocessed copy on disk
and new settings ([configs/preprocess/default.yaml](configs/preprocess/default.yaml)) apply
right away:

```python
import rootutils

rootutils.setup_root(".", indicator=".project-root", pythonpath=True)
from src.data.datamodule import load_datamodule

dm = load_datamodule("data.batch_size=256")  # data.preprocess=null: physical units
dm.setup()
for batch in dm.train_dataloader():
    batch["x"], batch["mask"], batch["label"]  # (B, K, F), (B, K), (B,)
```

`dm.columns` names the F features. It is a `LightningDataModule`, so `trainer.fit(model, dm)`
works too. In your tokenizer, use the same preprocessing in both directions:

```python
x = pre.transform(particles)  # in encode; pre = dm.preprocessor
particles = pre.inverse(x_decoded, mask)  # in decode
```

Save `pre.state_dict()` with the network and restore it with `Preprocessor.from_state(state)`.

## Tests

`python -m pytest` runs the whole chain on small fake files, without EOS or a GPU.
