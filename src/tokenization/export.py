"""Encode and decode every event of a dataset.

<out>/meta.json, tokenizer                        the tokenizer
<out>/ids/<split>/<process>/*_ids.npy             token ids (N, T, S)
<out>/vectorized/<split>/<process>/*_x.npy        decoded particles, stored like the
                                                  original dataset, same event order,
                                                  with the fields the tokenizer decodes
"""

import json
import os
import shutil

import numpy as np

from src.data.particles import Layout, flatten, shard_rows, unflatten
from src.data.vectorize import write_json
from src.tokenization.tokenizer import Tokenizer


def export(tokenizer: Tokenizer, vec_dir: str, out: str, overwrite: bool = False) -> None:
    if os.path.exists(out):
        if not overwrite:
            raise FileExistsError(f"{out} exists; overwrite=true replaces it.")
        shutil.rmtree(out)
    layout = Layout.read(vec_dir)
    os.makedirs(os.path.join(out, "vectorized"))
    for split in sorted(e.name for e in os.scandir(vec_dir) if e.is_dir()):
        for process in sorted(os.listdir(os.path.join(vec_dir, split))):
            src = os.path.join(vec_dir, split, process)
            dec_dir = os.path.join(out, "vectorized", split, process)
            ids_dir = os.path.join(out, "ids", split, process)
            os.makedirs(dec_dir)
            os.makedirs(ids_dir)
            for name, _ in shard_rows(src):
                ids = tokenizer.encode(unflatten(np.load(os.path.join(src, name)), layout))
                np.save(os.path.join(ids_dir, name.replace("_x.npy", "_ids.npy")), ids)
                decoded = tokenizer.decode(ids)
                fields = [f for f in layout.fields if f in decoded.values]
                np.save(os.path.join(dec_dir, name), flatten(decoded, Layout(layout.topk, fields)))
                shutil.copy(os.path.join(src, name.replace("_x.npy", "_y.npy")), dec_dir)
            print(f"Exported {split}/{process}", flush=True)
    with open(os.path.join(vec_dir, "feature_map.json")) as f:
        feature_map = json.load(f)
    feature_map["particles"]["columns"] = [f"particles_{f}" for f in fields]
    feature_map["particles"]["end"] = layout.topk * len(fields) + 1
    write_json(os.path.join(out, "vectorized", "feature_map.json"), feature_map)
    tokenizer.save(os.path.join(out, "tokenizer"))
    write_json(os.path.join(out, "meta.json"), {**tokenizer.meta(), "source": vec_dir})
