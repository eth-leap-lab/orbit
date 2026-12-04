"""COLLIDE-2V Parquet files -> shards. The source files are only ever read."""

import hashlib
import json
import os

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

SPLITS = ("train", "val", "test")


def class_seed(name: str, seed: int) -> int:
    """One seed per process, so one process's draw does not depend on the others."""
    digest = hashlib.blake2b(f"{seed}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(path + ".part", path)


def choose_files(source_dir: str, folder: str, targets: dict[str, int], seed: int) -> dict:
    """{split: [files]}: whole files in a seeded order until each split has its events."""
    path = os.path.join(source_dir, folder)
    names = sorted(n for n in os.listdir(path) if n.endswith(".parquet"))
    order = iter(np.random.default_rng(class_seed(folder, seed)).permutation(len(names)))
    chosen = {}
    for split, target in targets.items():
        chosen[split], events = [], 0
        while events < target:
            i = next(order, None)
            if i is None:
                raise ValueError(f"{path} has too few events for {targets}.")
            chosen[split].append(names[i])
            events += pq.read_metadata(os.path.join(path, names[i])).num_rows
    return chosen


def load_splits(path: str, source_dir: str, processes, split_counts, seed: int) -> dict:
    """{process: {split: [files]}} from the committed file, or a new one written there."""
    settings = {"processes": processes, "split_counts": split_counts, "seed": seed}
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
        if stored["settings"] != settings:
            raise ValueError(
                f"{path} was made with other processes, split_counts or seed. Give the new "
                "selection a new data.label."
            )
        return stored["files"]
    files = {}
    for name, folder in processes.items():
        targets = {s: split_counts.get(s, {}).get(name, 0) for s in SPLITS}
        files[name] = choose_files(source_dir, folder, targets, seed)
    write_json(path, {"settings": settings, "files": files})
    print(f"Chose the files of each split: {path}\nCommit it, so everyone gets the same events.")
    return files


def read_events(path: str, particles: dict) -> tuple[np.ndarray, int]:
    """Rows of one Parquet file (see src/data/particles.py), and how many events had more
    than topk particles."""
    prefix, topk = particles["collection"] + "_", particles["topk"]
    columns = [prefix + c for c in particles["fields"].values()]
    require = particles.get("require")
    cut = [prefix + require] if require else []
    table = pq.read_table(path, columns=list(dict.fromkeys(columns + cut)), partitioning=None)

    def column(name):
        return ak.values_astype(ak.from_arrow(table[name]), np.float32)

    arrays = [column(c) for c in columns]
    if require:
        keep = column(cut[0]) > 0
        arrays = [a[keep] for a in arrays]
    order = ak.argsort(arrays[0], axis=1, ascending=False)  # pt, highest first
    count = ak.to_numpy(ak.num(arrays[0], axis=1))
    padded = [ak.fill_none(ak.pad_none(a[order], topk, clip=True), 0) for a in arrays]
    block = np.stack([ak.to_numpy(a, allow_missing=False) for a in padded], axis=2)
    if not np.isfinite(block).all():
        raise ValueError(f"{path} has NaN or infinite values.")
    kept = np.minimum(count, topk)[:, None]
    rows = np.concatenate([block.reshape(len(block), -1), kept], axis=1)
    return rows.astype(np.float32), int((count > topk).sum())


def vectorize(source_dir: str, vec_dir: str, processes: dict, files: dict, particles: dict):
    """Write every shard that is missing."""
    fields = list(particles["fields"])
    if fields[0] != "pt":
        raise ValueError("data.particles.fields must start with pt.")
    width = particles["topk"] * len(fields) + 1
    feature_map = {
        "particles": {
            "start": 0,
            "end": width,
            "columns": [f"particles_{f}" for f in fields],
            "topk": particles["topk"],
            "count": True,
            "source": particles,
        }
    }
    map_path = os.path.join(vec_dir, "feature_map.json")
    if os.path.exists(map_path):
        with open(map_path) as f:
            if json.load(f) != feature_map:
                raise ValueError(
                    f"{vec_dir} was built with other data.particles settings. Use a new "
                    "data.label."
                )
    else:
        write_json(map_path, feature_map)

    for label, (name, folder) in enumerate(processes.items()):
        for split, names in files[name].items():
            out_dir = os.path.join(vec_dir, split, name)
            for i, fname in enumerate(names):
                out = os.path.join(out_dir, fname.replace(".parquet", "_x.npy"))
                if os.path.exists(out):
                    continue
                os.makedirs(out_dir, exist_ok=True)
                x, cut_short = read_events(os.path.join(source_dir, folder, fname), particles)
                # Labels first: a shard is finished once its _x.npy exists.
                np.save(out.replace("_x.npy", "_y.npy"), np.full(len(x), label, np.int64))
                with open(out + ".part", "wb") as f:
                    np.save(f, x)
                os.replace(out + ".part", out)
                note = f", {cut_short} with more than topk particles" if cut_short else ""
                print(f"{split}/{name} {i + 1}/{len(names)}: {len(x)} events{note}", flush=True)
