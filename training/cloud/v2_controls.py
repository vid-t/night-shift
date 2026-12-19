"""Local CPU controls. Prepare folds and validation before renting a card."""
import argparse
import tempfile
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from hai.baselines import features
from hai.config import use_table
from hai.dataset import LOOPS
from hai.export import record
from v2_data import file_sha256 as sha

PARQUET = "9ac154875ce72ceae9f6c787a48251b65bc97221785fadb32c98a69a1889bc4d"
FOLDS = tuple(f"fold{i}" for i in range(7))
PREPARE = (*FOLDS, "validation")
TRAINING = Path(__file__).resolve().parents[1]


def hint_features(train, evaluation):
    # Load just the dataset classes from the pinned checkout, without loading a language model.
    if "opentslm" not in sys.modules:
        pkg = types.ModuleType("opentslm")
        pkg.__path__ = [str(TRAINING.parent / "external/OpenTSLM/src/opentslm")]
        sys.modules["opentslm"] = pkg
    if str(TRAINING) not in sys.path:
        sys.path.insert(0, str(TRAINING))
    import HAIAttackQADataset as dataset

    rows = [record(r) for r in train.itertuples()]
    units, laws = dataset.quiet_units(rows), dataset.fit_laws(rows)

    def displayed(row):
        slots = {}
        for channel in row["series"]:
            unit = dataset.unit_for(units, row["version"], row["loop"], channel["name"])
            size = dataset.displayed_size(channel["values"], channel["scale"], unit)
            slots.setdefault(channel["role"], []).append(size)
        cols = []
        for role, n in (("target", 2), ("measurement", 1), ("command", 2)):
            xs = slots.get(role, [])
            cols.extend(xs + [np.nan] * (n - len(xs)))
        law = dataset.law_seconds(row, laws)
        cols.append(np.nan if law is None else law)
        return cols + [int(row["loop"] == k) for k in sorted(LOOPS)]

    return [displayed(row) for row in rows], [displayed(record(r)) for r in evaluation.itertuples()]


def tensor(frame):
    x = np.zeros((len(frame), 5, 300), dtype=np.float32)
    has = np.zeros((len(frame), 5), dtype=np.float32)
    for j, r in enumerate(frame.itertuples()):
        off = {"target": 0, "measurement": 2, "command": 3}
        for role, series, scale in zip(r.roles, r.values, r.scales, strict=True):
            k = off[role]
            off[role] += 1
            q = series.astype(np.float64)
            x[j, k] = (q - q[:30].mean()) / scale
            has[j, k] = 1
    return x, np.c_[has, np.array([[r == loop for loop in LOOPS] for r in frame.loop], np.float32)]


def rocket(train, held, y, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket

    xt, ct = train
    xv, cv = held
    model = MiniRocket(n_kernels=10000, n_jobs=3, random_state=seed)
    scaler = StandardScaler(with_mean=False)
    ft = scaler.fit_transform(np.c_[model.fit_transform(xt), ct])
    fv = scaler.transform(np.c_[model.transform(xv), cv])
    ridge = RidgeClassifier(alpha=1.0, solver="lsqr", tol=1e-4, max_iter=1000)
    return ridge.fit(ft, y).decision_function(fv)


def boost(x, y, held, seed):
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=seed)
    return model.fit(x, y).predict_proba(held)[:, 1]


def controls(train, held):
    if set(train.example_id) & set(held.example_id):
        raise ValueError("control train/held overlap")
    scales = {(r.version, t): c for r in train.itertuples() for t, c in zip(r.tags, r.scales)}
    xv, tv = features(held, scales), tensor(held)
    matched = train[train.train_use]
    hx, hv = hint_features(matched, held)
    scores = {"hints": boost(hx, matched.label.eq("attack"), hv, 0)[None, :]}
    for prefix, sample in (("matched", matched), ("full", train)):
        y = sample.label.eq("attack").to_numpy()
        x, t = features(sample, scales), tensor(sample)
        scores[prefix + "_hgb"] = np.stack([boost(x, y, xv, s) for s in range(3)])
        scores[prefix + "_rocket"] = np.stack([rocket(t, tv, y, s) for s in range(3)])
    return scores


def ids(path):
    with path.open() as stream:
        return [json.loads(line)["example_id"] for line in stream]


def prepare(source, data, cache, splits=PREPARE):
    if cache.exists():
        raise FileExistsError(cache)
    cache.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as staging:
        tmp = Path(staging) / "controls"
        _compute(source, data, tmp, splits)
        tmp.rename(cache)


def _compute(source, data, cache, splits):
    use_table("v2")
    path = source / "examples.parquet"
    if sha(path) != PARQUET:
        raise ValueError("unexpected v2 parquet")
    train = pd.read_parquet(path, filters=[("split", "=", "train")])
    cache.mkdir(parents=True, exist_ok=False)
    for split in splits:
        print("Controls", split, flush=True)
        target = ids(data / "truth" / f"{split}.jsonl")
        pool = train
        fit = "final"
        if split in FOLDS:
            held = train[train.example_id.isin(target)]
            ((version, file),) = held[["version", "file"]].drop_duplicates().to_numpy()
            pool = train[~((train.version == version) & (train.file == file))]
            fit = split
        else:
            frame = pd.read_parquet(path, filters=[("split", "=", split)])
            held = frame[frame.example_id.isin(target)]
        matched = ids(data / "fit" / fit / "train.jsonl")
        if sorted(matched) != sorted(pool[pool.train_use].example_id) or sorted(target) != sorted(held.example_id):
            raise ValueError(f"control ID mismatch in {split}")
        scores = controls(pool, held)
        np.savez(cache / f"{split}.npz", ids=held.example_id.to_numpy(dtype=str), **scores)
    (cache / "checks.json").write_text(json.dumps(checksums(data, cache, splits), sort_keys=True))


def checksums(data, cache, splits):
    expected = {s: sha(cache / f"{s}.npz") for s in splits}
    expected.update(package=sha(data / "manifest.json"), controls=sha(Path(__file__)),
                    renderer=sha(TRAINING / "HAIAttackQADataset.py"),
                    features=sha(TRAINING.parent / "src/hai/baselines.py"))
    return expected


def verify(data, cache, splits=PREPARE):
    checks = json.loads((cache / "checks.json").read_text())
    if checks != checksums(data, cache, splits):
        raise ValueError("stale CPU controls")
    return checks


def emit(cache, results, tier, splits=PREPARE):
    for split in splits:
        count = 2 if split in FOLDS and tier != 31 else 3
        dest = results / "scores" / split
        dest.mkdir(parents=True, exist_ok=True)
        with np.load(cache / f"{split}.npz") as scores:
            for name in scores.files:
                if name == "ids":
                    continue
                values = scores[name][:count].astype(np.float64).mean(axis=0)
                path = dest / f"{name}.jsonl"
                text = "".join(json.dumps(dict(example_id=i, margin=v), allow_nan=False) + "\n"
                               for i, v in zip(scores["ids"], values, strict=True))
                if path.exists():
                    if path.read_text() != text:
                        raise ValueError(f"control output differs from frozen predictions: {path}")
                    continue
                tmp = path.with_suffix(".tmp")
                tmp.write_text(text)
                tmp.replace(path)


if __name__ == "__main__":
    import v2_data

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "data", "cache"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    v2_data.verify(args.data)
    prepare(args.source, args.data, args.cache)
