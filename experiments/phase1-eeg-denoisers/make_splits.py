import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eegdenoisenet"
OUT = Path(__file__).resolve().parent / "splits.json"
SEED = 20261127
FRACTIONS = (0.8, 0.1, 0.1)
GROUP_R = 0.7


def correlation_groups(x, threshold=GROUP_R, chunk=1024):
    z = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    z = z.astype(np.float32)
    rows, cols = [], []
    for start in range(0, len(z), chunk):
        c = np.abs(z[start:start + chunk] @ z.T) / z.shape[1]
        r, k = np.nonzero(c >= threshold)
        rows.append(r + start)
        cols.append(k)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(z), len(z)))
    _, labels = connected_components(graph, directed=False)
    return labels


def grouped_split(labels, rng):
    groups = rng.permutation(np.unique(labels))
    sizes = np.bincount(labels)
    cumulative = np.cumsum(sizes[groups]) / len(labels)
    train_groups = groups[cumulative <= FRACTIONS[0]]
    val_groups = groups[(cumulative > FRACTIONS[0]) & (cumulative <= FRACTIONS[0] + FRACTIONS[1])]
    test_groups = groups[cumulative > FRACTIONS[0] + FRACTIONS[1]]
    pick = lambda g: np.flatnonzero(np.isin(labels, g)).tolist()
    return {"train": pick(train_groups), "val": pick(val_groups), "test": pick(test_groups)}


def main():
    rng = np.random.default_rng(SEED)
    splits = {
        "seed": SEED,
        "fractions": FRACTIONS,
        "grouping": {
            "EEG": f"connected components of the graph |pearson r| >= {GROUP_R} between epochs; whole groups go to one split",
            "EOG": "none; random split",
            "EMG": "none; random split",
        },
    }
    for name in ("EEG", "EOG", "EMG"):
        x = np.load(DATA / f"{name}_all_epochs.npy")
        labels = correlation_groups(x) if name == "EEG" else np.arange(len(x))
        splits[name] = grouped_split(labels, rng)
        splits[name]["n_groups"] = int(labels.max() + 1)
        splits[name]["largest_group"] = int(np.bincount(labels).max())
    OUT.write_text(json.dumps(splits))
    for name in ("EEG", "EOG", "EMG"):
        s = splits[name]
        print(name, {k: len(s[k]) for k in ("train", "val", "test")}, "groups", s["n_groups"], "largest", s["largest_group"])


if __name__ == "__main__":
    main()
