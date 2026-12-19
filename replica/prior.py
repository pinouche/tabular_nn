"""Reconstructed latent DAG prior. Each table is addressable by (seed, index)."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Prior:
    rows: int = 64
    features: int = 8
    context: int = 48
    categorical: float = 0.3
    sparse: float = 0.1

    def __post_init__(self):
        if not (2 <= self.context < self.rows and self.features > 0):
            raise ValueError("Need at least two context rows, one query and one feature")
        if not all(0 <= p <= 1 for p in (self.categorical, self.sparse)):
            raise ValueError("Probabilities must be in [0,1]")

    def sample(self, task, seed, index):
        rng = np.random.default_rng([seed, index])
        width = int(rng.integers(4, 17))
        nodes = []
        graph = []

        def transform(z):
            h = z @ rng.normal(size=(z.shape[1], width)) / np.sqrt(z.shape[1])
            h += rng.normal(scale=0.3, size=width)
            return rng.choice([np.tanh, np.sin, np.abs, np.negative])(h)

        for i in range(rng.integers(5, 16)):
            count = 0 if i == 0 or rng.random() < 0.12 else rng.integers(1, min(i, 3) + 1)
            parents = rng.choice(i, size=count, replace=False).tolist()
            graph.append(parents)
            if not parents:
                z = rng.normal(size=(self.rows, width))
            elif rng.random() < 0.5:
                z = transform(np.concatenate([nodes[p] for p in parents], axis=1))
            else:
                z = sum(transform(nodes[p]) for p in parents) / np.sqrt(count)
            nodes.append(z + rng.normal(scale=10 ** rng.uniform(-2, -0.5), size=z.shape))

        def readout(node):
            mask = rng.choice(width, size=rng.integers(1, width + 1), replace=False)
            return nodes[node][:, mask] @ rng.normal(size=len(mask))

        def bucket(v, k):
            # Midpoints between distinct context observations ensure class coverage.
            unique = np.unique(v[:self.context])
            k = min(k, len(unique))
            cuts = np.sort(rng.choice(len(unique) - 1, k - 1, replace=False))
            edges = (unique[cuts] + unique[cuts + 1]) / 2
            return rng.permutation(k)[np.searchsorted(edges, v)]

        target = int(rng.integers(len(nodes)))
        sources = rng.integers(len(nodes), size=self.features)
        # Guarantee one related feature, possibly from the same latent vector.
        sources[rng.integers(self.features)] = rng.choice(graph[target] or [target])
        x = np.column_stack([readout(i) for i in sources])
        cat = rng.random(self.features) < self.categorical
        for j in np.flatnonzero(cat):
            # Gumbel-max samples the categorical softmax of a latent projection.
            k = rng.integers(2, 13)
            logits = nodes[sources[j]] @ rng.normal(size=(width, k))
            x[:, j] = (logits + rng.gumbel(size=logits.shape)).argmax(axis=1)
        rates = rng.uniform(0, 0.12, self.features)
        sparse = rng.random(self.features) < self.sparse
        rates[sparse] = rng.uniform(0.65, 0.98, sparse.sum())
        pattern = rng.choice(["scattered", "together", "separate", "mostly", "complete"],
                             p=[0.45, 0.15, 0.15, 0.1, 0.15])
        missing = rng.random(x.shape) < rates
        if pattern in ("together", "separate"):
            group = rng.integers(2, size=self.features)
            rows = rng.random((self.rows, 1)) < rng.uniform(0.15, 0.5)
            missing |= (rows == group) if pattern == "separate" else (rows & (group == 1))
        elif pattern == "mostly":
            missing |= rng.random(x.shape) < rng.uniform(0.6, 0.9)
        elif pattern == "complete":
            missing[:] = False
        x[missing] = np.nan
        y = readout(target)
        if task == "classifier":
            y = bucket(y, rng.integers(2, min(10, self.context) + 1))
        elif task == "regressor":
            y = y.astype(np.float32)
        else:
            raise ValueError(task)
        return dict(x=x.astype(np.float32), y=y, categorical=cat, context=self.context,
                    pattern=pattern, seed=seed, index=index, task=task, sources=sources, target=target,
                    adjacency=np.array([[p in parents for p in range(len(nodes))] for parents in graph]))

    def stream(self, task, seed, start=0, stride=1):
        """For parallel workers, use worker id as start and worker count as stride."""
        while True:
            yield self.sample(task, seed, start)
            start += stride


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=128, help="tables per task")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--features", type=int, default=8)
    args = parser.parse_args()
    prior = Prior(args.rows, args.features, args.context)
    for task in ("classifier", "regressor"):
        path = Path("data/prior") / task / f"{args.seed}-{args.rows}-{args.context}-{args.features}"
        path.mkdir(parents=True, exist_ok=True)
        for i in range(args.count):
            np.savez_compressed(path / f"{i:06}.npz", **prior.sample(task, args.seed, i))
