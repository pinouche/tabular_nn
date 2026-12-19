"""Single-model accuracy and median MAE in original units on fixed splits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import prepare, standardize
from .model import Network, ModelConfig, pretrained


@torch.inference_mode()
def evaluate(model, table):
    x, y = prepare(table)
    c = int(table["context"])
    output = model(x[None], y[None, :c])[0]
    if model.config.max_classes:
        labels = output[:, :int(y[:c].max()) + 1].argmax(-1)
        return "accuracy", (labels == y[c:]).float().mean().item()
    _, mean, scale = standardize(table["y"], c)
    median = output[:, 499].numpy() * scale + mean
    return "MAE", np.abs(median - table["y"][c:]).mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.checkpoint:
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model = Network(ModelConfig(**state["config"]))
        model.load_state_dict(state["model"])
        tasks = ["classifier" if model.config.max_classes else "regressor"]
    else:
        tasks = ["classifier", "regressor"]
    files = sorted(Path("data/real").glob("*.npz"))
    if not files:
        raise SystemExit("Run python -m replica.data first")
    for task in tasks:
        if not args.checkpoint:
            model = pretrained(task)
        for file in files:
            with np.load(file) as table:
                if str(table["task"]) == task:
                    print(file.stem, *evaluate(model.eval(), table), flush=True)
