"""Train on fresh, independently sampled tables, with deterministic restart."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import prepare
from .model import ModelConfig, Network
from .nn.layers.attention import Attention
from .nn.layers.feedforward import FeedForward
from .prior import Prior

SIZES = {"tiny": (32, 2, 2), "small": (128, 8, 12), "large": (256, 8, 24)}


def optimizers(model, muon_lr, adam_lr):
    matrices = {p for m in model.modules() if isinstance(m, (Attention, FeedForward))
                for p in m.parameters() if p.ndim == 2}
    muon = [p for p in model.parameters() if p in matrices]
    adam = [p for p in model.parameters() if p not in matrices]
    return torch.optim.Muon(muon, lr=muon_lr), torch.optim.AdamW(adam, lr=adam_lr)


def objective(model, x, y, c):
    pred = model(x, y[:, :c])
    target = y[:, c:]
    if model.config.max_classes:
        classes = y[:, :c].amax(1) + 1
        unavailable = torch.arange(pred.size(-1), device=x.device)[None, :] >= classes[:, None]
        logits = pred.masked_fill(unavailable[:, None], -torch.inf)
        return F.cross_entropy(logits.transpose(1, 2), target)
    levels = torch.arange(1, 1000, device=x.device) / 1000
    residual = target.unsqueeze(-1) - pred
    return torch.maximum(levels * residual, (levels - 1) * residual).mean()


def train(args):
    torch.manual_seed(args.seed)
    prior = Prior(args.rows, args.features, args.context)
    width, blocks, depth = SIZES[args.size]
    config = ModelConfig(10 if args.task == "classifier" else 0, width, blocks, depth)
    model = Network(config).to(args.device)
    opts = optimizers(model, args.muon_lr, args.adam_lr)
    run = {k: v for k, v in vars(args).items() if k not in ("steps", "out", "resume", "device")}
    path = args.out or Path(f"runs/{args.task}-{args.size}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["run"] != run:
            raise ValueError("Resume requires the same training settings")
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["optimizers"], strict=True):
            opt.load_state_dict(saved)
        start = state["step"]
        del state
    stream = prior.stream(args.task, args.seed, start * args.batch)
    for step in range(start + 1, args.steps + 1):
        batch = [prepare(next(stream)) for _ in range(args.batch)]
        x, y = (torch.stack(t).to(args.device) for t in zip(*batch))
        model.zero_grad(set_to_none=True)
        loss = objective(model, x, y, args.context)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for opt in opts:
            opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"{args.task} step={step} loss={loss.item():.6f}", flush=True)
        if step % 100 == 0 or step == args.steps:
            tmp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), config=config.to_dict(), step=step,
                            optimizers=[o.state_dict() for o in opts], run=run), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["classifier", "regressor"])
    parser.add_argument("--size", choices=SIZES, default="tiny")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--muon-lr", type=float, default=0.01)
    parser.add_argument("--adam-lr", type=float, default=0.0003)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    torch.set_num_threads(4)
    train(parser.parse_args())
