from argparse import Namespace

import numpy as np
import pytest
import torch

from replica.data import prepare
from replica.model import Network, ModelConfig
from replica.nn.ecdf import ecdf_ranks, fit_ecdf_context
from replica.prior import Prior
from replica.train import train, objective

torch.set_num_threads(2)


def test_midrank():
    x = torch.tensor([[1.], [1.], [3.], [float("nan")], [2.]])
    ranks = ecdf_ranks(x, fit_ecdf_context(x, 4))
    torch.testing.assert_close(ranks[:, 0], torch.tensor([1/3, 1/3, 5/6, float("nan"), 2/3]),
                               equal_nan=True)


@pytest.mark.parametrize("task", ["classifier", "regressor"])
def test_prior_and_training(task):
    p = Prior(rows=16, context=12, features=4)
    table = next(p.stream(task, 7, start=3))
    for k, v in p.sample(task, 7, 3).items():
        np.testing.assert_equal(table[k], v)
    assert not np.triu(table["adjacency"]).any()
    if task == "classifier":
        assert set(table["y"][12:]) <= set(table["y"][:12])
    x, y = prepare(table)
    table["x"][12:] = 10000
    table["y"][12:] = 999
    xx, yy = prepare(table)
    torch.testing.assert_close(x[:12], xx[:12], equal_nan=True)
    torch.testing.assert_close(y[:12], yy[:12])
    model = Network(ModelConfig(10 if task == "classifier" else 0, 16, 2, 2))
    loss = objective(model, x[None], y[None], 12)
    loss.backward()
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


@torch.no_grad()
def test_invariance():
    torch.manual_seed(42)
    model = Network(ModelConfig(10, 16, 2, 2)).eval()
    x = torch.randn(2, 14, 4)
    x[:, :10, 1] = torch.nan
    y = torch.randint(0, 4, (2, 10))
    out = model(x, y)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, model(x.flip(2), y))
    torch.testing.assert_close(out[:, :1], model(x[:, :11], y))
    torch.testing.assert_close(out[:1], model(x[:1], y[:1]))


def test_resume(tmp_path):
    args = Namespace(size="tiny", task="classifier", seed=2, batch=1, rows=8,
                     context=6, features=2, device="cpu", muon_lr=0.01, adam_lr=0.0003,
                     steps=1, out=tmp_path / "split.pt", resume=False)
    train(args)
    args.resume = True
    args.steps = 2
    train(args)
    saved = torch.load(args.out, weights_only=True)
    args.out = tmp_path / "full.pt"
    args.resume = False
    train(args)
    full = torch.load(args.out, weights_only=True)
    torch.testing.assert_close(saved["model"], full["model"], rtol=0, atol=0)
