"""Compare identical preprocessed inputs with the independent installed release."""
import torch
from causilo.v1_5.execution.runner import ModelRunner
from causilo.v1_5.nn.model import Model
from causilo.v1_5.nn.model_config import ModelConfig

from .model import pretrained, SHA256


@torch.inference_mode()
def compare(model):
    with torch.device("meta"):
        reference = Model(ModelConfig(**model.config.to_dict()))
    reference.load_state_dict(model.state_dict(), strict=True, assign=True)
    runner = ModelRunner(reference.eval(), torch.device("cpu"))
    torch.manual_seed(31)
    x = torch.randn(2, 19, 5)
    x[:, 1, 0] = torch.nan
    x[:, :, 2] = x[:, :, 2].round()
    k = model.config.max_classes
    y = torch.randint(k, (2, 13)) if k else torch.randn(2, 13)
    expected = runner._predict_direct(x, y, num_classes=k, weights=None)
    actual = model(x, y)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    print(sum(p.numel() for p in model.parameters()), "parameters, max absolute error",
          (actual - expected).abs().max().item())


if __name__ == "__main__":
    torch.set_num_threads(4)
    for task in SHA256:
        print(task, flush=True)
        compare(pretrained(task))
