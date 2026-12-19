"""Dense, differentiable execution of the Causilo 1.5 network."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .nn.ecdf import fit_ecdf_context
from .nn.model import Model
from .nn.model_config import ModelConfig

REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
SHA256 = {
    "classifier": "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2",
    "regressor": "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be",
}


class Network(Model):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        # The inference package leaves these parameters empty for checkpoint assignment.
        for layer in self.columns.layers:
            torch.nn.init.normal_(layer.latents, std=0.02)
        torch.nn.init.normal_(self.row.latents, std=0.02)
        torch.nn.init.normal_(self.feature_embedding.missing, std=0.02)
        torch.nn.init.normal_(self.feature_embedding.frequencies, std=0.5)
        torch.nn.init.normal_(self.feature_embedding.rank_frequencies, std=1.0)

    def forward(self, x, y):
        """x [batch, context + query, features], y [batch, context]."""
        if x.ndim != 3 or y.ndim != 2 or x.size(0) != y.size(0) or not 0 < y.size(1) < x.size(1):
            raise ValueError("Expected batched tables with nonempty context and queries")
        c = y.size(1)
        columns = x.transpose(1, 2).unsqueeze(-1)
        context = fit_ecdf_context(columns, c)
        cells = self.feature_embedding(columns, context, y[:, None, :])
        latents = self.row.latents.expand(*x.shape[:2], -1, -1)
        for column, row in zip(self.columns.layers, self.row.layers, strict=True):
            cells = column(cells, c)
            latents, features = row(latents, cells.transpose(1, 2))
            cells = features.transpose(1, 2)
        rows = self.prediction.add_context_targets(self.row.pool_latents(latents), y)
        return self.prediction.head(self.prediction(rows, context_rows=c))


def pretrained(task, verify=False):
    from huggingface_hub import hf_hub_download

    def fetch(name):
        args = ("nums-ai/causilo-1.5", f"{task}/{name}")
        try:
            return Path(hf_hub_download(*args, revision=REVISION, local_files_only=True))
        except FileNotFoundError:
            return Path(hf_hub_download(*args, revision=REVISION))

    config = ModelConfig(**json.loads(fetch("config.json").read_text())["model"])
    path = fetch("model.safetensors")
    if verify:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[task]:
                raise ValueError(f"Bad checkpoint checksum for {task}")
    with torch.device("meta"):
        model = Network(config)
    model.load_state_dict(load_file(path), strict=True, assign=True)
    return model.eval()
