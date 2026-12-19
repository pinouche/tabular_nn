# Causilo 1.5 research replica

This workspace contains the released neural layers, a dense training and inference path, and an independent reconstruction of the synthetic pretraining process. Start with [the forward pass](replica/model.py), [the generator](replica/prior.py), and [training](replica/train.py).

The [technical report](https://arxiv.org/pdf/2612.08668), §§2–4, describes about **82 million synthetic tables per model**. It specifies the architecture, objectives and optimizer split. The exact prior distribution, initialization and training schedule are not recoverable from that description. The included ten-step runs exercise training from scratch. All full-size results below use released weights.

## Run locally

The existing Python 3.12 environment is ready. On another machine create a Python 3.12 virtual environment and install requirements.txt with pip or uv.

```sh
source .venv/bin/activate
python -m pytest -q
python -m replica.parity
python -m replica.data
python -m replica.evaluate
```

[Classifier and regressor weights](https://huggingface.co/nums-ai/causilo-1.5) are in the local Hugging Face cache. On a fresh machine the loader fetches about 2.2 GB total at the pinned revision in model.py. Use pretrained("classifier", verify=True) or pretrained("regressor", verify=True) for SHA-256 verification. Both cached files were verified here.

## What was checked

The parity script loads the same tensors strictly into the local network and the installed causilo 1.5.1 model. It compares our forward pass to the package's direct CPU runner on two 19-row tables with missing data and ties. The test compares raw outputs before any ensemble processing.

| Checkpoint | Parameters | Max absolute difference |
|---|---:|---:|
| Classifier | 275,037,982 | 0 |
| Regressor | 277,052,923 | 0.00000501 |

For real data, replica.data exports four [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) with the original row indices and fixed 80/20 splits (seed 42, stratified for classification). Evaluation uses one context-standardized view, native class logits or the median of 999 outputs rescaled to target units. These checks do not reproduce the paper's leaderboard protocols.

| Dataset | Context / query | Released checkpoint result |
|---|---:|---:|
| Iris | 120 / 30 | 100% accuracy |
| Wine | 142 / 36 | 100% accuracy |
| Breast Cancer | 455 / 114 | 98.25% accuracy |
| Diabetes | 353 / 89 | 40.5242 MAE |

The optional command `python -m replica.benchmark` downloads Airfoil Self Noise and Blood Transfusion from [BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena/tree/main). Add `--all` for the whole collection (~11 GB). The download requires network access and failed here during DNS resolution. It preserves the upstream artifacts separately from the four smoke tests. Benchmark scoring requires the benchmark's own splits and protocol.

## Modify the model

```python
import numpy as np
import torch
from replica.data import prepare
from replica.model import pretrained

model = pretrained("classifier")
with np.load("data/real/iris.npz") as table:
    x, y = prepare(table)
    c = int(table["context"])
with torch.inference_mode():
    logits = model(x[None], y[None, :c])
    probabilities = logits[0, :, :3].softmax(-1)
```

Use float32 inputs [batch, rows, features] with NaN for missing cells. Pass only context targets [batch, context], with integer class IDs from zero or standardized float32 regression values. The first context rows determine the empirical ranks. Feature and target scaling are fitted on context alone. Keep each batch rectangular. Dense execution retains the cell grid and can use substantial memory. The installed package provides the original estimator interface, ensembling, categorical preprocessing and memory-aware inference.

- [embeddings.py](replica/nn/embeddings.py) projects the scalar and Fourier features of the value and context midrank.
- [column.py](replica/nn/column.py) and [row.py](replica/nn/row.py) exchange information through 256 column inducing tokens and four row tokens. Block eight ends in two gathers.
- [prediction.py](replica/nn/prediction.py) implements the context-only transformer. [scaling.py](replica/nn/layers/scaling.py) controls bounded query scaling.
- [model_config.py](replica/nn/model_config.py) contains native dimensions. The large preset matches the release. Small uses the reported reduced width and prediction depth. Tiny is a local development preset.

## Reproduce a training run

```sh
python -m replica.prior --count 128 --seed 42
python -m replica.train classifier --steps 10
python -m replica.train regressor --steps 10
python -m replica.train classifier --resume --steps 20
python -m replica.evaluate --checkpoint runs/classifier-tiny.pt
```

Use `--out` for distinct runs. Without resume the selected file is replaced at save time. Resume interprets steps as the total desired count and restores both optimizers and the table index. Use `--size large` for the full architecture, with adequate accelerator memory. The command defaults to CPU and supports `--device cuda`. Only CPU execution was tested.

The prior command materializes examples under data/prior. Training instead streams the same tables by seed and index, so storing millions of files is unnecessary. Use another seed for synthetic validation. Each NPZ contains raw x, y, context length, categorical flags, missingness pattern, graph adjacency (child by parent), feature and target node indices, task, seed and table index. A fixed prior configuration and code version are needed to regenerate the same examples.

Each table shares one latent DAG across rows. The generator samples 5–15 nodes, Gaussian roots, noisy nonlinear projections of concatenated or separate parents, and partial linear readouts. Categories use stochastic softmax draws. Classification uses randomly permuted context-derived bins. Missingness includes scattered, grouped, complementary and highly sparse masks. These distributions, the related-feature constraint, standardization, active-class masking, learning rates, gradient clipping and initializers are reconstruction choices. Shapes are fixed per run via `--rows`, `--context`, `--features` and `--batch`. To vary shapes between batches, construct a different Prior for each batch and keep the global sample index.

Classification uses query cross-entropy. Regression averages pinball loss over query rows and levels 0.001 through 0.999. Muon handles attention and feed-forward matrices. AdamW handles the remaining parameters.

## Provenance

[Nums AI's Causilo](https://github.com/nums-ai/causilo) 1.5.1 supplies the unmodified Python modules under replica/nn, excluding its checkpoint loader. The [Apache 2.0 license](replica/nn/LICENSE) is included. The local adapter selects portable PyTorch operations. The separate [Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5#licenses) applies to released weights and governs derivatives and use. Review it before redistribution, hosting or commercial work. No weights are bundled in source.
