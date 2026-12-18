# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""mHC blueprint initialization (``mhc_blueprint_path``).

A blueprint holds, for every mHC sublayer of a trained model, the token averages of its three
mappings: E[H_pre] and E[H_post] (n each) and M = E[H_res] (n x n, doubly stochastic). These are
C-free numbers (n^2 + 2n per sublayer), so they can seed a new model of the same depth and widths.
The new model's static biases are set so that, with the small initial gating factor, its mappings
start at the blueprint's averages:

    H_pre  = sigmoid(b_pre) + eps   ->  b_pre  = T logit(E[H_pre] - eps)
    H_post = 2 sigmoid(b_post)      ->  b_post = T logit(E[H_post] / 2), rescaled so that the mean
                                       write weight stays 1 (the zero-bias value): the blueprint
                                       sets how the write is spread over the streams, not its size
    H_res  = Sinkhorn(b_res)        ->  b_res  = T log M   (M is doubly stochastic, so T = 1
                                       gives Sinkhorn(b_res) = M)

Trained gates and transports are often saturated (gate means of 0.00 / 1.00, transports with
q ~ 0.99). Gate probabilities are clipped to [0.01, 0.99] and the entries of M to at least 0.01
before the logits are taken, so every initial logit is within about +-4.6 and stays trainable
(the sigmoid slope there is ~1e-2, against ~1e-4 for a 1e-4 clip). T (temperature) scales all
the logits; T < 1 softens the blueprint towards the zero-bias start.

Gates and H_res of one sublayer always come from the same blueprint entry: trained mHC read/write
gates and transports are adapted to each other's stream labels. The mapping projections keep their
random initialization. ladder/DAHC/blueprint.py writes the file from ladder/DAHC/mhc_probe.py stats.

File format (JSON)::

    {"format": "mhc-blueprint-v1", "num_layers": L,
     "sublayers": {"<layer>.<attn|mlp>": {"n": n, "h_pre": [n], "h_post": [n], "h_res": [[n] * n]},
                   ...},
     ...}  # other keys (source, diagnostics) are ignored here

Layer numbers are the 1-based global decoder layer numbers; ``h_res[i][j]`` follows the module's
own H_res layout (the [n, n] view of the logits that Sinkhorn normalizes).
"""

import json
import logging
import random
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

import torch

from megatron.core.utils import log_single_rank

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)

BLUEPRINT_FORMAT = "mhc-blueprint-v1"
# H_pre = sigmoid(.) + eps in HyperConnectionModule._compute_h (_MHC_COMPUTE_H_EPS); imported
# lazily below to keep this module free of the hyper_connection import cycle.
_PROB_CLIP = 0.01
_RES_FLOOR = 0.01


@lru_cache(maxsize=4)
def load_blueprint(path: str) -> dict:
    """Read and check a blueprint file (cached per path)."""
    with open(path) as f:
        blueprint = json.load(f)
    if blueprint.get("format") != BLUEPRINT_FORMAT:
        raise ValueError(f"{path} is not an mHC blueprint ({BLUEPRINT_FORMAT})")
    for key, entry in blueprint["sublayers"].items():
        n = int(entry["n"])
        res = entry["h_res"]
        if len(entry["h_pre"]) != n or len(entry["h_post"]) != n or len(res) != n or any(
            len(row) != n for row in res
        ):
            raise ValueError(f"{path}: entry {key} does not match its width n={n}")
    return blueprint


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(_PROB_CLIP, 1.0 - _PROB_CLIP)
    return torch.log(p) - torch.log1p(-p)


def blueprint_bias(
    entry: dict, parts: str = "all", temperature: float = 1.0, compute_h_eps: float = 1e-6
) -> torch.Tensor:
    """The FP64 bias vector [b_pre (n), b_post (n), b_res (n*n)] that starts a module at ``entry``."""
    n = int(entry["n"])
    bias = torch.zeros(n * n + 2 * n, dtype=torch.float64)
    if parts in ("all", "gates"):
        pre = torch.tensor(entry["h_pre"], dtype=torch.float64) - compute_h_eps
        post = torch.tensor(entry["h_post"], dtype=torch.float64) / 2
        post = post * (0.5 / post.mean())   # mean write weight 2 * 0.5 = 1, as with zero biases
        bias[:n] = temperature * _logit(pre)
        bias[n : 2 * n] = temperature * _logit(post)
    if parts in ("all", "res"):
        res = torch.tensor(entry["h_res"], dtype=torch.float64).clamp_min(_RES_FLOOR)
        bias[2 * n :] = temperature * torch.log(res).flatten()
    elif parts != "gates":
        raise ValueError(f"Unknown blueprint parts {parts!r}")
    return bias


def cyclic_shuffle(keys_by_group: Dict[Tuple, list], seed: int) -> Dict[str, str]:
    """Map every key to another key of its group: one random cycle per group (Sattolo's
    algorithm), so no key keeps its own entry. Groups of one key keep it."""
    rng = random.Random(seed)
    mapping = {}
    for group in sorted(keys_by_group):
        keys = list(keys_by_group[group])
        order = list(range(len(keys)))
        for i in range(len(order) - 1, 0, -1):
            j = rng.randrange(i)
            order[i], order[j] = order[j], order[i]
        for target, source in zip(keys, order):
            mapping[target] = keys[source]
    return mapping


def _hyper_connection_modules(layers: Iterable) -> Iterable[Tuple[str, torch.nn.Module]]:
    for layer in layers:
        for kind, attr in (("attn", "self_attention_hyper_connection"), ("mlp", "mlp_hyper_connection")):
            module = getattr(layer, attr, None)
            if module is not None and hasattr(module, "bias"):
                yield f"{layer.layer_number}.{kind}", module


def apply_mhc_blueprint(layers: Iterable, config: "TransformerConfig") -> int:
    """Set the static biases of every mHC module in ``layers`` from config.mhc_blueprint_path.

    Returns the number of modules set. The blueprint must cover each module's global layer number
    and kind with the module's own width; any mismatch is an error, not a partial load.
    """
    from megatron.core.transformer.hyper_connection import _MHC_COMPUTE_H_EPS

    path = config.mhc_blueprint_path
    blueprint = load_blueprint(path)
    entries = blueprint["sublayers"]
    if int(blueprint["num_layers"]) != config.num_layers:
        raise ValueError(
            f"Blueprint {path} is for {blueprint['num_layers']} layers, the model has "
            f"{config.num_layers}"
        )
    seed: Optional[int] = config.mhc_blueprint_shuffle_seed
    if seed is not None:
        # Over the whole blueprint, so every pipeline stage computes the same assignment.
        groups: Dict[Tuple, list] = {}
        for key in sorted(entries, key=lambda k: (int(k.split(".")[0]), k)):
            groups.setdefault((key.split(".")[1], int(entries[key]["n"])), []).append(key)
        assignment = cyclic_shuffle(groups, seed)
    count = 0
    for key, module in _hyper_connection_modules(layers):
        source = assignment[key] if seed is not None else key
        if source not in entries:
            raise ValueError(f"Blueprint {path} has no entry {source}")
        entry = entries[source]
        if int(entry["n"]) != module.n:
            raise ValueError(
                f"Blueprint {path} entry {source} has width {entry['n']}, module {key} has "
                f"{module.n}"
            )
        bias = blueprint_bias(
            entry, config.mhc_blueprint_parts, config.mhc_blueprint_temperature, _MHC_COMPUTE_H_EPS
        )
        with torch.no_grad():
            module.bias.copy_(bias.to(device=module.bias.device, dtype=module.bias.dtype))
        count += 1
    log_single_rank(
        logger,
        logging.INFO,
        f"mHC blueprint {path}: set {count} sublayers (parts={config.mhc_blueprint_parts}, "
        f"temperature={config.mhc_blueprint_temperature}, shuffle seed={seed})",
    )
    return count
