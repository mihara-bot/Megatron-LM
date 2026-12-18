"""Validation pass that records the mHC mappings of a checkpoint (DA-mHC blueprints and diagnostics).

ladder/train.sh runs this instead of pretrain_gpt.py when MHC_PROBE_OUT is set, together with
EVAL_ONLY=1 (Megatron's --skip-train validation of one checkpoint) and the native mHC path
(MHC_FUSED=0: the fused read does not return H_pre). Nothing is trained or saved and the run's
TensorBoard is not written. Every rank writes its sums to $MHC_PROBE_OUT/rank<k>.pt at exit, and
ladder/DAHC/blueprint.py merges them (``blueprint.py merge``).

Per mHC sublayer, keyed "<layer>.<attn|mlp>" (1-based global layer number), over every validation
token, in FP64:
  h_pre, h_post         sums of the read and write gates (n each), and of their squares
  h_res                 sum of the doubly stochastic transport (n x n, the module's own layout), and
                        of its elementwise square: mean M and token spread (static vs dynamic part)
  gram                  sum of X X^T / C over the sublayer's n-stream input X (n x C per token): stream
                        energies, and the difference energy tr(Q G Q) with Q = I - 1 1^T / n
It also stores each learned width transition's stream matrix (mhc_learned_transitions).
"""
import atexit
import os

import torch

from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.core.transformer.hyper_connection_transformer_layer import HyperConnectionTransformerLayer

OUT = os.environ["MHC_PROBE_OUT"]
STATS = {}
META = {}
LAYERS = []
_CHUNK = 8192   # tokens per FP32 Gram chunk (8192 x 4 x 1280 x 4 B = 168 MB)

_layer_init = HyperConnectionTransformerLayer.__init__
_compute_mappings = HyperConnectionModule.compute_mappings


def _tagged_init(self, *args, **kwargs):
    _layer_init(self, *args, **kwargs)
    for kind, module in (("attn", self.self_attention_hyper_connection), ("mlp", self.mlp_hyper_connection)):
        if module is not None:
            module._probe_key = f"{self.layer_number}.{kind}"
    LAYERS.append(self)
    if not META:
        cfg = self.config
        META.update(num_layers=cfg.num_layers, layout=cfg.mhc_depth_layout,
                    peak=cfg.mhc_num_residual_streams, hidden_size=cfg.hidden_size,
                    learned_transitions=bool(getattr(cfg, "mhc_learned_transitions", False)),
                    blueprint=getattr(cfg, "mhc_blueprint_path", None), contract="mean")


def _accumulate(module, key, x, h_pre, h_post, h_res):
    n, c = module.n, module.hidden_size
    pre = h_pre.reshape(-1, n).double()
    post = h_post.reshape(-1, n).double()
    res = h_res.reshape(-1, n, n).double()
    gram = torch.zeros(n, n, dtype=torch.float64, device=x.device)
    for chunk in x.reshape(-1, n, c).split(_CHUNK):
        chunk = chunk.float()
        gram += torch.einsum("tic,tjc->ij", chunk, chunk).double()
    sums = {
        "h_pre": pre.sum(0), "h_pre_sq": pre.square().sum(0),
        "h_post": post.sum(0), "h_post_sq": post.square().sum(0),
        "h_res": res.sum(0), "h_res_sq": res.square().sum(0),
        "gram": gram / c,
    }
    entry = STATS.get(key)
    if entry is None:
        entry = STATS[key] = {"n": n, "tokens": 0}
        entry.update({k: torch.zeros_like(v, device="cpu") for k, v in sums.items()})
    entry["tokens"] += pre.shape[0]
    for k, v in sums.items():
        entry[k] += v.cpu()
    if "tp_rank" not in META:
        from megatron.core import parallel_state

        META["tp_rank"] = parallel_state.get_tensor_model_parallel_rank()


def _recording_compute_mappings(self, x):
    h_pre, h_post, h_res = _compute_mappings(self, x)
    key = getattr(self, "_probe_key", None)
    # Validation runs without gradients; a training step (never run here) would be skipped.
    if key is not None and not torch.is_grad_enabled():
        with torch.no_grad():
            _accumulate(self, key, x, h_pre, h_post, h_res)
    return h_pre, h_post, h_res


def _write():
    if not STATS:
        return
    rank = int(os.environ.get("RANK", "0"))
    meta = dict(META, rank=rank, world_size=int(os.environ.get("WORLD_SIZE", "1")))
    try:
        from megatron.training import get_args

        meta["iteration"] = getattr(get_args(), "iteration", None)
    except Exception:   # args not initialized
        meta["iteration"] = None
    if meta["iteration"] is None and os.environ.get("EVAL_STEP"):
        meta["iteration"] = int(os.environ["EVAL_STEP"])
    transitions = {}
    for layer in LAYERS:
        if getattr(layer, "stream_transition", None) is not None:
            with torch.no_grad():
                transitions[str(layer.layer_number)] = layer.stream_transition.matrix().double().cpu()
    os.makedirs(OUT, exist_ok=True)
    torch.save({"meta": meta, "stats": STATS, "transitions": transitions}, f"{OUT}/rank{rank:04d}.pt")


HyperConnectionTransformerLayer.__init__ = _tagged_init
HyperConnectionModule.compute_mappings = _recording_compute_mappings
atexit.register(_write)

if __name__ == "__main__":
    from pretrain_gpt import main

    main()
