"""CPU checks for history gradients, prefix readouts and paired log collection."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from ladder.looplm.collect import collect, write_csv

torch = pytest.importorskip("torch")
from ladder.looplm.evaluate import prefix_losses

# Standalone arithmetic with no Megatron distributed/CUDA runtime initialization.
src = Path(__file__).resolve().parents[2] / "megatron/core/transformer/looplm.py"
spec = importlib.util.spec_from_file_location("looplm", src)
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


@pytest.mark.parametrize("w", [1, 2, 4])
def test_full_bptt(w):
    module = history.ScalarHistory(w).double()
    x = torch.tensor([0.1, -0.5], dtype=torch.double, requires_grad=True)
    weight = torch.tensor(0.8, dtype=torch.double, requires_grad=True)
    beta = module.beta
    torch.testing.assert_close(module(x, [2*x]), x)
    with torch.no_grad():
        beta.copy_(torch.arange(1, w+1) * 0.03)
    ref, cache, state = [x], [], x
    for t in range(7):
        state = torch.sin(weight * (module(state, cache) if t else state))
        assert len(cache) == min(t, w)
        # Reference keeps the entire trajectory, explicitly excluding h_0.
        z = ref[-1] + sum(beta[j-1]*(ref[t-j] - ref[t]) for j in range(1, min(w+1, t)))
        ref.append(torch.sin(weight * z))
        torch.testing.assert_close(state, ref[-1])
    grads = torch.autograd.grad(state.sum(), (x, weight, beta))
    expected = torch.autograd.grad(ref[-1].sum(), (x, weight, beta))
    for a, b in zip(grads, expected):
        torch.testing.assert_close(a, b)
    assert torch.all(grads[-1] != 0)


class Layer(torch.nn.Module):
    def forward(self, x):
        return torch.sin(x + 0.1), None


class TinyGPT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(looplm_eval_loops=28, lm_head_feature_norm=None)
        self.share_embeddings_and_output_weights = False
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([Layer() for _ in range(4)])
        self.decoder.final_layernorm = torch.nn.LayerNorm(6)
        self.mix = history.ScalarHistory(4)
        torch.nn.init.constant_(self.mix.beta, 0.08)

    def output_layer(self, x):
        return x * 0.7, None

    def _scale_logits(self, x):
        return x

    def compute_language_model_loss(self, labels, logits):
        return torch.nn.functional.cross_entropy(logits, labels, reduction="none")

    def forward(self, tokens, position_ids, attention_mask, labels, loss_mask):
        x, cache = tokens, []
        for t in range(self.config.looplm_eval_loops):
            if t:
                x = self.mix(x, cache)
            for layer in self.decoder.layers:
                x, _ = layer(x)
        logits, _ = self.output_layer(self.decoder.final_layernorm(x))
        return self.compute_language_model_loss(labels, logits)


@torch.no_grad()
def test_prefix_vs_independent():
    model = TinyGPT().eval()
    batch = dict(tokens=torch.arange(6).float().reshape(1, 6), labels=torch.tensor([1]),
                 position_ids=None, attention_mask=None, loss_mask=torch.ones(1))
    outputs = prefix_losses(model, model, batch)
    assert len(outputs) == 28
    for r, actual in enumerate(outputs, 1):
        model.config.looplm_eval_loops = r
        torch.testing.assert_close(actual, model(**batch))


def test_collect(tmp_path):
    paths = []
    for w in [0, 1, 2, 4]:
        log = tmp_path / f"qwen3_r2_looplm4x7_w{w}_tpp20_eval-11.{w}.out"
        log.write_text(" validation loss at iteration 11000 on validation set | " +
                       "".join(f"looplm_r{r} value: {r+w:.6E} | " for r in range(1, 29)))
        paths.append(log)
    settings, curves = collect(paths)
    out = tmp_path / "scores.csv"
    write_csv(out, settings, curves)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 112
    assert float(rows[-1]["delta_vs_base"]) == 4
    assert float(rows[-1]["delta_vs_r7"]) == 21
    with pytest.raises(ValueError):
        collect(paths[:-1])
