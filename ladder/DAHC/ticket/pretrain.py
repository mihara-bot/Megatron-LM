"""Run pretrain_gpt with sparse, rank-zero mHC diagnostics for dense P2/P3."""

import os
from contextlib import ExitStack
from pathlib import Path

import torch

from ladder.DAHC.dense.run import save


@torch.no_grad()
def summarize(module, x, h):
    """Sample the same sequence positions in every stream without consuming RNG."""
    n = module.n
    stride = max(1, (x.shape[0] * x.shape[1] + 127) // 128)
    streams = x[::stride].reshape(-1, n, module.hidden_size).float()
    maps = h[::stride].reshape(-1, n, n).float()
    mean = maps.mean(0)
    diff = streams - streams.mean(1, keepdim=True)
    row = dict(
        tokens=maps.shape[0],
        mean=mean,
        sharpness=mean.amax(0).mean(),
        token_rms=(maps - mean).square().mean().sqrt(),
        difference_energy=diff.square().sum() / streams.square().sum().clamp_min(1e-30),
    )
    if getattr(module, "ticket_mode", None) in ("static", "dynamic"):
        # Recover the effective alpha after the forward dtype cast, along P's entries.
        alpha = ((maps * module.ticket_matrix).sum((-2, -1)) - 1) / (n - 1)
        row.update(alpha_mean=alpha.mean(), alpha_std=alpha.std(unbiased=False))
    return row


def snapshot(model, forward, path, iteration):
    """Observe a single normal forward. Never retain the graph or rerun the model."""
    sites = {}

    def record(module, inputs, outputs):
        sites[indices[module]] = summarize(module, inputs[0], outputs[1])

    indices = {}
    roles = {"self_attention_hyper_connection": 0, "mlp_hyper_connection": 1}
    with ExitStack() as stack:
        for name, module in model.named_modules():
            role = roles.get(name.rsplit(".", 1)[-1])
            if role is not None:
                indices[module] = 2 * (module.layer_number - 1) + role
                stack.callback(module.register_forward_hook(record).remove)
        output = forward()
    if not sites or set(sites) != set(range(len(indices))):
        raise RuntimeError("Expected to observe every dense mHC sublayer")
    rows = [
        {k: v.tolist() if torch.is_tensor(v) else v for k, v in sites[s].items()}
        for s in range(len(sites))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, dict(iteration=iteration, sites=rows))
    return output


def main():
    from megatron.training.global_vars import get_train_state
    from pretrain_gpt import forward_step
    from pretrain_gpt import main as pretrain

    if int(os.environ["RANK"]) != 0:
        return pretrain()
    directory = Path(os.environ["HRES_TICKET_DIAGNOSTICS"])
    seen = set()

    def step(data_iterator, model, return_schedule_plan=False):
        def forward():
            return forward_step(data_iterator, model, return_schedule_plan)

        # First training microbatch per launch (also exercises smoke resume), then
        # the first validation microbatch at each distinct validation iteration.
        iteration = get_train_state().iteration
        key = "train" if model.training else f"valid_{iteration}"
        if return_schedule_plan or key in seen:
            return forward()
        seen.add(key)
        split = "train" if model.training else "valid"
        return snapshot(model, forward, directory / f"{split}_{iteration:07d}.json", iteration)

    pretrain(step=step)


if __name__ == "__main__":
    main()
