"""Tests of the "bench" objective: data_mixing/bench_bpb.py (scoring) and data_mixing/bench_items.py (items).

    python3 data_mixing/tests/test_bench.py      # stdlib parts anywhere; the rest is skipped without its packages
    DM_TOKENIZER=/fast/users/zhuangxinlin/tokenizers/llama-3 python data_mixing/tests/test_bench.py
        # + torch / transformers (Megatron env): a tiny random Llama, batched scoring vs one sequence at a time
    DM_TOKENIZER=... DM_EVAL_DATA_DIR=/fast/users/zhuangxinlin/data/lm_eval_hf <vllm env>/bin/python data_mixing/tests/test_bench.py
        # + lm-eval (vLLM env): the scores equal lm-eval's loglikelihood (its pair encoding, ladder "eos" convention),
        #   and bench_items.py builds real items offline (lambada_openai skipped)
Also runs under pytest (-p no:cacheprovider -o addopts="").
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
if os.environ.get("DM_EVAL_DATA_DIR"):   # before datasets is imported: lm-eval must not reach the Hub
    for var in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_EVALUATE_OFFLINE"):
        os.environ.setdefault(var, "1")

import bench_bpb  # noqa: E402
import bench_items  # noqa: E402


def fake_encode(s: str):
    """Characters as tokens, except "ab", one token (100): enough to see where lm-eval splits a pair."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("ab", i):
            out.append(100)
            i += 2
        else:
            out.append(ord(s[i]))
            i += 1
    return out


def test_encode_pair():
    ctx, cont, text = bench_bpb.encode_pair(fake_encode, "Q: x ", "ab", prefix_id=7)
    assert text == " ab" and ctx == fake_encode("Q: x") and cont == [32, 100]       # the trailing space moves over
    assert bench_bpb.encode_pair(fake_encode, "", "ab c", prefix_id=7) == ([7], [100, 32, 99], "ab c")
    assert bench_bpb.encode_pair(fake_encode, "", "\x07ab", prefix_id=7) == ([7], [100], "\x07ab")  # starts with it
    # merged across the boundary: the context is encoded alone, the continuation is what the whole adds after it
    ctx, cont, _ = bench_bpb.encode_pair(fake_encode, "xa", "bc", prefix_id=7)
    assert ctx == [120, 97] and cont == [99]


def test_window():
    inp, tgt = bench_bpb.window(list(range(10)), [10, 11, 12], max_length=5)
    assert inp == [7, 8, 9, 10, 11] and tgt == [10, 11, 12]                        # the last 6 tokens, minus the last
    assert bench_bpb.window([1, 2], [3], max_length=100) == ([1, 2], [3])
    for cont in ([], list(range(6))):
        try:
            bench_bpb.window([1], cont, max_length=5)
            raise AssertionError(cont)
        except ValueError:
            pass


def test_batches():
    b = bench_bpb.batches([3, 10, 5, 7], batch_tokens=20)
    assert b == [[1, 3], [2, 0]]
    lengths = [((7 * i) % 13) + 1 for i in range(50)]
    b = bench_bpb.batches(lengths, batch_tokens=30)
    assert sorted(i for x in b for i in x) == list(range(50))
    assert all(len(x) * lengths[x[0]] <= 30 or len(x) == 1 for x in b)
    assert all(lengths[x[0]] == max(lengths[i] for i in x) for x in b)


def test_aggregate():
    items = [{"task": "b"}, {"task": "a"}, {"task": "b"}]
    r = bench_bpb.aggregate(items, nll=[1.0, 2.0, 3.0], nbytes=[10, 20, 30], ntokens=[1, 2, 3])
    ln2 = math.log(2)
    assert list(r["tasks"]) == ["a", "b"]
    assert r["tasks"]["b"] == {"docs": 2, "nll": 4.0, "bytes": 40, "tokens": 4, "bpb": 4 / ln2 / 40}
    assert abs(r["bench"] - (2 / ln2 / 20 + 4 / ln2 / 40) / 2) < 1e-15                  # every task counts the same


def test_gold_index():
    class NpInt:   # numpy integers have __index__
        def __index__(self):
            return 1

    choices = ["x", "y", "z"]
    assert [bench_items.gold_index(g, choices) for g in (2, "y", [0, 2], NpInt(), 3, -1, "w", True, None, [])] == \
        [2, 1, 0, 1, -1, -1, -1, -1, -1, -1]


def test_sample_docs():
    a = bench_items.sample_docs(1000, 10, seed=0, task="t")
    assert a == sorted(a) and len(set(a)) == 10 and a == bench_items.sample_docs(1000, 10, seed=0, task="t")
    assert a != bench_items.sample_docs(1000, 10, seed=0, task="u") != bench_items.sample_docs(1000, 10, seed=1, task="t")
    assert bench_items.sample_docs(5, 10, 0, "t") == bench_items.sample_docs(5, 0, 0, "t") == list(range(5))


ITEMS = [
    {"task": "t1", "context": "Question: what is two plus two?\nAnswer:", "continuation": " four"},
    {"task": "t1", "context": "The cat sat on the ", "continuation": "mat."},                 # trailing space
    {"task": "t2", "context": "", "continuation": "An empty context starts from the prefix token."},
    {"task": "t2", "context": "word " * 80, "continuation": " — and a long context, cut from the left: é"},
    {"task": "t2", "context": "Short", "continuation": " answer"},
]


def tiny_model(d: Path):
    """A 2-layer random Llama over DM_TOKENIZER's vocabulary, saved as a HF directory with that tokenizer."""
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    src = os.environ["DM_TOKENIZER"]
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), d / f)
    tok = AutoTokenizer.from_pretrained(str(d))
    config = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=64,
                         eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id, tie_word_embeddings=False)
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(str(d))
    return tok


def have(*modules) -> bool:
    try:
        for m in modules:
            __import__(m)
        return True
    except ImportError:
        return False


def test_score_tiny_model():
    """Batched, padded scoring = each sequence alone; the long item is cut to max_position_embeddings."""
    if not (have("torch", "transformers") and os.environ.get("DM_TOKENIZER")):
        print("skip test_score_tiny_model: needs torch, transformers and DM_TOKENIZER")
        return
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    with tempfile.TemporaryDirectory() as d:
        tok = tiny_model(Path(d))
        small = bench_bpb.run(d, ITEMS, batch_tokens=64)
        big = bench_bpb.run(d, ITEMS, batch_tokens=10**6)
        assert small["max_length"] == 64 and small["prefix_token_id"] == tok.eos_token_id and not small["skipped"]
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        for it, a, b in zip(ITEMS, small["nll"], big["nll"]):
            ctx, cont, _ = bench_bpb.encode_pair(enc, it["context"], it["continuation"], tok.eos_token_id)
            seq = (ctx + cont)[-65:]
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([seq[:-1]])).logits[0]
            ref = F.cross_entropy(logits[-len(cont):], torch.tensor(cont), reduction="sum").item()
            assert abs(a - ref) < 1e-3 and abs(b - ref) < 1e-3, (it, a, b, ref)
        assert len(enc(ITEMS[3]["context"])) > 64                                  # the truncation was exercised
        out = Path(d) / "bench.json"
        items = Path(d) / "items.jsonl"
        items.write_text("".join(json.dumps(it) + "\n" for it in ITEMS))
        bench_bpb.main(["--model", d, "--items", str(items), "--out", str(out), "--batch-tokens", "100"])
        r = json.loads(out.read_text())
        assert set(r["tasks"]) == {"t1", "t2"} and abs(r["bench"] - big["bench"]) < 1e-4 and r["items_sha256"]


def test_matches_lm_eval():
    """bench_bpb's NLL = -loglikelihood of lm-eval under the ladder convention (no BOS, EOS as the prefix token).

    The pairs go through lm-eval's own TemplateLM.loglikelihood: its empty-context rule and _encode_pair, the parts
    that decide which tokens are scored. Its HF backend (HFLM) needs accelerate, which the vLLM environment does not
    have; the scoring below is that backend's rule for a causal model, one sequence at a time: the input is
    (context + continuation)[-(max_length + 1):][:-1] and the continuation's log-probabilities are summed."""
    if not (have("torch", "transformers", "lm_eval") and os.environ.get("DM_TOKENIZER")):
        print("skip test_matches_lm_eval: needs lm_eval (vLLM env) and DM_TOKENIZER")
        return
    import torch
    from lm_eval.api.instance import Instance
    from lm_eval.api.model import TemplateLM
    from transformers import AutoModelForCausalLM

    class Reference(TemplateLM):
        def __init__(self, model, tok, max_length):
            super().__init__()
            self.model, self.tok, self.max_length = model, tok, max_length

        @property
        def eot_token_id(self):
            return self.tok.eos_token_id

        def tok_encode(self, string, add_special_tokens=None, **kwargs):   # HFLM with add_bos_token=False
            return self.tok(string, add_special_tokens=bool(add_special_tokens))["input_ids"]

        def _loglikelihood_tokens(self, requests, **kwargs):
            out = []
            for _, ctx, cont in requests:
                inp = (ctx + cont)[-(self.max_length + 1):][:-1]
                with torch.no_grad():
                    lp = self.model(input_ids=torch.tensor([inp])).logits[0, -len(cont):].float().log_softmax(-1)
                ll = lp.gather(-1, torch.tensor(cont)[:, None]).sum().item()
                out.append((ll, bool((lp.argmax(-1) == torch.tensor(cont)).all())))
            return out

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise NotImplementedError

        def generate_until(self, requests, disable_tqdm=False):
            raise NotImplementedError

    with tempfile.TemporaryDirectory() as d:
        tok = tiny_model(Path(d))
        ours = bench_bpb.run(d, ITEMS, batch_tokens=256)["nll"]
        lm = Reference(AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval(), tok, max_length=64)
        reqs = [Instance(request_type="loglikelihood", doc={}, arguments=(it["context"], it["continuation"]), idx=0)
                for it in ITEMS]
        theirs = [-ll for ll, _ in lm.loglikelihood(reqs, disable_tqdm=True)]
        for it, a, b in zip(ITEMS, ours, theirs):
            assert abs(a - b) < 1e-3, (it, a, b)


def test_items_from_lm_eval():
    """Real items, offline from DM_EVAL_DATA_DIR: training documents, the gold request, winogrande's contexts."""
    data = os.environ.get("DM_EVAL_DATA_DIR")
    if not (have("lm_eval") and data):
        print("skip test_items_from_lm_eval: needs lm_eval (vLLM env) and DM_EVAL_DATA_DIR")
        return
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "items.jsonl"
        try:
            bench_items.main(["--tasks", "hellaswag,winogrande,copa,lambada_openai", "--per-task", "5",
                              "--data-dir", data, "--out", str(out)])
        finally:
            os.chdir(cwd)
        items = [json.loads(x) for x in out.read_text().splitlines()]
        meta = json.loads((Path(d) / "items.meta.json").read_text())
        assert set(meta["skipped"]) == {"lambada_openai"}, meta["skipped"]    # not multiple choice, no training split
        assert {t: i["split"] for t, i in meta["tasks"].items()} == {"hellaswag": "train", "winogrande": "train",
                                                                     "copa": "train"}
        by = {}
        for it in items:
            by.setdefault(it["task"], []).append(it)
            assert it["choices"][it["gold"]] == [it["context"], it["continuation"]]
            assert it["context"] and it["continuation"].startswith(" ")
        assert {t: len(v) for t, v in by.items()} == {"hellaswag": 5, "winogrande": 5, "copa": 5}
        for it in by["hellaswag"] + by["copa"]:      # one context, the choices are continuations
            assert len({c for c, _ in it["choices"]}) == 1 and len({x for _, x in it["choices"]}) == len(it["choices"])
        for it in by["winogrande"]:                  # the choices fill the blank in the context; one continuation
            assert len({c for c, _ in it["choices"]}) == 2 and len({x for _, x in it["choices"]}) == 1
        items2 = Path(d) / "again.jsonl"
        try:
            bench_items.main(["--tasks", "copa", "--per-task", "5", "--data-dir", data, "--out", str(items2)])
        finally:
            os.chdir(cwd)
        assert items2.read_text() == "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in by["copa"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
