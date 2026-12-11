"""CPU tests for the Polaris-side tools: verify_files.py, report_tokenized.py, pool_tokenize.py (layout) and
check_download.py (stdlib only).

    python -m pytest data_mixing/tests/test_polaris_tools.py -p no:cacheprovider -o addopts=""
    python3 data_mixing/tests/test_polaris_tools.py          # without pytest
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import check_download  # noqa: E402
import objective  # noqa: E402
import pool_tokenize  # noqa: E402
import pool_weights  # noqa: E402
import regmix  # noqa: E402
import report_tokenized  # noqa: E402
import verify_files  # noqa: E402


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_text_dataset(root: Path) -> None:
    files = {"train/cluster_01/e0_a.parquet": b"aaa", "train/cluster_02/e0_b.parquet": b"bbbb",
             "val/all/val.parquet": b"v", "val/g1/val.parquet": b"g"}
    for rel, data in files.items():
        _write(root / rel, data)
    _write(root / "plan.json", b"{}")
    names = sorted(files) + ["plan.json"]
    (root / "files.sha256").write_text("".join(f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n"
                                               for n in names))
    (root / "_DONE").write_text(json.dumps({"files": len(names)}))


def test_verify_files():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_text_dataset(root)
        assert verify_files.verify(str(root), 2) == []
        _write(root / "train/cluster_01/e0_a.parquet", b"aaX")
        _write(root / "train/cluster_01/stray.parquet", b"s")
        os.remove(root / "val/g1/val.parquet")
        os.remove(root / "_DONE")
        problems = "\n".join(verify_files.verify(str(root), 2))
        for needle in ("sha256 mismatch: train/cluster_01/e0_a.parquet", "not listed: train/cluster_01/stray.parquet",
                       "missing: val/g1/val.parquet", "_DONE missing"):
            assert needle in problems, needle


def make_tokenized(text: Path, tok: Path, *, docs_off: int = 0, tokens_b: int = 300):
    plan = {
        "fingerprint": "f" * 16,
        "ops": [
            {"source": 1, "dst": "train/cluster_01/e0_a.parquet", "docs": 10, "bytes": 1000},
            {"source": 1, "dst": "train/cluster_01/e1_a.parquet", "docs": 10, "bytes": 1000},
            {"source": 2, "dst": "train/cluster_02/e0_b.parquet", "docs": 5, "bytes": 1200},
        ],
        "sources": {
            "1": {"dir": "cluster_01", "group": "g1", "weight": 0.6, "bytes_per_token": 4.0, "passes": 2},
            "2": {"dir": "cluster_02", "group": "g1", "weight": 0.4, "bytes_per_token": 4.0, "passes": 1},
        },
        "val": {"all": {"path": "val/all/val.parquet", "docs": 3, "bytes": 90},
                "groups": [{"slug": "g1", "path": "val/g1/val.parquet", "docs": 4, "bytes": 120}]},
        "requirements": {"r": 500},
    }
    text.mkdir(parents=True, exist_ok=True)
    (text / "plan.json").write_text(json.dumps(plan))
    entries = [
        # e0_a in two pieces (row-group chunks), the rest in one
        {"input": str(text / "train/cluster_01/e0_a.parquet"), "prefix": str(tok / "train/cluster_01/e0_a-rg00000-00001"),
         "docs": 6, "tokens": 150, "bytes": 600},
        {"input": str(text / "train/cluster_01/e0_a.parquet"), "prefix": str(tok / "train/cluster_01/e0_a-rg00002-00003"),
         "docs": 4, "tokens": 100, "bytes": 400},
        {"input": str(text / "train/cluster_01/e1_a.parquet"), "prefix": str(tok / "train/cluster_01/e1_a"),
         "docs": 10 + docs_off, "tokens": 250, "bytes": 1000},
        {"input": str(text / "train/cluster_02/e0_b.parquet"), "prefix": str(tok / "train/cluster_02/e0_b"),
         "docs": 5, "tokens": tokens_b, "bytes": 1200},
        {"input": str(text / "val/all/val.parquet"), "prefix": str(tok / "val/all/val"), "docs": 3, "tokens": 25, "bytes": 90},
        {"input": str(text / "val/g1/val.parquet"), "prefix": str(tok / "val/g1/val"), "docs": 4, "tokens": 30, "bytes": 120},
    ]
    tok.mkdir(parents=True, exist_ok=True)
    manifest = {"tokenizer": {"name_or_path": "tok", "vocab_size": 128256, "eos": ["</s>", 2]}, "files": entries}
    (tok / "manifest_0123abcd.json").write_text(json.dumps(manifest))
    train_tokens = 150 + 100 + 250 + tokens_b
    (tok / "train_merged.json").write_text(json.dumps({"docs": 25 + docs_off, "tokens": train_tokens}))
    for prefix in (tok / "val/all/val",):
        _write(Path(str(prefix) + ".bin"), b"BIN")
        _write(Path(str(prefix) + ".idx"), b"IDX")


def test_report_ok():
    with tempfile.TemporaryDirectory() as d:
        text, tok, ref = Path(d) / "text", Path(d) / "tok", Path(d) / "ref" / "val"
        make_tokenized(text, tok)
        _write(Path(str(ref) + ".bin"), b"BIN")
        _write(Path(str(ref) + ".idx"), b"IDX")
        rep = report_tokenized.report(str(text), str(tok), "llama3", str(ref))
        assert rep["ok"], rep["problems"]
        assert rep["train"]["tokens"] == 800 and rep["sources"]["1"]["tokens"] == 500
        assert abs(rep["sources"]["1"]["share"] - 0.625) < 1e-12
        assert rep["val"]["g1"]["tokens"] == 30 and rep["val_all_identical_to_reference"] is True
        assert rep["env"]["VALID_NAMES"] == "all g1"
        assert rep["env"]["VALID_DATA"] == f"{tok}/val/all/val {tok}/val/g1/val"
        assert rep["requirements"]["r"]["ok"]


def test_report_problems():
    with tempfile.TemporaryDirectory() as d:
        text, tok, ref = Path(d) / "text", Path(d) / "tok", Path(d) / "ref" / "val"
        make_tokenized(text, tok, docs_off=1, tokens_b=-560)
        _write(Path(str(ref) + ".bin"), b"BIN")
        _write(Path(str(ref) + ".idx"), b"XXX")
        rep = report_tokenized.report(str(text), str(tok), "llama3", str(ref))
        problems = "\n".join(rep["problems"])
        assert not rep["ok"]
        assert "train/cluster_01/e1_a.parquet: tokenized 11 docs" in problems
        assert "val/all differs" in problems
        assert "requirement r" in problems
        os.remove(tok / "train_merged.json")
        rep = report_tokenized.report(str(text), str(tok), "llama3")
        assert any("train_merged.json missing" in p for p in rep["problems"])


def test_pool_layout():
    # two clusters: 1 with three 1000-document files (the first cut at row 812), 2 with one small file
    ops = [{"source": 1, "src": f"s{i}", "lo": 812 if i == 0 else 0, "hi": 25_000, "docs": 10, "bytes": 10 ** 9} for i in range(3)]
    ops.append({"source": 2, "src": "t0", "lo": 0, "hi": 9, "docs": 9, "bytes": 100})
    plan = {"ops": ops, "sources": {"1": {"dir": "cluster_01", "train_bytes": 3 * 10 ** 9, "bytes_per_token": 4.0},
                                    "2": {"dir": "cluster_02", "train_bytes": 100, "bytes_per_token": 4.0}}}
    one = pool_tokenize.train_prefixes(plan, 0)
    assert [(c, [r for r, _ in v]) for c, v in one.items()] == [("2", ["clusters/cluster_02-00"]), ("1", ["clusters/cluster_01-00"])]
    cut = pool_tokenize.train_prefixes(plan, 2.5)["1"]  # ~1 GB of tokens per file
    assert [(r, [o["src"] for o in x]) for r, x in cut] == [("clusters/cluster_01-00", ["s0", "s1"]), ("clusters/cluster_01-01", ["s2"])]
    jobs = pool_tokenize.jobs_of(ops[:2], "text")
    assert jobs == [("s0", "text", 812, 10_000), ("s0", "text", 10_000, 20_000), ("s0", "text", 20_000, 25_000),
                    ("s1", "text", 0, 10_000), ("s1", "text", 10_000, 20_000), ("s1", "text", 20_000, 25_000)]


def test_pool_train_data():
    domains = {"clusters": {"1": {"tokens": 400, "shards": [{"prefix": "clusters/a", "tokens": 300}, {"prefix": "clusters/b", "tokens": 100}]},
                            "2": {"tokens": 50, "shards": [{"prefix": "clusters/c", "tokens": 50}]}}}
    assert pool_tokenize.train_data(domains, "/r", {"1": 0.6, "2": 0.4}) == "0.45 /r/clusters/a 0.15 /r/clusters/b 0.4 /r/clusters/c"
    assert pool_tokenize.train_data(domains, "/r", {"1": 1.0, "2": 0.0}) == "0.75 /r/clusters/a 0.25 /r/clusters/b"


def test_pool_weights():
    ref = json.loads((HERE.parent / "configs/climbmix_v1_m1_reference.json").read_text())["clusters"]
    grp = {str(c): g["slug"] for g in json.loads((HERE.parent / "configs/climbmix_groups_v1.json").read_text())["groups"] for c in g["clusters"]}
    domains = {"total_clusters": 20, "clusters": {c: {"group": grp[c], "m1_weight": r["weight"], "tokens": 10 ** 9,
                                                      "shards": [{"prefix": f"clusters/cluster_{int(c):02d}", "tokens": 10 ** 9}]}
                                                  for c, r in ref.items()}}
    m1 = pool_weights.cluster_weights(domains, None)
    assert all(abs(m1[c] - r["weight"]) < 1e-12 for c, r in ref.items())
    w = pool_weights.cluster_weights(domains, {"education": 3, "business": 1})  # not normalized; the other groups get none
    assert abs(sum(w.values()) - 1) < 1e-12 and abs(w["5"] - 0.25) < 1e-12 and w["12"] == 0
    assert abs(sum(w[c] for c in "1234") - 0.75) < 1e-12 and abs(w["1"] / w["4"] - ref["1"]["weight"] / ref["4"]["weight"]) < 1e-12
    for bad in ({"educatoin": 1}, {"education": -1, "business": 2}, {"education": 0}, {}):
        try:
            pool_weights.cluster_weights(domains, bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "domains.json").write_text(json.dumps(domains))
        args = ["--pool", d, "--groups", '{"business": 1}', "--train-tokens"]
        pool_weights.main(args + ["4e9"])
        try:
            pool_weights.main(args + ["5e9"])
            raise AssertionError("5 passes accepted")
        except SystemExit as e:
            assert "cluster 5 (business) 5.00x" in str(e)


def test_objective():
    with tempfile.TemporaryDirectory() as d:
        pool = Path(d) / "pool"
        val = {"all": {"prefix": "val/all/val"}, "g1": {"prefix": "val/g1/val"}, "g2": {"prefix": "val/g2/val"}}
        _write(pool / "domains.json", json.dumps({"clusters": {"1": {"group": "g1"}, "2": {"group": "g2"}, "3": {"group": "g2"},
                                                               "4": {"group": "g2"}}, "val": val}).encode())
        _write(pool / "val/g1/val.json", json.dumps({"tokens": 100, "bytes": 400}).encode())
        _write(pool / "val/g2/val.json", json.dumps({"tokens": 100, "bytes": 500}).encode())

        def log(name, run, evals):
            lines = [f"== run {d}/runs/{run}, mode stable (main), target iteration 20, 1 x 8 GPUs"]
            for it, d_ in evals.items():
                lines += [f" validation-{k} loss at iteration {it} | lm loss value: {v:.6E} | lm loss PPL: 1.0E+01 | " for k, v in d_.items()]
            _write(Path(d) / name, "\n".join(lines).encode())
            return str(Path(d) / name)

        a = log("a.out", "A", {10: {"all": 3.0, "g1": 2.0, "g2": 4.0}, 20: {"all": 2.9, "g1": 1.0}})   # stopped during the second eval
        a2 = log("a2.out", "A", {20: {"g2": 3.0}})                                                      # the resumed job finished it
        b = log("b.out", "B", {20: {"all": 2.5, "g1": 1.5, "g2": 2.0}})
        with open(b, "a") as f:
            f.write("\n validation-g1 loss at iteration 200 on test set | lm loss value: 9.0E+00 | ")
        out = Path(d) / "o.json"
        objective.main(["--pool", str(pool), a, b, "--json", str(out)])
        rows = {r["run"]: r for r in json.loads(out.read_text())}
        assert rows["A"]["iteration"] == 10 and rows["B"]["iteration"] == 20
        objective.main(["--pool", str(pool), a, a2, b, "--json", str(out)])
        rows = {r["run"]: r for r in json.loads(out.read_text())}
        r = rows["A"]
        assert r["iteration"] == 20 and abs(r["group"] - 2.0) < 1e-12 and abs(r["cluster"] - (1 * 1.0 + 3 * 3.0) / 4) < 1e-12
        assert abs(r["bpb"] - (1.0 * 100 / 400 + 3.0 * 100 / 500) / 2 / 0.6931471805599453) < 1e-12 and r["all"] == 2.9
        assert [r["run"] for r in json.loads(out.read_text())] == ["B", "A"]  # best first
        assert r["bench"] is None and r["bench_tasks"] == {} and r["bench_version"] is None   # no bench.json
        _write(Path(d) / "runs/A/bench.json", json.dumps({
            "version": 2, "bench": 1.25, "choice": 0.75, "items_sha256": "s",
            "tasks": {"t1": {"bpb": 1.0, "choice_nll": 0.5}, "t2": {"bpb": 1.5}}}).encode())
        _write(Path(d) / "runs/B/bench.json", json.dumps({"bench": 9.0, "items_sha256": "s",       # version 1
                                                           "tasks": {"t1": {"bpb": 9.0}}}).encode())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            objective.main(["--pool", str(pool), a, a2, b, "--json", str(out)])
        rows = {r["run"]: r for r in json.loads(out.read_text())}
        assert rows["A"]["bench"] == 1.25 and rows["A"]["bench_tasks"] == {"t1": 1.0, "t2": 1.5}
        assert rows["A"]["choice"] == 0.75 and rows["A"]["choice_tasks"] == {"t1": 0.5}
        assert rows["B"]["bench"] is None and rows["B"]["choice"] is None and rows["B"]["bench_version"] == 1
        assert "1 runs have a bench.json of another version" in err.getvalue() and "bench_rescore.sh" in err.getvalue()
        assert rows["A"]["choice9"] == 0.5 and rows["A"]["acc9"] is None and rows["A"]["acc"] is None   # no acc in it
        # another items file's scores, kept apart (bench_rescore.sh BENCH_NAME): the label task leaves choice9 / acc9
        _write(Path(d) / "runs/A/bench_all.json", json.dumps({
            "version": 2, "bench": 1.0, "choice": 0.8, "acc": 0.5, "items_sha256": "t",
            "tasks": {"t1": {"bpb": 1.0, "choice_nll": 0.4, "acc": 0.5, "label": False},
                      "t2": {"bpb": 2.0, "choice_nll": 1.4, "acc": 0.3, "label": True},
                      "t3": {"bpb": 1.0, "choice_nll": 0.6, "acc": 0.7, "label": False}}}).encode())
        objective.main(["--pool", str(pool), a, a2, b, "--json", str(out), "--bench", "bench_all.json"])
        r = {r["run"]: r for r in json.loads(out.read_text())}["A"]
        assert r["bench"] == 1.0 and abs(r["choice9"] - 0.5) < 1e-12 and abs(r["acc9"] - 0.6) < 1e-12 and r["acc"] == 0.5
        assert r["acc_tasks"] == {"t1": 0.5, "t2": 0.3, "t3": 0.7} and r["bench_items"] == "t"


def test_mix_sweep_task():
    """Jobs of mix_sweep.sh with a fake train.sh: a preempted run (exit 0, not at its end) stops the job and is resumed;
    a failed run does not stop the others; a run stopped during its final validation is validated again (EVAL_ONLY)."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "data_mixing").mkdir()
        for f in ("mix_sweep.sh", "mix_list.py"):
            shutil.copy(HERE.parent / f, root / "data_mixing")
        _write(root / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'.encode())
        os.chmod(root / "bin/python", 0o755)
        _write(root / "data_mixing/pool_weights.py", b"""import sys
a = sys.argv[1:]
open("pool_weights.calls", "a").write(a[a.index("--train-tokens") + 1] + "\\n")   # the cwd: the test root
print('0.5 /p/a 0.5 /p/b' if a[-1] == '{"education": 1}' else 'bad')
""")
        _write(root / "ladder/configs/llama3_mix.sh", (HERE.parents[1] / "ladder/configs/llama3_mix.sh").read_bytes())
        _write(root / "valid_sets.tsv", b"all /p/val\ng1 /p/g1\n")
        _write(root / "ladder/train.sh", b"""
C=$OUT_ROOT/runs/$RUN/ckpt/main; F=$C/latest_checkpointed_iteration.txt
validate() {   # the final validation of every set, unless NO_VAL names this run (stopped during it)
    if [ "${NO_VAL:-}" = "$RUN" ]; then return; fi
    for s in all g1; do echo " validation-$s loss at iteration $1 on validation set | lm loss value: 3.0E+00 | "; done
}
# as ladder/train.sh: at the target it stops before the "== run" line, dry run or not, unless EVAL_ONLY=1
if [ -f $F ] && [ $(cat $F) -ge 4000 ] && [ "${EVAL_ONLY:-0}" != 1 ]; then echo "$RUN already reached iteration 4000; nothing to do"; exit 0; fi
if [ "${DRY_RUN:-0}" = 1 ]; then echo "== run $OUT_ROOT/runs/$RUN, mode stable (main), target iteration 4000, 1 x 1 GPUs"; exit 0; fi
if [ "${EVAL_ONLY:-0}" = 1 ]; then echo "$RUN $(cat $F)" >> $OUT_ROOT/evaluated; validate $(cat $F); exit 0; fi
if [ "$RUN" = mix_bad ]; then exit 7; fi
mkdir -p $C; echo "$RUN $LR $SEED $CONFIG $TRAIN_DATA" >> $OUT_ROOT/trained; echo $STOP_AT > $F
if [ "$STOP_AT" = 4000 ]; then validate 4000; fi
""")
        _write(root / "ladder/export/export_hf.sh", b"""
mkdir -p $OUT; echo "$CONFIG $CKPT $ITER" >> $OUT_ROOT/exported
echo '{"validation": {"passed": true}}' > $OUT/export_meta.json
""")
        _write(root / "data_mixing/bench_bpb.py", b"""import json, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
json.dump({"model": a["--model"], "items": a["--items"]}, open(a["--out"], "w"))
""")
        _write(root / "list.jsonl", json.dumps({"name": "m1", "groups": "m1", "lr": "1e-3", "seed": 1}).encode() + b"\n"
               + json.dumps({"name": "x-y", "groups": {"education": 1}, "lr": "3e-3", "seed": 7}).encode() + b"\n")

        with open(root / "list.jsonl", "a") as f:
            f.write(json.dumps({"name": "bad", "groups": {"education": 1}, "lr": "3e-3", "seed": 7}) + "\n")
            f.write(json.dumps({"name": "last", "groups": {"education": 1}, "lr": "3e-3", "seed": 7}) + "\n")

        def task(stop_at: int, rc: int = 0, **env) -> str:
            env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "MIX_LIST": str(root / "list.jsonl"),
                   "OUT_ROOT": str(root / "out"), "POOL": "/p", "STOP_AT": str(stop_at), "BENCH_ITEMS": "/items.jsonl",
                   "VALID_SETS": str(root / "valid_sets.tsv"), **env}
            r = subprocess.run(["bash", "data_mixing/mix_sweep.sh"], cwd=root, env=env, capture_output=True, text=True)
            assert r.returncode == rc, r.stdout + r.stderr
            return r.stdout

        runs, odd = root / "out/runs", {"MIX_TASK": "1", "MIX_TASKS": "2"}     # lines 2 and 4: x-y, last
        assert "preempted" in task(1600, **odd)                                 # after the first checkpoint of x-y
        assert not (runs / "mix_x-y/DONE").exists() and (runs / "mix_x-y/ckpt").exists() and not (runs / "mix_last").exists()
        task(4000, **odd)                                                       # the requeued job finishes both
        assert not (root / "out/evaluated").exists()                            # their logs have the final validation
        # the read check sees the run's tokens: 4000 iterations x 64 x 4096 (llama3_mix)
        assert set((root / "pool_weights.calls").read_text().split()) == {str(4000 * 64 * 4096)}
        assert (runs / "mix_x-y/DONE").exists() and (runs / "mix_last/DONE").exists() and not (runs / "mix_x-y/ckpt").exists()
        # the final weights are kept as a HF export and scored on BENCH_ITEMS; the Megatron checkpoints are gone
        assert json.loads((runs / "mix_x-y/bench.json").read_text()) == {
            "model": str(runs / "mix_x-y/hf/main_iter4000"), "items": "/items.jsonl"}
        assert (runs / "mix_last/hf/main_iter4000/export_meta.json").exists()
        task(4000, **odd)                                                       # submitted again: nothing is trained
        trained = (root / "out/trained").read_text().splitlines()
        assert trained == ["mix_x-y 3e-3 7 llama3_mix 0.5 /p/a 0.5 /p/b"] * 2 + ["mix_last 3e-3 7 llama3_mix 0.5 /p/a 0.5 /p/b"]
        assert (root / "out/exported").read_text().splitlines() == [
            f"llama3_mix {runs}/mix_{r}/ckpt/main 4000" for r in ("x-y", "last")]  # once per run, at its last iteration
        task(4000, MIX_TASK="0", MIX_TASKS="4", BENCH_ITEMS="")                # line 1 (m1): no benchmark score
        assert (runs / "mix_m1/DONE").exists() and (runs / "mix_m1/hf").exists() and not (runs / "mix_m1/bench.json").exists()

        # a run stopped during its final validation: saved at 4000, no validation in its log
        with open(root / "list.jsonl", "a") as f:
            f.write(json.dumps({"name": "v", "groups": {"education": 1}, "lr": "3e-3", "seed": 7}) + "\n")
        five = {"MIX_TASK": "4", "MIX_TASKS": "5"}                                # line 5: v
        sweep = HERE.parent / "mix_sweep.sh"
        # (the job dies with the preemption right after training: a stand-in, return before the check)
        hooked = sweep.read_bytes().replace(b"\n    if ! final_validation ", b"\n    [ -z \"${DIE:-}\" ] || return 3\n    if ! final_validation ")
        assert hooked != sweep.read_bytes()
        _write(root / "data_mixing/mix_sweep.sh", hooked)
        task(4000, NO_VAL="mix_v", DIE="1", **five)                             # trained to 4000; no validation printed
        assert not (runs / "mix_v/DONE").exists() and not (root / "out/evaluated").exists()
        shutil.copy(sweep, root / "data_mixing/mix_sweep.sh")
        out = task(4000, **five)                                                 # requeued: validated, then exported
        assert "no validation at iteration 4000" in out and (root / "out/evaluated").read_text() == "mix_v 4000\n"
        assert (runs / "mix_v/DONE").exists() and (runs / "mix_v/bench.json").exists()
        assert sum(1 for x in (root / "out/trained").read_text().splitlines() if x.startswith("mix_v ")) == 1
        log = (root / "logs/mix_v.out").read_text()
        assert log.index("validating that checkpoint") < log.index("validation-all loss at iteration 4000")
        task(4000, **five)                                                       # done: nothing again
        assert (root / "out/evaluated").read_text() == "mix_v 4000\n"
        # the validation pass did not print it either: the run fails, the job reports it
        with open(root / "list.jsonl", "a") as f:
            f.write(json.dumps({"name": "w", "groups": {"education": 1}, "lr": "3e-3", "seed": 7}) + "\n")
        out = task(4000, rc=1, NO_VAL="mix_w", MIX_TASK="5", MIX_TASKS="6")
        assert "still no validation at iteration 4000" in out and "line 6 FAILED" in out
        assert not (runs / "mix_w/DONE").exists() and (runs / "mix_w/ckpt").exists()
        assert "line 3 FAILED" in task(4000, rc=1, MIX_TASK="2", MIX_TASKS="4")
        task(4000, SLURM_ARRAY_TASK_ID="3")                                     # an old-style job: exactly its own line


def test_bench_rescore():
    """bench_rescore.sh: which runs it scores again (real bench_bpb.is_current), the jobs it submits, a job's share."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "data_mixing").mkdir()
        for f in ("bench_rescore.sh", "bench_bpb.py"):
            shutil.copy(HERE.parent / f, root / "data_mixing")
        _write(root / "items.jsonl", b'{"task": "t", "context": "a", "continuation": " b"}\n')
        sha = hashlib.sha256((root / "items.jsonl").read_bytes()).hexdigest()
        runs = root / "out/runs"
        for run, done, iters, bench in [("A", 1, [4000], None), ("B", 1, [4000], {"version": 2, "items_sha256": sha}),
                                        ("C", 1, [2000, 10000], {"items_sha256": sha}),          # version 1
                                        ("D", 1, [4000], {"version": 2, "items_sha256": "other items"}),
                                        ("E", 0, [4000], None), ("F", 1, [], None)]:             # not done; no hf
            (runs / run).mkdir(parents=True)
            if done:
                (runs / run / "DONE").touch()
            for it in iters:
                _write(runs / run / f"hf/main_iter{it}/config.json", b"{}")
            if bench:
                _write(runs / run / "bench.json", json.dumps(bench).encode())
        _write(root / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'.encode())
        _write(root / "bin/sbatch", b'#!/bin/bash\necho "$RESCORE_TASK/$RESCORE_TASKS $ENTRY $GPUS_PER_NODE $RESCORE_LIST $*" >> "$SBATCH_LOG"\n')
        for f in ("python", "sbatch"):
            os.chmod(root / "bin" / f, 0o755)
        env0 = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "OUT_ROOT": str(root / "out"),
                "BENCH_ITEMS": str(root / "items.jsonl"), "SBATCH_LOG": str(root / "sbatch.log")}

        def rescore(*args, **env):
            r = subprocess.run(["bash", "data_mixing/bench_rescore.sh", *args], cwd=root, env={**env0, **env},
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stdout + r.stderr
            return r.stdout

        real = lambda p: os.path.realpath(p)  # noqa: E731
        out = rescore(DRY_RUN="1")
        assert out.splitlines()[1:] == [f"{real(runs / r)} {real(runs / r)}/hf/main_iter{i}"
                                        for r, i in (("A", 4000), ("C", 10000), ("D", 4000))], out
        assert len(rescore(DRY_RUN="1", FORCE="1").splitlines()) == 1 + 4
        assert rescore(str(runs / "B"), DRY_RUN="1").startswith("0 runs")
        assert not list((root / "logs").glob("bench_rescore_*.txt"))           # a dry run keeps no list
        # other items into another file (BENCH_NAME): no run has that file yet
        assert len(rescore(DRY_RUN="1", BENCH_NAME="bench_all.json").splitlines()) == 1 + 4
        rescore(JOBS="2")
        jobs = (root / "sbatch.log").read_text().splitlines()
        lst = next((root / "logs").glob("bench_rescore_*.txt"))
        assert [j.split()[:4] for j in jobs] == [[f"{k}/2", "data_mixing/bench_rescore.sh", "1", real(lst)] for k in (0, 1)], jobs
        assert all("--gpus-per-node=1" in j and "--requeue" in j and "ladder/launch/slurm.sbatch" in j for j in jobs)

        _write(root / "data_mixing/bench_bpb.py", b"""import json, sys
a = sys.argv[1:]
open(a[a.index("--out") + 1], "w").write(json.dumps(a))
""")
        out = rescore(RESCORE_TASK="0", RESCORE_TASKS="2", RESCORE_LIST=str(lst))    # lines 1 and 3: A and D
        assert [json.loads((runs / r / "bench.json").read_text()) for r in ("A", "D")] == [
            ["--model", f"{real(runs / r)}/hf/main_iter4000", "--items", str(root / "items.jsonl"), "--out",
             f"{real(runs / r)}/bench.json", "--skip-current"] for r in ("A", "D")]
        assert json.loads((runs / "C/bench.json").read_text()) == {"items_sha256": sha}   # the other job's
        rescore(RESCORE_TASK="1", RESCORE_TASKS="2", RESCORE_LIST=str(lst), FORCE="1")
        assert json.loads((runs / "C/bench.json").read_text())[-1] == f"{real(runs / 'C')}/bench.json"   # no --skip-current
        rescore(RESCORE_TASK="0", RESCORE_TASKS="1", RESCORE_LIST=str(lst), BENCH_NAME="bench_all.json", BATCH_TOKENS="8192")   # bench.json stays
        args = json.loads((runs / "A/bench_all.json").read_text())
        assert args[args.index("--out") + 1] == f"{real(runs / 'A')}/bench_all.json" and args[args.index("--batch-tokens") + 1] == "8192"
        assert json.loads((runs / "A/bench.json").read_text())[0] == "--model"            # untouched
        r = subprocess.run(["bash", "data_mixing/bench_rescore.sh"], cwd=root, env={**env0, "BENCH_NAME": "a/b.json"},
                           capture_output=True, text=True)
        assert r.returncode != 0 and "file name" in r.stderr


def test_regmix_sample():
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
        for out in (a, b):
            regmix.main(["sample", "--n", "64", "--lr", "3e-3", "--out", str(out)])
        assert a.read_text() == b.read_text()                       # reproducible
        rows = [json.loads(x) for x in a.read_text().splitlines()]
        assert len({r["name"] for r in rows}) == 64
        for r in rows:
            assert set(r["groups"]) == set(regmix.m1_groups()) and abs(sum(r["groups"].values()) - 1) < 1e-3
        for g in regmix.m1_groups():                                # every group is covered on both sides of its equal share
            w = [r["groups"][g] for r in rows]
            assert min(w) < 0.06 and max(w) > 0.2, g


def test_mix_sweep_submit_needs_bench_items():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "data_mixing").mkdir()
        for f in ("mix_sweep.sh", "mix_list.py"):
            shutil.copy(HERE.parent / f, root / "data_mixing")
        _write(root / "pool/valid_sets_fast.tsv", b"all /p/val\n")
        _write(root / "list.jsonl", json.dumps({"name": "a", "groups": "m1", "lr": "1e-3", "seed": 1}).encode() + b"\n")

        def submit(**env):
            env = {**os.environ, "POOL": str(root / "pool"), "DRY_RUN": "1", **env}
            return subprocess.run(["bash", "data_mixing/mix_sweep.sh", "list.jsonl"], cwd=root, env=env,
                                  capture_output=True, text=True)

        r = submit(BENCH_ITEMS=str(root / "missing.jsonl"))
        assert r.returncode == 1 and "bench_items.sh" in r.stderr
        _write(root / "items.jsonl", b"{}\n")
        for items in (str(root / "items.jsonl"), ""):
            r = submit(BENCH_ITEMS=items)
            assert r.returncode == 0 and "sbatch" in r.stdout, r.stderr
            assert "--gpus-per-node=1 --cpus-per-task=16 --mem=64G" in r.stdout
        r = submit(BENCH_ITEMS="", GPUS="4")                                      # the R1-sized proxy
        assert r.returncode == 0 and "--gpus-per-node=4 --cpus-per-task=64 --mem=256G" in r.stdout, r.stdout
        with open(root / "list.jsonl", "a") as f:                                 # a parent and its fork: one job
            f.write(json.dumps({"name": "p", "groups": "m1", "decay_groups": "m1", "lr": "1e-3", "seed": 1}) + "\n")
            f.write(json.dumps({"name": "q", "groups": "m1", "decay_groups": "m1", "fork": "p", "lr": "1e-3", "seed": 1}) + "\n")
        r = submit(BENCH_ITEMS="")
        assert r.returncode == 0 and r.stdout.count("--job-name") == 2 and "MIX_TASKS=2" in r.stdout, r.stdout
        with open(root / "list.jsonl", "a") as f:
            f.write(json.dumps({"name": "x", "groups": "m1", "fork": "nobody", "lr": "1e-3", "seed": 1}) + "\n")
        r = submit(BENCH_ITEMS="")
        assert r.returncode != 0 and "not an earlier line" in r.stderr, r.stdout + r.stderr


def test_regmix_sample_continues():
    with tempfile.TemporaryDirectory() as d:
        whole, first, rest = (Path(d) / f"{n}.jsonl" for n in ("whole", "first", "rest"))
        regmix.main(["sample", "--n", "128", "--lr", "6e-3", "--out", str(whole)])
        regmix.main(["sample", "--n", "64", "--lr", "6e-3", "--out", str(first)])
        regmix.main(["sample", "--start", "64", "--n", "64", "--lr", "6e-3", "--out", str(rest)])
        assert first.read_text() + rest.read_text() == whole.read_text()
        assert json.loads(rest.read_text().splitlines()[0])["name"] == "rm064"


def test_regmix_fit():
    """Fit on two lists, a target that only some runs have (bench), and the cross-target report (needs numpy)."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("skip test_regmix_fit: no numpy")
        return
    import contextlib
    import io
    import random as _random

    groups = sorted(regmix.m1_groups())
    rng = _random.Random(0)
    with tempfile.TemporaryDirectory() as d:
        lists, results = [Path(d) / "a.jsonl", Path(d) / "b.jsonl"], []
        for k, path in enumerate(lists):
            with open(path, "w") as f:
                for i in range(30):
                    w = regmix.dirichlet({g: 3.0 for g in groups}, rng)
                    name = f"x{k}_{i}"
                    f.write(json.dumps({"name": name, "groups": w, "lr": "6e-3", "seed": 1234}) + "\n")
                    loss = 3 + sum((w[g] - 0.125) ** 2 for g in groups) + 0.5 * w[groups[0]]
                    results.append({"run": "mix_" + name, "group": loss, "cluster": loss + 0.1 * w[groups[1]],
                                    "bench": (1 - w[groups[2]]) if k == 1 else None})
            if k == 0:
                with open(path, "a") as f:   # an m1 run in a list: no weights to regress on
                    f.write(json.dumps({"name": "m1_s1", "groups": "m1", "lr": "6e-3", "seed": 1}) + "\n")
        res = Path(d) / "res.json"
        res.write_text(json.dumps(results))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            regmix.main(["fit", "--list", str(lists[0]), "--list", str(lists[1]), "--results", str(res),
                         "--out", str(Path(d) / "best.jsonl")])
        text = out.getvalue()
        assert text.startswith("60 runs, group") and re.search(r"cluster +60 runs", text) and re.search(r"bench +30 runs", text), text
        assert len((Path(d) / "best.jsonl").read_text().splitlines()) == 3
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            regmix.main(["fit", "--list", str(lists[0]), "--list", str(lists[1]), "--results", str(res),
                         "--target", "bench"])
        assert out.getvalue().startswith("30 runs, bench") and re.search(r"group +60 runs", out.getvalue())
        try:
            regmix.main(["fit", "--list", str(lists[0]), "--results", str(res), "--target", "bench"])
            raise AssertionError("fit on a target no run has")
        except SystemExit as e:
            assert "only 0 of 30 runs have bench" in str(e)


def test_pool_needs_a_finished_pool_text():
    with tempfile.TemporaryDirectory() as d:
        for mode, done, ok in (("pool", False, False), ("mix", True, False), ("pool", True, True)):
            (Path(d) / "plan.json").write_text(json.dumps({"mode": mode}))
            if done:
                (Path(d) / "_DONE").write_text("{}")
            try:
                pool_tokenize.load_plan(d)
                assert ok, (mode, done)
            except SystemExit:
                assert not ok, (mode, done)


def test_check_download():
    with tempfile.TemporaryDirectory() as d:
        root, remote = Path(d) / "local", Path(d) / "remote"
        a, b = b"parquet-a", b"parquet-b" * 3
        files = {"cluster_id=1/train-0.parquet": a, "cluster_id=2/train-0.parquet": b}
        for rel, data in files.items():
            _write(remote / rel, data)
        listing = {"cluster_id=1/train-0.parquet": {"size": len(a), "sha256": hashlib.sha256(a).hexdigest()},
                   "cluster_id=2/train-0.parquet": {"size": len(b), "git_sha1": hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()}}
        regex = r"^cluster_id=\d+$"
        _write(root / "README.md", b"outside the checked directories")
        assert len(check_download.check(str(root), listing, regex, 2)) == 2            # both missing
        _write(root / "cluster_id=2" / "train-0.parquet", b"short")                    # an interrupted transfer
        check_download.download(str(root), listing, lambda p: (remote / p).as_uri(), 2)
        assert check_download.check(str(root), listing, regex, 2) == []
        assert (root / "cluster_id=2" / "train-0.parquet").read_bytes() == b
        _write(root / "cluster_id=1" / "train-1.parquet.aria2", b"x")
        _write(root / "cluster_id=2" / "train-0.parquet", b"parquet-B" * 3)            # same size, other content
        problems = "\n".join(check_download.check(str(root), listing, regex, 2))
        assert "aria2c control file): cluster_id=1/train-1.parquet.aria2" in problems
        assert "hash mismatch: cluster_id=2/train-0.parquet" in problems
        assert "hash mismatch" not in "\n".join(check_download.check(str(root), listing, regex, 2, hash_files=False))
    assert check_download._next_link('<https://x/api?cursor=a>; rel="next"') == "https://x/api?cursor=a"
    assert check_download._next_link("") is None


def _pool_domains(tokens=10 ** 9):
    ref = json.loads((HERE.parent / "configs/climbmix_v1_m1_reference.json").read_text())["clusters"]
    grp = {str(c): g["slug"] for g in json.loads((HERE.parent / "configs/climbmix_groups_v1.json").read_text())["groups"] for c in g["clusters"]}
    return {"total_clusters": 20, "clusters": {c: {"group": grp[c], "m1_weight": r["weight"], "tokens": tokens,
                                                   "shards": [{"prefix": f"clusters/cluster_{int(c):02d}-{k}", "tokens": tokens // 2}
                                                              for k in range(2)]}
                                               for c, r in ref.items()}}


def test_pool_weights_phases():
    """--decay-groups: TRAIN_DATA = the token-weighted union of the two mixtures, the plan = each phase's shard weights;
    a phase run reads every cluster less than once."""
    domains = _pool_domains()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "domains.json").write_text(json.dumps(domains))
        plan = Path(d) / "plan.json"
        args = ["--pool", d, "--groups", "m1", "--train-tokens", "1e9", "--decay-groups", '{"business": 1}',
                "--decay-tokens", "2e8", "--switch-iteration", "80", "--phase-plan", str(plan)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            pool_weights.main(args)
        words = out.getvalue().split()
        union = {p: float(w) for w, p in zip(words[::2], words[1::2])}
        m1 = pool_weights.cluster_weights(domains, None)
        p = json.loads(plan.read_text())
        assert p["version"] == 1 and p["switch_iteration"] == 80 and len(p["phases"]) == 2
        a, b = p["phases"]
        assert set(b) == {f"{d}/clusters/cluster_05-0", f"{d}/clusters/cluster_05-1"} and abs(sum(b.values()) - 1) < 1e-9
        assert set(a) == set(union) and abs(a[f"{d}/clusters/cluster_01-0"] - m1["1"] / 2) < 1e-9
        for k in union:   # 80% of the tokens on m1, 20% on business
            assert abs(union[k] - (0.8 * a.get(k, 0) + 0.2 * b.get(k, 0))) < 1e-9, k
        try:   # business (cluster 5, 1e9 tokens): 0.8 * m1 share + 0.2 of 5e9 tokens is more than once
            pool_weights.main(args[:5] + ["5e9"] + args[6:9] + ["1e9"] + args[10:])
            raise AssertionError("a phase run reading a cluster twice")
        except SystemExit as e:
            assert "--max-epochs 0.99" in str(e) and "cluster 5" in str(e)
        try:
            pool_weights.main(args[:8])
            raise AssertionError("--decay-groups without a plan")
        except SystemExit as e:
            assert "--phase-plan" in str(e)


def test_mix_list():
    import mix_list

    base = {"groups": "m1", "lr": "1e-3", "seed": 1}
    runs = [{"name": "p", **base, "decay_groups": "m1"}, {"name": "a", **base},
            {"name": "f", **base, "decay_groups": {"x": 1}, "fork": "p"}, {"name": "b", **base}]
    assert mix_list.problems(runs) == []
    assert mix_list.chains(runs) == [[0, 2], [1], [3]]
    assert mix_list.lines(runs, 0, 2) == [0, 2, 3] and mix_list.lines(runs, 1, 2) == [1]
    plain = [{"name": str(i), **base} for i in range(5)]
    assert [mix_list.lines(plain, k, 2) for k in (0, 1)] == [[0, 2, 4], [1, 3]]   # without forks: as before
    for bad, msg in [
        ([runs[2], runs[0]], "not an earlier line"),
        (runs[:3] + [{"name": "g", **base, "decay_groups": "m1", "fork": "f"}], "itself a fork"),
        ([runs[0], {**runs[2], "seed": 2}], "differs from its parent"),
        ([runs[1], {**runs[2], "fork": "a"}], "both need decay_groups"),
        ([runs[0], runs[0]], "is also line 1"),
        ([{"name": "x", "groups": "m1"}], "no ['lr', 'seed']"),
    ]:
        assert any(msg in p for p in mix_list.problems(bad)), (msg, mix_list.problems(bad))


def test_mix_sweep_fork():
    """A parent with decay_groups and its forks in one job: the forks start from the parent's checkpoint at the decay
    start, every phase run gets a plan, and the parent keeps only that checkpoint until all its forks are done."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "data_mixing").mkdir()
        for f in ("mix_sweep.sh", "mix_list.py"):
            shutil.copy(HERE.parent / f, root / "data_mixing")
        _write(root / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'.encode())
        os.chmod(root / "bin/python", 0o755)
        _write(root / "data_mixing/pool_weights.py", b"""import json, sys
a = sys.argv[1:]
opt = lambda k: a[a.index(k) + 1] if k in a else ""
keys = ("--groups", "--train-tokens", "--decay-groups", "--decay-tokens", "--switch-iteration", "--phase-plan")
open("pool_weights.calls", "a").write(json.dumps({k: opt(k) for k in keys}) + "\\n")
if opt("--phase-plan"):
    open(opt("--phase-plan"), "w").write("{}")
print("0.5 /p/a 0.5 /p/b")
""")
        _write(root / "ladder/configs/llama3_mix.sh", (HERE.parents[1] / "ladder/configs/llama3_mix.sh").read_bytes())
        _write(root / "valid_sets.tsv", b"all /p/val\n")
        _write(root / "ladder/train.sh", b"""
C=$OUT_ROOT/runs/$RUN/ckpt/main; F=$C/latest_checkpointed_iteration.txt
if [ -f $F ] && [ $(cat $F) -ge 4000 ] && [ "${EVAL_ONLY:-0}" != 1 ]; then exit 0; fi
if [ "${DRY_RUN:-0}" = 1 ]; then echo "== run $OUT_ROOT/runs/$RUN, mode stable (main), target iteration 4000, 1 x 1 GPUs"; exit 0; fi
if [ "$RUN" = "${FAIL:-}" ]; then exit 7; fi
echo "$RUN ${FORK_CKPT:-} ${FORK_ITER:-} ${PHASE_PLAN:-}" >> $OUT_ROOT/trained
if [ -n "${FORK_CKPT:-}" ] && [ ! -d "$FORK_CKPT/iter_0003200" ]; then exit 9; fi
mkdir -p $C/iter_0002800 $C/iter_0003200 $C/iter_0004000; echo 4000 > $F
echo " validation-all loss at iteration 4000 on validation set | lm loss value: 3.0E+00 | "
""")
        _write(root / "ladder/export/export_hf.sh", b"""
mkdir -p $OUT; echo '{"validation": {"passed": true}}' > $OUT/export_meta.json
""")
        base = {"groups": "m1", "lr": "1e-3", "seed": 1}
        runs = [{"name": "p", **base, "decay_groups": "m1"}, {"name": "q", **base, "decay_groups": {"education": 1}, "fork": "p"},
                {"name": "r", **base, "decay_groups": {"business": 1}, "fork": "p"}, {"name": "solo", **base}]
        _write(root / "list.jsonl", "".join(json.dumps(r) + "\n" for r in runs).encode())

        def task(rc=0, **env):
            env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "MIX_LIST": str(root / "list.jsonl"),
                   "OUT_ROOT": str(root / "out"), "POOL": "/p", "BENCH_ITEMS": "", "MIX_TASK": "0", "MIX_TASKS": "1",
                   "VALID_SETS": str(root / "valid_sets.tsv"), **env}
            r = subprocess.run(["bash", "data_mixing/mix_sweep.sh"], cwd=root, env=env, capture_output=True, text=True)
            assert r.returncode == rc, r.stdout + r.stderr
            return r.stdout

        out_runs = root / "out/runs"
        assert "line 2 FAILED" in task(rc=1, FAIL="mix_q")          # q fails; p, r and solo finish
        p_ckpt = out_runs / "mix_p/ckpt/main"
        assert sorted(x.name for x in p_ckpt.iterdir()) == ["iter_0003200", "latest_checkpointed_iteration.txt"]
        assert (p_ckpt / "latest_checkpointed_iteration.txt").read_text().strip() == "3200"
        assert not (out_runs / "mix_r/ckpt").exists() and not (out_runs / "mix_solo/ckpt").exists()
        task()                                                       # q now: then p's checkpoint goes
        assert all((out_runs / f"mix_{r}/DONE").exists() for r in "pqr") and not (out_runs / "mix_p/ckpt").exists()
        trained = [x.split(" ") for x in (root / "out/trained").read_text().splitlines()]
        assert [t[0] for t in trained] == ["mix_p", "mix_r", "mix_solo", "mix_q"]
        assert trained[0][1:] == ["", "", str(out_runs / "mix_p/phase_plan.json")]
        assert trained[1][1:] == [str(p_ckpt), "3200", str(out_runs / "mix_r/phase_plan.json")]
        assert trained[2][1:] == ["", "", ""]
        calls = [json.loads(x) for x in (root / "pool_weights.calls").read_text().splitlines()]
        assert calls[0] == {"--groups": "m1", "--train-tokens": str(4000 * 64 * 4096), "--decay-groups": "m1",
                            "--decay-tokens": str(800 * 64 * 4096), "--switch-iteration": "3200",
                            "--phase-plan": str(out_runs / "mix_p/phase_plan.json")}
        assert [c["--decay-groups"] for c in calls] == ["m1", '{"education": 1}', '{"business": 1}', "", '{"education": 1}']
        with open(root / "list.jsonl", "a") as f:                    # a fork added after its parent let its checkpoint go
            f.write(json.dumps({"name": "late", **base, "decay_groups": "m1", "fork": "p"}) + "\n")
        out = task(rc=1)
        assert "has no checkpoint there" in (root / "logs/mix_late.out").read_text() and "line 5 FAILED" in out


def test_regmix_front_pick_transfer_blend():
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("skip test_regmix_front_pick_transfer_blend: no numpy")
        return
    import random as _random

    groups = sorted(regmix.m1_groups())
    rng = _random.Random(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        lst, results = d / "small.jsonl", []
        with open(lst, "w") as f:
            for i in range(60):
                w = regmix.dirichlet({g: 2.0 for g in groups}, rng)
                f.write(json.dumps({"name": f"s{i}", "groups": w, "lr": "6e-3", "seed": 1234}) + "\n")
                even = sum((w[g] - 0.125) ** 2 for g in groups)
                # group wants less science, bench more: a trade-off, with an even mixture good for both
                results.append({"run": f"mix_s{i}", "group": 3 + 0.5 * w["science_nature"] + even,
                                "bench": 2 - 0.4 * w["science_nature"] + even, "all": 3 + even})
            f.write(json.dumps({"name": "m1_s1234", "groups": "m1", "lr": "6e-3", "seed": 1234}) + "\n")
        m1 = regmix.m1_groups()
        even = sum((m1[g] - 0.125) ** 2 for g in groups)
        results.append({"run": "mix_m1_s1234", "group": 3 + 0.5 * m1["science_nature"] + even,
                        "bench": 2 - 0.4 * m1["science_nature"] + even, "all": 3 + even})
        res = d / "small.json"
        res.write_text(json.dumps(results))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            regmix.main(["front", "--list", str(lst), "--results", str(res), "--also", "all", "--json", str(d / "front.json"),
                         "--out", str(d / "comp.jsonl"), "--seeds", "1,2", "--lr", "3.4e-3", "--prefix", "r1_"])
        front = json.loads((d / "front.json").read_text())
        xs, ys = [p["group"] for p in front["front"]], [p["bench"] for p in front["front"]]
        assert xs == sorted(xs) and ys == sorted(ys, reverse=True) and len(xs) > 5
        rows = {r["name"]: r for r in front["rows"]}
        assert rows["compromise"]["group"] <= rows["m1"]["group"] + 1e-12 and rows["compromise"]["bench"] < rows["m1"]["bench"]
        assert rows["front 1"]["weights"]["science_nature"] < rows[f"front {len(rows) - 2}"]["weights"]["science_nature"]
        comp = [json.loads(x) for x in (d / "comp.jsonl").read_text().splitlines()]
        assert [c["name"] for c in comp] == ["r1_compromise_s1", "r1_compromise_s2"] and comp[0]["lr"] == "3.4e-3"
        assert "compromise" in out.getvalue() and "dall" in out.getvalue()

        pool = d / "pool"
        _write(pool / "domains.json", json.dumps(_pool_domains(10 ** 9)).encode())
        with contextlib.redirect_stdout(io.StringIO()):
            regmix.main(["pick", "--list", str(lst), "--results", str(res), "--n", "6", "--out", str(d / "pick.jsonl"),
                         "--pool", str(pool), "--tokens", "6e9", "--max-passes", "1.0", "--prefix", "t_"])
        picked = [json.loads(x) for x in (d / "pick.jsonl").read_text().splitlines()]
        assert len(picked) == 6 and all(p["name"].startswith("t_s") and p["lr"] == "3.4e-3" for p in picked)
        domains = json.loads((pool / "domains.json").read_text())
        small_groups = {"mix_" + r["name"]: r["groups"] for r in map(json.loads, lst.read_text().splitlines())}
        ok = {r["run"]: r for r in results if isinstance(small_groups[r["run"]], dict)
              and regmix.max_passes(domains, small_groups[r["run"]], 6e9) <= 1.0}
        assert len(ok) < 60                                          # some mixtures were too much of one cluster
        names = {p["name"][2:] for p in picked}
        for t in ("group", "bench"):                                 # both ends of both targets
            assert {min(ok, key=lambda r: ok[r][t])[4:], max(ok, key=lambda r: ok[r][t])[4:]} <= names

        # the large scale: the picked mixtures and m1; group keeps its order, bench reverses it
        large_list, large = d / "large.jsonl", []
        with open(large_list, "w") as f:
            for p in picked + [{"name": "big_m1_s1", "groups": "m1"}, {"name": "big_m1_s2", "groups": "m1"}]:
                f.write(json.dumps({**p, "lr": "3.4e-3", "seed": 1}) + "\n")
                small = next(r for r in results if r["run"] == ("mix_m1_s1234" if p["groups"] == "m1" else "mix_" + p["name"][2:]))
                large.append({"run": "mix_" + p["name"], "group": 2 * small["group"], "bench": -small["bench"],
                              "all": None})
        (d / "large.json").write_text(json.dumps(large))
        with contextlib.redirect_stdout(io.StringIO()):
            regmix.main(["transfer", "--small-list", str(lst), "--small", str(res), "--large-list", str(large_list),
                         "--large", str(d / "large.json"), "--targets", "group,bench,all", "--boot", "200",
                         "--json", str(d / "transfer.json")])
        tr = json.loads((d / "transfer.json").read_text())
        assert tr["summary"]["group"]["n"] == 7 and abs(tr["summary"]["group"]["spearman"] - 1) < 1e-9
        assert abs(tr["summary"]["bench"]["spearman"] + 1) < 1e-9 and "all" not in tr["summary"]
        assert any(m["label"] == "big_m1" for m in tr["mixtures"])

        with contextlib.redirect_stdout(io.StringIO()):
            regmix.main(["blend", "--b", f"{lst}:s3", "--t", "0.5", "--out", str(d / "mid.jsonl"), "--seeds", "7"])
        mid = json.loads((d / "mid.jsonl").read_text())
        s3 = json.loads(lst.read_text().splitlines()[3])["groups"]
        assert mid["name"] == "r1_mid_s7" and mid["seed"] == 7
        assert all(abs(mid["groups"][g] - (m1[g] / sum(m1.values()) + s3[g]) / 2) < 1e-4 for g in groups)


def test_mix_compare():
    import mix_compare

    rows = [{"run": "mix_base_s1", "group": 3.0, "acc9": 0.5}, {"run": "mix_base_s2", "group": 3.2, "acc9": 0.5},
            {"run": "mix_a_s1", "group": 2.9, "acc9": 0.6}, {"run": "mix_a_s2", "group": 3.0, "acc9": None},
            {"run": "mix_one", "group": 2.0}]
    with tempfile.TemporaryDirectory() as d:
        path, out = Path(d) / "r.json", Path(d) / "o.json"
        path.write_text(json.dumps(rows))
        with contextlib.redirect_stdout(io.StringIO()):
            mix_compare.main([str(path), "--base", "base", "--targets", "group,acc9", "--json", str(out)])
        t = json.loads(out.read_text())["arms"]
        assert abs(t["a"]["group"]["diff"] + 0.15) < 1e-12                       # 2.95 - 3.1
        assert abs(t["a"]["group"]["se"] - math.sqrt(0.005 / 2 + 0.02 / 2)) < 1e-12
        assert t["a"]["acc9"]["n"] == 1 and t["a"]["acc9"]["se"] is None and abs(t["a"]["acc9"]["diff"] - 0.1) < 1e-12
        assert t["one"]["group"]["n"] == 1 and t["one"]["group"]["se"] is None
        with contextlib.redirect_stdout(io.StringIO()):
            mix_compare.main([str(path), "--base", "base", "--targets", "group", "--paired", "--json", str(out)])
        a = json.loads(out.read_text())["arms"]["a"]["group"]
        assert abs(a["diff"] + 0.15) < 1e-12 and abs(a["se"] - 0.05) < 1e-12 and abs(a["t"] + 3) < 1e-9   # diffs -0.1, -0.2
        try:
            mix_compare.main([str(path), "--base", "nope"])
            raise AssertionError("unknown base")
        except SystemExit as e:
            assert "no arm nope" in str(e)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
