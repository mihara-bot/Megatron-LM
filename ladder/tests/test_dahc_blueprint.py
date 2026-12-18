"""CPU tests for ladder/DAHC/blueprint.py (merge and report of ladder/DAHC/mhc_probe.py rank files).

    python -m pytest ladder/tests/test_dahc_blueprint.py -p no:cacheprovider -o addopts=""
"""
import json

import pytest

torch = pytest.importorskip("torch")

from ladder.DAHC import blueprint as bp   # noqa: E402


def _rank_file(path, rank, entries, tp_rank=0, iteration=22000):
    stats = {}
    for key, (n, tokens, pre, post, res, gram) in entries.items():
        stats[key] = {
            "n": n, "tokens": tokens,
            "h_pre": pre * tokens, "h_pre_sq": pre.square() * tokens,
            "h_post": post * tokens, "h_post_sq": post.square() * tokens,
            "h_res": res * tokens, "h_res_sq": res.square() * tokens,
            "gram": gram * tokens,
        }
    meta = dict(num_layers=1, layout="uniform", peak=entries["1.attn"][0], hidden_size=8, contract="mean",
                learned_transitions=False, blueprint=None, tp_rank=tp_rank, rank=rank, world_size=2,
                iteration=iteration)
    torch.save({"meta": meta, "stats": stats, "transitions": {}}, path / f"rank{rank:04d}.pt")


def _perm_matrix(perm, n, mix=0.1):
    m = torch.full((n, n), mix / (n - 1), dtype=torch.float64)
    for target, source in enumerate(perm):
        m[source, target] = 1 - mix
    return m


def test_merge_and_report(tmp_path, capsys):
    n = 4
    res = _perm_matrix([2, 0, 3, 1], n)
    pre = torch.tensor([0.9, 0.2, 0.3, 0.4], dtype=torch.float64)
    post = torch.tensor([1.5, 0.5, 1.0, 1.0], dtype=torch.float64)
    gram = torch.eye(n, dtype=torch.float64) + 0.5   # common part 0.5, difference part I
    entries = {"1.attn": (n, 100, pre, post, res, gram), "1.mlp": (n, 100, pre, post, res.T.contiguous(), gram)}
    _rank_file(tmp_path, 0, entries)
    _rank_file(tmp_path, 1, entries)
    _rank_file(tmp_path, 2, entries, tp_rank=1)      # a second TP rank sees the same tokens: ignored
    out = bp.merge(str(tmp_path))
    e = out["sublayers"]["1.attn"]
    assert e["tokens"] == 200 and e["n"] == 4
    torch.testing.assert_close(torch.tensor(e["h_res"], dtype=torch.float64), res)
    assert e["diag"]["perm"] == [2, 0, 3, 1] and e["diag"]["q"] == pytest.approx(0.9)
    assert e["diag"]["dynamic_rms"] == pytest.approx(0.0, abs=1e-6)   # every token at the mean
    assert e["diag"]["diff_energy"] == pytest.approx(3 / 6)   # tr(QGQ) = 3, tr(G) = 4 * 1.5
    assert sum(e["diag"]["diff_spectrum"]) == pytest.approx(1.0)
    on_disk = json.loads((tmp_path / "blueprint.json").read_text())
    assert on_disk["format"] == "mhc-blueprint-v1" and on_disk["num_layers"] == 1
    assert on_disk["source"]["iteration"] == 22000

    # The core loader accepts the file.
    from megatron.core.transformer.mhc_blueprint import blueprint_bias, load_blueprint

    loaded = load_blueprint(str(tmp_path / "blueprint.json"))
    assert blueprint_bias(loaded["sublayers"]["1.mlp"]).shape == (n * n + 2 * n,)

    bp.report(str(tmp_path / "blueprint.json"), csv=str(tmp_path / "r.csv"))
    text = capsys.readouterr().out
    assert "mean q 0.900" in text and (tmp_path / "r.csv").read_text().startswith("key,n,q,perm")


def test_compare_matches_labels(tmp_path, capsys):
    """Two blueprints that differ by a relabeling of the streams compare as identical."""
    n = 4
    sigma = [1, 3, 0, 2]                     # old label i -> new label sigma[i]
    inv = [sigma.index(k) for k in range(n)]
    pre = torch.full((n,), 0.5, dtype=torch.float64)
    post = torch.ones(n, dtype=torch.float64)
    gram = torch.eye(n, dtype=torch.float64)
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir()
    b_dir.mkdir()
    ra = _perm_matrix([2, 0, 3, 1], n)
    rb = ra[inv][:, inv]
    _rank_file(a_dir, 0, {"1.attn": (n, 10, pre, post, ra, gram), "1.mlp": (n, 10, pre, post, ra, gram)})
    _rank_file(b_dir, 0, {"1.attn": (n, 10, pre, post, rb, gram), "1.mlp": (n, 10, pre, post, rb, gram)})
    bp.merge(str(a_dir))
    bp.merge(str(b_dir))
    bp.report(str(a_dir / "blueprint.json"), compare=str(b_dir / "blueprint.json"))
    text = capsys.readouterr().out
    assert "2/2 dominant permutations equal" in text


def test_merge_needs_every_sublayer(tmp_path):
    n = 3
    m = _perm_matrix([0, 1, 2], n)
    v = torch.ones(n, dtype=torch.float64)
    _rank_file(tmp_path, 0, {"1.attn": (n, 5, v / 2, v, m, torch.eye(n, dtype=torch.float64))})
    with pytest.raises(SystemExit):
        bp.merge(str(tmp_path))
