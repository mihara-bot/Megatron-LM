"""Summarize zero-RL phase 0 (ladder/rl/zero_phase0.py) into <root>/report.md and <root>/table.csv.

    python3 -m ladder.rl.zero_phase0_report [--root logs/zero_rl_phase0]

Standard library only. Reads <root>/<model>/<task>/{summary.json,<task>.jsonl}, the sampled answers only.

- Outcome: pass@1 / pass@8 / pass@64; boxed pass@1 = correct with a \\boxed{} answer (what a strict reward pays:
  the GSM8K grader otherwise takes the last number of the text); boxed rate; how answers end: EOS, the
  "\\nProblem:" stop string, or the length limit; mean answer tokens.
- GRPO signal: a group of G answers gives a gradient only if it is neither all wrong nor all right. mix@G is that
  probability, exact for each problem from its count of correct answers among the n samples (hypergeometric),
  averaged over problems; G / mix@G is the number of answers sampled per useful group. "Pool" filters the problems
  by solvability without selection bias: problems solved in the first half of the samples, mix@G measured on the
  second half.
- Tokens: the share of fork tokens (probability below 0.9, GRPO's rl/fork_token_fraction) and the mean NLL per
  token for all answers, for answers that ended before the length limit ("ended"; of those the correct and the
  wrong ones, GRPO's positive / negative advantages) and for answers cut at the limit ("cut": at temperature 1 a
  small model often degenerates into high-NLL text, which inflates the all-answer numbers); the cut answers' share
  of the tokens. Margin weights: per signed margin m the fork / confident ratio of mean weights and the weights'
  coefficient of variation over tokens, all answers and ended ones. Adam cancels a constant weight, so a ratio of 1
  and a CV of 0 mean the margin cannot change the update.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from ladder.sft.eval.eval_vllm import TOKEN_STAT_MARGINS, margin_key, token_stat_metrics

GROUPS = (8, 16)
PASS_K = (1, 8, 64)
SUBSETS = ("", "ended_", "correct_", "wrong_", "cut_")   # token-statistic prefixes, see task_metrics


def pass_at_k(n, c, k):
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mixed_fraction(n, c, g):
    """Probability that g of n answers, c of them correct, drawn without replacement are neither all wrong nor
    all right."""
    if not 0 <= c <= n or not 1 <= g <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= g <= n; got n={n}, c={c}, g={g}")
    return 1.0 - (math.comb(n - c, g) + math.comb(c, g)) / math.comb(n, g)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [row for row in map(json.loads, filter(str.strip, f)) if row["sample"] >= 0]


def task_metrics(summary, rows):
    n = int(summary["num_samples"])
    correct, first, second, answers = {}, {}, {}, {}
    for r in rows:
        i, ok = r["index"], int(bool(r["correct"]))
        answers[i] = answers.get(i, 0) + 1
        correct[i] = correct.get(i, 0) + ok
        half = first if r["sample"] < n // 2 else second
        half[i] = half.get(i, 0) + ok
    if not rows or any(count != n for count in answers.values()):
        raise ValueError(f"expected {n} sampled answers for every problem of {summary.get('tasks')}")
    problems = len(correct)
    out = {"problems": problems, "samples": n}
    for k in PASS_K:
        if k <= n:
            out[f"pass@{k}"] = sum(pass_at_k(n, c, k) for c in correct.values()) / problems
    out["boxed_pass@1"] = sum(int(bool(r["correct"]) and bool(r["boxed"])) for r in rows) / len(rows)
    out["boxed_rate"] = sum(int(bool(r["boxed"])) for r in rows) / len(rows)
    if all("stop_reason" in r for r in rows):
        out["eos_rate"] = sum(int(r["finished"] and r["stop_reason"] is None) for r in rows) / len(rows)
        out["stop_string_rate"] = sum(int(r["finished"] and isinstance(r["stop_reason"], str)) for r in rows) / len(rows)
    out["length_rate"] = sum(int(r["finish_reason"] == "length") for r in rows) / len(rows)
    out["mean_tokens"] = sum(r["num_tokens"] for r in rows) / len(rows)
    out["solved"] = sum(int(c > 0) for c in correct.values()) / problems
    n_second = n - n // 2
    pool = [i for i in correct if first.get(i, 0) > 0]
    out["pool_share"] = len(pool) / problems
    for g in GROUPS:
        if g <= n:
            mix = sum(mixed_fraction(n, c, g) for c in correct.values()) / problems
            out[f"mix@{g}"] = mix
            out[f"answers_per_useful_group@{g}"] = g / mix if mix > 0 else math.inf
        if g <= n_second and pool:
            mix = sum(mixed_fraction(n_second, second.get(i, 0), g) for i in pool) / len(pool)
            out[f"pool_mix@{g}"] = mix
            out[f"pool_answers_per_useful_group@{g}"] = g / mix if mix > 0 else math.inf
    if rows and all("token_stats" in r for r in rows):
        margins = summary.get("token_stats_margins") or TOKEN_STAT_MARGINS
        cut = [r for r in rows if r["finish_reason"] == "length"]
        ended = [r for r in rows if r["finish_reason"] != "length"]
        for prefix, subset in (("", rows), ("ended_", ended), ("correct_", [r for r in ended if r["correct"]]),
                               ("wrong_", [r for r in ended if not r["correct"]]), ("cut_", cut)):
            if subset:
                out.update(token_stat_metrics(subset, margins, prefix=prefix))
        tokens = sum(r["token_stats"]["n"] for r in rows)
        out["cut_token_share"] = sum(r["token_stats"]["n"] for r in cut) / tokens if tokens else 0.0
    return out


def collect(root):
    """{(model, task): metrics} for every finished task under root."""
    results = {}
    for summary_path in sorted(Path(root).glob("*/*/summary.json")):
        task_dir = summary_path.parent
        summary = json.loads(summary_path.read_text())
        (task,) = summary["tasks"]
        results[(task_dir.parent.name, task)] = (summary, task_metrics(summary, read_rows(task_dir / f"{task}.jsonl")))
    return results


def order(results):
    try:
        from ladder.rl.zero_phase0 import labels

        rank = {label: i for i, label in enumerate(labels())}
    except ImportError:
        rank = {}
    return sorted(results, key=lambda key: (rank.get(key[0], len(rank)), key[0], key[1]))


def fmt(value, kind):
    if value is None:
        return "—"
    if kind == "pct":
        return f"{100 * value:.1f}"
    if kind == "int":
        return f"{value:.0f}"
    return "inf" if math.isinf(value) else f"{value:.2f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def report(results):
    keys = order(results)
    margins = next((results[k][0]["token_stats_margins"] for k in keys
                    if results[k][0].get("token_stats_margins")), TOKEN_STAT_MARGINS)
    outcome, signal, tokens, weights = [], [], [], []
    for key in keys:
        m = results[key][1]
        get = m.get
        outcome.append([*key, fmt(get("problems"), "int"), fmt(get("pass@1"), "pct"), fmt(get("pass@8"), "pct"),
                        fmt(get("pass@64"), "pct"), fmt(get("boxed_pass@1"), "pct"), fmt(get("boxed_rate"), "pct"),
                        fmt(get("eos_rate"), "pct"), fmt(get("stop_string_rate"), "pct"),
                        fmt(get("length_rate"), "pct"), fmt(get("mean_tokens"), "int")])
        signal.append([*key, fmt(get("solved"), "pct"),
                       *[fmt(get(f"{p}{x}@{g}"), kind) for p in ("", "pool_") for g in GROUPS
                         for x, kind in (("mix", "pct"), ("answers_per_useful_group", "num"))],
                       fmt(get("pool_share"), "pct")])
        tokens.append([*key, fmt(get("cut_token_share"), "pct"),
                       *[fmt(get(f"{p}fork_token_fraction"), "pct") for p in SUBSETS],
                       *[fmt(get(f"{p}mean_token_nll"), "num") for p in ("", "ended_")]])
        weights.append([*key, *[fmt(get(f"{p}margin_weight_{x}_{margin_key(mg)}"), "num") for mg in margins
                                for p, x in (("", "fork_over_confident"), ("", "cv"), ("ended_", "cv"))]])
    sig_header = ["model", "task", "solved %"]
    sig_header += [f"{p}{x}@{g}" for p in ("", "pool ") for g in GROUPS for x in ("mix %", "answers/useful")]
    sig_header.append("pool share %")
    tok_header = ["model", "task", "cut tokens %", "fork % all", "fork % ended", "fork % correct", "fork % wrong",
                  "fork % cut", "NLL/token all", "NLL/token ended"]
    weight_header = ["model", "task"] + [f"{x} {margin_key(mg)}" for mg in margins
                                         for x in ("fork/conf", "CV", "CV ended")]
    return "\n\n".join([
        "# Zero-RL phase 0", "Generated by ladder/rl/zero_phase0_report.py; definitions in its docstring.",
        "## Outcome and format (%)",
        table(["model", "task", "problems", "pass@1", "pass@8", "pass@64", "boxed pass@1", "boxed", "EOS",
               "stop string", "length limit", "tokens"], outcome),
        "## GRPO signal", table(sig_header, signal),
        "## Tokens", table(tok_header, tokens),
        "## Margin weights (all tokens; CV ended = answers that ended before the length limit)",
        table(weight_header, weights),
    ]) + "\n"


def write_csv(results, path):
    keys = order(results)
    fields = sorted({f for key in keys for f in results[key][1]})
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "task", *fields])
        for key in keys:
            writer.writerow([*key, *[results[key][1].get(x, "") for x in fields]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "logs/zero_rl_phase0")
    args = parser.parse_args(argv)
    results = collect(args.root)
    if not results:
        raise SystemExit(f"no finished task under {args.root} (<model>/<task>/summary.json)")
    text = report(results)
    (args.root / "report.md").write_text(text)
    write_csv(results, args.root / "table.csv")
    print(text, end="")
    print(f"wrote {args.root / 'report.md'} and {args.root / 'table.csv'}")


if __name__ == "__main__":
    main()
