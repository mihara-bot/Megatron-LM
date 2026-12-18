"""Which lm-eval tasks carry signal for a set of ladder runs: above chance, moving with training, above seed noise.

    python3 ladder/eval/task_signal.py --summary logs/pretrain_evals/summary.jsonl \\
        --runs 'llama3_r2_muon_lr2e-3(_mhc3|_mhc4|_da_front)?' --early tpp20 --late tpp50 \\
        [--seed-runs 'mix_r2_m1_s[0-9]+'] [--csv out.csv] [--md out.md]

Reads the summary.jsonl lines ladder/eval/lm_eval.sh writes (several --summary files may be given; a model evaluated
with several task sets, e.g. small + extra6 + probe, has its metrics merged, the latest line winning). A model is
(run, tag, iteration); --runs / --seed-runs are regular expressions matched against the whole run name.

Per task metric ("<task>/<metric>" of the tasks each line requested), over the --runs models that have both the --early
and the --late tag (the first export of each tag, by iteration):
  late       mean over the runs at --late (accuracies in %, other metrics as they are)
  se         median of lm-eval's standard error at --late (for bits_per_byte: that of bpb_mean, the per-document mean
             of the same quantity; the pooled ratio has no standard error)
  z_chance   (late - chance) / se, for tasks with a known chance level (table CHANCE; majority class for boolq)
  gain       mean over the runs of late - early, signed so that positive is better (lower bpb / NLL is better)
  z_gain     gain / (se * sqrt(2 / runs)): the two stages scored separately, so conservative (paired items would be
             tighter)
  spread     (max - min) over the runs at --late, in units of the standard error of a difference, se * sqrt(2)
  agree      share of run pairs whose order at --early is the same at --late (1 = rank-stable; with 3 runs, 3 pairs)
  mdd        2 * se * sqrt(2): the smallest difference between two models that clears 2 standard errors
With --seed-runs (runs that differ only in the seed, or arms x seeds: an arm is the run name without the
--seed-pattern suffix), at --seed-tag (default --late; the latest iteration of each run if that tag is absent):
  seed_sd    pooled within-arm standard deviation over seeds
  F          seeds * var(arm means) / seed_sd^2, when there are two or more arms (about 1 = arms indistinguishable)
  gain_sd    gain / seed_sd: training signal against seed noise

verdict (thresholds are arguments):
  random     a chance level is known and z_chance < --min-z-chance
  flat       z_gain < --min-z-gain: does not move between --early and --late
  noisy      seeds given and gain_sd < --min-gain-sd (or F < --min-f with several arms)
  keep       otherwise
Standard library only.
"""

import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Chance level per task, as a fraction (accuracy metrics) or in nats (choice_nll = log of the number of choices).
CHANCE = {
    "hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "winogrande": 0.5, "openbookqa": 0.25,
    "sciq": 0.25, "boolq": 0.6217, "copa": 0.5, "social_iqa": 1 / 3, "commonsense_qa": 0.2, "mmlu": 0.25,
    "mmlu_continuation": 0.25, "race": 0.25, "xstorycloze_en": 0.5, "logiqa": 0.25,
    "ladder_csqa_cloze": 0.2, "ladder_mmlu_cloze": 0.25,
}
CHOICES = {"ladder_csqa_cloze": 5, "ladder_mmlu_cloze": 4}
ACCURACY = ("acc", "acc_norm", "em", "f1", "exact_match", "pass@1", "pass_at_1", "mcc", "contains")
LOWER_BETTER = ("bits_per_byte", "bpb_mean", "choice_nll", "perplexity", "word_perplexity", "byte_perplexity")
SKIP_METRICS = ("sample_len", "alias")


def base_metric(metric: str) -> str:
    return metric.split(",", 1)[0]


def is_accuracy(metric: str) -> bool:
    return base_metric(metric) in ACCURACY


def lower_better(metric: str) -> bool:
    return base_metric(metric) in LOWER_BETTER


def chance(task: str, metric: str) -> Optional[float]:
    m = base_metric(metric)
    if m in ("acc", "acc_norm"):
        return CHANCE.get(task)
    if m == "choice_nll" and task in CHOICES:
        return math.log(CHOICES[task])
    return None


def scale(metric: str) -> float:
    return 100.0 if is_accuracy(metric) else 1.0


# ---- reading --------------------------------------------------------------------------------------
Model = Tuple[str, str, int]   # (run, tag, iteration)


def read_models(paths: Sequence[str]) -> Dict[Model, Dict[str, float]]:
    """{(run, tag, iteration): {"<task>/<metric>": value, "<task>/<metric>_stderr": se}} over the summary lines;
    only the tasks a line requested (not their subtasks); lines without run or iteration are skipped. Limited runs
    (LIMIT) are skipped: their scores are not comparable."""
    models: Dict[Model, Dict[str, float]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("limit") not in (None, "") or not row.get("run") or row.get("iteration") is None:
                    continue
                key = (row["run"], row.get("tag") or "", int(row["iteration"]))
                tasks = set(row.get("tasks") or ())
                got = models.setdefault(key, {})
                for k, v in row.items():
                    if "/" not in k or k.startswith("score/") or not isinstance(v, (int, float)) or isinstance(v, bool):
                        continue
                    task, metric = k.split("/", 1)
                    if tasks and task not in tasks:
                        continue
                    if base_metric(metric).replace("_stderr", "") in SKIP_METRICS:
                        continue
                    got[k] = float(v)
    return models


def metric_keys(models: Sequence[Dict[str, float]]) -> List[str]:
    keys = set()
    for m in models:
        keys.update(k for k in m if not k.split("/", 1)[1].split(",", 1)[0].endswith("_stderr"))
    return sorted(keys)


def stderr_of(m: Dict[str, float], key: str) -> Optional[float]:
    task, metric = key.split("/", 1)
    name, _, filt = metric.partition(",")
    cands = [f"{task}/{name}_stderr" + (f",{filt}" if filt else "")]
    if name == "bits_per_byte":
        cands.append(f"{task}/bpb_mean_stderr")
    for c in cands:
        v = m.get(c)
        if v is not None and math.isfinite(v) and v > 0:
            return v
    return None


def pick(models: Dict[Model, Dict[str, float]], run: str, tag: str) -> Optional[Dict[str, float]]:
    """The metrics of run's first export with this tag (lowest iteration), or None."""
    its = sorted(it for (r, t, it) in models if r == run and t == tag)
    return models[(run, tag, its[0])] if its else None


def latest(models: Dict[Model, Dict[str, float]], run: str) -> Optional[Dict[str, float]]:
    keys = sorted((it, t) for (r, t, it) in models if r == run)
    return models[(run, keys[-1][1], keys[-1][0])] if keys else None


# ---- statistics -----------------------------------------------------------------------------------
def concordance(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    pairs = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a)) if a[i] != a[j] and b[i] != b[j]]
    if not pairs:
        return None
    return sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in pairs) / len(pairs)


def seed_stats(groups: Dict[str, List[float]]) -> Tuple[Optional[float], Optional[float], int]:
    """(pooled within-arm SD, F of the arm means, number of arms with two or more seeds)."""
    multi = {a: v for a, v in groups.items() if len(v) >= 2}
    if not multi:
        return None, None, 0
    pooled = math.sqrt(sum(st.variance(v) * (len(v) - 1) for v in multi.values())
                       / sum(len(v) - 1 for v in multi.values()))
    f = None
    if len(multi) >= 2 and pooled > 0:
        n = st.mean(len(v) for v in multi.values())
        f = n * st.variance([st.mean(v) for v in multi.values()]) / pooled ** 2
    return pooled, f, len(multi)


def analyse(models: Dict[Model, Dict[str, float]], runs_re: str, early: str, late: str,
            seed_re: Optional[str] = None, seed_pattern: str = r"_s\d+$", seed_tag: Optional[str] = None,
            min_z_chance: float = 3.0, min_z_gain: float = 2.0, min_gain_sd: float = 2.0,
            min_f: float = 2.0) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(one row per task metric, the runs used)."""
    rx = re.compile(runs_re)
    runs = sorted({r for (r, _, _) in models if rx.fullmatch(r)})
    runs = [r for r in runs if pick(models, r, early) is not None and pick(models, r, late) is not None]
    if not runs:
        raise SystemExit(f"no run matching {runs_re!r} has both a {early!r} and a {late!r} export in the summaries")
    e = {r: pick(models, r, early) for r in runs}
    l_ = {r: pick(models, r, late) for r in runs}
    seed_groups_all: Dict[str, Dict[str, List[float]]] = {}
    seed_runs: List[str] = []
    if seed_re:
        srx, strip = re.compile(seed_re), re.compile(seed_pattern)
        seed_runs = sorted({r for (r, _, _) in models if srx.fullmatch(r)})
        tag = seed_tag or late
        for r in seed_runs:
            m = pick(models, r, tag) or latest(models, r)
            for k, v in (m or {}).items():
                seed_groups_all.setdefault(k, {}).setdefault(strip.sub("", r), []).append(v)
    out = []
    for key in metric_keys([*e.values(), *l_.values()]):
        if not all(key in e[r] and key in l_[r] for r in runs):
            continue
        task, metric = key.split("/", 1)
        k = scale(metric)
        sign = -1.0 if lower_better(metric) else 1.0
        late_v = [l_[r][key] for r in runs]
        early_v = [e[r][key] for r in runs]
        ses = [s for s in (stderr_of(l_[r], key) for r in runs) if s is not None]
        se = st.median(ses) if ses else None
        c = chance(task, metric)
        gain = st.mean(sign * (b - a) for a, b in zip(early_v, late_v))
        row: Dict[str, Any] = {
            "task": task, "metric": metric, "runs": len(runs), "late": st.mean(late_v) * k,
            "early": st.mean(early_v) * k, "chance": None if c is None else c * k,
            "se": None if se is None else se * k, "gain": gain * k,
            "spread": None, "z_chance": None, "z_gain": None, "mdd": None,
            "agree": concordance(early_v, late_v),
            **{f"late:{r}": l_[r][key] * k for r in runs},
        }
        if se:
            row["z_chance"] = None if c is None else sign * (st.mean(late_v) - c) / se
            row["z_gain"] = gain / (se * math.sqrt(2 / len(runs)))
            row["spread"] = (max(late_v) - min(late_v)) / (se * math.sqrt(2))
            row["mdd"] = 2 * se * math.sqrt(2) * k
        sd, f, arms = seed_stats(seed_groups_all.get(key, {}))
        row.update(seed_sd=None if sd is None else sd * k, F=f, arms=arms,
                   gain_sd=(gain / sd) if sd else None)
        if row["z_chance"] is not None and row["z_chance"] < min_z_chance:
            verdict = "random"
        elif row["z_gain"] is not None and row["z_gain"] < min_z_gain:
            verdict = "flat"
        elif row["z_gain"] is None and gain <= 0:
            verdict = "flat"
        elif (row["gain_sd"] is not None and row["gain_sd"] < min_gain_sd) or (f is not None and f < min_f):
            verdict = "noisy"
        else:
            verdict = "keep"
        row["verdict"] = verdict
        out.append(row)
    order = {"keep": 0, "noisy": 1, "flat": 2, "random": 3}
    out.sort(key=lambda r: (order[r["verdict"]], -(r["z_gain"] if r["z_gain"] is not None else r["gain"])))
    return out, runs


# ---- output ---------------------------------------------------------------------------------------
def fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def markdown(rows: List[Dict[str, Any]], runs: List[str], early: str, late: str) -> str:
    cols = ["task", "metric", "late", "chance", "se", "z_chance", "gain", "z_gain", "spread", "agree", "mdd",
            "seed_sd", "F", "gain_sd", "verdict"]
    lines = [f"runs ({len(runs)}): {', '.join(runs)}; {early} -> {late}", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        nd = 2 if is_accuracy(r["metric"]) else 4
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(fmt(v, nd if c in ("late", "chance", "se", "gain", "mdd", "seed_sd") else 2))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "late / chance / se / gain / mdd / seed_sd: accuracies in %, other metrics as reported; gain > 0 is "
              "better; z_* in standard errors; spread in standard errors of a difference."]
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", action="append", required=True, help="summary.jsonl of lm_eval.sh (repeatable)")
    p.add_argument("--runs", required=True, help="regex for the runs to compare (whole run name)")
    p.add_argument("--early", default="tpp20", help="tag of the earlier export (default tpp20)")
    p.add_argument("--late", default="tpp50", help="tag of the later export (default tpp50)")
    p.add_argument("--seed-runs", default=None, help="regex for seed replicates (arms x seeds)")
    p.add_argument("--seed-pattern", default=r"_s\d+$", help="suffix that names the seed (stripped to get the arm)")
    p.add_argument("--seed-tag", default=None, help="tag of the seed runs' exports (default --late, else latest)")
    p.add_argument("--min-z-chance", type=float, default=3.0)
    p.add_argument("--min-z-gain", type=float, default=2.0)
    p.add_argument("--min-gain-sd", type=float, default=2.0)
    p.add_argument("--min-f", type=float, default=2.0)
    p.add_argument("--csv", default=None, help="write every row here")
    p.add_argument("--md", default=None, help="write the markdown table here (also printed)")
    a = p.parse_args(argv)
    models = read_models(a.summary)
    rows, runs = analyse(models, a.runs, a.early, a.late, a.seed_runs, a.seed_pattern, a.seed_tag,
                         a.min_z_chance, a.min_z_gain, a.min_gain_sd, a.min_f)
    text = markdown(rows, runs, a.early, a.late)
    print(text)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if a.csv:
        fields: List[str] = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\n{len(rows)} rows -> {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
