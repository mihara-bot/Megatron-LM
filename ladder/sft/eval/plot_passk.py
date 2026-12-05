#!/usr/bin/env python3
"""Plot pass@k curves of SFT models from the offline vLLM eval: one panel per task plus the macro average.

Reads what ladder/sft/eval.sh writes (eval_vllm.py): ``<eval root>/<run>/<name>/summary.json``, and the per-sample
``<task>.jsonl`` next to it for --ci / --maj. ``<run>`` is an SFT run (``<pretraining run>_<tag>_sft_<SFT_TAG>``, see
ladder/sft/common.sh) or, for a pre-SFT reference, the pretraining run; ``<name>`` is ``iter_<N>`` (SFT checkpoint)
or ``<tag>_iter<N>`` (pretraining checkpoint). The design and style follow pretrain_LLM_pipeline's
scripts/sft/plot_passk.py; this script reads only Megatron-LM's own eval outputs.

    python ladder/sft/eval/plot_passk.py                                  # every SFT run, latest checkpoint
    python ladder/sft/eval/plot_passk.py --runs 'llama3_r1_*_sft_*' --delta --ci
    python ladder/sft/eval/plot_passk.py --iter 9612 --tasks gsm8k math500 amc23 countdown
    python ladder/sft/eval/plot_passk.py --maj --delta --ci --out logs/sft_evals/plots/r1
    python ladder/sft/eval/plot_passk.py --runs '*_sft_*' llama3_r1_muon_lr2.8e-3   # + a pre-SFT reference

Runs: --runs takes run names or shell patterns (default ``*_sft_*``: every SFT run under --eval-root).
Sampling temperature: --temperature (default 0.6, the standard eval; 1 plots the T = 1 evals, ``iter_<N>_T1``). Evals
at other temperatures are ignored.
Checkpoint: --iter latest (default: per run, the largest iteration with a full eval) or an iteration number; pre-SFT
references always use their latest evaluation. Only full evals count (every problem, MAX_PROBLEMS unset). A task-only
re-eval of the same checkpoint (eval.sh TASKS=..., directory ``iter_<N>_<tasks>``) replaces those tasks when it has at
least as many samples, so the plot shows the latest evaluation of each task. The source of every (run, task) is
printed, and a note when the eval settings (samples, temperature, top_p, seed, vLLM version) differ between runs.

Style: Times New Roman (math in STIX), thin lines, recessive grid, one shared legend. Colors are fixed per head
family, cool for a forward margin and warm for a reverse one (the legend puts the cool runs on its first row and the
warm ones on the second, a reverse run under its head): plain = baseline dark gray, hfn blue, sfn aqua, nfn
violet; reverse hfn red, reverse sfn yellow, reverse nfn orange; a protocol B run with a reverse SFT margin is warm
as well (plain brown, hfn red, sfn yellow, nfn orange). The margin d is encoded by line style and marker as well,
and pre-SFT references have hollow markers. Labels add the
parts of the run name that differ between the plotted runs (pretraining run, start checkpoint, SFT data, protocol B
margin, SFT optimizer); --label RUN=TEXT replaces a label. Runs that still look alike get lighter tints.
The "Average" panel is the unweighted mean over the plotted tasks minus --average-exclude (default amc23: 40
problems would weigh as much as GSM8K's 1319), at the k every task has. k stops at the largest k every run has
(--max-k all / a number to change that).

--delta adds a row with each run minus --ref (default: the plain-head SFT run) in percentage points. --ci adds 95%
bootstrap bands over problems; every run of a task is resampled with the same problem indices, so differences are
paired. --maj adds maj@k rows: the majority vote of k samples (Monte Carlo over --maj-draws subsets per problem and k,
the same subsets for every run). As in the pipeline, every correct sample is one vote for the right answer, a sample
without a finished, boxed answer does not vote, wrong answers are grouped by the grader's extracted answer (numbers by
value), and a tie gives 1/#tied when the right answer is among the tied ones.

Output: ``<out>.pdf`` (TrueType fonts embedded), ``<out>.png`` and ``<out>.csv`` (every plotted value, with the CI
bounds when --ci); default ``<eval root>/plots/passk_<latest|iter<N>>[_maj][_delta][_ci]``. Needs numpy and
matplotlib: the Megatron environment has both (the vLLM environment has no matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import glob
import json
import os
import random
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from math_grader import pass_at_k, pass_k_values  # noqa: E402

DEFAULT_EVAL_ROOT = os.path.join(REPO, "logs", "sft_evals")   # eval.sh's EVAL_ROOT default
TASK_TITLES = {"gsm8k": "GSM8K", "math": "MATH", "math500": "MATH-500", "amc23": "AMC23", "countdown": "Countdown",
               "countdown_sft": "Countdown", "countdown_multi": "Countdown (multi-solution)"}
TASK_GRADER = {"gsm8k": "gsm8k", "math": "math", "math500": "math", "amc23": "math", "countdown": "countdown",
               "countdown_sft": "countdown", "countdown_multi": "countdown"}  # math_passk.yaml

# Fixed color per head family (never re-assigned by rank or count): cool hues for a forward margin, warm hues for a
# reverse one, a neutral gray for the plain baseline. plain/hfn/sfn and their reverse (or SFT-reverse) partners, six
# colors with plain-B brown, pass the dataviz validator on all pairs in light mode (worst CVD Delta E 9.4, normal
# vision 16.0); aqua and yellow sit below 3:1 on white, so the legend carries the identity.
FAMILY_COLORS = {
    "plain": "#3d3d3a",         # neutral reference
    "hfn": "#257de0",           # blue (cool)
    "sfn": "#00b894",           # aqua (cool)
    "nfn": "#6a4ce2",           # violet (cool)
    "reverse_hfn": "#ec4647",   # red (warm)
    "reverse_sfn": "#f2a600",   # yellow (warm)
    "reverse_nfn": "#f47230",   # orange (warm)
}
# Protocol B runs with a reverse SFT margin are reverse-margin models too: warm, by pretraining head.
SFT_REVERSE_COLORS = {
    "plain": "#8c4a1f",         # brown (warm neutral)
    "hfn": "#ec4647",
    "sfn": "#f2a600",
    "nfn": "#f47230",
}
OTHER_COLOR = "#8a8986"
FAMILY_LABELS = {"plain": "Baseline", "hfn": "HFN", "sfn": "SFN", "nfn": "NFN", "reverse_hfn": "Reverse HFN",
                 "reverse_sfn": "Reverse SFN", "reverse_nfn": "Reverse NFN"}
FAMILY_ORDER = ["plain", "hfn", "reverse_hfn", "sfn", "reverse_sfn", "nfn", "reverse_nfn"]
STAGE_ORDER = {"sft": 0, "pre": 1, "other": 2}
# Secondary encoding of the margin d: (line style, marker).
D_STYLES = {0.0: ((0, (1.2, 1.4)), "s"), 0.02: ("-", "o"), 0.05: ((0, (4.0, 1.6)), "^")}
TEMPERATURE = 0.6        # math_passk.yaml
SETTING_KEYS = ("num_samples", "temperature", "top_p", "seed", "backend", "vllm_version")
CORRECT = "<correct>"


# --------------------------------------------------------------------------------------------
# Run names
# --------------------------------------------------------------------------------------------

# ladder/configs/head.sh HEAD_TAG: _<head>[_rev]_d<D>[_s<scale>][_t<sfn weight>]
_HEAD_TAG = (r"_(?P<head>hfn|sfn|nfn)(?P<rev>_rev)?_d(?P<d>\d+(?:\.\d+)?)"
             r"(?P<head_extra>(?:_s[\d.]+)?(?:_t[\d.eE+-]+)?)")
# ladder/train.sh run name <CONFIG>_<OPT>_lr<LR><HEAD_TAG>, then ladder/sft/common.sh SFT_NAME
# <pretraining run>_<PRETRAIN_TAG>_sft_<SFT_TAG>[_B[_rev]_d<SFT_MARGIN_D>][_<SFT_OPT>]
_RUN_NAME = re.compile(r"(?P<pretrain>.+?_lr\d[\d.]*(?:e[+-]?\d+)?)(?:" + _HEAD_TAG + r")?"
                       r"(?:_(?P<start>[A-Za-z0-9]+)_sft_(?P<sft>.+))?")
LABEL_FIELDS = ("pretrain", "head_extra", "start", "sft_data", "sft_loss", "sft_opt")


@dataclass
class RunInfo:
    name: str
    family: str             # plain | hfn | sfn | nfn | reverse_<head> | other (name not in the ladder format)
    d: Optional[float]      # pretraining token margin; None for the plain head and unparsed names
    stage: str              # sft | pre (the pretraining run itself: a pre-SFT reference) | other
    fields: Dict[str, str] = field(default_factory=dict)   # LABEL_FIELDS that the name has
    sft_margin: Optional[str] = None   # protocol B: forward | reverse (the SFT margin's sign); None without one


def sft_optimizers() -> List[str]:
    """SFT_OPT values that common.sh appends to the SFT run name (every ladder/configs/opt/ but the default muon)."""
    names = [os.path.basename(p)[:-3] for p in glob.glob(os.path.join(REPO, "ladder", "configs", "opt", "*.sh"))]
    return sorted(n for n in names if n != "muon") or ["adamw"]


def parse_run_name(name: str, sft_opts: Optional[Sequence[str]] = None) -> RunInfo:
    m = _RUN_NAME.fullmatch(name)
    if m is None:
        return RunInfo(name, "other", None, "other")
    fields = {"pretrain": m["pretrain"]}
    if m["head_extra"]:
        fields["head_extra"] = m["head_extra"].strip("_").replace("_", " ")
    if m["head"]:
        family, d = ("reverse_" if m["rev"] else "") + m["head"], float(m["d"])
    else:
        family, d = "plain", None
    if m["sft"] is None:
        return RunInfo(name, family, d, "pre", fields)
    opts = "|".join(re.escape(o) for o in (sft_optimizers() if sft_opts is None else sft_opts))
    s = re.fullmatch(r"(?P<tag>.+?)(?P<b>_B(?P<brev>_rev)?_d(?P<bd>\d+(?:\.\d+)?))?"
                     + (rf"(?:_(?P<opt>{opts}))?" if opts else ""), m["sft"])
    fields["start"] = m["start"]
    fields["sft_data"] = s["tag"]
    if s["b"]:
        fields["sft_loss"] = f"SFT margin{' rev' if s['brev'] else ''} $d$={float(s['bd']):g}"
    if opts and s["opt"]:
        fields["sft_opt"] = f"SFT {s['opt']}"
    sft_margin = ("reverse" if s["brev"] else "forward") if s["b"] else None
    return RunInfo(name, family, d, "sft", fields, sft_margin)


def run_sort_key(info: RunInfo):
    order = FAMILY_ORDER.index(info.family) if info.family in FAMILY_ORDER else len(FAMILY_ORDER)
    return (STAGE_ORDER[info.stage], info.fields.get("pretrain", ""), order, -1.0 if info.d is None else info.d,
            info.name)


def run_labels(infos: Sequence[RunInfo], overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Family (and d) plus every name part whose value differs between the runs that have it."""
    varying = [f for f in LABEL_FIELDS if len({i.fields[f] for i in infos if f in i.fields}) > 1]
    labels = {}
    for info in infos:
        if info.family == "other":
            labels[info.name] = info.name
            continue
        core = FAMILY_LABELS.get(info.family, info.family)
        if info.d is not None:
            core += f" ($d$={info.d:g})"
        parts = [info.fields[f] for f in varying if f in info.fields]
        if info.stage == "pre":
            parts.append("pre-SFT")
        labels[info.name] = core + (", " + ", ".join(parts) if parts else "")
    labels.update(overrides or {})
    return labels


def _tint(color: str, amount: float) -> str:
    """Mix a #rrggbb color with white."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def run_color(info: RunInfo) -> str:
    """Head-family color; a reverse SFT margin (protocol B) makes the run warm, by its pretraining head."""
    if info.sft_margin == "reverse" and not info.family.startswith("reverse_"):
        return SFT_REVERSE_COLORS.get(info.family, OTHER_COLOR)
    return FAMILY_COLORS.get(info.family, OTHER_COLOR)


def is_reverse(info: RunInfo) -> bool:
    """A reverse margin, in pretraining or (protocol B) in SFT: the warm colors."""
    return info.family.startswith("reverse_") or info.sft_margin == "reverse"


def partner_key(info: RunInfo):
    """Runs with the same key share a legend column: a head and its reverse (or SFT-reverse) partner."""
    return info.family.replace("reverse_", ""), info.d


def run_styles(infos: Sequence[RunInfo], labels: Dict[str, str]) -> Dict[str, Dict]:
    """Color by family (run_color), line style + marker by d, hollow markers for pre-SFT; look-alikes get lighter
    tints."""
    seen: Counter = Counter()
    styles = {}
    for info in infos:
        color = run_color(info)
        key = (color, info.d, info.stage)
        j = seen[key]
        seen[key] += 1
        if j:
            color = _tint(color, min(0.3 + 0.2 * (j - 1), 0.7))
        linestyle, marker = D_STYLES.get(info.d, ("-", "D")) if info.d is not None else ("-", "o")
        lw = (1.7 if info.family == "plain" else 1.3) * (0.8 if info.stage == "pre" else 1.0)
        styles[info.name] = {"color": color, "linestyle": linestyle, "marker": marker, "lw": lw,
                             "hollow": info.stage == "pre", "label": labels[info.name]}
    return styles


# --------------------------------------------------------------------------------------------
# Eval results
# --------------------------------------------------------------------------------------------

# iter_<N>, <tag>_iter<N>, plus the suffix eval.sh adds for TASKS / NUM_SAMPLES / MAX_PROBLEMS / TEMPERATURE
_EVAL_DIR = re.compile(r"(?:(?P<tag>.+?)_)?iter_?(?P<iter>\d+)(?P<suffix>_.*)?")


def discover_runs(eval_root: str) -> List[str]:
    """Run directories under eval_root that hold at least one <name>/summary.json."""
    return sorted({os.path.basename(os.path.dirname(os.path.dirname(p)))
                   for p in glob.glob(os.path.join(eval_root, "*", "*", "summary.json"))})


def select_runs(names: Sequence[str], patterns: Sequence[str]) -> List[str]:
    names = sorted(set(names))
    chosen = set()
    for pattern in patterns:
        hits = [n for n in names if n == pattern or fnmatch.fnmatchcase(n, pattern)]
        if not hits:
            print(f"warning: --runs {pattern!r} matches no run with eval results", file=sys.stderr)
        chosen.update(hits)
    return sorted(chosen)


def _eval_entries(run_dir: str) -> List[Dict]:
    entries = []
    for sub in sorted(os.listdir(run_dir)):
        summary_path = os.path.join(run_dir, sub, "summary.json")
        if not os.path.isfile(summary_path):
            continue
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        m = _EVAL_DIR.fullmatch(re.sub(r"_T\d+(\.\d+)?$", "", sub))     # the temperature is read from the summary
        entries.append({"dir": os.path.join(run_dir, sub), "summary": summary,
                        "iteration": int(m["iter"]) if m else None, "suffix": (m["suffix"] or "") if m else "",
                        "temperature": float(summary.get("temperature", TEMPERATURE)),
                        "full": int(summary.get("max_problems") or 0) == 0,
                        "mtime": os.path.getmtime(summary_path)})
    return entries


def load_run(run_dir: str, iteration: str = "latest",
             temperature: float = TEMPERATURE) -> Optional[Tuple[Optional[int], Dict[str, Dict]]]:
    """(iteration, task -> {passk: {k: v}, greedy, num_problems, num_samples, dir, settings}) or None.

    Full evals sampled at ``temperature`` only. ``latest``: the largest iteration with a full eval in its own directory (no suffix), else with
    any full eval. A suffixed full eval of the same iteration (eval.sh TASKS=...) replaces a task when it has at least
    as many samples; later evaluations win.
    """
    full = [e for e in _eval_entries(run_dir) if e["full"] and e["temperature"] == temperature]
    if not full:
        return None
    if iteration == "latest":
        pool = [e for e in full if not e["suffix"]] or full
        it = max(pool, key=lambda e: (-1 if e["iteration"] is None else e["iteration"], e["mtime"]))["iteration"]
    else:
        it = int(iteration)
    chosen = sorted((e for e in full if e["iteration"] == it), key=lambda e: (e["suffix"] != "", e["mtime"]))
    if not chosen:
        return None
    tasks: Dict[str, Dict] = {}
    for e in chosen:
        summary = e["summary"]
        metrics = summary.get("metrics", {})
        settings = {k: summary.get(k) for k in SETTING_KEYS}
        found: Dict[str, Dict[int, float]] = {}
        for key, value in metrics.items():
            m = re.fullmatch(r"([A-Za-z0-9_]+)/pass@(\d+)", key)
            if m:
                found.setdefault(m.group(1), {})[int(m.group(2))] = float(value)
        for task, passk in found.items():
            num_samples = int(summary.get("num_samples") or max(passk))
            prev = tasks.get(task)
            if prev is not None and num_samples < prev["num_samples"]:
                continue
            tasks[task] = {"passk": passk, "greedy": metrics.get(f"{task}/greedy_acc"),
                           "num_problems": int(metrics.get(f"{task}/num_problems", 0)), "num_samples": num_samples,
                           "dir": e["dir"], "settings": settings}
    return it, tasks


def _canon_number(text: str) -> Optional[str]:
    try:
        return str(Fraction(text.strip()))
    except (ValueError, ZeroDivisionError):
        return None


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def answer_key(grader: str, row: Dict) -> Optional[str]:
    """CORRECT, a normalized wrong answer, or None (no vote: not finished or nothing boxed)."""
    if row.get("correct"):
        return CORRECT
    answer = row.get("extracted")
    if not (row.get("finished") and row.get("boxed")) or answer is None:
        return None
    answer = str(answer)
    if grader == "gsm8k":   # extracted = the boxed text; the grader compares its last number
        nums = _NUMBER.findall(answer.replace(",", ""))
        value = _canon_number(nums[-1]) if nums else None
    else:                   # math: Minerva-normalized; countdown: the boxed expression
        value = _canon_number(answer.replace(",", ""))
    return f"num:{value}" if value is not None else "box:" + "".join(answer.split())


def read_samples(jsonl: str, grader: str) -> Dict[int, List[Tuple[bool, Optional[str]]]]:
    """problem index -> [(correct, answer key)] of the sampled completions in sample order (greedy rows skipped)."""
    rows: Dict[int, List[Tuple[int, bool, Optional[str]]]] = {}
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r["sample"]) < 0:
                continue
            rows.setdefault(int(r["index"]), []).append((int(r["sample"]), bool(r["correct"]), answer_key(grader, r)))
    if not rows:
        raise ValueError(f"{jsonl}: no sampled completions")
    sizes = Counter(len(v) for v in rows.values())
    if len(sizes) != 1:
        raise ValueError(f"{jsonl}: problems have different sample counts {dict(sizes)}")
    return {i: [(c, k) for _, c, k in sorted(v)] for i, v in sorted(rows.items())}


def num_samples_of(samples: Dict[int, List]) -> int:
    return len(next(iter(samples.values())))


def per_problem_passk(samples: Dict[int, List], ks: Sequence[int]) -> np.ndarray:
    """[problems, len(ks)] unbiased pass@k per problem, problems in index order."""
    n = num_samples_of(samples)
    return np.array([[pass_at_k(n, sum(c for c, _ in s), k) for k in ks] for _, s in sorted(samples.items())])


def _vote(keys: Sequence[Optional[str]]) -> float:
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return 0.0
    top = max(counts.values())
    tied = [k for k, c in counts.items() if c == top]
    return 1.0 / len(tied) if CORRECT in tied else 0.0


def maj_at_k(keys: Sequence[Optional[str]], ks: Sequence[int], draws: int, rng: random.Random) -> List[float]:
    """Expected majority-vote accuracy of k samples drawn without replacement (k = n: all of them)."""
    n = len(keys)
    out = []
    for k in ks:
        if k >= n:
            out.append(_vote(keys))
        elif k == 1:
            out.append(sum(key == CORRECT for key in keys) / n)
        else:
            out.append(sum(_vote([keys[i] for i in rng.sample(range(n), k)]) for _ in range(draws)) / draws)
    return out


def per_problem_maj(samples: Dict[int, List], ks: Sequence[int], draws: int, seed: int, task: str) -> np.ndarray:
    """[problems, len(ks)] maj@k per problem; the subsets depend only on (seed, task, problem), so they are the
    same for every run."""
    return np.array([maj_at_k([key for _, key in s], ks, draws, random.Random(f"{seed}:{task}:{index}"))
                     for index, s in sorted(samples.items())])


def bootstrap_draws(per_problem: np.ndarray, iters: int, seed: int = 0) -> np.ndarray:
    """[iters, columns] bootstrap means over problems. The indices depend only on (seed, #problems): every run of a
    task is resampled with the same problems, so differences between runs are paired."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, per_problem.shape[0], size=(iters, per_problem.shape[0]))
    return per_problem[idx].mean(axis=1)


# --------------------------------------------------------------------------------------------
# Plot style
# --------------------------------------------------------------------------------------------


def setup_style(font_path: Optional[str]) -> str:
    import matplotlib
    from matplotlib import font_manager

    if font_path:
        font_manager.fontManager.addfont(font_path)
    chosen = None
    for family in ("Times New Roman", "Times", "TeX Gyre Termes", "Nimbus Roman", "Nimbus Roman No9 L",
                   "Liberation Serif", "STIXGeneral"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            chosen = family
            break
        except ValueError:
            continue
    if chosen != "Times New Roman":
        warnings.warn(f"Times New Roman not found; using {chosen or 'the default serif'}. "
                      "Pass --font-path /path/to/Times New Roman.ttf to use it.")
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": [chosen or "DejaVu Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",               # Times-compatible math
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#3d3d3a",
        "axes.labelcolor": "#0b0b0b",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.color": "#3d3d3a",
        "ytick.color": "#3d3d3a",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,                       # embed TrueType (editable, accepted by publishers)
        "ps.fonttype": 42,
    })
    return chosen or "default serif"


def legend_row_major(handles, labels, ncol):
    """Reorder so the legend (filled column by column) reads in order left to right, row by row."""
    from matplotlib.lines import Line2D

    nrows = int(np.ceil(len(handles) / ncol))
    pad = nrows * ncol - len(handles)
    handles = list(handles) + [Line2D([], [], alpha=0)] * pad
    labels = list(labels) + [""] * pad
    order = [r * ncol + c for c in range(ncol) for r in range(nrows)]
    return [handles[i] for i in order], [labels[i] for i in order]


def legend_grouped(handles, labels, reverse, keys, max_cols):
    """(handles, labels, ncol) for fig.legend: the no-margin / forward-margin runs (cool colors) on the first row,
    the reverse-margin runs (warm colors) on the second, each under the run with the same partner key when there is
    one. When either group needs more than max_cols columns, one sequence in the given order."""
    from matplotlib.lines import Line2D

    cool = [(h, l, k) for h, l, r, k in zip(handles, labels, reverse, keys) if not r]
    warm = [(h, l, k) for h, l, r, k in zip(handles, labels, reverse, keys) if r]
    if not cool or not warm or max(len(cool), len(warm)) > max_cols:
        ncol = max(1, min(len(handles), max_cols))
        h, l = legend_row_major(handles, labels, ncol)
        return h, l, ncol
    ncol = max(len(cool), len(warm))
    blank = (Line2D([], [], alpha=0), "")
    first = [(h, l) for h, l, _ in cool] + [blank] * (ncol - len(cool))
    second: List = [None] * ncol
    rest = []
    for h, l, k in warm:
        cols = [i for i, (_, _, ck) in enumerate(cool) if ck == k and second[i] is None]
        if cols:
            second[cols[0]] = (h, l)
        else:
            rest.append((h, l))
    for entry in rest:
        second[second.index(None)] = entry
    second = [e if e is not None else blank for e in second]
    entries = first + second
    h, l = legend_row_major([e[0] for e in entries], [e[1] for e in entries], ncol)
    return h, l, ncol


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval-root", default=os.environ.get("EVAL_ROOT", DEFAULT_EVAL_ROOT),
                   help="eval.sh's EVAL_ROOT (default $EVAL_ROOT, else <Megatron-LM>/logs/sft_evals).")
    p.add_argument("--runs", nargs="+", default=["*_sft_*"],
                   help="run names or shell patterns (default '*_sft_*': every SFT run).")
    p.add_argument("--iter", default="latest", help="SFT checkpoint: latest (per run) or an iteration number.")
    p.add_argument("--temperature", type=float, default=TEMPERATURE,
                   help="plot the evals sampled at this temperature (default 0.6; 1: eval.sh TEMPERATURE=1).")
    p.add_argument("--tasks", nargs="+", default=["gsm8k", "math500", "amc23"],
                   help="panels, in order; add countdown to include it (also in the average).")
    p.add_argument("--average-exclude", nargs="*", default=["amc23"],
                   help="tasks plotted as panels but left out of the Average panel (default amc23, 40 problems; "
                        "the flag with no task averages every plotted task).")
    p.add_argument("--no-average", action="store_true", help="omit the macro-average panel.")
    p.add_argument("--max-k", default="common",
                   help="largest k: 'common' (the largest k every run has), 'all', or a number.")
    p.add_argument("--delta", action="store_true",
                   help="add a row with the difference to --ref in percentage points (paired CI with --ci).")
    p.add_argument("--ref", default=None,
                   help="reference run of --delta: a run name or a pattern matching one run (default: the "
                        "plain-head SFT run, when there is exactly one).")
    p.add_argument("--ci", action="store_true", help="95%% bootstrap bands over problems (reads <task>.jsonl).")
    p.add_argument("--ci-iters", type=int, default=1000)
    p.add_argument("--maj", action="store_true", help="add maj@k rows (majority vote over k samples).")
    p.add_argument("--maj-draws", type=int, default=100, help="Monte Carlo subsets per problem and k for maj@k.")
    p.add_argument("--seed", type=int, default=0, help="seed of the maj@k subsets and the bootstrap.")
    p.add_argument("--label", action="append", default=[], metavar="RUN=TEXT", help="legend label of a run.")
    p.add_argument("--ncols", type=int, default=0,
                   help="panels per row (default: one row up to 4 panels; always one row with --delta / --maj).")
    p.add_argument("--panel-width", type=float, default=1.9, help="inches per panel.")
    p.add_argument("--panel-height", type=float, default=1.9, help="inches per panel row.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--font-path", default=None, help="a Times New Roman .ttf to register.")
    p.add_argument("--out", default=None, help="output path without extension.")
    args = p.parse_args(argv)
    if args.iter != "latest" and not args.iter.isdigit():
        p.error(f"--iter: 'latest' or an iteration number, not {args.iter!r}")
    for item in args.label:
        if "=" not in item:
            p.error(f"--label {item!r}: use RUN=TEXT")
    return args


def resolve_ref(ref: Optional[str], runs: Sequence[str], infos: Dict[str, RunInfo]) -> str:
    if ref:
        hits = [n for n in runs if n == ref] or [n for n in runs if fnmatch.fnmatchcase(n, ref)]
        if len(hits) != 1:
            sys.exit(f"--ref {ref!r} must name one plotted run; it matches {hits or 'none'} (runs: {list(runs)})")
        return hits[0]
    plain = [n for n in runs if infos[n].family == "plain" and infos[n].stage == "sft"]
    if len(plain) != 1:
        sys.exit(f"--delta: pass --ref; the plotted plain-head SFT runs are {plain or 'none'}")
    return plain[0]


def main(argv=None) -> str:
    args = parse_args(argv)
    eval_root = os.path.abspath(args.eval_root)
    names = select_runs(discover_runs(eval_root), args.runs)
    if not names:
        sys.exit(f"no eval results for --runs {args.runs} under {eval_root} (<run>/<name>/summary.json, "
                 "written by ladder/sft/eval.sh)")
    sft_opts = sft_optimizers()
    infos = {n: parse_run_name(n, sft_opts) for n in names}
    data: Dict[str, Dict[str, Dict]] = {}
    iterations: Dict[str, Optional[int]] = {}
    for name in names:
        loaded = load_run(os.path.join(eval_root, name), "latest" if infos[name].stage == "pre" else args.iter,
                          args.temperature)
        if loaded is None:
            print(f"warning: {name}: no full eval at T={args.temperature:g}" + ("" if args.iter == "latest" else f" of iteration {args.iter}"),
                  file=sys.stderr)
            continue
        iterations[name], data[name] = loaded
    if not data:
        sys.exit("nothing to plot")
    runs = sorted(data, key=lambda n: run_sort_key(infos[n]))
    overrides = dict(item.split("=", 1) for item in args.label)
    unknown = sorted(set(overrides) - set(runs))
    if unknown:
        print(f"warning: --label for runs that are not plotted: {unknown}", file=sys.stderr)
    labels = run_labels([infos[n] for n in runs], overrides)
    styles = run_styles([infos[n] for n in runs], labels)
    ref = resolve_ref(args.ref, runs, infos) if args.delta else None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

    font = setup_style(args.font_path)
    print(f"font: {font}; eval root: {eval_root}")
    for name in runs:
        it = iterations[name]
        print(f"  {labels[name]:44s} {name} @ {'?' if it is None else it}" + ("  [ref]" if name == ref else ""))
        for task in args.tasks:
            rec = data[name].get(task)
            print(f"      {task:10s} " + (os.path.relpath(rec["dir"], eval_root) if rec else "MISSING"))
    for task in args.tasks:
        settings = {n: data[n][task]["settings"] for n in runs if task in data[n]}
        distinct = {json.dumps(s, sort_keys=True) for s in settings.values()}
        if len(distinct) > 1:
            print(f"note: {task}: eval settings differ between runs:")
            for n, s in settings.items():
                print(f"      {n}: {s}")

    # Largest k to plot.
    if args.max_k == "all":
        max_k = None
    elif args.max_k == "common":
        maxima = [max(rec["passk"]) for n in runs for t, rec in data[n].items() if t in args.tasks]
        max_k = min(maxima) if maxima else None
        if maxima and min(maxima) != max(maxima):
            print(f"note: runs have pass@k up to {sorted(set(maxima))}; plotting k <= {max_k} "
                  "(--max-k all to plot everything)")
    else:
        max_k = int(args.max_k)

    metric_rows = ["passk"] + (["maj"] if args.maj else [])
    avg_excluded = [t for t in args.tasks if t in set(args.average_exclude)]
    avg_tasks = [t for t in args.tasks if t not in avg_excluded]
    if not avg_tasks and not args.no_average:
        print("note: --average-exclude leaves no task to average; omitting the Average panel")
    avg_label = "Average" + (f" (w/o {', '.join(TASK_TITLES.get(t, t) for t in avg_excluded)})"
                             if avg_excluded else "")
    avg_csv = "average" + "".join(f"_wo_{t}" for t in avg_excluded)

    samples_cache: Dict[str, Optional[Dict[int, List]]] = {}
    maj_cache: Dict[Tuple[str, str], Optional[Tuple[List[int], np.ndarray]]] = {}

    def samples(name: str, task: str) -> Optional[Dict[int, List]]:
        rec = data[name].get(task)
        if rec is None:
            return None
        path = os.path.join(rec["dir"], f"{task}.jsonl")
        if path not in samples_cache:
            if os.path.isfile(path):
                samples_cache[path] = read_samples(path, TASK_GRADER.get(task, "math"))
            else:
                print(f"warning: no {path}; no CI / maj@k for {name} {task}", file=sys.stderr)
                samples_cache[path] = None
        return samples_cache[path]

    def maj_matrix(name: str, task: str) -> Optional[Tuple[List[int], np.ndarray]]:
        if (name, task) not in maj_cache:
            s = samples(name, task)
            if s is None:
                maj_cache[(name, task)] = None
            else:
                print(f"maj@k: {name} {task} ({len(s)} problems)", flush=True)
                ks = pass_k_values(num_samples_of(s))
                maj_cache[(name, task)] = (ks, per_problem_maj(s, ks, args.maj_draws, args.seed, task))
        return maj_cache[(name, task)]

    def curve(metric: str, name: str, task: str) -> Optional[Dict[int, float]]:
        """k -> pass@k (eval summary) or maj@k (from the samples)."""
        if metric == "passk":
            rec = data[name].get(task)
            return None if rec is None else rec["passk"]
        m = maj_matrix(name, task)
        return None if m is None else {k: float(m[1][:, j].mean()) for j, k in enumerate(m[0])}

    def ks_of(values: Dict[int, float]) -> List[int]:
        return [k for k in sorted(values) if max_k is None or k <= max_k]

    def per_problem_matrix(metric: str, name: str, task: str, ks: List[int]) -> Optional[np.ndarray]:
        if metric == "passk":
            s = samples(name, task)
            return None if s is None else per_problem_passk(s, ks)
        m = maj_matrix(name, task)
        return None if m is None else m[1][:, [m[0].index(k) for k in ks]]

    draws: Dict[Tuple[str, str, str], Tuple[List[int], np.ndarray]] = {}
    if args.ci:
        for metric in metric_rows:
            for name in runs:
                for task in args.tasks:
                    values = curve(metric, name, task)
                    if values is None:
                        continue
                    ks = ks_of(values)
                    matrix = per_problem_matrix(metric, name, task, ks)
                    if matrix is not None:
                        draws[(metric, name, task)] = (ks, bootstrap_draws(matrix, args.ci_iters, seed=args.seed))

    def series(name: str, task: str, metric: str):
        """(ks, values [n_k], bootstrap draws [iters, n_k] or None), in [0, 1]."""
        if task != "__average__":
            values = curve(metric, name, task)
            if values is None:
                return None
            ks = ks_of(values)
            d = draws[(metric, name, task)][1] if (metric, name, task) in draws else None
            return ks, np.array([values[k] for k in ks]), d
        curves = [curve(metric, name, t) for t in avg_tasks]
        if any(c is None for c in curves):
            return None
        ks = sorted(set.intersection(*(set(ks_of(c)) for c in curves)))
        vals = np.mean([[c[k] for k in ks] for c in curves], axis=0)
        d = None
        if all((metric, name, t) in draws for t in avg_tasks):
            d = np.mean([draws[(metric, name, t)][1][:, [draws[(metric, name, t)][0].index(k) for k in ks]]
                         for t in avg_tasks], axis=0)
        return ks, vals, d

    def delta_series(name: str, task: str, metric: str):
        """name minus ref, on the k both have; paired draws when both have them."""
        a, b = series(name, task, metric), series(ref, task, metric)
        if a is None or b is None:
            return None
        ks = [k for k in a[0] if k in b[0]]
        ia, ib = [a[0].index(k) for k in ks], [b[0].index(k) for k in ks]
        vals = a[1][ia] - b[1][ib]
        d = a[2][:, ia] - b[2][:, ib] if a[2] is not None and b[2] is not None else None
        return ks, vals, d

    # Rows: pass@k [, its difference to ref] [, maj@k [, its difference to ref]].
    row_specs = [(m, is_delta) for m in metric_rows for is_delta in ((False, True) if args.delta else (False,))]
    panels = list(args.tasks) + ([] if args.no_average or not avg_tasks else ["__average__"])
    multi_row = len(row_specs) > 1
    if multi_row:
        ncols, nrows = len(panels), len(row_specs)
        heights = [0.8 if is_delta else 1.0 for _, is_delta in row_specs]
    else:
        ncols = args.ncols or (len(panels) if len(panels) <= 4 else int(np.ceil(len(panels) / 2)))
        nrows = int(np.ceil(len(panels) / ncols))
        heights = [1.0] * nrows
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(args.panel_width * ncols, args.panel_height * sum(heights)),
                             gridspec_kw={"height_ratios": heights})
    rows_csv = []
    table: Dict[Tuple[str, str, str, bool], Tuple[List[int], np.ndarray]] = {}

    def style_x(ax, ks, show_label: bool):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(ks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(k) for k in ks])
        if ks:
            ax.set_xlim(ks[0] / 1.15, ks[-1] * 1.15)
        if show_label:
            ax.set_xlabel("$k$", labelpad=1)
        ax.tick_params(axis="both", which="major", pad=2)

    def task_title(task: str) -> str:
        if task == "__average__":
            return avg_label
        n = next((data[r][task]["num_problems"] for r in runs if task in data[r]), 0)
        return TASK_TITLES.get(task, task) + (f" ($n$={n})" if n else "")

    def plot_line(ax, name, ks, vals, d, scale=100.0):
        st = styles[name]
        if d is not None:
            lo, hi = np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)
            ax.fill_between(ks, lo * scale, hi * scale, color=st["color"], alpha=0.12, lw=0, zorder=1)
        else:
            lo = hi = None
        ax.plot(ks, vals * scale, color=st["color"], linestyle=st["linestyle"], lw=st["lw"], marker=st["marker"],
                markersize=3.6, markeredgecolor=st["color"] if st["hollow"] else "white",
                markerfacecolor="white" if st["hollow"] else st["color"], markeredgewidth=0.8 if st["hollow"] else 0.5,
                label=st["label"], zorder=3 if name == ref else 2, clip_on=False)
        return lo, hi

    metric_tex = {"passk": "pass@$k$", "maj": "maj@$k$"}
    metric_csv = {"passk": "pass_at_k", "maj": "maj_at_k"}
    ref_style = styles[ref] if ref else None
    for r, (metric, is_delta) in enumerate(row_specs):
        for i, task in enumerate(panels):
            ax = axes[r][i] if multi_row else axes[i // ncols][i % ncols]
            if is_delta:
                ax.axhline(0, color=ref_style["color"], lw=ref_style["lw"], zorder=2)
            ks_panel = set()
            for name in runs:
                if is_delta and name == ref:
                    continue
                s = delta_series(name, task, metric) if is_delta else series(name, task, metric)
                if s is None:
                    continue
                ks, vals, d = s
                ks_panel.update(ks)
                lo, hi = plot_line(ax, name, ks, vals, d)
                table[(metric, name, task, is_delta)] = (ks, vals)
                csv_metric = metric_csv[metric] + ("_delta_vs_ref" if is_delta else "")
                for j, k in enumerate(ks):
                    rows_csv.append({"run": name, "label": labels[name], "iteration": iterations[name],
                                     "task": avg_csv if task == "__average__" else task, "metric": csv_metric,
                                     "k": k, "value": vals[j], "ci_low": "" if lo is None else lo[j],
                                     "ci_high": "" if hi is None else hi[j], "ref": ref if is_delta else ""})
            if r == 0:
                ax.set_title(task_title(task), pad=4)
            style_x(ax, sorted(ks_panel), show_label=(r == len(row_specs) - 1) if multi_row else True)
            if is_delta:
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:+g}" if v else "0")
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(decimals=None))
                ax.set_ylim(bottom=0)
            if i % ncols == 0:
                if not is_delta:
                    ax.set_ylabel(metric_tex[metric])
                elif args.maj:
                    ax.set_ylabel(f"$\\Delta$ {metric_tex[metric]} (pp)\nvs. {ref_style['label']}")
                else:
                    ax.set_ylabel(f"$\\Delta$ vs. {ref_style['label']} (pp)")
    if not multi_row:
        for j in range(len(panels), nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)

    # Legend: every run once, in run order (a run without the first panel's task still gets its entry).
    by_label = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(label, handle)
    legend_runs = [n for n in runs if labels[n] in by_label]
    legend_labels = [labels[n] for n in legend_runs]
    handles = [by_label[label] for label in legend_labels]
    handles, legend_labels, legend_cols = legend_grouped(
        handles, legend_labels, [is_reverse(infos[n]) for n in legend_runs],
        [partner_key(infos[n]) for n in legend_runs], max_cols=4)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=legend_cols,
               frameon=False, handlelength=2.6, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.2)

    # Text summary: the first and last plotted k of each panel, in percent (differences in points).
    for metric, is_delta in row_specs:
        title = metric_tex[metric].replace("$", "") + (f" - {ref}" if is_delta else "")
        print(f"== {title} (%: first / last plotted k)")
        print(f"  {'':44s} " + " ".join(f"{(avg_csv if t == '__average__' else t):>18s}" for t in panels))
        for name in runs:
            cells = []
            for t in panels:
                entry = table.get((metric, name, t, is_delta))
                if entry is None:
                    cells.append(f"{'-':>18s}")
                    continue
                first, last = 100 * entry[1][0], 100 * entry[1][-1]
                cells.append(f"{first:+8.2f}/{last:+8.2f}" if is_delta else f"{first:8.2f}/{last:8.2f}")
            if any(c.strip() != "-" for c in cells):
                print(f"  {labels[name][:44]:44s} " + " ".join(cells))

    suffix = ("_maj" if args.maj else "") + ("_delta" if args.delta else "") + ("_ci" if args.ci else "")
    which = "latest" if args.iter == "latest" else f"iter{args.iter}"
    if args.temperature != TEMPERATURE:
        which += f"_T{args.temperature:g}"
    out = args.out or os.path.join(eval_root, "plots", f"passk_{which}{suffix}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=args.dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "label", "iteration", "task", "metric", "k", "value", "ci_low",
                                          "ci_high", "ref"])
        w.writeheader()
        w.writerows(rows_csv)
    print(f"wrote {out}.pdf, {out}.png, {out}.csv")
    return out


if __name__ == "__main__":
    main()
