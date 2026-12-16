"""Score canonical expressions, including the other target for the same ordered operands."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from ladder.rl.zero_countdown import GROUP_SIZE, SAMPLES
from ladder.sft.countdown.countdown_solver import canonical, leaves, parse, value
from ladder.sft.eval.math_grader import countdown_gold, grade_countdown


def solution(grade, doc):
    """The original grader can also accept a bare boxed target. Exclude those fallbacks."""
    if not grade["correct"] or not grade["boxed"] or grade["fallback"]:
        return None
    tree = parse(grade["extracted"])
    code = canonical(tree)
    if (
        code in doc["classes"]
        and sorted(leaves(tree)) == sorted(doc["nums"])
        and value(tree) == doc["target"]
    ):
        return code
    return None


def partners(docs):
    by_nums = defaultdict(list)
    for i, row in enumerate(docs):
        by_nums[tuple(row["nums"])].append(i)
    twins = {}
    for a, b in by_nums.values():
        if docs[a]["target"] == docs[b]["target"]:
            raise ValueError("Matched problems must have distinct targets")
        twins[a], twins[b] = b, a
    return twins


def solves_other(text, other):
    """Apply the identical boxed-expression rule to an answer under the alternate target."""
    gold = countdown_gold(other["nums"], other["target"])
    return solution(grade_countdown(text, gold), other) is not None


def valid_other(grade, doc, other):
    """A boxed, evaluable expression using exactly the inputs and hitting neither target."""
    expr = grade["extracted"]
    if not grade["boxed"] or grade["fallback"] or not expr or len(expr) > 200:
        return False
    if not re.fullmatch(r"[\d+\-*/().\s]+", expr):
        return False
    nums = sorted(doc["nums"])
    if sorted(map(int, re.findall(r"\d+", expr))) != nums:
        return False
    try:
        tree = parse(expr)
        return sorted(leaves(tree)) == nums and value(tree) not in (doc["target"], other["target"])
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return False


def signed_mix(hits, swapped, partial=0):
    """Probability that eight draws without replacement contain at least two reward values."""
    counts = (hits, swapped, partial, SAMPLES - hits - swapped - partial)
    uniform = sum(math.comb(n, GROUP_SIZE) for n in counts)
    return 1 - uniform / math.comb(SAMPLES, GROUP_SIZE)


@dataclass
class Draws:
    """One problem's sampled solutions in draw order. Greedy is scored separately."""

    solutions: tuple
    lengths: tuple
    metrics: dict

    def prefix(self, limit):
        """Keep whole answers only, up to a cumulative generated-token budget."""
        total = 0
        for i, n in enumerate(self.lengths):
            total += n
            if total > limit:
                return self.solutions[:i]
        return self.solutions


def statistics(solutions):
    if len(solutions) != SAMPLES:
        raise ValueError(f"Expected {SAMPLES} draws")
    counts = Counter(s for s in solutions if s is not None)
    hits = sum(counts.values())
    groups = math.comb(SAMPLES, GROUP_SIZE)
    pass8 = 1 - math.comb(SAMPLES - hits, GROUP_SIZE) / groups
    different = None
    if hits >= 2:
        # Two successes sampled without replacement, conditional on the problem.
        different = 1 - sum(n * (n - 1) for n in counts.values()) / (hits * (hits - 1))
    return dict(
        hits=hits,
        pass1=hits / SAMPLES,
        pass8=pass8,
        pass16=1 - math.comb(SAMPLES - hits, 16) / math.comb(SAMPLES, 16),
        pass64=int(hits > 0),
        mix8=pass8 - math.comb(hits, GROUP_SIZE) / groups,
        distinct64=len(counts),
        both64=int(len(counts) >= 2),
        eligible=int(hits >= 2),
        different_if_two_correct=different,
    )


def read_samples(path, docs, task, greedy):
    """Validate every sample index and gold, then discard raw text before loading the next run."""
    twins = partners(docs)
    golds = [countdown_gold(d["nums"], d["target"]) for d in docs]
    specs = [json.loads(g) for g in golds]
    groups = [{} for _ in docs]
    with path.open() as f:
        for row in map(json.loads, f):
            i, j = row["index"], row["sample"]
            if not 0 <= i < len(docs) or row["task"] != task or j in groups[i]:
                raise ValueError(f"Unexpected or duplicate sample {(i, j)} in {path}")
            if json.loads(row["gold"]) != specs[i]:
                raise ValueError(f"Wrong problem order at index {i} in {path}")
            grade = grade_countdown(row["text"], golds[i])
            code = solution(grade, docs[i])
            swapped = False
            if code is None and grade["boxed"] and not grade["fallback"]:
                swapped = solves_other(row["text"], docs[twins[i]])
            partial = code is None and not swapped and valid_other(grade, docs[i], docs[twins[i]])
            # Count the original four-number demonstration shape on three-input tasks.
            shape = re.sub(r"\d+", "N", grade["extracted"] or "").replace(" ", "")
            stats = row.get("token_stats", {})
            groups[i][j] = (
                code,
                swapped,
                grade["boxed"],
                row["finish_reason"] == "length",
                stats.get("n"),
                stats.get("nll"),
                partial,
                shape == "(N+N)*(N-N)",
            )

    draws = []
    for i, group in enumerate(groups):
        if set(group) != set(range(-int(greedy), SAMPLES)):
            raise ValueError(f"Incomplete or unexpected draws for problem {i} in {path}")
        sols, swapped, boxes, cuts, lengths, nll, partial, four = zip(
            *(group[j] for j in range(SAMPLES))
        )
        if None in lengths or None in nll:
            raise ValueError(f"Missing token statistics for problem {i} in {path}")
        metrics = statistics(sols)
        metrics.update(
            greedy=int(group[-1][0] is not None) if greedy else None,
            greedy_swap=int(group[-1][1]) if greedy else None,
            box=mean(boxes),
            cut=mean(cuts),
            tokens=sum(lengths),
            nll=sum(nll),
            swap_hits=sum(swapped),
            swap1=mean(swapped),
            net1=metrics["pass1"] - mean(swapped),
            signed_mix8=signed_mix(metrics["hits"], sum(swapped)),
            valid_mix8=signed_mix(metrics["hits"], sum(swapped), sum(partial)),
            valid1=(metrics["hits"] + sum(swapped) + sum(partial)) / SAMPLES,
            four_number_template=mean(four),
        )
        draws.append(Draws(sols, lengths, metrics))
    for i, draw in enumerate(draws):
        m = draw.metrics
        m["both_targets64"] = m["pass64"] * draws[twins[i]].metrics["pass64"]
    return draws


def target_control(arm, docs, draws, temperature):
    """Compare strict hits on the requested versus paired target with identical responses."""

    def total(key):
        return sum(draw.metrics[key] for draw in draws)

    return dict(
        arm=arm,
        T=temperature,
        draws=len(docs) * SAMPLES,
        hits=total("hits"),
        swapped=total("swap_hits"),
        net1_pp=100 * total("net1") / len(docs),
        solved=total("pass64"),
        greedy=total("greedy"),
        both_targets_pairs=total("both_targets64") // 2,
        both_classes=total("both64"),
        repeatable_double=sum(
            draw.metrics["eligible"] for doc, draw in zip(docs, draws) if doc["num_solutions"] == 2
        ),
        entropy=total("nll") / total("tokens"),
    )
