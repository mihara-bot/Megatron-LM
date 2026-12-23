"""Run lists of data_mixing/mix_sweep.sh: checks, the runs of each job, the runs that fork from a run.

    python data_mixing/mix_list.py check LIST                 # exit 1 with the problems
    python data_mixing/mix_list.py jobs LIST                  # the number of chains (default number of jobs)
    python data_mixing/mix_list.py lines LIST TASK TASKS      # 0-based line indices job TASK of TASKS trains, in order
    python data_mixing/mix_list.py forks LIST NAME            # names of the runs that fork from run NAME

A line: {"name", "groups": "m1" or {group: weight}, "lr", "seed"} and optionally
  "decay_groups"  the mixture from the decay start of the run's schedule on (data_mixing/phase_dataset.py); "m1"
                  too, so that the run reads its data the way its forks do
  "fork"          the name of an earlier run of the list that has "decay_groups": this run starts from that run's
                  checkpoint at the decay start, so it must have the same "groups", "lr" and "seed" (the parent's
                  first phase is its own) and its own "decay_groups"
A chain is a run with the runs that fork from it (forks of forks are refused). Jobs get whole chains, round robin,
and train a chain's runs in list order, so a fork starts after its parent, in the same job. Without forks every
line is a chain: job k trains lines k, k + TASKS, ... (mix_sweep.sh before forks). Stdlib only.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List


def read(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def problems(runs: List[Dict[str, Any]]) -> List[str]:
    out, seen = [], {}
    for i, r in enumerate(runs, 1):
        missing = {"name", "groups", "lr", "seed"} - set(r)
        if missing:
            out.append(f"line {i}: no {sorted(missing)}")
            continue
        if r["name"] in seen:
            out.append(f"line {i}: {r['name']} is also line {seen[r['name']]}")
        seen[r["name"]] = i
        if "v21_id" in r or r["name"].startswith("v21_"):
            if not r.get("v21_id") or not r.get("quotas") or "fork" in r or "decay_groups" in r:
                out.append(f"line {i}: v2.1 requires a prepared static plan")
        if "fork" not in r:
            continue
        parent = next((p for p in runs[: i - 1] if p.get("name") == r["fork"]), None)
        if parent is None:
            out.append(f"line {i}: forks from {r['fork']}, which is not an earlier line")
        elif "fork" in parent:
            out.append(f"line {i}: forks from {r['fork']}, itself a fork")
        elif "decay_groups" not in parent or "decay_groups" not in r:
            out.append(f"line {i}: a fork and its parent both need decay_groups")
        else:
            for k in ("groups", "lr", "seed"):
                if r[k] != parent[k]:
                    out.append(f"line {i}: {k} {r[k]!r} differs from its parent's {parent[k]!r}")
    return out


def chains(runs: List[Dict[str, Any]]) -> List[List[int]]:
    """Line indices (0-based) of every chain, in list order."""
    head = {r["name"]: i for i, r in enumerate(runs) if "fork" not in r}
    out: Dict[int, List[int]] = {}
    for i, r in enumerate(runs):
        out.setdefault(head[r["fork"]] if "fork" in r else i, []).append(i)
    return [out[k] for k in sorted(out)]


def lines(runs: List[Dict[str, Any]], task: int, tasks: int) -> List[int]:
    return [i for c in chains(runs)[task::tasks] for i in c]


def main(argv: List[str]) -> None:
    cmd, path, rest = argv[0], argv[1], argv[2:]
    runs = read(path)
    bad = problems(runs)
    if bad:
        raise SystemExit(f"{path}:\n  " + "\n  ".join(bad))
    if cmd == "jobs":
        print(len(chains(runs)))
    elif cmd == "lines":
        print(" ".join(map(str, lines(runs, int(rest[0]), int(rest[1])))))
    elif cmd == "forks":
        print(" ".join(r["name"] for r in runs if r.get("fork") == rest[0]))
    elif cmd != "check":
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
