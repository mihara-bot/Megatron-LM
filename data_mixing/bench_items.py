"""The items of the "bench" objective: lm-eval's 0-shot request for the right answer, on training-split documents.

    data_mixing/bench_items.sh          # the vLLM environment (lm-eval), offline from EVAL_DATA_DIR
    python data_mixing/bench_items.py --tasks hellaswag,arc_easy --per-task 1000 --data-dir DIR --out ITEMS.jsonl

For every task (groups expand to their tasks), up to --per-task documents of its training split, a fixed random
sample (--seed). lm-eval builds each document's requests as it does for evaluation (fewshot_context with 0 shots,
construct_requests); the item keeps the request of the gold answer: its context and continuation, which
data_mixing/bench_bpb.py scores. The other choices are kept too ("choices", "gold"), for later metrics.
The training split keeps the documents that choose a mixture apart from the ones ladder/eval/lm_eval.sh reports
(validation / test). Tasks without a training split (lambada_openai) and tasks that are not multiple choice are
skipped with a note.

Writes ITEMS.jsonl, one line per document: {"task", "doc", "context", "continuation", "gold", "choices"}, and
ITEMS.meta.json: lm-eval version, per task its dataset, split, documents and items, the skipped tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ladder", "eval"))
from check_datasets import task_objects  # noqa: E402


def gold_index(gold: Any, choices: Sequence[str]) -> int:
    """The right choice as lm-eval's process_results reads it (an index or the choice's text; with several right
    answers, the first); -1 when it is not one of the choices."""
    if isinstance(gold, (list, tuple)):
        gold = gold[0] if gold else None
    if isinstance(gold, str):
        return list(choices).index(gold) if gold in choices else -1
    if hasattr(gold, "__index__") and not isinstance(gold, bool):
        g = int(gold)
        return g if 0 <= g < len(choices) else -1
    return -1


def sample_docs(n_docs: int, per_task: int, seed: int, task: str) -> List[int]:
    """Sorted indices of up to per_task documents; the same for a task whatever other tasks are asked for."""
    if per_task <= 0 or per_task >= n_docs:
        return list(range(n_docs))
    return sorted(random.Random(f"{seed}:{task}").sample(range(n_docs), per_task))


def leaf_tasks(tm: Any, name: str) -> List[Any]:
    """The tasks of a task, group or tag: TaskManager.load (lm-eval >= 0.4.12) or the older nested loader."""
    if hasattr(tm, "load"):
        return list(tm.load([name])["tasks"].values())
    return list(task_objects(tm.load_task_or_group([name])))


def task_items(task: Any, name: str, per_task: int, seed: int) -> Dict[str, Any]:
    """{"items": [...], "info": {...}} of one lm-eval task, or {"skip": reason}."""
    if getattr(task, "OUTPUT_TYPE", None) != "multiple_choice":
        return {"skip": f"output type {getattr(task, 'OUTPUT_TYPE', None)}, not multiple_choice"}
    if not task.has_training_docs():
        return {"skip": "no training split"}
    docs = task.training_docs()
    picked = sample_docs(len(docs), per_task, seed, name)
    items, bad = [], 0
    for i in picked:
        doc = docs[i]
        ctx = task.fewshot_context(doc, 0)
        reqs = task.construct_requests(doc=doc, ctx=ctx, metadata=(name, i, 1))
        reqs = reqs if isinstance(reqs, list) else [reqs]
        choices = task.doc_to_choice(doc)
        gold = gold_index(task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc), choices)
        pairs = [list(r.arguments[:2]) for r in reqs[: len(choices)]]
        if gold < 0 or len(pairs) != len(choices):
            bad += 1
            continue
        items.append({"task": name, "doc": i, "context": pairs[gold][0], "continuation": pairs[gold][1],
                      "gold": gold, "choices": pairs})
    cfg = task.config
    dataset = cfg.dataset_path + (f"/{cfg.dataset_name}" if getattr(cfg, "dataset_name", None) else "")
    return {"items": items, "info": {"dataset": dataset, "split": cfg.training_split, "docs": len(docs),
                                     "items": len(items), "no_gold": bad}}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", required=True, help="comma-separated lm-eval tasks or groups")
    p.add_argument("--per-task", type=int, default=1000, help="documents per task (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="", help="EVAL_DATA_DIR: lm-eval reads the datasets from here")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = os.path.abspath(args.out)
    if args.data_dir:
        os.chdir(args.data_dir)   # load_dataset("<org>/<name>") takes the local directory at that relative path

    import lm_eval
    from lm_eval.tasks import TaskManager

    try:
        from importlib.metadata import version

        lm_eval_version = version("lm_eval")
    except Exception:  # noqa: BLE001
        lm_eval_version = "?"
    tm = TaskManager()
    items: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"lm_eval": lm_eval_version, "lm_eval_path": os.path.dirname(os.path.dirname(lm_eval.__file__)),
                            "per_task": args.per_task, "seed": args.seed, "num_fewshot": 0, "tasks": {}, "skipped": {}}
    for top in [t for t in args.tasks.split(",") if t]:
        for task in leaf_tasks(tm, top):
            name = task.config.task
            r = task_items(task, name, args.per_task, args.seed)
            if "skip" in r:
                meta["skipped"][name] = r["skip"]
                print(f"[skip] {name}: {r['skip']}", flush=True)
                continue
            items += r["items"]
            meta["tasks"][name] = r["info"]
            i = r["info"]
            print(f"[ ok ] {name}: {i['items']} items from {i['docs']} {i['split']} docs of {i['dataset']}"
                  + (f", {i['no_gold']} without a valid gold answer" if i["no_gold"] else ""), flush=True)
    if not items:
        raise SystemExit("no items")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for path, text in ((out, "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)),
                       (os.path.splitext(out)[0] + ".meta.json", json.dumps(meta, indent=1))):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    print(f"{len(items)} items from {len(meta['tasks'])} tasks -> {out}")


if __name__ == "__main__":
    main()
