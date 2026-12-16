"""Prepare and submit the Llama R2 decay-phase (anneal) experiments on Polaris.

Every arm forks from the TPP-50 duration experiment's A checkpoint at 22000 and trains through the end of its decay
at 27500 on two nodes with four GPUs each (data_mixing/anneal_plan.py describes the arms). A CPU job freezes the plan
and submits the arms, which do not depend on each other, followed by a CPU report that pairs every arm with the
duration A and, when the experiment has one, with its own rerun A2. --experiment selects:

  c11    code (c11-code) x2: A2, B, Burst, C-fresh, C-rep, on the duration experiment's validation sets
  c11x3  code x3: C-fresh only, compared with the duration A, on the same validation sets
  c06    c06-research (the whole cluster, 12% of tokens) x2: A2, B, C-fresh, C-rep, on the topic groups, the plan's
         own target and target_large and every other cluster's v1 validation set. After the arms, one GPU scores
         the 27500 checkpoints on the 12 small lm-eval tasks and with data_mixing/bench_bpb.py
         (data_mixing/r2_anneal_eval.sh)
  c06s2  c06 again on a second data order of the phase (anneal_plan.py --order-seed 2): A2 (A on that order), B,
         C-rep, with the benchmarks. Same validation sets as c06 (the plan rebuilds them with the same seed)
  c11s2  c11 on the second data order: A2 (A on that order), B, C-rep, on the duration experiment's validation sets
  c06gap  rotate C-rep within each 20-step window and across the full decay. Read the existing c06 plan and
          controls. Only the two shifted arms train and run benchmarks.
  c06gap2w / c06gap2h  repeat just the window / half-phase treatment on c06s2, respectively.
  c06sweep / c06sweep2  train the 100, 500 and 1000 step gap arms on c06 / c06s2. Include the
          original controls and the existing window and half-phase runs in the paired reports.
  c06late / c06late2  change only the second half of C-rep-half's extra blocks on each order.
  c11long / c11long2 / c01long / c05long  half-phase replay on code (two orders), QA and business.
  c06dose15 / c06dose2 / c06dose3  1.5x, 2x and 3x with successive gaps near 1/6 of decay.
  joint  code, QA and business together at 2x on the natural order: A2, B, C-rep, C-rep-half.

ANNEAL_QOS selects the training arms' QoS (default standard, e.g. polaris_idle); the CPU and evaluation jobs always
use standard QoS. ANNEAL_AFTER=JOB makes the arms wait for that job to succeed. ANNEAL_SERIAL=1 starts each arm after
the previous one succeeds instead (one 8-GPU job at a time; the first waits for ANNEAL_AFTER).
"""
import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from data_mixing import joint_plan, repeat_spacing
from data_mixing.bench_bpb import VERSION as BENCH_VERSION
from data_mixing.pilot_plan import TARGETS
from data_mixing.pilot_submit import public_validation, submit
from data_mixing.r2_tpp50 import BASE, DECAY, END
from data_mixing.r2_tpp50 import collect as collect_scores
from ladder.polaris_archive import PUBLIC_M1, map_path

REPO = Path(__file__).resolve().parents[1]
DURATION_PLAN = "r2_c11_tpp50_duration_v1"
# runs: run label -> plan arm. A2 reruns the duration experiment's A from the same checkpoint.
EXPERIMENTS = {
    "joint": dict(target="joint", factor=2, plan="r2_joint_anneal_v1",
                  sources=("c11", "c01long", "c05long"), contrasts=("C-rep", "B"),
                  runs={"A2": "A", "B": "B", "C-rep": "C-rep", repeat_spacing.HALF: repeat_spacing.HALF},
                  benchmarks=True),
    "c11": dict(target="c11-code", factor=2, plan="r2_c11_anneal_v1",
                runs={"A2": "A", "B": "B", "Burst": "Burst", "C-fresh": "C-fresh", "C-rep": "C-rep"}),
    "c11x3": dict(target="c11-code", factor=3, plan="r2_c11_anneal_x3_v1", runs={"C-fresh": "C-fresh"}),
    "c06": dict(target="c06-research", factor=2, plan=repeat_spacing.DOSE_PLAN,
                runs={"A2": "A", "B": "B", "C-fresh": "C-fresh", "C-rep": "C-rep"}, benchmarks=True),
    # A second data order: A2 is A on that order, the baseline of B and C-rep.
    "c06s2": dict(target="c06-research", factor=2, order_seed=2, plan="r2_c06_anneal_s2_v1",
                  runs={"A2": "A", "B": "B", "C-rep": "C-rep"}, benchmarks=True),
    "c11s2": dict(target="c11-code", factor=2, order_seed=2, plan="r2_c11_anneal_s2_v1",
                  runs={"A2": "A", "B": "B", "C-rep": "C-rep"}),
}
for _name, _controls, _arms in (
    ("c06gap", "c06", repeat_spacing.ARMS),
    ("c06gap2w", "c06s2", [repeat_spacing.WINDOW]),
    ("c06gap2h", "c06s2", [repeat_spacing.HALF]),
):
    EXPERIMENTS[_name] = dict(EXPERIMENTS[_controls], controls=_controls,
                              runs={arm: arm for arm in _arms})
for _suffix, _window, _half in (("", "c06gap", "c06gap"), ("2", "c06gap2w", "c06gap2h")):
    EXPERIMENTS["c06sweep" + _suffix] = dict(
        EXPERIMENTS[_window], anchors={repeat_spacing.WINDOW: _window, repeat_spacing.HALF: _half},
        runs={arm: arm for arm in repeat_spacing.GAPS})
    EXPERIMENTS["c06late" + _suffix] = dict(
        EXPERIMENTS[_half], anchors={repeat_spacing.HALF: _half},
        runs={repeat_spacing.LATE: repeat_spacing.LATE})

# The dated cohorts were produced outside this launcher. Only read their files.
for _name, _control, _target, _factor in (
    ("c01long", "r2_c01qa_20261214", "c01-qa", 2),
    ("c05long", "r2_c05biz_20261214", "c05-business", 2),
    ("c06dose15", "r2_c06x150_20261214", "c06-research", 1.5),
    ("c06dose3", "r2_c06x300_20261214", "c06-research", 3),
):
    _arm = repeat_spacing.HALF if _factor == 2 else repeat_spacing.DOSE
    EXPERIMENTS[_name] = dict(target=_target, factor=_factor, plan=_control, controls=_control,
                              runs={_arm: _arm}, benchmarks=True)
for _name, _control, _arm in (
    ("c11long", "c11", repeat_spacing.HALF),
    ("c11long2", "c11s2", repeat_spacing.HALF),
    ("c06dose2", "c06", repeat_spacing.DOSE),
):
    EXPERIMENTS[_name] = dict(EXPERIMENTS[_control], controls=_control, runs={_arm: _arm},
                              benchmarks=_name != "c11long")
COMMON = dict(start=DECAY, steps=END - DECAY, window=20, gbs=256, length=4096, train_iters=55000, seed=1234,
              cache_hash="007512f27f1018a6b238f0b65cedc363")
BENCH_ITEMS = BASE / "data/bench_items/small_train_n1000.jsonl"
GROUPS = Path(__file__).resolve().parent / "configs/climbmix_groups_v1.json"


def spec(name):
    experiment = EXPERIMENTS[name]
    order = {"order_seed": experiment["order_seed"]} if experiment.get("order_seed") else {}
    return dict(COMMON, target=experiment["target"], factor=experiment["factor"], **order)


def duration_prefix(out, duration):
    return out / "runs" / ("r2_c11_tpp50_" + json.loads((duration / "plan.json").read_text())["id"][:12])


def prepare(plan, duration, root, out, name, *, check_only=False):
    if name == "joint":
        inputs = [EXPERIMENTS[k] for k in EXPERIMENTS[name]["sources"]]
        sources = {entry["target"]: plan.parent / entry["plan"] for entry in inputs}
        return joint_plan.prepare(plan, duration, root, spec(name), sources, check_only=check_only)
    if not (plan / "plan.json").is_file():
        if "controls" in EXPERIMENTS[name]:
            raise FileNotFoundError(f"spacing requires the original plan at {plan}")
        args = ["bash", "ladder/data/m1.sh", sys.executable, "data_mixing.anneal_plan", "--root", str(root),
                "--cache", str(out / "data_cache"), "--out", str(plan), "--duration-plan", str(duration)]
        for key, value in spec(name).items():
            args.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(args, check=True)
    report = json.loads((plan / "plan.json").read_text())
    expected = {**spec(name), "root": str(root), "kind": "anneal", "duration_plan": str(duration)}
    report["root"] = map_path(report["root"])
    if (any(report.get(k) != v for k, v in expected.items())
            or report.get("order_seed", 0) != expected.get("order_seed", 0)):
        raise ValueError(f"incompatible anneal plan: {plan}")
    return report


def cohort_metadata(name, plan, frozen, root, previous, fork, env):
    valid = valid_sets(frozen, plan, root, previous)
    metadata = dict(plan=str(plan), plan_id=frozen["id"], duration_prefix=str(previous),
                    fork=str(fork), start=DECAY, end=END, nodes=2, gpus_per_node=4)
    if "controls" in EXPERIMENTS[name]:
        metadata.update(spacing_metadata(name, previous.parent, metadata, frozen, valid, Path(env["BENCH_ITEMS"])))
    if name == "joint":
        metadata["single_effects"] = joint_plan.single_effects(frozen)
    return valid, metadata


def control_labels(experiment):
    control = experiment["controls"]
    if control in EXPERIMENTS:
        return EXPERIMENTS[control]["runs"]
    return ("A2", "B", "C-fresh", "C-rep")


def check_control(source, arm, item_hash):
    run = source.name + "_" + arm
    for path in (source.parent / run / "DONE", source.parent / run / "pilot.log"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if item_hash is not None:
        result = source / "benchmark_small" / run / f"pilot_iter{END}" / "results.json"
        if not result.is_file():
            raise FileNotFoundError(result)
        bench = json.loads((source / "bench" / f"{arm}.json").read_text())
        if bench["version"] != BENCH_VERSION or bench["items_sha256"] != item_hash:
            raise ValueError(f"control benchmark items differ for {run}")


def check_cohort(source, expected, valid):
    if json.loads((source / "cohort.json").read_text()) != expected:
        raise ValueError(f"control cohort differs at {source}")
    if public_validation((source / "valid_sets.tsv").read_text()).split() != valid.split():
        raise ValueError(f"control validation sets differ at {source}")


def dose_reference(runs, cohort, plan, valid):
    """All three doses read the same original target stream and the same A2 control."""
    directory = Path(cohort["plan"])
    reference = directory.parent / repeat_spacing.DOSE_PLAN
    base = json.loads((reference / "plan.json").read_text())
    expected = dict(spec("c06"), kind="anneal", duration_plan_id=plan["duration_plan_id"],
                    repeat_tokens=plan["repeat_tokens"])
    if (any(base.get(k) != v for k, v in expected.items()) or base.get("order_seed")
            or map_path(base["root"]) != plan["root"]):
        raise ValueError("incompatible 2x reference for the dose experiment")
    if directory != reference:
        # The 1.5x and 3x plans own separate but byte-identical copies of the validation files.
        for filename in ("A.npy", "repeat_pieces.npy", "target.idx", "target.bin",
                         "target_large.idx", "target_large.bin"):
            if (directory / filename).read_bytes() != (reference / filename).read_bytes():
                raise ValueError(f"dose reference differs at {filename}")
    source = runs / f"r2_c06_anneal_{base['id'][:12]}"
    check_cohort(source, dict(cohort, plan=str(reference), plan_id=base["id"]),
                 valid.replace(str(directory) + "/", str(reference) + "/"))
    return dict(a2_prefix=str(source), repeat_plan=str(reference), repeat_plan_id=base["id"])


def spacing_metadata(name, runs, cohort, plan, valid, items):
    """Bind each treatment to its original plan, fork, validation sets and benchmark items."""
    experiment = EXPERIMENTS[name]
    control = experiment["controls"]
    source = runs / (f"r2_{control}_anneal_{plan['id'][:12]}" if control in EXPERIMENTS else control)
    check_cohort(source, cohort, valid)
    if plan["duration_plan_id"] != json.loads((Path(plan["duration_plan"]) / "plan.json").read_text())["id"]:
        raise ValueError("control duration plan changed")
    item_hash = hashlib.sha256(items.read_bytes()).hexdigest() if experiment.get("benchmarks") else None
    treatments = tuple(experiment["runs"])
    anchors = experiment.get("anchors", {})
    metadata = dict(control_prefix=str(source))
    if repeat_spacing.DOSE in treatments:
        metadata.update(dose_reference(runs, cohort, plan, valid))
    for arm in control_labels(experiment):
        origin = Path(metadata["a2_prefix"]) if arm == "A2" and "a2_prefix" in metadata else source
        check_control(origin, arm, item_hash)

    # Older gap experiments stored both rotations even for a single-arm run.
    sweep = repeat_spacing.WINDOW in anchors
    arms = None
    if repeat_spacing.LATE in treatments:
        arms = (repeat_spacing.HALF, repeat_spacing.LATE)
    elif repeat_spacing.DOSE in treatments or plan["target"] != "c06-research":
        arms = treatments
    stats = repeat_spacing.audit(Path(cohort["plan"]), plan, arms=arms, sweep=sweep)
    for arm, record in stats.items():
        if arm == "C-rep":
            continue
        median = record["median_steps"]
        if arm == repeat_spacing.WINDOW:
            ok = 9 <= median <= 11
        elif arm in repeat_spacing.GAPS:
            gap = repeat_spacing.GAPS[arm]
            ok = abs(median - gap) <= 0.02 * gap
        elif arm == repeat_spacing.DOSE:
            gap = plan["steps"] / 6
            ok = record["min_steps"] >= gap * 0.98 and record["max_steps"] <= gap * 1.02
        else:
            ok = 2700 <= median <= 2800
        if not ok or record["same_step"]:
            raise ValueError(f"unexpected spacing for {arm}: {record}")
    metadata["spacing"] = stats
    if anchors:
        prefixes = {}
        for arm, anchor in anchors.items():
            path = runs / f"r2_{anchor}_anneal_{plan['id'][:12]}"
            previous = json.loads((path / "cohort.json").read_text())
            recorded = previous.pop("spacing")
            if (previous != dict(cohort, control_prefix=str(source))
                    or public_validation((path / "valid_sets.tsv").read_text()).split() != valid.split()):
                raise ValueError(f"spacing cohort differs at {path}")
            if recorded[arm]["order_sha256"] != stats[arm]["order_sha256"]:
                raise ValueError(f"spacing order differs for {arm} at {path}")
            if repeat_spacing.LATE in treatments:
                check_control(path, arm, item_hash)
            prefixes[arm] = str(path)
        metadata["spacing_prefixes"] = prefixes
    print(json.dumps(stats, indent=2), flush=True)
    return metadata


def comparison_sources(prefix, name):
    """Ordered mapping from labels to source cohorts. Controls are read in place, A2 first."""
    experiment = EXPERIMENTS[name]
    sources = {}
    if "controls" in experiment:
        cohort = json.loads((prefix / "cohort.json").read_text())
        source = Path(cohort["control_prefix"])
        sources.update(dict.fromkeys(control_labels(experiment), source))
        if "a2_prefix" in cohort:
            sources["A2"] = Path(cohort["a2_prefix"])
        if "anchors" in experiment:
            for arm in experiment["anchors"]:
                sources[arm] = Path(cohort["spacing_prefixes"][arm])
    sources.update(dict.fromkeys(experiment["runs"], prefix))
    return sources


def valid_sets(report, plan, root, previous):
    """The duration A's sets, in its order, when the plan shares its target validation. Otherwise the topic
    groups, the plan's target and target_large, and the v1 validation set of every cluster that is not the target."""
    if report.get("kind") == "joint":
        lines = public_validation((root / "val_groups/valid_sets.tsv").read_text()).strip().splitlines()
        domains = report["domains"]
        for domain, info in domains.items():
            for key in ("target", "target_large"):
                lines.append(f"{key}_{domain} {info['validation']}/{key}")
        clusters = sorted(c for group in json.loads(GROUPS.read_text())["groups"] for c in group["clusters"])
        lines += [f"cluster_{c:02} {root}/val/cluster_{c:02}/val" for c in clusters if f"c{c:02}" not in domains]
        if len({line.split()[0] for line in lines}) != 32:
            raise ValueError("expected all, eight groups, six targets and 17 other clusters")
        for line in lines:
            for suffix in (".bin", ".idx"):
                path = Path(line.split()[1] + suffix)
                if not path.is_file():
                    raise FileNotFoundError(path)
        return "\n".join(lines) + "\n"
    if report.get("validation_sets", "duration") == "duration":
        return public_validation((previous / "valid_sets.tsv").read_text())
    cluster, pattern = TARGETS[report["target"]]
    clusters = sorted(c for group in json.loads(GROUPS.read_text())["groups"] for c in group["clusters"])
    lines = [(root / "val_groups/valid_sets.tsv").read_text().rstrip(),
             f"target {plan}/target", f"target_large {plan}/target_large"]
    lines += [f"cluster_{c:02} {root}/val/cluster_{c:02}/val" for c in clusters if c != cluster or pattern]
    return "\n".join(lines) + "\n"


def launch(plan, prefix, fork, env, queue, name="c11", dry=False):
    experiment = EXPERIMENTS[name]
    ledger = prefix / "jobs.tsv"
    train = ["--nodes=2", "--ntasks-per-node=1", "--gpus-per-node=4", "--cpus-per-task=64",
             "--mem=256G", "--time=24:00:00"]
    qos = env.get("ANNEAL_QOS", "polaris_std_zhuangxinlin")
    serial = env.get("ANNEAL_SERIAL") == "1"
    wait = env.get("ANNEAL_AFTER") or None
    jobs = []
    for label, arm in experiment["runs"].items():
        run = prefix.with_name(prefix.name + "_" + label)
        if not dry and (run / "DONE").exists():
            continue
        # The duration A's own schedule: TPP-50 decay from 22000, validation every 500 steps.
        stage_env = dict(env, RUN=run.name, PILOT_ARM=arm, PILOT_PLAN=str(plan), PILOT_TPP="50",
                         PILOT_PARENT=str(fork), PILOT_START=str(DECAY), PILOT_END=str(END),
                         PILOT_TREATMENT_END=str(END), PILOT_EVAL="500",
                         VALID_SETS=str(prefix / "valid_sets.tsv"), VAL_GROUPS="1",
                         CONFIG="llama3_r2", MODE="pilot", OPT="muon", LR="2e-3", SEED="1234", GPUS_PER_NODE="4")
        print(f"{label}: arm {arm}, load {fork} iter {DECAY}, train through {END}", flush=True)
        job = submit(run.name, ["bash", "data_mixing/pilot_arm.sh", "--slurm"], train,
                     stage_env, queue, ledger, wait, dry, qos=qos)
        jobs.append(job)
        if serial:
            wait = job
    after = ":".join(jobs) or None
    if dry or not (prefix / "report.DONE").exists():
        cmd = ["python", "-m", "data_mixing.r2_anneal", "--experiment", name, "--report", str(prefix)]
        submit(prefix.name + "_report", cmd, ["-N1", "-n1", "-c2", "--mem=16G", "--time=01:00:00"],
               env, queue, ledger, after, dry)
    if experiment.get("benchmarks") and (dry or not (prefix / "eval_small.DONE").exists()):
        evaluation = ["--nodes=1", "--ntasks-per-node=1", "--gpus-per-node=1", "--cpus-per-task=16",
                      "--mem=128G", "--time=12:00:00"]
        cmd = ["srun", "--ntasks=1", "ht-run", "bash", "data_mixing/r2_anneal_eval.sh", str(prefix), name,
               *experiment["runs"]]
        submit(prefix.name + "_eval", cmd, evaluation, env, queue, ledger, after, dry)


def report(prefix, name="c11"):
    """Write every arm's validation losses and their differences from the duration A and from the rerun A2.

    The duration A counts only for the sets it validated on with the same name and prefix (a plan's own target
    is not the duration experiment's target); minus_A is empty for the others, and minus_A2 when the experiment
    has no A2. Every run must have every set at the final iteration.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from objective import parse_log

    runs = comparison_sources(prefix, name)
    cohort = json.loads((prefix / "cohort.json").read_text())
    base = Path(cohort["duration_prefix"])
    logs = {"A": parse_log(str(base.with_name(base.name + "_A") / "pilot.log"))[1]}
    for label, source in runs.items():
        logs[label] = parse_log(str(source.with_name(source.name + "_" + label) / "pilot.log"))[1]
    def table(path):
        return dict(line.split()[:2] for line in public_validation(path.read_text()).splitlines() if line.strip())

    mine, theirs = table(prefix / "valid_sets.tsv"), table(base / "valid_sets.tsv")
    sets = [*mine, "group_mean"]
    averages = {}
    if name == "joint":
        averages["target_large_mean"] = [k for k in mine if k.startswith("target_large_")]
        averages["other17_mean"] = [k for k in mine if k.startswith("cluster_")]
        sets.extend(averages)
    shared = {name for name, path in mine.items() if theirs.get(name) == path}
    groups = {name for name in mine if name.startswith("all_")}
    if groups and groups <= shared:
        shared.add("group_mean")
    rerun = "A2" if "A2" in runs else None
    contrasts = ["C-rep", "B"] if "controls" in EXPERIMENTS[name] else list(EXPERIMENTS[name].get("contrasts", ()))
    if "anchors" in EXPERIMENTS[name]:
        contrasts.extend(EXPERIMENTS[name]["anchors"])

    def value(label, it, set_name):
        loss = logs[label].get(it, {}) if label else {}
        if set_name in averages:
            keys = averages[set_name]
            return mean(loss[k] for k in keys) if all(k in loss for k in keys) else None
        if set_name != "group_mean":
            return loss.get(set_name)
        groups = [loss[k] for k in loss if k.startswith("all_")]
        return mean(groups) if len(groups) == 8 else None

    def minus(loss, baseline):
        return "" if baseline is None else f"{loss - baseline:+.6f}"

    iterations = sorted({i for label in runs for i in logs[label] if DECAY < i <= END})
    if END not in iterations:
        raise ValueError(f"no run reached the final iteration {END}")
    rows = []
    for it in iterations:
        for set_name in sets:
            a = value("A", it, set_name) if set_name in shared else None
            a2 = value(rerun, it, set_name)
            for label in ("A", *runs) if set_name in shared else runs:
                loss = value(label, it, set_name)
                if loss is None:
                    if it == END and label != "A":
                        raise ValueError(f"{label} lacks {set_name} at the final iteration {END}")
                    continue
                rows.append((it, label, set_name, f"{loss:.6f}", minus(loss, a), minus(loss, a2),
                             *(minus(loss, value(ref, it, set_name)) for ref in contrasts)))
    tmp = prefix / "anneal.tsv.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("iteration", "arm", "validation_set", "loss", "minus_A", "minus_A2",
                         *("minus_" + ref for ref in contrasts)))
        writer.writerows(rows)
    tmp.replace(prefix / "anneal.tsv")
    if name == "joint":
        joint_plan.write_comparison(prefix, cohort["single_effects"], END)
    for row in rows:
        if row[0] == END and row[2].startswith("target_large"):
            print(*row, sep="\t")
    (prefix / "report.DONE").touch()


def collect(prefix, name, tasks):
    """Pair the 27500 benchmark scores of every run with the experiment's first run: lm-eval accuracies in
    benchmark_small/scores.tsv, data_mixing/bench_bpb.py scores in bench.tsv. bench<k>/choice<k>/acc<k> are the
    means over the k tasks that are not label tasks (bench_bpb.py), the regmix bench9/choice9 objectives."""
    sources = comparison_sources(prefix, name)
    runs = list(sources)
    experiment = EXPERIMENTS[name]
    contrasts = experiment.get("contrasts", ())
    if "controls" in experiment and (repeat_spacing.LATE in runs or repeat_spacing.DOSE in runs
                                     or experiment["target"] != "c06-research"):
        contrasts = ("B", "C-rep", *experiment.get("anchors", {}))
    collect_scores(prefix, "small", tasks, arms=runs, iterations=(END,), sources=sources, contrasts=contrasts)
    by_arm, items = {}, None
    for label in runs:
        bench = json.loads((sources[label] / "bench" / f"{label}.json").read_text())
        if bench["version"] != BENCH_VERSION or (items and bench["items_sha256"] != items):
            raise ValueError(f"{label}'s bench.json has another version or other items")
        items = bench["items_sha256"]
        scored = bench["tasks"]
        plain = [t for t, d in scored.items() if not d["label"]]
        choice = [t for t in plain if "choice_nll" in scored[t]]
        scores = {f"bench{len(plain)}": mean(scored[t]["bpb"] for t in plain),
                  f"choice{len(choice)}": mean(scored[t]["choice_nll"] for t in choice),
                  f"acc{len(choice)}": mean(scored[t]["acc"] for t in choice)}
        for task, d in scored.items():
            scores.update({f"{task}:{k}": d[k] for k in ("bpb", "choice_nll", "acc") if k in d})
        if by_arm and scores.keys() != by_arm[runs[0]].keys():
            raise ValueError(f"{label} has other benchmark tasks than {runs[0]}")
        by_arm[label] = scores
    references = (runs[0], *contrasts)
    tmp = prefix / "bench.tsv.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("iteration", "arm", "metric", "value", *("minus_" + ref for ref in references)))
        for label, scores in by_arm.items():
            for k, v in scores.items():
                writer.writerow((END, label, k, f"{v:.6f}", *(f"{v - by_arm[ref][k]:+.6f}" for ref in references)))
    tmp.replace(prefix / "bench.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="c11")
    parser.add_argument("--dry-run", action="store_true", help="preview the full graph locally")
    parser.add_argument("--check-spacing", action="store_true",
                        help="verify the frozen plan, controls and exact label gaps without submitting")
    parser.add_argument("--prepare-and-submit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, metavar="PREFIX", help="pair the finished arms' validation losses")
    parser.add_argument("--collect", nargs=2, metavar=("PREFIX", "TASKS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    name = args.experiment
    if args.check_spacing and (("controls" not in EXPERIMENTS[name] and name != "joint")
                               or args.dry_run or args.prepare_and_submit
                               or args.report or args.collect):
        parser.error("--check-spacing requires a spacing experiment and no other action")
    if args.report:
        report(args.report.resolve(), name)
        return
    if args.collect:
        collect(Path(args.collect[0]).resolve(), name, args.collect[1].split(","))
        return
    os.chdir(REPO)
    experiment = EXPERIMENTS[name]
    out = Path(os.environ.get("OUT_ROOT", BASE / "ckpts")).resolve()
    root = Path(map_path(os.environ.get("DATA_ROOT", PUBLIC_M1))).resolve()
    duration = out / "pilot_plans" / DURATION_PLAN
    plan = out / "pilot_plans" / experiment["plan"]
    ctl = plan.parent
    previous = out / "runs/r2_c11_tpp50_DURATION" if args.dry_run else duration_prefix(out, duration)
    fork = previous.with_name(previous.name + "_A") / "ckpt/pilot"
    env = dict(os.environ, OUT_ROOT=str(out), DATA_ROOT=str(root), TRAIN_DATA=str(root / "train_merged"),
               VENV=str(BASE / "envs/megatron"), TOKENIZER=str(BASE / "tokenizers/llama-3"), DRY_RUN="0")
    env.setdefault("BENCH_ITEMS", str(BENCH_ITEMS))
    env["PATH"] = str(Path(env["VENV"]) / "bin") + os.pathsep + env["PATH"]
    for key in ("VALID_DATA", "VALID_NAMES", "MASTER_ADDR", "MASTER_PORT", "EXTRA_ARGS", "EVAL_ONLY", "STOP_TPP"):
        env.pop(key, None)
    if not args.dry_run:
        if not ((fork / f"iter_{DECAY:07d}" / "train_state.pt").is_file()
                and (fork.parents[1] / "DONE").is_file()):
            parser.error(f"missing the duration A checkpoint at {fork}, step {DECAY}")
        if experiment.get("benchmarks") and not Path(env["BENCH_ITEMS"]).is_file():
            parser.error(f"missing BENCH_ITEMS={env['BENCH_ITEMS']}: build it with data_mixing/bench_items.sh")
        if args.check_spacing:
            frozen = prepare(plan, duration, root, out, name, check_only=True)
            if name == "joint":
                valid_sets(frozen, plan, root, previous)
                joint_plan.single_effects(frozen)
                print(json.dumps(frozen, indent=2))
            else:
                cohort_metadata(name, plan, frozen, root, previous, fork, env)
            return
        ctl.mkdir(parents=True, exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
    ledger_name = name if "controls" in experiment else plan.name
    lock_name = ledger_name + (".prepare.lock" if args.prepare_and_submit else ".submit.lock")
    lock = contextlib.nullcontext() if args.dry_run else (ctl / lock_name).open("a")
    with lock as f:
        queue = {}
        if not args.dry_run:
            fcntl.flock(f, fcntl.LOCK_EX)
            listing = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%A|%T|%E"], text=True)
            queue = {job_name: (job, state, deps) for job_name, job, state, deps in
                     (line.strip().split("|") for line in listing.splitlines() if line.strip())}
        if not args.prepare_and_submit:
            prep_name = f"r2-{name}-anneal-plan-" + hashlib.sha256(str(plan).encode()).hexdigest()[:8]
            cmd = [str(Path(env["VENV"]) / "bin/python"), "-m", "data_mixing.r2_anneal", "--experiment", name,
                   "--prepare-and-submit"]
            submit(prep_name, cmd, ["-N1", "-n1", "-c8", "--mem=96G", "--time=12:00:00"],
                   env, queue, ctl / (ledger_name + ".jobs.tsv"), dry=args.dry_run)
            if not args.dry_run:
                return
        report_ = None if args.dry_run else prepare(plan, duration, root, out, name)
        key = report_["id"][:12] if report_ else "PLAN_ID"
        prefix = out / "runs" / f"r2_{name}_anneal_{key}"
        if report_:
            valid, metadata = cohort_metadata(name, plan, report_, root, previous, fork, env)
            prefix.mkdir(parents=True, exist_ok=True)
            cohort = json.dumps(metadata, indent=2) + "\n"
            for filename, contents in (("valid_sets.tsv", valid), ("cohort.json", cohort)):
                path = prefix / filename
                if path.exists():
                    existing = path.read_text()
                    if filename == "valid_sets.tsv":
                        existing = public_validation(existing)
                    if existing != contents:
                        raise ValueError(f"existing experiment has different metadata in {path}")
                else:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(contents)
                    tmp.replace(path)
        print(f"run prefix: {prefix}", flush=True)
        launch(plan, prefix, fork, env, queue, name, args.dry_run)


if __name__ == "__main__":
    main()
