"""Build matched training prompts with different operation families on the same operands."""

from collections import defaultdict

from ladder.rl.zero_countdown import EPOCH_SIZE, PROMPTS
from ladder.sft.countdown.countdown_solver import solve

# One of each single/single pair plus two single/double pairs per optimizer update.
SINGLE_PAIRS = (
    ("sum", "signed"),
    ("mul_add", "division"),
    ("mul_sub", "signed"),
    ("mul_sub", "grouped"),
    ("grouped", "division"),
    ("signed", "division"),
)
MIXED = ("single", "double")


def family(code):
    """Partition canonical three-leaf expressions, independent of operand order."""
    if "/" in code:
        return "division"
    if code.startswith("P("):
        return "grouped"  # A product with a sum/difference, or a pure product.
    if "*" in code:
        return "mul_sub" if "-" in code else "mul_add"
    return "signed" if "-" in code else "sum"


def options(nums, goals, rng):
    singles = defaultdict(list)
    doubles = []
    for count, targets in goals.items():
        for target in targets:
            codes = sorted(solve(nums, target, integer=False))
            if len(codes) != count:
                continue
            if count == 1:
                singles[family(codes[0])].append((target, codes))
            else:
                doubles.append((target, codes))
    mixed = [
        (one, two)
        for two in doubles
        for kind, choices in singles.items()
        if kind not in ("sum", "mul_add") and kind not in map(family, two[1])
        for one in choices
    ]
    if mixed:
        yield MIXED, rng.choice(mixed)
    for a, b in SINGLE_PAIRS:
        if a in singles and b in singles:
            yield (a, b), (rng.choice(singles[a]), rng.choice(singles[b]))


def paired_training(pool, rng, steps=EPOCH_SIZE // PROMPTS, *, epochs=4):
    """Sample triples without replacement. Keep both prompts in the same GRPO update."""
    available = defaultdict(list)
    for nums, goals in pool:
        for slot, pair in options(nums, goals, rng):
            available[slot].append((nums, pair))

    selected = {}
    used = set()
    slots = (MIXED,) + SINGLE_PAIRS
    for slot in sorted(slots, key=lambda k: len(available[k])):
        rng.shuffle(available[slot])
        need = steps * (2 if slot == MIXED else 1)
        rows = []
        for nums, pair in available[slot]:
            if nums in used:
                continue
            used.add(nums)
            arr = list(nums)
            rng.shuffle(arr)
            rows.append(
                [
                    dict(id=f"p{len(used)}-{target}", nums=arr, target=target, classes=codes)
                    for target, codes in pair
                ]
            )
            if len(rows) == need:
                break
        if len(rows) != need:
            raise ValueError(f"Only found {len(rows)} of {need} training pairs for {slot}")
        selected[slot] = rows

    train = []
    for _ in range(epochs):
        for pairs in selected.values():
            rng.shuffle(pairs)
        for i in range(steps):
            batch = [selected[k][i] for k in SINGLE_PAIRS] + selected[MIXED][2 * i : 2 * i + 2]
            rng.shuffle(batch)
            for pair in batch:
                rng.shuffle(pair)
                train.extend(pair)
    return train
