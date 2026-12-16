"""Few-shot Countdown Zero-RL on the R2 SFN pretraining margin matrix."""

from dataclasses import asdict, dataclass

# Keep the short run names used on Polaris. Values index run_zero_rl.ARMS.
ARMS = {"d0": "d0", "f005": "f0.05", "r005": "r0.05", "f002": "f0.02", "r002": "r0.02"}
LONG_ARMS = ("d0", "f005", "r005")
TEMPERATURES = (0.5, 0.7, 0.3, 0.9, 1.0)
FIXED_T = 0.7
STEPS = (0, 500, 1000, 2000)
DESIGNS = ("v1", "paired", "contrastive")
PAIRED_STEPS = (0, 250, 500, 1000, 2000)
SAMPLES = 64
PROMPTS = 16
GROUP_SIZE = 8
EPOCH_SIZE = 8000
EPOCH_STEPS = EPOCH_SIZE // PROMPTS
MAX_NEW_TOKENS = 256


@dataclass(frozen=True)
class ReverseArm:
    """A training condition. The primary test always uses the original prompt at FIXED_T."""

    pretrain: str
    temperature: float = FIXED_T
    three_numbers: bool = False
    valid_reward: float = 0.0

    @property
    def scan_temperatures(self):
        # Cross both prompts with both temperatures on the same r005 calibration questions.
        return (0.5, FIXED_T) if self.pretrain == "r0.05" else (FIXED_T,)


REVERSE_ARMS = {
    "r002": ReverseArm("r0.02"),
    "r005_3num": ReverseArm("r0.05", temperature=0.5, three_numbers=True),
    "r005_valid": ReverseArm("r0.05", valid_reward=0.1),
}


def reverse_settings():
    return {arm: asdict(spec) for arm, spec in REVERSE_ARMS.items()}


def pretrain_key(arm):
    return REVERSE_ARMS[arm].pretrain if arm in REVERSE_ARMS else ARMS[arm]


def checkpoints(design, steps, *, long_run=False):
    """Select the post-training evaluations for a full run or a one-epoch pilot."""
    if long_run:
        if design not in ("contrastive", "paired") or steps not in (2000, 4000):
            raise ValueError("--long requires paired or contrastive and 2000 or 4000 steps")
        return tuple(range(0, steps + 1, EPOCH_STEPS))
    if design == "v1":
        if steps != STEPS[-1]:
            raise ValueError("The v1 reproduction requires 2000 steps")
        return STEPS
    if design not in DESIGNS or steps not in (EPOCH_SIZE // PROMPTS, PAIRED_STEPS[-1]):
        raise ValueError(f"Invalid Countdown study {design}, {steps} steps")
    return tuple(s for s in PAIRED_STEPS if s <= steps)
