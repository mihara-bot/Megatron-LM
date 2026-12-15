"""Few-shot Countdown Zero-RL on the R2 SFN pretraining margin matrix."""

# Keep the short run names used on Polaris. Values index run_zero_rl.ARMS.
ARMS = {"d0": "d0", "f005": "f0.05", "r005": "r0.05", "f002": "f0.02", "r002": "r0.02"}
TEMPERATURES = (0.5, 0.7, 0.3, 0.9, 1.0)
FIXED_T = 0.7
STEPS = (0, 500, 1000, 2000)
SAMPLES = 64
PROMPTS = 16
GROUP_SIZE = 8
EPOCH_SIZE = 8000
MAX_NEW_TOKENS = 256
