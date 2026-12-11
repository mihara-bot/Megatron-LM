# R2-sized proxy for data-mixing checks (data_mixing/mix_sweep.sh with GPUS=8): the llama3_r2 model, batch and
# intervals, as one WSD run to TPP 20 instead of the rung's stable run to TPP 100 with decay branches. Sourced by
# ladder/train.sh. Not a scaling rung: the name must not match llama3_r*, which the ladder tests and analysis pick up.
#
# E(20) = 11000 iterations = 11.5B tokens, decay from 8800: the schedule of the R2 TPP20 branch (--lr-decay-iters
# 11000, WSD decay 2200 iterations), without the stable run before it. 8 GPUs of one node: MBS 8, 4 grad-accum steps.
_mix_r2_lr=${LR:-}
source "$(dirname "${BASH_SOURCE[0]}")/llama3_r2.sh"

TPP_MAX=20
BRANCH_TPPS=""
LR=${_mix_r2_lr:-2.1e-3}   # the R2 Muon optimum at TPP 20 (m1, v1 data); a run list sets its own
LR_GRID="2.1e-3"
unset _mix_r2_lr
