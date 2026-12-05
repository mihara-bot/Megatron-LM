# R1-sized proxy for data-mixing checks (data_mixing/mix_sweep.sh with GPUS=4): the llama3_r1 model, batch and
# intervals, as one WSD run to TPP 20 instead of the rung's stable run to TPP 100 with decay branches. Sourced by
# ladder/train.sh. Not a scaling rung: the name must not match llama3_r*, which the ladder tests and analysis pick up.
#
# E(20) = 7000 iterations = 7.34B tokens, decay from 5600: the schedule of the R1 TPP20 branch (--lr-decay-iters 7000,
# WSD decay 1400 iterations), without the stable run before it. 4 GPUs: MBS 8, 8 grad-accum steps.
_mix_r1_lr=${LR:-}
source "$(dirname "${BASH_SOURCE[0]}")/llama3_r1.sh"

TPP_MAX=20
BRANCH_TPPS=""
LR=${_mix_r1_lr:-3.4e-3}   # the R1 Muon optimum at TPP 20 (m1, v1 data); a run list sets its own
LR_GRID="3.4e-3"
unset _mix_r1_lr
