# Qwen3 R3 Muon LR sweep (2026-12-03), one horizon at a time. Chain file for ladder/launch/chain.sbatch:
#   mkdir -p logs
#   CHAIN=ladder/chains/qwen3_r3_lr_sweep.sh \
#       sbatch --nodes=4 --time=72:00:00 -J qwen3_r3-chain ladder/launch/chain.sbatch
# Preview (no SLURM, writes nothing):
#   DRY_RUN=1 NNODES=4 CHAIN=ladder/chains/qwen3_r3_lr_sweep.sh bash ladder/launch/chain.sbatch
# It takes 60-75 h on 4 nodes, about the 72 h limit. Resubmitting the same command continues it:
# finished runs exit at once, every choice below is read again from the logs, and the interrupted run
# resumes from its latest checkpoint. A second copy submitted with --dependency=afterany:<first job> keeps
# its place in the FIFO queue.
#
# Where lr* should be (Muon, window 2; TPP 20 / 50 / 100):
#   Qwen3  R1 3.95 / 2.91 / 2.32e-3     R2 2.84 / 2.14 / 1.73e-3      (R2/R1 ~0.73)
#   Llama3 R2 2.07 / 1.81 / 1.59e-3     R3 ~2.5-2.9 / ~2.3 / 1.84e-3  (R3/R2 ~1.2-1.3)
# lr* ~ 1/(d*L) predicts R2 -> R3 x0.64, i.e. 1.8 / 1.4 / 1.1e-3. Llama's R2 -> R3 step, with the same
# GBS change from 1M to 1.5M tokens, predicts x1.2-1.3, i.e. 3.7 / 2.7 / 2.0e-3. A fixed 3-point grid
# cannot cover both, so each horizon takes its points from the result of the one before. In both
# families and every rung so far, lr*_50 ~ 0.75 lr*_20 and lr*_100 ~ 0.8 lr*_50.
#   A  TPP20: 2e-3, 2.8e-3, 1.4e-3, 4e-3: stable run to the TPP20 decay start (11200) + TPP20 branch,
#      ~3.4 h each. While the best is at an end of the points run so far, add the next grid point
#      beyond it (at most 2).
#   B  TPP50: B20/sqrt2, B20, B20/2 (B20 = best at TPP20): stable run continued to 28000 + TPP50 branch,
#      ~5.8 h each (~9 h for an LR new here, which also gets a TPP20 branch). If the best is at an end,
#      one more point beyond it.
#   C  TPP100: B50/sqrt2 and B50 (B50 = best at TPP50), continued to 70000, ~10 h each; then the grid
#      point beyond the better of the two (~10 h, ~17 h if it starts from scratch).
# Time: A ~14 h, B ~17-21 h, C ~30-37 h, plus 0-15 h for added end points. At 0.87 s/iter (estimated from
# Llama3-R3 and the FLOPs ratio, not measured).
#
# Disk: a Qwen3-R3 checkpoint is ~14 GB, and the stable run keeps every multiple of 5600 (13 at
# TPP100, ~180 GB per LR); /fast had 624 GB free on 2026-12-03. prune deletes, after each stage of an
# LR, the stable-run checkpoints that no branch starts from: it keeps 11200, 28000, 70000 and the latest.
# What stays is ~70 GB per LR run to TPP100.
#
# Fit (needs numpy, scipy, matplotlib):
#   python ladder/analysis/lr_fit.py --logs 'logs/*.out' --config qwen3_r3 --opt muon \
#       --window 2.0 --noise 1e-3 --out-dir logs/lr_fit
export CONFIG=qwen3_r3 OPT=muon
GRID=(7e-4 1e-3 1.4e-3 2e-3 2.8e-3 4e-3 5.6e-3)   # sqrt(2) apart, the points of the other rungs
KEEP=" 11200 28000 70000 "                        # S(20), S(50) and E(100) of qwen3_r3

gi() {   # gi <lr>: index of <lr> in GRID, -1 if it is not there
    local i
    for i in "${!GRID[@]}"; do
        if [ "${GRID[$i]}" = "$1" ]; then echo "$i"; return; fi
    done
    echo -1
}

nb() {   # nb <lr> <k>: the grid point k steps above <lr> (k < 0: below), nothing past the ends
    local i
    if [ "$(gi "$1")" -lt 0 ]; then return; fi
    i=$(( $(gi "$1") + $2 ))
    if [ "$i" -ge 0 ] && [ "$i" -lt "${#GRID[@]}" ]; then echo "${GRID[$i]}"; fi
}

edge() {   # edge <lr> <lr>...: 1 if the first is the highest of the list, -1 if the lowest, else 0
    local i n hi=1 lo=1
    i=$(gi "$1"); shift
    for n in "$@"; do
        if [ "$(gi "$n")" -gt "$i" ]; then hi=0; fi
        if [ "$(gi "$n")" -lt "$i" ]; then lo=0; fi
    done
    if [ "$hi" = 1 ]; then echo 1; elif [ "$lo" = 1 ]; then echo -1; else echo 0; fi
}

best() {   # best <tag> <lr>...: the LR whose <tag> run (tpp20, tpp50, main) ends lowest; nothing if none ended
    local tag=$1 lr l b="" bl=""
    shift
    for lr in "$@"; do
        l=$(endpoint "qwen3_r3-muon-lr$lr-$tag")
        echo "   $tag lr $lr: ${l:-n/a}"   >&2
        if [ -n "$l" ] && { [ -z "$bl" ] || below "$l" "$bl"; }; then b=$lr; bl=$l; fi
    done
    echo "$b"
}

prune() {   # prune <lr>: delete the stable run's checkpoints that are neither in KEEP nor the latest
    local d f i latest
    d=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}/runs/qwen3_r3_muon_lr$1/ckpt/main
    if [ "$DRY" = 1 ] || [ ! -f "$d/latest_checkpointed_iteration.txt" ]; then return 0; fi
    latest=$(cat "$d/latest_checkpointed_iteration.txt")
    for f in "$d"/iter_*; do
        [ -d "$f" ] || continue
        i=$((10#${f##*iter_}))
        if [ "$i" -lt "$latest" ] && [[ "$KEEP" != *" $i "* ]]; then
            echo "== $(stamp) prune $f"
            rm -rf "$f"
        fi
    done
}

to20() {   # to20 <lr>: stable run to the TPP20 decay start + TPP20 branch
    step "s20-$1" - LR=$1 MODE=stable STOP_TPP=20
    step "b20-$1" "s20-$1" LR=$1 MODE=branch TPP=20
    prune "$1"
}

to50() {   # to50 <lr>: stable run to the TPP50 decay start + TPP50 branch (+ TPP20 branch, at once if done)
    step "s50-$1" - LR=$1 MODE=stable STOP_TPP=50
    step "b20-$1" "s50-$1" LR=$1 MODE=branch TPP=20
    step "b50-$1" "s50-$1" LR=$1 MODE=branch TPP=50
    prune "$1"
}

to100() {   # to100 <lr>: stable run to the end (TPP100)
    step "s100-$1" - LR=$1 MODE=stable
    prune "$1"
}

# ---- A: TPP20 ----
RUN20="2e-3 2.8e-3 1.4e-3 4e-3"
for lr in $RUN20; do to20 "$lr"; done
B20=$(best tpp20 $RUN20)
for _ in 1 2; do
    if [ -z "$B20" ]; then break; fi
    e=$(edge "$B20" $RUN20)
    if [ "$e" = 0 ]; then break; fi
    x=$(nb "$B20" "$e")
    if [ -z "$x" ]; then break; fi
    echo "== $(stamp) best at TPP20 is the end point $B20: adding $x"
    to20 "$x"
    RUN20+=" $x"
    B20=$(best tpp20 $RUN20)
done
if [ -z "$B20" ]; then echo "== $(stamp) no TPP20 result: stop"; return 1; fi
echo "== $(stamp) best at TPP20: $B20"

# ---- B: TPP50 ----
RUN50=""
for k in -1 0 -2; do
    x=$(nb "$B20" "$k")
    if [ -n "$x" ]; then RUN50+=" $x"; fi
done
echo "== $(stamp) TPP50 points:$RUN50"
for lr in $RUN50; do to50 "$lr"; done
B50=$(best tpp50 $RUN50)
if [ -z "$B50" ]; then echo "== $(stamp) no TPP50 result: stop"; return 1; fi
e=$(edge "$B50" $RUN50)
x=""
if [ "$e" != 0 ]; then x=$(nb "$B50" "$e"); fi
if [ -n "$x" ]; then
    echo "== $(stamp) best at TPP50 is the end point $B50: adding $x"
    to50 "$x"
    RUN50+=" $x"
    B50=$(best tpp50 $RUN50)
fi
echo "== $(stamp) best at TPP50: $B50"

# ---- C: TPP100 ----
LO=$(nb "$B50" -1)
echo "== $(stamp) TPP100 points: $LO $B50"
for lr in $LO $B50; do to100 "$lr"; done
B100=$(best main $LO $B50)
if [ -z "$B100" ]; then echo "== $(stamp) no TPP100 result: stop"; return 1; fi
if [ "$B100" = "$LO" ]; then x=$(nb "$LO" -1); else x=$(nb "$B50" 1); fi
if [ -n "$x" ]; then
    echo "== $(stamp) better at TPP100: $B100, adding $x beyond it"
    to100 "$x"
fi
B100=$(best main $LO $B50 $x)
echo "== $(stamp) best at TPP100: $B100"
