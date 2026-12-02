# Llama R3 Muon LR sweep, third round (2026-12-02): 3.4e-3, between 2.8e-3 and 4e-3. Chain file for
# ladder/launch/chain.sbatch, 2.5 h on 4 nodes, up to ~14 h with the conditional steps:
#   CHAIN=ladder/chains/llama3_r3_lr3.4e-3.sh \
#       sbatch --nodes=2-4 --time=36:00:00 -J llama3_r3-chain ladder/launch/chain.sbatch
#
# Validation loss at TPP 20 / 50 / 100 so far:
#   7e-4 2.5947 / 2.5024 / 2.4463    1e-3 2.5887 / 2.4963 / 2.4427    1.4e-3 2.5868 / 2.4937 / 2.4417
#   2e-3 2.5805 / 2.4918 / 2.4412    2.8e-3 2.5783 / 2.4919 / (job 6609)    4e-3 2.5917 / - / -
# 4e-3 loses at TPP20 by +0.013, far more than the +0.002 that the quadratic through 1.4e-3 / 2e-3 /
# 2.8e-3 predicts (lr* 2.9e-3, k 0.016), so it is past a high-LR cliff and only bounds the fit. With 4e-3
# in the fit instead, lr* is 2.5e-3 with k 0.064. 3.4e-3 at TPP20 tells them apart: ~+0.0004 over 2.8e-3
# (lr* ~2.9e-3, cliff above 3.4e-3), ~+0.005 (lr* ~2.5e-3), >> +0.01 (cliff between 2.8e-3 and 3.4e-3).
# Inside the basin it is also the missing high-side point at TPP50 (2e-3 and 2.8e-3 tie there).
export CONFIG=llama3_r3 OPT=muon
# Submitted with --nodes=2-4 so it starts on whatever whole nodes the previous chain frees. GBS 384:
# 4 nodes MBS 12 x DP 32, 2 nodes MBS 12 x DP 16 x 2; 3 nodes need MBS 8 x DP 24 x 2.
if [ "${SLURM_NNODES:-${NNODES:-4}}" = 3 ]; then export MBS=8; fi

step 1 -  LR=3.4e-3 MODE=stable STOP_TPP=20   # 3.4e-3 to the TPP20 decay start (iter 9600)       ~2.0 h
step 2 1  LR=3.4e-3 MODE=branch TPP=20        # 3.4e-3 at TPP20                                    ~0.5 h

L=$(endpoint llama3_r3-muon-lr3.4e-3-tpp20)
echo "== 3.4e-3 at TPP20: ${L:-n/a} (2.8e-3: 2.5783, 4e-3: 2.5917)"
if below "$L" 2.5783 6e-3; then              # inside the basin: continue for the TPP50 bracket point
    step 3 1 LR=3.4e-3 MODE=stable STOP_TPP=50   # continued to the TPP50 decay start (24000)       ~2.9 h
    step 4 3 LR=3.4e-3 MODE=branch TPP=50        # 3.4e-3 at TPP50                                  ~1.2 h
    L=$(endpoint llama3_r3-muon-lr2.8e-3-main)
    echo "== 2.8e-3 at TPP100: ${L:-n/a} (2e-3: 2.441238)"
    if below "$L" 2.441238 1.5e-3; then      # 2.8e-3 does not clearly lose at TPP100: bracket with 3.4e-3
        step 5 3 LR=3.4e-3 MODE=stable           # continued from 24000 to TPP100                   ~7.5 h
    fi
fi
